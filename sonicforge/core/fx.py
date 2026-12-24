"""Effects: convolution reverb, delay, chorus/flanger, dynamics, stereo tools.

The reverbs are built from synthetic impulse responses (exponentially decaying
noise with early reflections, damping and stereo decorrelation). No sample
libraries are shipped or required, yet the spaces sound like real rooms,
plates, halls and cathedrals because the energy envelope and spectral damping
follow physical decay behaviour.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .util import (
    clamp,
    db_to_lin,
    lin_to_db,
    make_rng,
    normalize,
    peak,
)
from .dsp import (
    adsr,
    bandpass,
    dc_block,
    drive,
    envelope_follower,
    highpass,
    high_shelf,
    lowpass,
    low_shelf,
    peaking,
    smooth,
)

try:
    from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
    from scipy.signal import fftconvolve, lfilter
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY = False

    def maximum_filter1d(x, size, mode="nearest"):  # type: ignore
        size = max(1, int(size))
        pad = size // 2
        xp = np.pad(x, pad, mode="edge")
        out = np.empty_like(x)
        for i in range(len(x)):
            out[i] = np.max(xp[i:i + size])
        return out

    def minimum_filter1d(x, size, mode="nearest"):  # type: ignore
        size = max(1, int(size))
        pad = size // 2
        xp = np.pad(x, pad, mode="edge")
        out = np.empty_like(x)
        for i in range(len(x)):
            out[i] = np.min(xp[i:i + size])
        return out

    def uniform_filter1d(x, size, mode="nearest"):  # type: ignore
        size = max(1, int(size))
        pad = size // 2
        xp = np.pad(x, pad, mode="edge")
        c = np.cumsum(np.concatenate([[0.0], xp]))
        out = (c[size:] - c[:-size]) / size
        return out[: len(x)]


# --------------------------------------------------------------------------------------
# Reverb
# --------------------------------------------------------------------------------------
_SPACES = {
    "room":      {"duration": 0.8,  "damping": 0.25, "early": 0.35, "bright": 0.85},
    "chamber":   {"duration": 1.8,  "damping": 0.35, "early": 0.28, "bright": 0.7},
    "hall":      {"duration": 2.4,  "damping": 0.40, "early": 0.22, "bright": 0.65},
    "plate":     {"duration": 1.6,  "damping": 0.30, "early": 0.10, "bright": 0.75},
    "spring":    {"duration": 0.9,  "damping": 0.55, "early": 0.45, "bright": 0.55},
    "tunnel":    {"duration": 3.0,  "damping": 0.55, "early": 0.30, "bright": 0.5},
    "cathedral": {"duration": 4.5,  "damping": 0.60, "early": 0.18, "bright": 0.45},
}


@lru_cache(maxsize=32)
def _ir_cached(sr: int, size: str, decay: float, damping: float,
               predelay: float, seed: int, width: float) -> tuple[np.ndarray, ...]:
    """Build (and cache) a stereo impulse response. Cached by rounded params."""
    spec = _SPACES.get(size, _SPACES["hall"])
    duration = spec["duration"] * max(0.25, min(decay, 3.0))
    damping = spec["damping"] if damping is None else damping
    bright = spec["bright"]
    n = max(64, int(duration * sr))
    rng = make_rng(seed, "ir-" + size)
    t = np.arange(n, dtype=np.float64) / sr
    env = np.exp(-t * (6.9 / max(duration, 0.05)))  # ~ -60 dB at `duration`
    # Two independent noise beds decorrelate L/R; spectral damping darkens the tail.
    nL = rng.standard_normal(n)
    nR = rng.standard_normal(n)
    tail_l = lowpass(nL, sr, 1200 + 7000 * bright)
    tail_r = lowpass(nR, sr, 1200 + 7000 * bright)
    dark_l = lowpass(nL, sr, 250 + 1400 * bright)
    dark_r = lowpass(nR, sr, 250 + 1400 * bright)
    L = (1 - damping) * tail_l + damping * dark_l
    R = (1 - damping) * tail_r + damping * dark_r
    L *= env
    R *= env
    # Early reflections: short sparse taps in the first 70 ms, alternating sign.
    er_l = np.zeros(n)
    er_r = np.zeros(n)
    taps = 10
    for i in range(taps):
        idx = int((0.0015 + i * 0.0055 + rng.uniform(0, 0.003)) * sr)
        if idx >= n:
            break
        g = (0.6 ** i) * (1.0 if i % 2 == 0 else -1.0) * spec["early"] * 0.6
        er_l[idx] += g * rng.uniform(0.7, 1.0)
        j = min(n - 1, idx + int(rng.uniform(0.0001, 0.002) * sr))
        er_r[j] += g * rng.uniform(0.7, 1.0)
    L = L + er_l
    R = R + er_r
    # Remove rumble and excessive top.
    L = highpass(lowpass(L, sr, 9000 * bright + 1000), sr, 120, 0.707)
    R = highpass(lowpass(R, sr, 9000 * bright + 1000), sr, 120, 0.707)
    # Pre-delay.
    pre = max(0, int(predelay * sr))
    ir = np.zeros((n + pre, 2), dtype=np.float64)
    if pre:
        ir[pre:] = np.stack([L, R], axis=1)
    else:
        ir[:] = np.stack([L, R], axis=1)
    ir *= width
    # Unit energy so the wet signal has roughly the same RMS as the dry signal.
    energy = float(np.sum(ir * ir)) + 1e-12
    ir /= math.sqrt(energy)
    return ir


def make_ir(sr: int, size: str = "hall", decay: float = 1.0, damping: float | None = None,
            predelay: float = 0.02, seed: int = 0, width: float = 1.0) -> np.ndarray:
    d = 0.4 if damping is None else float(damping)
    ir = _ir_cached(int(sr), size, round(float(decay), 3), round(d, 2),
                    round(float(predelay), 3), int(seed), round(float(width), 2))
    return ir.copy()


def convolve_reverb(x: np.ndarray, sr: int, ir: np.ndarray, mix: float = 0.3) -> np.ndarray:
    """Convolve a buffer with a stereo IR and blend dry/wet."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    wet = np.zeros_like(x)
    for ch in range(min(2, ir.shape[1])):
        wet[:, ch] = fftconvolve(x[:, ch], ir[:, ch])[: len(x)]
    m = clamp(mix, 0.0, 1.0)
    return (x * (1.0 - m) + wet * m).astype(np.float32)


def reverb(x: np.ndarray, sr: int, size: str = "hall", mix: float = 0.3,
           decay: float = 1.0, damping: float | None = None, predelay: float = 0.02,
           seed: int = 0, width: float = 1.0) -> np.ndarray:
    """High-quality synthetic convolution reverb.

    ``size``: room, chamber, hall, plate, spring, tunnel, cathedral.
    ``mix``: 0 = dry, 1 = wet.
    """
    ir = make_ir(sr, size, decay, damping, predelay, seed, width)
    return convolve_reverb(x, sr, ir, mix)


# --------------------------------------------------------------------------------------
# Delay / modulation
# --------------------------------------------------------------------------------------
def delay(x: np.ndarray, sr: int, time: float = 0.25, feedback: float = 0.35,
          mix: float = 0.25, damping: float = 0.3, pingpong: bool = False,
          taps: int = 5) -> np.ndarray:
    """Feedback delay with optional damped repeats and ping-pong routing."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    n = len(x)
    d = max(1, int(time * sr))
    if d >= n:
        return x.astype(np.float32)
    wet = x.copy()
    for k in range(1, taps + 1):
        if k * d >= n:
            break
        g = feedback ** k
        shifted = np.zeros_like(x)
        shifted[k * d:] = x[: n - k * d] * g
        if damping > 0:
            shifted = lowpass(shifted, sr, 12000 * (1 - damping) + 600)
        wet += shifted
    wet = wet - x  # taps only
    if pingpong:
        wet = wet[:, ::-1]
    m = clamp(mix, 0.0, 1.0)
    return (x * (1 - m) + wet * m).astype(np.float32)


def chorus(x: np.ndarray, sr: int, rate: float = 0.5, depth_ms: float = 2.5,
           mix: float = 0.35, voices: int = 2, seed: int = 0) -> np.ndarray:
    """Modulated-delay chorus with linear interpolation (stereo, no combing)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    n = len(x)
    out = x.copy()
    rng = make_rng(seed, "chorus")
    t = np.arange(n, dtype=np.float64) / sr
    for ch in range(2):
        acc = np.zeros(n)
        for v in range(voices):
            phase = rng.uniform(0, 2 * math.pi)
            base = (1.5 + depth_ms) * sr / 1000.0
            depth = depth_ms * sr / 1000.0
            delay_samples = base + depth * np.sin(2 * math.pi * rate * t + phase)
            idx = np.clip(np.arange(n) - delay_samples, 0, n - 1)
            acc += np.interp(idx, np.arange(n), x[:, ch])
        out[:, ch] += (acc / max(voices, 1) - x[:, ch]) * mix
    return out.astype(np.float32)


def flanger(x: np.ndarray, sr: int, rate: float = 0.15, depth_ms: float = 1.8,
            feedback: float = 0.35, mix: float = 0.3) -> np.ndarray:
    """Feedback flanger built from a few damped, modulated taps."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    n = len(x)
    out = x.copy()
    t = np.arange(n, dtype=np.float64) / sr
    for ch in range(2):
        d = (1.0 + depth_ms) * sr / 1000.0 + depth_ms * sr / 1000.0 * np.sin(
            2 * math.pi * rate * t + ch * 0.7)
        idx = np.clip(np.arange(n) - d, 0, n - 1)
        wet = np.interp(idx, np.arange(n), x[:, ch])
        for _ in range(3):
            wet = wet + feedback * np.interp(np.clip(np.arange(n) - d * 2, 0, n - 1),
                                             np.arange(n), wet) * 0.5
        out[:, ch] = x[:, ch] * (1 - mix) + wet * mix
    return out.astype(np.float32)


def haas(x: np.ndarray, sr: int, ms: float = 12.0) -> np.ndarray:
    """Haas widening: delay the right channel by a few milliseconds."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    d = max(0, int(ms * sr / 1000))
    if d == 0 or d >= len(x):
        return x.astype(np.float32)
    out = x.copy()
    out[d:, 1] = x[:-d, 1]
    return out.astype(np.float32)


def stereo_width(x: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Mid/side width. 0 = mono, 1 = original, up to 1.5 = wider."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x.astype(np.float32)
    mid = 0.5 * (x[:, 0] + x[:, 1])
    side = 0.5 * (x[:, 0] - x[:, 1]) * clamp(amount, 0.0, 1.5)
    return np.stack([mid + side, mid - side], axis=1).astype(np.float32)


def wow_flutter(x: np.ndarray, sr: int, rate: float = 0.6,
                depth: float = 0.0015) -> np.ndarray:
    """Subtle tape wow/flutter (slow pitch modulation) for lo-fi material."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    t = np.arange(n, dtype=np.float64) / sr
    mod = np.sin(2 * math.pi * rate * t + 0.3) * depth
    idx = np.clip(t * (1 + mod) * sr, 0, n - 1)
    out = np.stack([np.interp(idx, np.arange(n), x[:, c]) for c in range(x.shape[1])], axis=1)
    return out.astype(np.float32)


# --------------------------------------------------------------------------------------
# Dynamics
# --------------------------------------------------------------------------------------
def _soft_knee_gain(level_db: np.ndarray, threshold_db: float, ratio: float,
                    knee_db: float) -> np.ndarray:
    over = level_db - threshold_db
    half = knee_db / 2.0
    linear = over <= -half
    bent = over >= half
    gain = np.zeros_like(level_db)
    if np.any(bent):
        gain[bent] = -over[bent] * (1.0 - 1.0 / max(ratio, 1.0))
    mid = ~(linear | bent)
    if np.any(mid):
        gain[mid] = -(1.0 / max(ratio, 1.0) - 1.0) * (
            (over[mid] + half) ** 2) / (2.0 * max(knee_db, 1e-6))
    return gain


def compress(x: np.ndarray, sr: int, threshold_db: float = -18.0, ratio: float = 3.0,
             attack: float = 0.008, release: float = 0.15, knee_db: float = 6.0,
             makeup_db: float = 0.0, lookahead: float = 0.005) -> np.ndarray:
    """Feed-forward compressor with soft knee, RMS-ish detector and lookahead."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    win = max(1, int(lookahead * sr))
    peak_env = maximum_filter1d(np.max(np.abs(x), axis=1), size=win * 2 + 1, mode="nearest")
    # RMS smoothing for a less twitchy detector (uniform filter, not convolution).
    level = np.sqrt(uniform_filter1d(peak_env ** 2, size=win, mode="nearest") + 1e-12)
    level_db = 20.0 * np.log10(np.maximum(level, 1e-12))
    gain_db = _soft_knee_gain(level_db, threshold_db, max(ratio, 1.0), knee_db)
    target = db_to_lin(gain_db + makeup_db)
    a = 1.0 - math.exp(-1.0 / max(release * sr, 1.0))
    target = lfilter([a], [1.0, a - 1.0], target) if _HAVE_SCIPY else target
    return (x * target[:, None]).astype(np.float32)


def limit(x: np.ndarray, sr: int, ceiling: float = 0.98, lookahead_ms: float = 5.0,
          release_ms: float = 60.0) -> np.ndarray:
    """Lookahead brickwall limiter with smooth release and no overshoot."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    win = max(1, int(lookahead_ms * sr / 1000))
    p = maximum_filter1d(np.max(np.abs(x), axis=1), size=win * 2 + 1, mode="nearest")
    target = np.minimum(1.0, ceiling / np.maximum(p, 1e-9))
    target = minimum_filter1d(target, size=win * 2 + 1, mode="nearest")
    a = 1.0 - math.exp(-1.0 / max(release_ms * sr / 1000, 1.0))
    smoothed = target
    if _HAVE_SCIPY:
        smoothed = lfilter([a], [1.0, a - 1.0], target)
    # Never let release smoothing rise above the lookahead gain ceiling.
    gain = np.minimum(smoothed, target)
    return (x * gain[:, None]).astype(np.float32)


def duck(x: np.ndarray, key: np.ndarray, sr: int, depth: float = 0.6,
         attack: float = 0.005, release: float = 0.12) -> np.ndarray:
    """Duck ``x`` using an amplitude envelope from ``key`` (e.g. kick -> pads)."""
    key = np.abs(np.asarray(key, dtype=np.float64))
    if key.ndim == 2:
        key = np.max(key, axis=1)
    env = envelope_follower(key, sr, attack, release)
    if np.max(env) > 0:
        env = env / np.max(env)
    gain = 1.0 - clamp(depth, 0.0, 0.99) * np.clip(env, 0.0, 1.0)
    gain = smooth(gain, sr, 0.01)
    return (np.asarray(x, dtype=np.float64) * gain[:, None] if np.asarray(x).ndim == 2
            else np.asarray(x, dtype=np.float64) * gain).astype(np.float32)


def transient(x: np.ndarray, sr: int, amount: float = 0.3) -> np.ndarray:
    """Simple transient designer: boost the difference between fast and slow envelopes."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    fast = envelope_follower(x, sr, 0.002, 0.02)
    slow = envelope_follower(x, sr, 0.02, 0.15)
    diff = np.clip(fast - slow, 0.0, None) * amount
    diff = diff / (np.max(diff) + 1e-9)
    return np.clip(x * (1.0 + diff[:, None]), -1.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------------------
# EQ / tone
# --------------------------------------------------------------------------------------
def eq_lowpass(x: np.ndarray, sr: int, fc: float, q: float = 0.707) -> np.ndarray:
    return lowpass(x, sr, fc, q)


def eq_highpass(x: np.ndarray, sr: int, fc: float, q: float = 0.707) -> np.ndarray:
    return highpass(x, sr, fc, q)


def eq_peak(x: np.ndarray, sr: int, fc: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    return peaking(x, sr, fc, gain_db, q)


def eq_low(x: np.ndarray, sr: int, fc: float, gain_db: float, q: float = 0.707) -> np.ndarray:
    return low_shelf(x, sr, fc, gain_db, q)


def eq_high(x: np.ndarray, sr: int, fc: float, gain_db: float, q: float = 0.707) -> np.ndarray:
    return high_shelf(x, sr, fc, gain_db, q)


def tape(x: np.ndarray, sr: int, drive_amount: float = 1.2, wow: bool = True,
         hiss: float = 0.0, seed: int = 0) -> np.ndarray:
    """Tape-style saturation, optional wow/flutter and very low-level hiss."""
    y = drive(x, drive_amount, "tanh")
    y = highpass(y, sr, 25.0)
    if wow:
        y = wow_flutter(y, sr, rate=0.55, depth=0.0012)
    if hiss > 0:
        rng = make_rng(seed, "hiss")
        n = len(y)
        nz = rng.standard_normal(n) * hiss * 0.01
        nz = lowpass(highpass(nz, sr, 1000), sr, 9000)
        y = (np.asarray(y) + (nz[:, None] if np.asarray(y).ndim == 2 else nz)).astype(np.float32)
    return y


def air(x: np.ndarray, sr: int, amount: float = 1.5) -> np.ndarray:
    """Gentle high-shelf 'air' lift for mixes that feel dull."""
    return high_shelf(x, sr, min(12000.0, sr * 0.45), amount, 0.7)
