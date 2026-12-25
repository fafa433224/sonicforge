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
    "tight_room": {"duration": 0.45, "damping": 0.30, "early": 0.45, "bright": 0.80, "diff_ms": 4.0},
    "room":       {"duration": 0.85, "damping": 0.28, "early": 0.36, "bright": 0.85, "diff_ms": 6.0},
    "chamber":    {"duration": 1.75, "damping": 0.35, "early": 0.30, "bright": 0.72, "diff_ms": 10.0},
    "hall":       {"duration": 2.40, "damping": 0.42, "early": 0.22, "bright": 0.65, "diff_ms": 14.0},
    "plate":      {"duration": 1.65, "damping": 0.24, "early": 0.14, "bright": 0.88, "diff_ms": 3.5},
    "spring":     {"duration": 0.95, "damping": 0.50, "early": 0.50, "bright": 0.60, "diff_ms": 5.0},
    "tunnel":     {"duration": 3.10, "damping": 0.52, "early": 0.34, "bright": 0.52, "diff_ms": 12.0},
    "stadium":    {"duration": 3.80, "damping": 0.48, "early": 0.38, "bright": 0.62, "diff_ms": 18.0},
    "gated":      {"duration": 0.48, "damping": 0.18, "early": 0.22, "bright": 0.90, "diff_ms": 2.5},
    "cathedral":  {"duration": 4.60, "damping": 0.58, "early": 0.18, "bright": 0.48, "diff_ms": 22.0},
    "shimmer":    {"duration": 3.60, "damping": 0.32, "early": 0.16, "bright": 0.82, "diff_ms": 18.0},
}


@lru_cache(maxsize=48)
def _ir_cached(sr: int, size: str, decay: float, damping: float,
               predelay: float, seed: int, width: float) -> np.ndarray:
    """Build (and cache) a stereo impulse response with multiband decay."""
    spec = _SPACES.get(size, _SPACES["hall"])
    duration = spec["duration"] * max(0.25, min(decay, 3.0))
    damping = spec["damping"] if damping is None else clamp(float(damping), 0.0, 0.95)
    bright = spec["bright"]
    n = max(64, int(duration * sr))
    rng = make_rng(seed, "ir-" + size)
    t = np.arange(n, dtype=np.float64) / sr

    # Frequency-dependent RT60: highs die faster than mids, mids faster than lows.
    if size == "gated":
        # 80s gated reverb: flat dense burst then steep smooth dropoff.
        env_lo = np.where(t < duration * 0.78, 1.0, np.exp(-(t - duration * 0.78) * 32.0))
        env_mid = env_lo
        env_hi = env_lo
    else:
        env_lo = np.exp(-t * (6.2 / max(duration, 0.05)))
        env_mid = np.exp(-t * ((6.9 + damping * 2.5) / max(duration, 0.05)))
        env_hi = np.exp(-t * ((8.5 + damping * 8.0) / max(duration, 0.05)))

    # Smooth diffusion buildup avoids harsh instant-noise slapback.
    diff_n = max(1, int(spec.get("diff_ms", 10.0) * sr / 1000.0))
    diff_env = np.ones(n, dtype=np.float64)
    if diff_n < n:
        diff_env[:diff_n] = np.sin(np.linspace(0.0, math.pi * 0.5, diff_n)) ** 1.4

    def _band_noise(seed_off: int) -> np.ndarray:
        nz = make_rng(seed + seed_off, "irn-" + size).standard_normal(n)
        lo = lowpass(nz, sr, 420.0)
        mid = bandpass(nz, sr, 1400.0 + 1200.0 * bright, 0.6)
        hi = highpass(lowpass(nz, sr, 10500.0 * bright + 1800.0), sr, 2600.0)
        return (lo * env_lo * 0.65 + mid * env_mid * 0.95 + hi * env_hi * (0.55 * bright)) * diff_env

    L = _band_noise(0)
    R = _band_noise(137)

    # Richer early reflections (prime-ish spacing, alternating polarity, stereo offsets).
    er_l = np.zeros(n, dtype=np.float64)
    er_r = np.zeros(n, dtype=np.float64)
    tap_ms = (2.3, 4.1, 6.7, 9.7, 13.1, 17.3, 21.1, 26.3, 31.7, 37.9,
              43.1, 49.9, 57.1, 64.3, 71.9, 79.7)
    for i, ms in enumerate(tap_ms):
        idx = int((ms + rng.uniform(-0.8, 1.4)) * sr / 1000.0)
        if 0 <= idx < n:
            g = (0.72 ** (i * 0.7)) * (1.0 if i % 2 == 0 else -1.0) * spec["early"] * 0.45
            er_l[idx] += g * rng.uniform(0.7, 1.0)
            j = min(n - 1, max(0, idx + int(rng.uniform(-1.5, 2.5) * sr / 1000.0)))
            er_r[j] += g * rng.uniform(0.7, 1.0) * (-1.0 if i % 3 == 0 else 1.0)
    L = L + er_l
    R = R + er_r

    # Clean up sub mud and excessive fizz.
    L = highpass(lowpass(L, sr, min(sr * 0.46, 11000 * bright + 1500)), sr, 130.0, 0.707)
    R = highpass(lowpass(R, sr, min(sr * 0.46, 11000 * bright + 1500)), sr, 130.0, 0.707)

    # Real Mid/Side stereo width applied BEFORE energy normalization (fixes dead width bug!).
    w = clamp(float(width), 0.0, 1.6)
    mid_s = 0.5 * (L + R)
    side_s = 0.5 * (L - R) * w
    L = mid_s + side_s
    R = mid_s - side_s

    pre = max(0, int(predelay * sr))
    ir = np.zeros((n + pre, 2), dtype=np.float64)
    ir[pre:] = np.stack([L, R], axis=1)
    energy = float(np.sum(ir * ir)) + 1e-12
    ir /= math.sqrt(energy)
    return ir


def make_ir(sr: int, size: str = "hall", decay: float = 1.0, damping: float | None = None,
            predelay: float = 0.02, seed: int = 0, width: float = 1.0) -> np.ndarray:
    spec = _SPACES.get(size, _SPACES["hall"])
    d = spec["damping"] if damping is None else float(damping)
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


def _pitch_up_octave(x: np.ndarray, sr: int = 44100) -> np.ndarray:
    """Smooth Hann-windowed overlap-add octave-up shimmer (click-free)."""
    arr = np.asarray(x, dtype=np.float64)
    was_mono = arr.ndim == 1
    if was_mono:
        arr = arr[:, None]
    n, chs = arr.shape
    if n < 128:
        return (arr[:, 0] if was_mono else arr).astype(np.float32)
    grain = max(512, min(4096, int(0.055 * sr)))
    hop = grain // 2
    win = np.hanning(grain)[:, None]
    out = np.zeros_like(arr)
    wsum = np.zeros((n, 1), dtype=np.float64)
    grid = np.arange(grain, dtype=np.float64)
    for pos in range(0, n - grain, hop):
        # Read at 2x speed centered inside the window to keep phase continuous.
        read_idx = np.clip(pos + grid * 2.0, 0.0, n - 1.0)
        g = np.zeros((grain, chs), dtype=np.float64)
        for c in range(chs):
            g[:, c] = np.interp(read_idx, np.arange(n), arr[:, c])
        out[pos:pos + grain] += g * win
        wsum[pos:pos + grain] += win
    out /= np.maximum(wsum, 1e-6)
    return (out[:, 0] if was_mono else out).astype(np.float32)


def _cubic_interp(y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """4-point Catmull-Rom cubic interpolation for smooth chorus/flanger delays."""
    n = len(y)
    if n < 4:
        return np.interp(idx, np.arange(n), y)
    i1 = np.clip(np.floor(idx).astype(np.int64), 1, n - 3)
    f = np.clip(idx - i1, 0.0, 1.0)
    y0 = y[i1 - 1]
    y1 = y[i1]
    y2 = y[i1 + 1]
    y3 = y[i1 + 2]
    c0 = y1
    c1 = 0.5 * (y2 - y0)
    c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
    c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2)
    return ((c3 * f + c2) * f + c1) * f + c0


_PB_REVERB_MAP = {
    "tight_room": (0.20, 0.62, 0.65, 0.006),
    "room":       (0.32, 0.55, 0.80, 0.010),
    "chamber":    (0.46, 0.50, 0.88, 0.014),
    "hall":       (0.68, 0.42, 0.96, 0.022),
    "plate":      (0.58, 0.28, 1.00, 0.008),
    "tunnel":     (0.76, 0.36, 0.82, 0.026),
    "stadium":    (0.86, 0.44, 1.00, 0.036),
    "cathedral":  (0.90, 0.40, 1.00, 0.034),
    "shimmer":    (0.88, 0.30, 1.00, 0.028),
}


def reverb(x: np.ndarray, sr: int, size: str = "hall", mix: float = 0.3,
           decay: float = 1.0, damping: float | None = None, predelay: float = 0.02,
           seed: int = 0, width: float = 1.0) -> np.ndarray:
    """High-quality studio reverb (algorithmic JUCE hall when available, IR fallback).

    ``size``: tight_room, room, chamber, hall, plate, spring, tunnel, stadium,
    gated, cathedral, shimmer.
    ``mix``: 0 = dry, 1 = wet.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    if len(arr) == 0:
        return arr.astype(np.float32)
    m = clamp(mix, 0.0, 1.0)
    if m <= 1e-6:
        return arr.astype(np.float32)

    # Prefer smooth algorithmic JUCE reverb for natural spaces (eliminates grainy noise IR hiss).
    pb_out = None
    if size in _PB_REVERB_MAP:
        from .pro_dsp import pedalboard_reverb
        base_rs, base_damp, base_w, base_pre = _PB_REVERB_MAP[size]
        rs = clamp(base_rs + (float(decay) - 1.0) * 0.14, 0.08, 0.96)
        dm = base_damp if damping is None else clamp(float(damping), 0.10, 0.92)
        wd = clamp(base_w * clamp(float(width), 0.0, 1.2), 0.0, 1.0)
        pre_n = max(0, int((predelay if predelay != 0.02 else base_pre) * sr))
        wet_in = highpass(arr, sr, 180.0, 0.707)
        wet_in = lowpass(wet_in, sr, min(sr * 0.44, 9500.0 - 4500.0 * dm), 0.707)
        pb_wet = pedalboard_reverb(wet_in, sr, room_size=rs, damping=dm, wet=1.0, width=wd)
        if pb_wet is not None:
            # pedalboard_reverb uses dry_level = 1 - 0.35*wet, so extract pure wet contribution cleanly.
            pure_wet = pb_wet.astype(np.float64) - wet_in.astype(np.float64) * 0.65
            if pre_n > 0 and pre_n < len(pure_wet):
                pure_wet = np.pad(pure_wet, ((pre_n, 0), (0, 0)))[: len(arr)]
            pure_wet = lowpass(highpass(pure_wet, sr, 150.0, 0.7), sr, min(sr * 0.44, 10500.0), 0.7)
            pb_out = (arr * (1.0 - m * 0.35) + pure_wet * (m * 0.78)).astype(np.float32)

    if pb_out is not None:
        out = pb_out
    else:
        ir = make_ir(sr, size, decay, damping, predelay, seed, width)
        out = convolve_reverb(arr, sr, ir, m)

    if size == "shimmer":
        # Lush ethereal click-free octave-up harmonic bloom.
        hi_in = highpass(arr, sr, 420.0, 0.7)
        oct_up = _pitch_up_octave(hi_in, sr)
        if pb_out is not None:
            from .pro_dsp import pedalboard_reverb
            oct_pb = pedalboard_reverb(oct_up, sr, room_size=0.90, damping=0.28, wet=1.0, width=1.0)
            oct_wet = (oct_pb - oct_up * 0.65) if oct_pb is not None else convolve_reverb(oct_up, sr, make_ir(sr, "hall", decay, 0.25, predelay, seed, width), 1.0)
        else:
            ir = make_ir(sr, "hall", decay, 0.25, predelay, seed, width)
            oct_wet = convolve_reverb(oct_up, sr, ir, 1.0)
        oct_wet = lowpass(oct_wet, sr, 6200.0, 0.7)
        out = (out + oct_wet * (0.28 * m)).astype(np.float32)
    return out


# --------------------------------------------------------------------------------------
# Delay / modulation
# --------------------------------------------------------------------------------------
def delay(x: np.ndarray, sr: int, time: float = 0.25, feedback: float = 0.35,
          mix: float = 0.25, damping: float = 0.3, pingpong: bool = False,
          taps: int = 6, bpm: float | None = None, sync_beats: float | None = None) -> np.ndarray:
    """Progressive damped feedback delay with true alternating ping-pong and BPM sync."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    n = len(x)
    if bpm is not None and sync_beats is not None and bpm > 0:
        time = float(sync_beats) * 60.0 / float(bpm)
    d = max(1, int(time * sr))
    if d >= n:
        return x.astype(np.float32)
    wet = np.zeros_like(x)
    tap_sig = x.copy()
    fb = clamp(feedback, 0.0, 0.92)
    damp_fc = max(450.0, min(sr * 0.44, 14000.0 * (1.0 - clamp(damping, 0.0, 0.95)) + 500.0))
    for k in range(1, max(1, taps) + 1):
        start = k * d
        if start >= n:
            break
        # Progressive darkening & low-end cleanup per repeat like real tape/bucket-brigade delays.
        if damping > 0:
            tap_sig = lowpass(highpass(tap_sig, sr, 180.0, 0.707), sr, damp_fc, 0.707)
        g = fb ** k
        src = tap_sig[: n - start] * g
        if pingpong:
            mono_src = 0.5 * (src[:, 0] + src[:, 1])
            ch = (k - 1) % 2
            wet[start:, ch] += mono_src
        else:
            wet[start:] += src
    m = clamp(mix, 0.0, 1.0)
    return (x * (1.0 - m) + wet * m).astype(np.float32)


def chorus(x: np.ndarray, sr: int, rate: float = 0.5, depth_ms: float = 2.5,
           mix: float = 0.35, voices: int = 2, seed: int = 0) -> np.ndarray:
    """Smooth stereo chorus with cubic interpolation and phase-safe wet blend."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    n = len(x)
    if n < 8:
        return x.astype(np.float32)
    out = x.copy()
    rng = make_rng(seed, "chorus")
    t = np.arange(n, dtype=np.float64) / sr
    m = clamp(mix, 0.0, 1.0)
    grid = np.arange(n, dtype=np.float64)
    for ch in range(2):
        acc = np.zeros(n, dtype=np.float64)
        for v in range(max(1, voices)):
            phase = rng.uniform(0, 2 * math.pi) + ch * 1.57 + v * 2.09
            base = (4.5 + depth_ms * 1.15) * sr / 1000.0
            depth = depth_ms * sr / 1000.0
            delay_samples = base + depth * np.sin(2 * math.pi * rate * (1.0 + 0.08 * v) * t + phase)
            idx = np.clip(grid - delay_samples, 0.0, n - 1.0)
            acc += _cubic_interp(x[:, ch], idx)
        wet = lowpass(acc / max(voices, 1), sr, min(sr * 0.42, 9500.0), 0.707)
        out[:, ch] = x[:, ch] * (1.0 - 0.35 * m) + wet * (0.55 * m)
    return out.astype(np.float32)


def flanger(x: np.ndarray, sr: int, rate: float = 0.15, depth_ms: float = 1.8,
            feedback: float = 0.35, mix: float = 0.3) -> np.ndarray:
    """Causal multi-tap modulated flanger (clean comb sweep, bounded feedback)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    n = len(x)
    out = x.copy()
    t = np.arange(n, dtype=np.float64) / sr
    fb = clamp(feedback, 0.0, 0.75)
    grid = np.arange(n, dtype=np.float64)
    m = clamp(mix, 0.0, 1.0)
    for ch in range(2):
        d = (0.8 + depth_ms) * sr / 1000.0 + depth_ms * sr / 1000.0 * np.sin(
            2 * math.pi * rate * t + ch * 1.1)
        wet = np.zeros(n, dtype=np.float64)
        for tap in range(1, 4):
            idx = np.clip(grid - d * tap, 0, n - 1)
            wet += (fb ** (tap - 1)) * np.interp(idx, grid, x[:, ch])
        wet *= (1.0 - fb) if fb < 0.99 else 0.35
        out[:, ch] = x[:, ch] * (1.0 - m) + wet * m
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
    """Bounded analog tape wow/flutter (constant depth across any track length)."""
    x = np.asarray(x, dtype=np.float64)
    was_mono = x.ndim == 1
    if was_mono:
        x = x[:, None]
    n = len(x)
    if n <= 1:
        return (x[:, 0] if was_mono else x).astype(np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    # Bounded delay modulation prevents time-growing drift on long cues.
    max_delay_ms = clamp(depth * 2200.0, 0.2, 8.0)
    base_samp = (max_delay_ms + 0.5) * sr / 1000.0
    depth_samp = max_delay_ms * sr / 1000.0
    wow = np.sin(2 * math.pi * rate * t + 0.3)
    flutter = 0.28 * np.sin(2 * math.pi * (rate * 7.3) * t + 1.1)
    grid = np.arange(n, dtype=np.float64)
    idx = np.clip(grid - (base_samp + depth_samp * (wow + flutter)), 0, n - 1)
    out = np.stack([np.interp(idx, grid, x[:, c]) for c in range(x.shape[1])], axis=1)
    return (out[:, 0] if was_mono else out).astype(np.float32)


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
             makeup_db: float = 0.0, lookahead: float = 0.005, mix: float = 1.0) -> np.ndarray:
    """Feed-forward compressor with soft knee, true attack/release, lookahead & parallel mix."""
    x = np.asarray(x, dtype=np.float64)
    was_mono = x.ndim == 1
    if was_mono:
        x = x[:, None]
    win = max(1, int(lookahead * sr))
    peak_env = maximum_filter1d(np.max(np.abs(x), axis=1), size=win * 2 + 1, mode="nearest")
    level = np.sqrt(uniform_filter1d(peak_env ** 2, size=max(1, win // 2), mode="nearest") + 1e-12)
    level_db = 20.0 * np.log10(np.maximum(level, 1e-12))
    gain_db = _soft_knee_gain(level_db, threshold_db, max(ratio, 1.0), knee_db)
    target = db_to_lin(gain_db)
    if _HAVE_SCIPY:
        a_att = 1.0 - math.exp(-1.0 / max(attack * sr, 1.0))
        a_rel = 1.0 - math.exp(-1.0 / max(release * sr, 1.0))
        g_att = lfilter([a_att], [1.0, a_att - 1.0], target)
        g_rel = lfilter([a_rel], [1.0, a_rel - 1.0], target)
        # Follow faster reduction on transients, smooth recovery on release.
        smoothed = np.minimum(g_att, g_rel)
    else:
        smoothed = target
    wet = x * (smoothed * db_to_lin(makeup_db))[:, None]
    m = clamp(mix, 0.0, 1.0)
    out = x * (1.0 - m) + wet * m
    return (out[:, 0] if was_mono else out).astype(np.float32)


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
    """Duck ``x`` using a spike-resistant amplitude envelope from ``key``."""
    key = np.abs(np.asarray(key, dtype=np.float64))
    if key.ndim == 2:
        key = np.max(key, axis=1)
    env = envelope_follower(key, sr, attack, release)
    if len(env) > 0 and np.max(env) > 1e-6:
        # 99th-percentile reference prevents a single crash spike from collapsing all ducking.
        ref = float(np.percentile(env, 99.0))
        if ref <= 1e-6:
            ref = float(np.max(env))
        env = np.clip(env / ref, 0.0, 1.0)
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


def saturate(x: np.ndarray, sr: int, drive_db: float = 3.0, color: str = "warm",
             mix: float = 1.0, oversample: int = 2) -> np.ndarray:
    """Musical oversampled analog saturation for glue and warmth without aliasing."""
    arr = np.asarray(x, dtype=np.float64)
    g = db_to_lin(drive_db)
    kind = "tube" if color == "warm" else "tanh"
    asym = 0.14 if color == "warm" else 0.0
    wet = drive(arr * g, 1.0 if g <= 1.0 else min(g, 4.0), kind, asym=asym,
                oversample=oversample, sr=sr)
    wet = wet / max(g * 0.75, 1.0) if g > 1.0 else wet
    wet = highpass(wet, sr, 24.0, 0.707)
    m = clamp(mix, 0.0, 1.0)
    return (arr * (1.0 - m) + wet * m).astype(np.float32)


def stereo_imager(x: np.ndarray, sr: int, width: float = 1.15,
                  bass_mono_hz: float = 120.0) -> np.ndarray:
    """Keep low end tight & mono while widening mids/highs safely."""
    from .dsp import mono_below
    y = mono_below(x, sr, bass_mono_hz)
    return stereo_width(y, clamp(width, 0.0, 1.5))


def vinyl_crackle(n: int, sr: int, dust: float = 0.35, hiss: float = 0.06,
                  seed: int = 0) -> np.ndarray:
    """Authentic lo-fi vinyl crackle, pops, and warm surface noise (stereo)."""
    n = int(n)
    if n <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    rng = make_rng(seed, "vinyl")
    out = np.zeros((n, 2), dtype=np.float64)
    if hiss > 0:
        nz = rng.standard_normal((n, 2))
        nz = lowpass(highpass(nz, sr, 700.0, 0.7), sr, 6800.0, 0.7)
        out += nz * (hiss * 0.015)
    if dust > 0:
        dur = n / float(sr)
        n_pops = int(dur * (6.0 + 18.0 * clamp(dust, 0.0, 2.0)))
        for _ in range(n_pops):
            idx = int(rng.integers(0, max(1, n - 4)))
            ln = min(n - idx, max(4, int(rng.uniform(0.0005, 0.0035) * sr)))
            ch = int(rng.integers(0, 2))
            imp = rng.standard_normal(ln) * np.exp(-np.arange(ln) / max(ln * 0.25, 1.0))
            amp = rng.uniform(0.03, 0.22) * clamp(dust, 0.0, 1.5)
            out[idx:idx + ln, ch] += imp * amp
            if rng.random() < 0.35:
                out[idx:idx + ln, 1 - ch] += imp * amp * 0.4
    out = highpass(out, sr, 400.0, 0.7)
    return out.astype(np.float32)


def tape_stop_fx(x: np.ndarray, sr: int, start_frac: float = 0.0,
                 curve: float = 2.2) -> np.ndarray:
    """Apply a realistic turntable/tape slowdown brake to any buffer."""
    from .dsp import pitch_shift_env
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return arr.astype(np.float32)
    s = int(clamp(start_frac, 0.0, 0.95) * n)
    spd = np.ones(n, dtype=np.float64)
    tail = n - s
    if tail > 1:
        u = np.linspace(0.0, 1.0, tail)
        spd[s:] = np.maximum(0.0, (1.0 - u) ** max(curve, 0.5))
    y = pitch_shift_env(arr, spd)
    if tail > 16:
        fade = np.linspace(1.0, 0.0, min(tail, int(0.08 * sr)))
        if y.ndim == 2:
            y[-len(fade):] *= fade[:, None]
        else:
            y[-len(fade):] *= fade
    return y.astype(np.float32)


def stutter_fx(x: np.ndarray, sr: int, bpm: float = 140.0, division: float = 0.25,
               repeats: int = 4, start_frac: float = 0.5) -> np.ndarray:
    """Beat-synced glitch stutter repeat for drops, transitions & hyperpop cuts."""
    arr = np.asarray(x, dtype=np.float64).copy()
    n = len(arr)
    if n < 64:
        return arr.astype(np.float32)
    spb = 60.0 / max(float(bpm), 30.0)
    seg = max(32, int(spb * max(float(division), 0.0625) * sr))
    s = min(max(0, int(clamp(start_frac, 0.0, 0.9) * n)), max(0, n - seg))
    grain = arr[s:s + seg].copy()
    # Micro-fade grain edges to avoid nasty DC clicks.
    mf = min(24, seg // 4)
    if mf > 1:
        ramp = np.linspace(0.0, 1.0, mf)
        if grain.ndim == 2:
            grain[:mf] *= ramp[:, None]
            grain[-mf:] *= ramp[::-1, None]
        else:
            grain[:mf] *= ramp
            grain[-mf:] *= ramp[::-1]
    for k in range(max(1, int(repeats))):
        p = s + k * seg
        if p + seg > n:
            break
        arr[p:p + seg] = grain
    return arr.astype(np.float32)


def limit_true_peak(x: np.ndarray, sr: int, ceiling_db: float = -1.0,
                    oversample: int = 4, lookahead_ms: float = 4.0,
                    release_ms: float = 65.0) -> np.ndarray:
    """Inter-sample true-peak brickwall limiter via ``oversample``x detection."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr.astype(np.float32)
    ceiling = db_to_lin(float(ceiling_db))
    was_mono = arr.ndim == 1
    # Softly kiss peaks slightly below ceiling first so stray ISPs never dim the whole track.
    y = limit(arr, sr, ceiling=ceiling * 0.96, lookahead_ms=lookahead_ms, release_ms=release_ms)
    from .util import resample_fft
    for _ in range(2):
        if y.ndim == 1:
            up = resample_fft(y, int(oversample), 1)
            isp = float(np.max(np.abs(up))) if len(up) else 0.0
        else:
            isp = max(
                (float(np.max(np.abs(resample_fft(y[:, ch], int(oversample), 1)))) for ch in range(y.shape[1])),
                default=0.0,
            )
        if isp <= ceiling * 1.002:
            break
        # Softly trim ONLY overshoot samples via smooth soft-clip before final scaling fallback.
        if isp > ceiling * 1.15:
            y = ceiling * 0.98 * np.tanh(y / max(ceiling * 0.98, 1e-6))
        else:
            y = (y * (ceiling * 0.99 / max(isp, 1e-9))).astype(np.float32)
    return (y[:, 0] if (was_mono and y.ndim == 2) else y).astype(np.float32)


def multiband_duck(x: np.ndarray, key: np.ndarray, sr: int,
                   split_hz: float = 220.0, low_depth: float = 0.78,
                   high_depth: float = 0.18, attack: float = 0.004,
                   release: float = 0.14) -> np.ndarray:
    """Frequency-selective sidechain ducking: carves bass cleanly while keeping top-end open."""
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) == 0:
        return arr.astype(np.float32)
    fc = clamp(split_hz, 80.0, min(800.0, sr * 0.25))
    low = lowpass(arr, sr, fc, 0.707)
    high = highpass(arr, sr, fc, 0.707)
    low_d = duck(low, key, sr, depth=clamp(low_depth, 0.0, 0.96), attack=attack, release=release)
    high_d = duck(high, key, sr, depth=clamp(high_depth, 0.0, 0.9), attack=attack, release=release * 0.8)
    return (low_d + high_d).astype(np.float32)


def transient_shaper(x: np.ndarray, sr: int, attack_gain: float = 0.35,
                     sustain_gain: float = 0.0) -> np.ndarray:
    """Musical transient designer with bounded scaling and smooth attack/sustain."""
    arr = np.asarray(x, dtype=np.float64)
    was_mono = arr.ndim == 1
    if was_mono:
        arr = arr[:, None]
    if len(arr) == 0:
        return (arr[:, 0] if was_mono else arr).astype(np.float32)
    mono = np.max(np.abs(arr), axis=1)
    fast = envelope_follower(mono, sr, 0.0015, 0.018)
    slow = envelope_follower(mono, sr, 0.025, 0.14)
    ref_f = max(float(np.percentile(fast, 99.0)) if len(fast) > 16 else float(np.max(fast)), 1e-6)
    ref_s = max(float(np.percentile(slow, 99.0)) if len(slow) > 16 else float(np.max(slow)), 1e-6)
    atk_env = np.clip((fast - slow) / ref_f, 0.0, 1.0)
    sus_env = np.clip((slow - fast * 0.5) / ref_s, 0.0, 1.0)
    gain = np.clip(1.0 + attack_gain * 1.45 * atk_env + sustain_gain * 0.7 * sus_env, 0.25, 2.0)
    gain = smooth(gain, sr, 0.004)
    out = arr * gain[:, None]
    return (out[:, 0] if was_mono else out).astype(np.float32)
