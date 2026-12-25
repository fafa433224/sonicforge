"""DSP primitives: band-limited oscillators, noise, envelopes, filters, waveshaping.

Design notes
-----------
* All oscillators are band-limited (PolyBLEP for saw/square, additive for
  pulse/triangle) so that high notes and hard mixes do not produce aliasing.
* Filters use the RBJ Audio EQ Cookbook biquad formulas, applied as
  second-order sections via :func:`scipy.signal.sosfilt` for numerical
  stability.
* Envelope generators are vectorised numpy (no per-sample Python loops), so a
  4-minute cue still renders in seconds on a laptop.
* Every function accepts plain numpy arrays and returns float32. There is no
  hidden global state; randomness is always injected through a seeded RNG.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .util import (
    TWO_PI,
    clamp,
    make_rng,
    smoothstep,
)

try:  # scipy is a hard dependency, but a graceful fallback keeps DSP importable
    from scipy.signal import lfilter, sosfilt, sosfilt_zi
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY = False


# --------------------------------------------------------------------------------------
# Oscillators
# --------------------------------------------------------------------------------------
def phase(freq, n: int, sr: int, phase0: float = 0.0) -> np.ndarray:
    """Phase in [0, 1) for a constant or time-varying frequency array."""
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    f = np.asarray(freq, dtype=np.float64)
    if f.ndim == 0:
        p = phase0 + (float(f) / sr) * np.arange(n, dtype=np.float64)
    else:
        if f.shape[0] != n:
            raise ValueError(f"freq array length {f.shape[0]} != n {n}")
        p = phase0 + np.cumsum(f) / sr
    return np.mod(p, 1.0)


def _polyblep(p: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """PolyBLEP correction for a sawtooth discontinuity at phase wrap."""
    p = np.asarray(p, dtype=np.float64)
    dt = np.asarray(dt, dtype=np.float64)
    if dt.ndim == 0:
        dt = np.full_like(p, float(dt))
    out = np.zeros_like(p)
    m = p < dt
    if np.any(m):
        t = p[m] / np.maximum(dt[m], 1e-12)
        out[m] = 2.0 * t - t * t - 1.0
    m2 = p > 1.0 - dt
    if np.any(m2):
        t = (p[m2] - 1.0) / np.maximum(dt[m2], 1e-12)
        out[m2] = t * t + 2.0 * t + 1.0
    return out


def sine(freq, n: int, sr: int, phase0: float = 0.0) -> np.ndarray:
    return np.sin(TWO_PI * phase(freq, n, sr, phase0)).astype(np.float32)


def saw(freq, n: int, sr: int, phase0: float = 0.0) -> np.ndarray:
    """Band-limited sawtooth (PolyBLEP)."""
    p = phase(freq, n, sr, phase0)
    dt = np.asarray(freq, dtype=np.float64) / sr
    y = 2.0 * p - 1.0 - _polyblep(p, dt if np.ndim(dt) else float(dt))
    return y.astype(np.float32)


def square(freq, n: int, sr: int, phase0: float = 0.0) -> np.ndarray:
    """Band-limited square wave (two PolyBLEP saws half a period apart)."""
    a = saw(freq, n, sr, phase0)
    b = saw(freq, n, sr, phase0 + 0.5)
    return (a - b).astype(np.float32)


def triangle(freq, n: int, sr: int, phase0: float = 0.0) -> np.ndarray:
    """Phase-accurate additive band-limited triangle (odd harmonics, 1/k^2)."""
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    f = np.asarray(freq, dtype=np.float64)
    f_min = float(np.min(f)) if np.ndim(f) else float(f)
    k_max = int(min(31, max(1, (sr * 0.45) / max(f_min, 1.0))))
    ph = TWO_PI * phase(freq, n, sr, phase0)
    y = np.zeros(n, dtype=np.float64)
    for k in range(1, k_max + 1, 2):
        y += ((-1) ** ((k - 1) // 2)) * np.sin(k * ph) / (k * k)
    return (y * (8.0 / math.pi ** 2)).astype(np.float32)


def pulse(freq, n: int, sr: int, width: float = 0.5, phase0: float = 0.0) -> np.ndarray:
    """Phase-accurate band-limited pulse via its Fourier series (duty cycle ``width``)."""
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    w = clamp(width, 0.02, 0.98)
    f = np.asarray(freq, dtype=np.float64)
    f_min = float(np.min(f)) if np.ndim(f) else float(f)
    k_max = int(min(48, max(1, (sr * 0.45) / max(f_min, 1.0))))
    ph = TWO_PI * phase(freq, n, sr, phase0)
    y = np.full(n, 2.0 * w - 1.0, dtype=np.float64)
    for k in range(1, k_max + 1):
        amp = (2.0 / (math.pi * k)) * math.sin(math.pi * k * w)
        y += amp * np.sin(k * ph)
    return y.astype(np.float32)


def supersaw(freq, n: int, sr: int, voices: int = 7, detune_cents: float = 18.0,
             stereo: bool = True, mix_center: float = 0.55, seed: int = 0) -> np.ndarray:
    """Detuned stereo supersaw stack (classic EDM, future bass, synthwave & trailer)."""
    n = int(n)
    if n <= 0:
        return np.zeros((0, 2) if stereo else 0, dtype=np.float32)
    v = max(1, int(voices))
    rng = make_rng(seed, "supersaw")
    f = np.asarray(freq, dtype=np.float64)
    offsets = np.linspace(-1.0, 1.0, v) if v > 1 else np.array([0.0])
    # Nonlinear spread keeps center tight while edges shimmer.
    offsets = np.sign(offsets) * (np.abs(offsets) ** 1.35)
    if stereo:
        out = np.zeros((n, 2), dtype=np.float64)
    else:
        out = np.zeros(n, dtype=np.float64)
    norm_g = 1.0 / math.sqrt(v)
    for i, off in enumerate(offsets):
        cents = off * detune_cents + rng.normal(0.0, 0.8)
        fv = f * (2.0 ** (cents / 1200.0))
        ph0 = float(rng.uniform(0.0, 1.0))
        w = saw(fv, n, sr, ph0)
        is_center = abs(off) < 1e-6
        g = norm_g * (1.0 if is_center else (1.0 - mix_center * 0.25))
        if stereo:
            p = float(off * 0.88)
            gl = math.cos((p + 1.0) * math.pi / 4.0) * g
            gr = math.sin((p + 1.0) * math.pi / 4.0) * g
            out[:, 0] += w * gl
            out[:, 1] += w * gr
        else:
            out += w * g
    return out.astype(np.float32)


def noise(n: int, color: str = "white", rng=None, seed=0) -> np.ndarray:
    """Spectrally shaped noise: white, pink, brown, blue or violet.

    Colouring is done in the frequency domain (ideal 1/f^p shaping), which is
    both faster and more statistically stable than time-domain filtering.
    """
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = rng if rng is not None else make_rng(seed, "noise")
    w = rng.standard_normal(n)
    if color in ("white", "normal"):
        m = float(np.max(np.abs(w))) if len(w) else 0.0
        return (w / (m if m > 1e-12 else 1.0)).astype(np.float32)
    X = np.fft.rfft(w)
    f = np.fft.rfftfreq(n)
    f[0] = max(f[1] if n > 1 else 1.0, 1e-9)
    shape = {
        "pink": 1.0 / np.sqrt(f),
        "brown": 1.0 / f,
        "blue": np.sqrt(f),
        "violet": f,
    }.get(color)
    if shape is None:
        raise ValueError(f"unknown noise colour {color!r}")
    X *= shape
    y = np.fft.irfft(X, n=n)
    m = float(np.max(np.abs(y))) if len(y) else 0.0
    return (y / (m if m > 1e-12 else 1.0)).astype(np.float32)


# --------------------------------------------------------------------------------------
# Envelopes / LFOs
# --------------------------------------------------------------------------------------
def adsr(n: int, sr: int, a: float = 0.005, d: float = 0.1, s: float = 0.7,
         r: float = 0.2, curve: float = 1.0) -> np.ndarray:
    """ADSR envelope with smooth decay and a guaranteed zero at the end.

    Segment lengths are clamped to the buffer, so ``adsr`` never overruns a
    note and never leaves a click.
    """
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    a_n = max(0, min(n, int(a * sr)))
    d_n = max(0, min(n - a_n, int(d * sr)))
    r_n = max(0, min(n - a_n - d_n, int(r * sr)))
    env = np.zeros(n, dtype=np.float32)
    if a_n:
        env[:a_n] = np.linspace(0.0, 1.0, a_n, dtype=np.float32) ** max(curve, 1e-4)
    if d_n:
        env[a_n:a_n + d_n] = 1.0 - (1.0 - s) * smoothstep(d_n)
    env[a_n + d_n:n - r_n] = s
    if r_n:
        env[n - r_n:] = s * np.linspace(1.0, 0.0, r_n, dtype=np.float32) ** max(curve, 1e-4)
    env[-1] = 0.0
    return env


def expdecay(n: int, sr: int, tau: float) -> np.ndarray:
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    return np.exp(-t / max(tau, 1e-6)).astype(np.float32)


def ar_env(n: int, sr: int, a: float = 0.005, r: float = 0.5) -> np.ndarray:
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    a_n = max(1, min(n, int(a * sr)))
    env = np.ones(n, dtype=np.float32)
    env[:a_n] = smoothstep(a_n)
    env[a_n:] = np.exp(-np.arange(n - a_n, dtype=np.float64) / max(r * sr, 1.0)).astype(np.float32)
    return env


def perc_env(n: int, sr: int, attack: float = 0.002, decay: float = 0.3,
             curve: float = 1.0) -> np.ndarray:
    """Percussive envelope: fast attack, exponential decay, zero at the end."""
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    a_n = max(1, min(n, int(attack * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    env = np.exp(-t / max(decay, 1e-6)).astype(np.float32)
    env[:a_n] *= smoothstep(a_n)
    env[-1] = 0.0
    return env


def lfo(n: int, sr: int, rate: float, shape: str = "sine",
        phase0: float = 0.0, seed=0) -> np.ndarray:
    """Low-frequency oscillator in [-1, 1] (``sine``, ``tri``, ``saw``, ``square``, ``random``)."""
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    ph = phase0
    if shape in ("sine", "sin"):
        y = np.sin(TWO_PI * rate * t + ph)
    elif shape == "tri":
        y = 2.0 / math.pi * np.arcsin(np.sin(TWO_PI * rate * t + ph))
    elif shape == "saw":
        y = 2.0 * np.mod(rate * t + ph / TWO_PI, 1.0) - 1.0
    elif shape == "square":
        y = np.sign(np.sin(TWO_PI * rate * t + ph))
    elif shape in ("random", "sample_hold", "s&h"):
        step = max(1, int(sr / max(rate, 1e-6)))
        rng = make_rng(seed, "lfo")
        vals = rng.uniform(-1.0, 1.0, n // step + 2)
        y = np.repeat(vals, step)[:n]
    else:
        raise ValueError(f"unknown LFO shape {shape!r}")
    return y.astype(np.float32)


def envelope_follower(x: np.ndarray, sr: int, attack: float = 0.004,
                      release: float = 0.12) -> np.ndarray:
    """Peak envelope follower (max of fast-attack and slow-release one-poles)."""
    x = np.abs(np.asarray(x, dtype=np.float64))
    if x.ndim == 2:
        x = np.max(x, axis=1)
    a_att = 1.0 - math.exp(-1.0 / max(attack * sr, 1.0))
    a_rel = 1.0 - math.exp(-1.0 / max(release * sr, 1.0))
    fast = lfilter([a_att], [1.0, a_att - 1.0], x) if _HAVE_SCIPY else x
    slow = lfilter([a_rel], [1.0, a_rel - 1.0], x) if _HAVE_SCIPY else x
    return np.maximum(fast, slow).astype(np.float32)


# --------------------------------------------------------------------------------------
# Filters (RBJ biquads)
# --------------------------------------------------------------------------------------
def _rbj(kind: str, fc: float, Q: float, gain_db: float, sr: int) -> np.ndarray:
    """Return one second-order section [b0,b1,b2,1,a1,a2]."""
    fc = clamp(fc, 5.0, sr * 0.49)
    w0 = TWO_PI * fc / sr
    cos_w = math.cos(w0)
    sin_w = math.sin(w0)
    alpha = sin_w / (2.0 * max(Q, 1e-4))
    if kind == "lowpass":
        b0, b1, b2 = (1 - cos_w) / 2, 1 - cos_w, (1 - cos_w) / 2
        a0, a1, a2 = 1 + alpha, -2 * cos_w, 1 - alpha
    elif kind == "highpass":
        b0, b1, b2 = (1 + cos_w) / 2, -(1 + cos_w), (1 + cos_w) / 2
        a0, a1, a2 = 1 + alpha, -2 * cos_w, 1 - alpha
    elif kind == "bandpass":
        b0, b1, b2 = alpha, 0.0, -alpha
        a0, a1, a2 = 1 + alpha, -2 * cos_w, 1 - alpha
    elif kind == "notch":
        b0, b1, b2 = 1.0, -2 * cos_w, 1.0
        a0, a1, a2 = 1 + alpha, -2 * cos_w, 1 - alpha
    elif kind == "peaking":
        A = 10.0 ** (gain_db / 40.0)
        b0, b1, b2 = 1 + alpha * A, -2 * cos_w, 1 - alpha * A
        a0, a1, a2 = 1 + alpha / A, -2 * cos_w, 1 - alpha / A
    elif kind == "low_shelf":
        A = 10.0 ** (gain_db / 40.0)
        sqA = math.sqrt(A)
        b0 = A * ((A + 1) - (A - 1) * cos_w + 2 * sqA * alpha)
        b1 = 2 * A * ((A - 1) - (A + 1) * cos_w)
        b2 = A * ((A + 1) - (A - 1) * cos_w - 2 * sqA * alpha)
        a0 = (A + 1) + (A - 1) * cos_w + 2 * sqA * alpha
        a1 = -2 * ((A - 1) + (A + 1) * cos_w)
        a2 = (A + 1) + (A - 1) * cos_w - 2 * sqA * alpha
    elif kind == "high_shelf":
        A = 10.0 ** (gain_db / 40.0)
        sqA = math.sqrt(A)
        b0 = A * ((A + 1) + (A - 1) * cos_w + 2 * sqA * alpha)
        b1 = -2 * A * ((A - 1) + (A + 1) * cos_w)
        b2 = A * ((A + 1) + (A - 1) * cos_w - 2 * sqA * alpha)
        a0 = (A + 1) - (A - 1) * cos_w + 2 * sqA * alpha
        a1 = 2 * ((A - 1) - (A + 1) * cos_w)
        a2 = (A + 1) - (A - 1) * cos_w - 2 * sqA * alpha
    else:
        raise ValueError(f"unknown filter kind {kind!r}")
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _apply_sos(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if _HAVE_SCIPY:
        y = sosfilt(sos, x, axis=0)
    else:  # pragma: no cover - slow fallback, kept for import safety
        y = lfilter(sos[0, :3], sos[0, 3:], x, axis=0)
    return y.astype(np.float32)


def filter_biquad(x: np.ndarray, sr: int, kind: str = "lowpass", fc: float = 1000.0,
                  Q: float = 0.707, gain_db: float = 0.0) -> np.ndarray:
    """Static biquad filter (RBJ cookbook)."""
    return _apply_sos(_rbj(kind, fc, Q, gain_db, sr), x)


def lowpass(x, sr: int, fc: float, Q: float = 0.707) -> np.ndarray:
    return filter_biquad(x, sr, "lowpass", fc, Q)


def highpass(x, sr: int, fc: float, Q: float = 0.707) -> np.ndarray:
    return filter_biquad(x, sr, "highpass", fc, Q)


def bandpass(x, sr: int, fc: float, Q: float = 1.0) -> np.ndarray:
    return filter_biquad(x, sr, "bandpass", fc, Q)


def notch(x, sr: int, fc: float, Q: float = 4.0) -> np.ndarray:
    return filter_biquad(x, sr, "notch", fc, Q)


def peaking(x, sr: int, fc: float, gain_db: float, Q: float = 1.0) -> np.ndarray:
    return filter_biquad(x, sr, "peaking", fc, Q, gain_db)


def low_shelf(x, sr: int, fc: float, gain_db: float, Q: float = 0.707) -> np.ndarray:
    return filter_biquad(x, sr, "low_shelf", fc, Q, gain_db)


def high_shelf(x, sr: int, fc: float, gain_db: float, Q: float = 0.707) -> np.ndarray:
    return filter_biquad(x, sr, "high_shelf", fc, Q, gain_db)


def sweep_filter(x: np.ndarray, sr: int, f_start: float, f_end: float,
                 kind: str = "bandpass", Q: float = 1.0, gain_db: float = 0.0,
                 block: int = 256, curve: str = "exp") -> np.ndarray:
    """Time-varying biquad: cutoff/centre glides from ``f_start`` to ``f_end``.

    Processed in small blocks with carried filter state, which is much faster
    than per-sample coefficient recalculation and click-free for the sweeps
    used in whooshes, risers and dub impacts.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        return np.stack([sweep_filter(x[:, c], sr, f_start, f_end, kind, Q, gain_db, block, curve)
                        for c in range(x.shape[1])], axis=1).astype(np.float32)
    n = len(x)
    if n == 0:
        return x.astype(np.float32)
    if curve == "exp" or curve == "log":
        f_start, f_end = max(f_start, 1.0), max(f_end, 1.0)
        freqs = np.geomspace(f_start, f_end, max(1, n // block + 1))
    else:
        freqs = np.linspace(f_start, f_end, max(1, n // block + 1))
    out = np.zeros(n, dtype=np.float64)
    sos = _rbj(kind, float(freqs[0]), Q, gain_db, sr)
    # Initialize filter state at x[0] instead of unit step 1.0 to avoid startup pops.
    zi = (sosfilt_zi(sos) * float(x[0])) if _HAVE_SCIPY else None
    pos = 0
    for i, f in enumerate(freqs):
        if pos >= n:
            break
        seg = min(block, n - pos)
        sos = _rbj(kind, float(f), Q, gain_db, sr)
        chunk = x[pos:pos + seg]
        if _HAVE_SCIPY:
            y, zi = sosfilt(sos, chunk, zi=zi)
        else:  # pragma: no cover
            y = lfilter(sos[0, :3], sos[0, 3:], chunk)
        out[pos:pos + seg] = y
        pos += seg
    return out.astype(np.float32)


def cascade_filter(x: np.ndarray, sr: int, kind: str = "lowpass", fc: float = 1000.0,
                   Q: float = 0.707, stages: int = 2) -> np.ndarray:
    """Multi-stage (e.g. 24 dB/oct ladder-style) biquad filter."""
    y = np.asarray(x, dtype=np.float64)
    st = max(1, int(stages))
    q_stage = Q if st == 1 else max(0.5, Q ** (1.0 / st))
    for i in range(st):
        # Put resonance emphasis mostly on the final stage for musical analog bite.
        qi = q_stage if i < st - 1 else max(0.5, Q)
        y = _apply_sos(_rbj(kind, fc, qi, 0.0, sr), y)
    return y.astype(np.float32)


# --------------------------------------------------------------------------------------
# Waveshaping / modulation
# --------------------------------------------------------------------------------------
def drive(x: np.ndarray, amount: float = 1.0, kind: str = "tanh",
          asym: float = 0.0, oversample: int = 1, sr: int = 48000) -> np.ndarray:
    """Waveshaper (``tanh``, ``tube``, ``hard``, ``fold``). ``amount`` 0 = bypass.

    Set ``oversample=2`` or ``4`` to eliminate harmonic aliasing on hot drives.
    """
    arr = np.asarray(x, dtype=np.float64)
    amount = max(float(amount), 0.0)
    if amount < 1e-6:
        return arr.astype(np.float32)

    def _shape(sig: np.ndarray) -> np.ndarray:
        s = np.asarray(sig, dtype=np.float64)
        if kind == "tanh":
            # Soft-knee blend prevents moderate drive from squashing dynamics flat.
            y = np.tanh(amount * s) / max(math.tanh(min(amount, 20.0)), 1e-6)
            return y
        if kind == "tube":
            # Asymmetric even-harmonic tube curve with DC removal so headroom is never lost.
            a = clamp(float(asym), -0.45, 0.45)
            # Softly clamp quadratic term so peaks don't fold or explode.
            sc = np.tanh(s)
            y = np.tanh(amount * (s + a * (sc * sc)))
            norm = max(math.tanh(min(amount * (1.0 + abs(a) * 0.58), 20.0)), 1e-6)
            y = y / norm
            # Remove DC bias created by even-order asymmetry.
            if y.shape[0] > 0:
                y = y - np.mean(y, axis=0, keepdims=True)
            return y
        if kind == "hard":
            return np.clip(s * amount, -1.0, 1.0)
        if kind == "fold":
            return np.sin(amount * s * math.pi * 0.5)
        raise ValueError(f"unknown drive kind {kind!r}")

    if oversample > 1 and len(arr) >= 16:
        from .pro_dsp import oversample_process
        out = oversample_process(arr, sr, _shape, factor=int(oversample))
        if kind == "tube" and len(out) > 0:
            out = out - np.mean(out, axis=0, keepdims=True)
        return out.astype(np.float32)
    return _shape(arr).astype(np.float32)


def soft_clip(x: np.ndarray, ceiling: float = 0.95) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (ceiling * np.tanh(x / max(ceiling, 1e-6))).astype(np.float32)


def dc_block(x: np.ndarray, sr: int, fc: float = 18.0) -> np.ndarray:
    return highpass(x, sr, fc, 0.707)


def ring_mod(x: np.ndarray, sr: int, freq: float, depth: float = 1.0,
             shape: str = "sine") -> np.ndarray:
    """Ring modulation / tremolo. ``depth`` 0 = dry, 1 = full modulation."""
    mod = lfo(len(x), sr, freq, shape)
    mod = 1.0 - depth + depth * mod
    return (np.asarray(x, dtype=np.float64) * mod).astype(np.float32)


def allpass(x: np.ndarray, g: float = 0.5) -> np.ndarray:
    """First-order allpass (phase rotation without amplitude change)."""
    g = clamp(g, -0.99, 0.99)
    b = [-g, 1.0]
    a = [1.0, g]
    if _HAVE_SCIPY:
        return lfilter(b, a, np.asarray(x, dtype=np.float64)).astype(np.float32)
    return np.asarray(x).astype(np.float32)  # pragma: no cover


def smooth(x: np.ndarray, sr: int, time: float = 0.01) -> np.ndarray:
    """One-pole lowpass smoother, useful for gain automation."""
    a = 1.0 - math.exp(-1.0 / max(time * sr, 1.0))
    if _HAVE_SCIPY:
        return lfilter([a], [1.0, a - 1.0], np.asarray(x, dtype=np.float64)).astype(np.float32)
    return np.asarray(x).astype(np.float32)  # pragma: no cover


def declick(x: np.ndarray, sr: int, fade: float = 0.003) -> np.ndarray:
    """Tiny raised-cosine fade at both ends (for loops and one-shots)."""
    from .util import fade_edges
    return fade_edges(x, sr, fade, fade)


def midi_swing(freq: float, cents: float) -> float:
    return freq * (2.0 ** (cents / 1200.0))


def safe_log(x: np.ndarray, floor: float = 1e-9) -> np.ndarray:
    return np.log10(np.maximum(np.asarray(x, dtype=np.float64), floor))


def bitcrush(x: np.ndarray, bits: float = 8.0, downsample: int = 4,
             mix: float = 1.0) -> np.ndarray:
    """Quantization + sample-rate reduction for glitch, lo-fi, hyperpop & retro SFX."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr.astype(np.float32)
    y = arr.copy()
    ds = max(1, int(downsample))
    if ds > 1:
        idx = (np.arange(len(y)) // ds) * ds
        y = y[idx]
    b = clamp(float(bits), 2.0, 24.0)
    levels = 2.0 ** (b - 1.0)
    y = np.round(y * levels) / levels
    m = clamp(mix, 0.0, 1.0)
    return (arr * (1.0 - m) + y * m).astype(np.float32)


def exciter(x: np.ndarray, sr: int, cutoff: float = 3800.0, amount: float = 0.22,
            drive_amt: float = 1.65) -> np.ndarray:
    """Harmonic air exciter: adds silky top-end presence without harsh sizzle."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0 or amount <= 1e-6:
        return arr.astype(np.float32)
    fc = clamp(cutoff, 1200.0, sr * 0.40)
    hi = highpass(arr, sr, fc, 0.707)
    harm = drive(hi, min(drive_amt, 2.0), "tube", asym=0.14, oversample=2, sr=sr)
    # Band-limit generated harmonics so they shine as silky air, not digital fizz.
    harm = highpass(harm, sr, clamp(fc * 1.15, 1400.0, sr * 0.42), 0.707)
    harm = lowpass(harm, sr, min(14500.0, sr * 0.44), 0.707)
    return (arr + harm * clamp(amount, 0.0, 1.0)).astype(np.float32)


def tilt_eq(x: np.ndarray, sr: int, db_tilt: float = 0.0, pivot: float = 1000.0) -> np.ndarray:
    """Gentle broadband warmth/brightness tilt around ``pivot`` Hz."""
    if abs(db_tilt) < 0.05:
        return np.asarray(x, dtype=np.float32)
    y = low_shelf(x, sr, pivot, -db_tilt * 0.5, 0.55)
    y = high_shelf(y, sr, pivot, db_tilt * 0.5, 0.55)
    return y.astype(np.float32)


def mono_below(x: np.ndarray, sr: int, cutoff: float = 120.0) -> np.ndarray:
    """Collapse sub frequencies below ``cutoff`` Hz to mono for tight phone/club translation."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) == 0:
        return arr.astype(np.float32)
    fc = clamp(cutoff, 30.0, min(400.0, sr * 0.25))
    mid = 0.5 * (arr[:, 0] + arr[:, 1])
    side = 0.5 * (arr[:, 0] - arr[:, 1])
    side_hi = highpass(side, sr, fc, 0.707)
    return np.stack([mid + side_hi, mid - side_hi], axis=1).astype(np.float32)


def pitch_shift_env(x: np.ndarray, speed_curve: np.ndarray) -> np.ndarray:
    """Variable-speed resampling along ``speed_curve`` (e.g. tape-stop, vinyl brake)."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return arr.astype(np.float32)
    spd = np.maximum(np.asarray(speed_curve, dtype=np.float64), 0.0)
    if len(spd) != n:
        spd = np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, len(spd)), spd)
    pos = np.clip(np.cumsum(spd), 0.0, n - 1.0)
    grid = np.arange(n, dtype=np.float64)
    if arr.ndim == 1:
        return np.interp(pos, grid, arr).astype(np.float32)
    return np.stack([np.interp(pos, grid, arr[:, c]) for c in range(arr.shape[1])], axis=1).astype(np.float32)
