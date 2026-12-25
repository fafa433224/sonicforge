"""Synthesis voices: subtractive, FM, additive, wavetable, Karplus-Strong, modal,
granular and formant synthesis, plus a full synthesized drum kit.

No samples, no AI models: every sound is generated from oscillators, noise and
math at render time. The parameter ranges are deliberately wide so an agent can
dial anything from a soft music-box pluck to a distorted trailer braam.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .dsp import (
    TWO_PI,
    adsr,
    bandpass,
    drive,
    expdecay,
    highpass,
    high_shelf,
    lowpass,
    lfo,
    noise,
    perc_env,
    phase,
    pulse,
    saw,
    sine,
    smoothstep,
    square,
    sweep_filter,
    triangle,
)
from .util import (
    SR_DEFAULT,
    clamp,
    make_rng,
    normalize,
    pan,
    samples,
    stereoize,
)

try:
    from scipy.signal import lfilter
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY = False


# --------------------------------------------------------------------------------------
# Subtractive synthesis
# --------------------------------------------------------------------------------------
def subtractive(freq: float, dur: float, sr: int = SR_DEFAULT, *,
                 waves: Sequence[str] = ("saw", "saw"),
                 detune: Sequence[float] = (-6.0, 6.0),
                 unison: int = 1,
                 filter_type: str = "lowpass",
                 cutoff: float = 2200.0,
                 cutoff_end: float | None = None,
                 resonance: float = 0.8,
                 amp_env: Sequence[float] = (0.008, 0.12, 0.7, 0.25),
                 key_track: float = 0.4,
                 glide_from: float | None = None,
                 glide_time: float = 0.06,
                 vibrato: float = 0.0,
                 vibrato_rate: float = 5.2,
                 noise_mix: float = 0.0,
                 noise_color: str = "pink",
                 saturation: float = 0.0,
                 stereo: bool = True,
                 seed: int = 0) -> np.ndarray:
    """General-purpose subtractive voice.

    ``waves``: saw, square, triangle, pulse, sine. ``detune`` cents per voice.
    ``cutoff_end`` enables a filter envelope sweep. ``key_track`` shifts cutoff
    with pitch. ``glide_from`` creates a portamento into the note.
    """
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "subtractive")
    base = float(freq)
    # Glide.
    if glide_from is not None and glide_time > 0:
        g_n = min(n, samples(glide_time, sr))
        f = np.full(n, base, dtype=np.float64)
        f[:g_n] = np.geomspace(max(float(glide_from), 1.0), base, g_n)
    else:
        f = np.full(n, base, dtype=np.float64)
    if vibrato > 0:
        vib = lfo(n, sr, vibrato_rate, "sine", seed=seed) * vibrato
        f = f * (2.0 ** (vib / 1200.0))
    # Filter cutoff follows key and envelope.
    cutoff_eff = float(cutoff) * (1.0 + key_track * math.log2(max(base, 1.0) / 261.63))
    cutoff_eff = clamp(cutoff_eff, 60.0, sr * 0.45)
    cutoff_end = cutoff_eff if cutoff_end is None else clamp(float(cutoff_end), 60.0, sr * 0.45)
    n_uni = max(1, int(unison))
    layers = []
    for ch in range(2 if stereo else 1):
        acc = np.zeros(n, dtype=np.float64)
        for v in range(n_uni):
            cents = detune[v % len(detune)] + rng.normal(0, 1.5)
            fv = f * (2.0 ** (cents / 1200.0))
            w = waves[v % len(waves)]
            ph0 = rng.uniform(0, 1)
            if w == "saw":
                y = saw(fv, n, sr, ph0)
            elif w == "square":
                y = square(fv, n, sr, ph0)
            elif w == "triangle":
                y = triangle(fv, n, sr, ph0)
            elif w == "pulse":
                y = pulse(fv, n, sr, 0.35, ph0)
            else:
                y = sine(fv, n, sr, ph0)
            acc += y / math.sqrt(n_uni)
        # Static filter or swept filter.
        if cutoff_end != cutoff_eff:
            y = sweep_filter(acc, sr, cutoff_eff, cutoff_end, filter_type,
                             resonance, block=192)
        else:
            y = _static_filter(acc, sr, filter_type, cutoff_eff, resonance)
        if noise_mix > 0:
            nz = noise(n, noise_color, make_rng(seed + ch * 313, "noise"), seed + ch * 313)
            nz = bandpass(nz, sr, clamp(cutoff_eff * 1.4, 200, sr * 0.4), 0.8)
            y = y * (1 - noise_mix) + nz * noise_mix * 0.5
        env = adsr(n, sr, *amp_env)
        y = y * env
        if saturation > 0:
            y = drive(y, saturation, "tanh", oversample=2, sr=sr)
        layers.append(y)
    if stereo:
        out = np.stack(layers[:2], axis=1) if len(layers) >= 2 else stereoize(layers[0], sr, 0.8, seed)
    else:
        out = layers[0]
    return normalize(out, 0.85)


def _static_filter(x: np.ndarray, sr: int, kind: str, fc: float, Q: float) -> np.ndarray:
    from .dsp import filter_biquad
    return filter_biquad(x, sr, kind, fc, Q)


# --------------------------------------------------------------------------------------
# FM synthesis
# --------------------------------------------------------------------------------------
def fm(freq: float, dur: float, sr: int = SR_DEFAULT, *,
       ratios: Sequence[float] = (1.0, 2.0, 3.0),
       indices: Sequence[float] = (1.4, 0.6, 0.25),
       index_decays: Sequence[float] = (0.35, 0.2, 0.15),
       amp_env: Sequence[float] = (0.003, 0.25, 0.35, 0.4),
       feedback: float = 0.0,
       detune: float = 3.0,
       vibrato: float = 0.0,
       stereo: bool = True,
       seed: int = 0) -> np.ndarray:
    """Two/three-operator FM voice with independent index envelopes.

    Ratios near integers give bell/EP tones; inharmonic ratios give metallic or
    percussive timbres. ``feedback`` (0-1) adds a feedback path for grit.
    """
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "fm")
    layers = []
    for ch in range(2 if stereo else 1):
        t = np.arange(n, dtype=np.float64) / sr
        base = freq * (2.0 ** ((detune * (1 if ch == 0 else -1)) / 1200.0))
        if vibrato > 0:
            f_arr = base * (2.0 ** (lfo(n, sr, 5.5, "sine", seed=seed + ch) * (vibrato / 1200.0)))
            base_ph = TWO_PI * np.cumsum(f_arr) / sr
        else:
            base_ph = TWO_PI * base * t
        env = adsr(n, sr, *amp_env)
        carrier = np.sin(base_ph)
        phase_mod = np.zeros(n, dtype=np.float64)
        for r, idx, dec in zip(ratios, indices, index_decays):
            i_env = idx * np.exp(-t / max(dec, 1e-3))
            phase_mod += i_env * np.sin(base_ph * r + rng.uniform(0, TWO_PI))
        if feedback > 0:
            fb_sig = np.sin(base_ph + phase_mod * 0.7)
            phase_mod += feedback * np.sin(base_ph + feedback * 0.65 * fb_sig)
        y = np.sin(base_ph + phase_mod) * env
        y = y + 0.30 * carrier * env
        layers.append(y)
    out = np.stack(layers[:2], axis=1) if stereo and len(layers) >= 2 else layers[0]
    return normalize(out, 0.8)


# --------------------------------------------------------------------------------------
# Additive / wavetable / formant
# --------------------------------------------------------------------------------------
def additive(freq: float, dur: float, sr: int = SR_DEFAULT, *,
             harmonics: int = 16,
             rolloff: float = 1.2,
             tilt: float = 0.0,
             formants: Sequence[tuple[float, float, float]] | None = None,
             inharmonicity: float = 0.0,
             odd_only: bool = False,
             harmonic_damp: float = 0.0,
             amp_env: Sequence[float] = (0.02, 0.3, 0.55, 0.4),
             vibrato: float = 0.0,
             vibrato_rate: float = 5.0,
             seed: int = 0,
             stereo: bool = False) -> np.ndarray:
    """Additive voice with optional formant weighting, inharmonicity & harmonic damping.

    ``harmonic_damp`` > 0 decays upper harmonics faster than the fundamental,
    like real pianos, acoustic strings and bells.
    """
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "additive")
    t = np.arange(n, dtype=np.float64) / sr
    if vibrato > 0:
        vib = 2.0 ** (lfo(n, sr, vibrato_rate, "sine", seed=seed) * (vibrato / 1200.0))
    else:
        vib = None
    f_arr = np.asarray(freq, dtype=np.float64)
    array_mode = f_arr.ndim > 0
    if array_mode:
        if f_arr.shape[0] != n:
            raise ValueError("freq array length must match the number of samples")
        f_base = float(np.mean(f_arr))
        base_ph = TWO_PI * np.cumsum(f_arr * (vib if vib is not None else 1.0)) / sr
    else:
        f_base = float(f_arr)
        if vib is not None:
            base_ph = TWO_PI * np.cumsum(f_base * vib) / sr
        else:
            base_ph = TWO_PI * f_base * t
    y = np.zeros(n, dtype=np.float64)
    for k in range(1, harmonics + 1):
        if odd_only and k % 2 == 0:
            continue
        stretch = k * (1.0 + inharmonicity * (k * k - 1.0))
        fk_scalar = f_base * stretch
        if fk_scalar >= sr * 0.45:
            break
        amp = 1.0 / (k ** max(rolloff, 0.05))
        if tilt:
            amp *= (1.0 + tilt * (k - 1.0) / max(harmonics, 1))
        if formants:
            w = 0.0
            for ff, bw, g in formants:
                sigma = max(bw * ff / 2.0, 20.0)
                w += g * math.exp(-0.5 * ((fk_scalar - ff) / sigma) ** 2)
            amp *= max(0.02, w)
        part = np.sin(base_ph * stretch + rng.uniform(0, TWO_PI)) * amp
        if harmonic_damp > 0 and k > 1:
            part *= np.exp(-t * harmonic_damp * (k - 1) * 0.55)
        y += part
    y *= adsr(n, sr, *amp_env)
    return normalize(y, 0.8)


def wavetable(freq: float, dur: float, sr: int = SR_DEFAULT, *,
              table_a: Sequence[float] = (1.0, 0.6, 0.3, 0.15, 0.1),
              table_b: Sequence[float] = (1.0, 0.0, 0.4, 0.0, 0.2),
              morph_rate: float = 0.2,
              amp_env: Sequence[float] = (0.01, 0.2, 0.6, 0.3),
              seed: int = 0) -> np.ndarray:
    """Morphing wavetable built from two harmonic spectra (fixed array truthiness bug)."""
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    f_arr = np.asarray(freq, dtype=np.float64)
    if f_arr.ndim > 0:
        base_ph = TWO_PI * np.cumsum(f_arr) / sr
    else:
        t = np.arange(n, dtype=np.float64) / sr
        base_ph = TWO_PI * float(f_arr) * t
    m = 0.5 + 0.5 * lfo(n, sr, morph_rate, "sine", seed=seed)
    y = np.zeros(n, dtype=np.float64)
    for k in range(1, max(len(table_a), len(table_b)) + 1):
        if float(np.min(f_arr)) * k >= sr * 0.45:
            break
        a = float(table_a[k - 1]) if k - 1 < len(table_a) else 0.0
        b = float(table_b[k - 1]) if k - 1 < len(table_b) else 0.0
        amp = a * (1.0 - m) + b * m
        if not np.any(amp > 1e-6):
            continue
        y += amp * np.sin(base_ph * k + 0.13 * k)
    y *= adsr(n, sr, *amp_env)
    return normalize(y, 0.8)


_VOWELS = {
    "a": ((800, 80, 1.0), (1150, 90, 0.7), (2900, 120, 0.35)),
    "e": ((400, 70, 1.0), (1600, 100, 0.6), (2700, 140, 0.3)),
    "i": ((280, 60, 1.0), (2250, 110, 0.45), (2900, 160, 0.3)),
    "o": ((450, 80, 1.0), (800, 80, 0.6), (2830, 120, 0.25)),
    "u": ((325, 70, 1.0), (700, 80, 0.5), (2700, 150, 0.25)),
    "ah": ((750, 90, 1.0), (1150, 100, 0.6), (2900, 140, 0.3)),
    "oo": ((320, 80, 1.0), (800, 90, 0.55), (2600, 150, 0.2)),
    "male_ah": ((620, 110, 1.0), (1050, 120, 0.65), (2350, 160, 0.28)),
    "war_oh": ((380, 95, 1.0), (740, 110, 0.72), (2200, 160, 0.26)),
}


def formant_voice(freq: float, dur: float, sr: int = SR_DEFAULT, *,
                  vowel: str = "a",
                  breath: float = 0.04,
                  vibrato: float = 12.0,
                  amp_env: Sequence[float] = (0.12, 0.4, 0.6, 0.5),
                  seed: int = 0) -> np.ndarray:
    """Warm vowel-like formant voice for lush, natural choir and pad textures."""
    if vowel not in _VOWELS:
        vowel = "a"
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    # Warmer glottal rolloff (0.92 vs 0.65) removes digital buzz while preserving formant clarity.
    base = additive(freq, dur, sr, harmonics=28, rolloff=0.92,
                    formants=_VOWELS[vowel], amp_env=amp_env,
                    vibrato=vibrato, vibrato_rate=5.1, seed=seed)
    base = lowpass(base, sr, min(sr * 0.42, 4600.0), 0.707)
    if breath > 0:
        rng = make_rng(seed, "breath")
        nz = noise(n, "pink", rng, seed)
        nz = bandpass(nz, sr, 2400.0, 0.65)
        nz = lowpass(nz, sr, 6800.0, 0.707)
        base = base * (1.0 - breath * 0.75) + nz * breath * 0.28 * adsr(n, sr, *amp_env)
    return normalize(base, 0.76)


# --------------------------------------------------------------------------------------
# Karplus-Strong (plucked string)
# --------------------------------------------------------------------------------------
def karplus(freq: float, dur: float, sr: int = SR_DEFAULT, *,
            decay: float = 1.2,
            brightness: float = 0.5,
            body: float = 0.3,
            pick: float = 0.2,
            seed: int = 0) -> np.ndarray:
    """Karplus-Strong plucked string with TRUE in-loop damping and fractional tuning.

    Using a 2-tap averaging filter directly inside the feedback polynomial ``a``
    keeps rendering at C-speed via ``lfilter`` while making upper harmonics decay
    naturally faster than fundamentals and keeping high notes accurately tuned.
    """
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "karplus")
    exact_period = max(2.0, sr / max(float(freq), 1.0))
    period = int(math.floor(exact_period))
    frac = exact_period - period
    # Blend damping (brightness) and fractional delay in the feedback polynomial.
    damp = clamp(0.45 - 0.38 * clamp(brightness, 0.0, 1.0), 0.06, 0.48)
    exc_len = max(2, period)
    exc = rng.standard_normal(exc_len)
    exc = lowpass(exc, sr, 700 + 7500 * clamp(brightness, 0, 1), 0.7)
    exc *= np.hanning(exc_len)
    if pick > 0:
        pos = max(1, int(clamp(pick, 0, 0.9) * exc_len))
        exc = exc - np.roll(exc, pos) * 0.45
    # 60 dB decay over `decay` seconds.
    periods = max(1.0, decay * max(float(freq), 1.0))
    g = clamp(10.0 ** (-3.0 / max(periods, 1.0)), 0.85, 0.9992)
    # In-loop 2-tap lowpass + fractional sample interpolation.
    a = np.zeros(period + 3, dtype=np.float64)
    a[0] = 1.0
    w0 = (1.0 - damp) * (1.0 - frac * 0.5)
    w1 = damp * (1.0 - frac * 0.5) + (1.0 - damp) * (frac * 0.5)
    w2 = damp * (frac * 0.5)
    s_w = w0 + w1 + w2
    a[period] = -g * (w0 / s_w)
    a[period + 1] = -g * (w1 / s_w)
    a[period + 2] = -g * (w2 / s_w)
    x = np.zeros(n, dtype=np.float64)
    m = min(n, exc_len)
    x[:m] = exc[:m]
    if _HAVE_SCIPY:
        y = lfilter([1.0], a, x)
    else:  # pragma: no cover
        y = x.copy()
        for i in range(period + 1, n):
            y[i] += g * ((1.0 - damp) * y[i - period] + damp * y[i - period - 1])
    if body > 0:
        from .dsp import peaking
        y = peaking(y, sr, clamp(110 + 60 * math.log2(max(float(freq), 20.0) / 110.0), 80, 420), 3.8 * body, 1.1)
    y *= adsr(n, sr, 0.001, 0.01, 1.0, min(0.06, dur * 0.22))
    return normalize(y, 0.8)


# --------------------------------------------------------------------------------------
# Modal synthesis
# --------------------------------------------------------------------------------------
def modal(freq: float, dur: float, sr: int = SR_DEFAULT, *,
          modes: Sequence[tuple[float, float, float]] | None = None,
          decay: float = 0.6,
          noise: float = 0.15,
          noise_color: str = "white",
          attack: float = 0.001,
          seed: int = 0,
          stereo: bool = False) -> np.ndarray:
    """Modal synthesis: a sum of decaying sinusoids with inharmonic ratios.

    ``modes``: (frequency_ratio, amplitude, decay_tau_seconds). Great for
    impacts, mallets, glass, metal and wooden objects.
    """
    if modes is None:
        modes = ((1.0, 1.0, decay), (2.0, 0.5, decay * 0.6),
                 (2.76, 0.35, decay * 0.45), (5.4, 0.18, decay * 0.3),
                 (8.9, 0.1, decay * 0.22))
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "modal")
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n)
    for ratio, amp, tau in modes:
        f = freq * ratio
        if f >= sr * 0.45:
            continue
        ph = rng.uniform(0, TWO_PI)
        y += amp * np.sin(TWO_PI * f * t + ph) * np.exp(-t / max(tau, 1e-4))
    if noise > 0:
        nz = _noise(n, noise_color, make_rng(seed, "modal-noise"))
        nz = highpass(nz, sr, 800)
        burst = nz * np.exp(-t / max(attack * 20, 0.001))
        y += noise * burst
    env = adsr(n, sr, attack, 0.01, 1.0, min(0.08, dur * 0.25))
    y *= env
    return normalize(y, 0.85)


def _noise(n: int, color: str, rng) -> np.ndarray:
    return noise(n, color, rng, 0)


# --------------------------------------------------------------------------------------
# Granular clouds
# --------------------------------------------------------------------------------------
def granular(dur: float, sr: int = SR_DEFAULT, *,
             density: float = 40.0,
             grain_ms: float = 30.0,
             base_freq: float = 440.0,
             pitch_spread: float = 0.5,
             pitch_jitter: float = 0.05,
             brightness: float = 0.5,
             pan_spread: float = 1.0,
             grain_env: str = "hann",
             seed: int = 0,
             stereo: bool = True) -> np.ndarray:
    """Granular cloud of pitched/noisy grains with random positions.

    Used for sparkles, debris, glass shimmer, ambient textures and risers.
    """
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "granular")
    count = max(1, int(dur * clamp(density, 0.1, 500.0)))
    out = np.zeros((n, 2 if stereo else 1), dtype=np.float64)
    for i in range(count):
        start = int(rng.uniform(0, max(1, n - 1)))
        g_len = max(4, int(rng.uniform(0.5, 1.5) * grain_ms * sr / 1000.0))
        g_len = min(g_len, n - start) if start < n else 0
        if g_len <= 2:
            continue
        t = np.arange(g_len, dtype=np.float64) / sr
        f = base_freq * (2.0 ** (rng.normal(0, pitch_spread) + rng.normal(0, pitch_jitter)))
        tone = np.sin(TWO_PI * f * t + rng.uniform(0, TWO_PI))
        nz = rng.standard_normal(g_len)
        nz = lowpass(nz, sr, 800 + 9000 * clamp(brightness, 0, 1))
        mixg = 0.3 + 0.4 * rng.uniform(0, 1)
        g = tone * (1 - mixg) + nz * mixg
        if grain_env == "hann":
            g *= np.hanning(g_len)
        elif grain_env == "exp":
            g *= np.exp(-np.linspace(0, 5, g_len))
        else:
            g *= smoothstep(g_len)
        amp = 0.4 + 0.6 * rng.uniform(0, 1)
        pn = rng.uniform(-pan_spread, pan_spread)
        if stereo:
            left, right = math.cos((pn + 1) * math.pi / 4), math.sin((pn + 1) * math.pi / 4)
            out[start:start + g_len, 0] += g * amp * left
            out[start:start + g_len, 1] += g * amp * right
        else:
            out[start:start + g_len, 0] += g * amp
    return normalize(out, 0.8)


# --------------------------------------------------------------------------------------
# Drums (fully synthesized)
# --------------------------------------------------------------------------------------
def kick(sr: int = SR_DEFAULT, dur: float = 0.45, *, f0: float = 175.0, f1: float = 46.0,
         pitch_time: float = 0.048, decay: float = 0.16, click: float = 0.48,
         saturation: float = 0.75, sub: float = 0.28, seed: int = 0) -> np.ndarray:
    """Punchy modern kick: tight pitch-drop sine, crisp beater click, warm saturation."""
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    # Smooth exponential pitch drop sounds far punchier than linear segments.
    tau_p = max(pitch_time * 0.42, 0.008)
    f = f1 + (f0 - f1) * np.exp(-t / tau_p)
    ph = np.cumsum(f) / sr
    body = np.sin(TWO_PI * ph) * np.exp(-t / max(decay, 1e-3))
    if sub > 0:
        body += sub * np.sin(TWO_PI * max(f1, 28.0) * t) * np.exp(-t / max(decay * 1.45, 1e-3))
    body *= adsr(n, sr, 0.0004, 0.01, 1.0, min(0.03, dur * 0.2))
    if click > 0:
        rng = make_rng(seed, "kick")
        c_len = min(n, samples(0.008, sr))
        c = bandpass(rng.standard_normal(c_len), sr, 2800.0, 0.9)
        c *= np.exp(-np.arange(c_len) / max(c_len / 4.0, 1.0))
        body[:c_len] += c * click * 0.55
        # Subtle mid knock (180-320 Hz) helps kicks punch on phone speakers.
        k_len = min(n, samples(0.025, sr))
        body[:k_len] += 0.22 * click * np.sin(TWO_PI * 240.0 * t[:k_len]) * np.exp(-t[:k_len] / 0.007)
    if saturation > 0:
        body = drive(body, 1.0 + saturation * 0.65, "tube", asym=0.10, oversample=2, sr=sr)
        body = highpass(body, sr, 28.0, 0.707)
    return normalize(body, 0.94)


def snare(sr: int = SR_DEFAULT, dur: float = 0.28, *, tone: float = 190.0,
          noise_amount: float = 0.72, decay: float = 0.115, brightness: float = 0.65,
          snap: float = 0.45, seed: int = 0) -> np.ndarray:
    """Crisp modern snare: phase-accurate pitched shell + snare wires + crack transient."""
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    rng = make_rng(seed, "snare")
    # Proper integrated pitch drop (fixes old tone * t * exp(-3t) bug).
    f_shell = tone + (tone * 1.15) * np.exp(-t / 0.018)
    ph_shell = np.cumsum(f_shell) / sr
    body = (np.sin(TWO_PI * ph_shell) + 0.35 * np.sin(TWO_PI * ph_shell * 1.62)) * np.exp(-t / max(decay * 0.55, 1e-3))
    nz_raw = rng.standard_normal(n)
    wires = bandpass(nz_raw, sr, 2200 + 3600 * brightness, 0.55) * np.exp(-t / max(decay, 1e-3))
    air_nz = highpass(rng.standard_normal(n), sr, 5200) * np.exp(-t / max(decay * 0.75, 1e-3)) * 0.4
    y = body * (1.0 - noise_amount * 0.75) + (wires + air_nz) * noise_amount
    if snap > 0:
        s_len = min(n, samples(0.014, sr))
        s = highpass(rng.standard_normal(s_len), sr, 3200)
        s *= np.exp(-np.arange(s_len) / max(s_len / 4.0, 1.0))
        y[:s_len] += s * snap * 0.65
    y = drive(y, 1.25, "tube", asym=0.08, oversample=2, sr=sr)
    y = highpass(y, sr, 110.0, 0.707)
    y *= adsr(n, sr, 0.0004, 0.01, 1.0, min(0.04, dur * 0.2))
    return normalize(y, 0.88)


def hat(sr: int = SR_DEFAULT, dur: float = 0.06, *, open: bool = False,
        brightness: float = 0.8, seed: int = 0) -> np.ndarray:
    """TR-808-style hi-hat: authentic metallic square cluster + crisp noise + tight HP."""
    if open:
        dur = max(dur, 0.35)
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    rng = make_rng(seed, "hat")
    # Classic TR-808 metallic oscillator bank frequencies (instead of old 40 Hz buzz!).
    freqs = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)
    metal = np.zeros(n, dtype=np.float64)
    for f0 in freqs:
        metal += square(f0 * rng.uniform(0.985, 1.015), n, sr, rng.uniform(0, 1))
    metal = bandpass(metal / 6.0, sr, 9500.0 - 1500.0 * (1.0 - brightness), 1.4)
    nz = highpass(rng.standard_normal(n), sr, 7200.0 - 1800.0 * brightness, 0.8) * 0.65
    y = metal * 0.65 + nz
    decay = 0.22 if open else 0.036
    y *= np.exp(-t / max(decay, 1e-3))
    # Tiny crisp stick transient.
    c_len = min(n, samples(0.003, sr))
    y[:c_len] += highpass(rng.standard_normal(c_len), sr, 8000) * 0.35 * np.exp(-np.arange(c_len) / max(c_len / 2.5, 1))
    y *= adsr(n, sr, 0.0002, 0.004, 1.0, min(0.02, dur * 0.3))
    return normalize(y, 0.58)


def clap(sr: int = SR_DEFAULT, dur: float = 0.3, *, bursts: int = 4,
         decay: float = 0.075, brightness: float = 0.55, seed: int = 0) -> np.ndarray:
    """Humanized multi-hand clap: jittered bursts + bright snap + stereo spread."""
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "clap")
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n, dtype=np.float64)
    for b in range(max(1, bursts)):
        jitter = rng.uniform(-0.0025, 0.0025) if b > 0 else 0.0
        start = max(0, int((b * 0.0115 + jitter) * sr))
        if start >= n:
            break
        ln = min(n - start, samples(0.028, sr))
        burst = rng.standard_normal(ln)
        burst = bandpass(burst, sr, (1150 + 950 * brightness) * rng.uniform(0.9, 1.15), 1.0)
        burst *= np.exp(-np.arange(ln) / max(ln / 4.2, 1.0))
        y[start:start + ln] += burst * (0.85 ** b)
    tail = rng.standard_normal(n)
    tail = bandpass(tail, sr, 1450 + 700 * brightness, 0.65) * np.exp(-t / max(decay * 2.2, 1e-3))
    y += tail * 0.38
    y = drive(y, 1.25, "tanh", oversample=2, sr=sr)
    y *= adsr(n, sr, 0.0004, 0.01, 1.0, min(0.05, dur * 0.2))
    return normalize(y, 0.82)


def tom(sr: int = SR_DEFAULT, dur: float = 0.4, *, f0: float = 120.0,
        f1: float = 80.0, decay: float = 0.22, seed: int = 0) -> np.ndarray:
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    p_n = min(n, samples(0.08, sr))
    f = np.full(n, f1, dtype=np.float64)
    if p_n:
        f[:p_n] = np.geomspace(max(f0, 1.0), max(f1, 1.0), p_n)
    y = np.sin(TWO_PI * np.cumsum(f) / sr) * np.exp(-t / max(decay, 1e-3))
    rng = make_rng(seed, "tom")
    nz = lowpass(rng.standard_normal(n), sr, 1200) * np.exp(-t / 0.03)
    y += 0.25 * nz
    return normalize(y * adsr(n, sr, 0.001, 0.01, 1.0, min(0.04, dur * 0.2)), 0.85)


def cymbal(sr: int = SR_DEFAULT, dur: float = 1.4, *, brightness: float = 0.7,
           seed: int = 0) -> np.ndarray:
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    rng = make_rng(seed, "cymbal")
    y = np.zeros(n)
    # Inharmonic metallic partial shimmer (higher base avoids low square buzz).
    for r in (3.1, 4.37, 5.71, 7.19, 8.83, 10.7, 12.9, 15.4):
        y += square(180.0 * r * rng.uniform(0.985, 1.015), n, sr, rng.uniform(0, 1)) / math.sqrt(r)
    y = bandpass(y, sr, 6200.0 + 1800.0 * brightness, 0.7) * 0.52
    y += highpass(rng.standard_normal(n), sr, 4200.0 - 1000.0 * brightness, 0.7) * 0.78
    y = lowpass(y, sr, min(sr * 0.44, 15500.0), 0.707)
    y *= np.exp(-t / max(dur * 0.36, 0.01))
    y = drive(y, 0.5, "tanh")
    y *= adsr(n, sr, 0.0005, 0.02, 1.0, min(0.08, dur * 0.3))
    return normalize(y, 0.65)


def shaker(sr: int = SR_DEFAULT, dur: float = 0.12, *, brightness: float = 0.6,
           seed: int = 0) -> np.ndarray:
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    rng = make_rng(seed, "shaker")
    y = bandpass(rng.standard_normal(n), sr, 4000 + 3000 * brightness, 1.4)
    env = np.exp(-t / max(dur * 0.25, 1e-3)) * (1 - np.exp(-t / 0.002))
    y *= env
    # Fine amplitude modulation makes it feel like many grains.
    y *= 0.8 + 0.2 * np.sin(TWO_PI * 90 * t + rng.uniform(0, 6))
    return normalize(y, 0.55)


def rim(sr: int = SR_DEFAULT, dur: float = 0.09, *, tone: float = 1700.0,
        seed: int = 0) -> np.ndarray:
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    rng = make_rng(seed, "rim")
    y = np.sin(TWO_PI * tone * t) * np.exp(-t / 0.01)
    y += highpass(rng.standard_normal(n), sr, 3000) * np.exp(-t / 0.004) * 0.7
    return normalize(y * adsr(n, sr, 0.0005, 0.005, 1, 0.02), 0.8)


def kick808(sr: int = SR_DEFAULT, dur: float = 0.8, *, f0: float = 95.0, f1: float = 41.0,
         decay: float = 0.5, drive_amount: float = 0.75, glide: float | None = None,
         seed: int = 0) -> np.ndarray:
    """Long 808-style sub kick with warm tube harmonics (audible on phone speakers) and glide."""
    n = samples(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    f = f1 + (f0 - f1) * np.exp(-t / 0.028)
    if glide is not None:
        f = f * (2.0 ** (glide * np.linspace(0, 1, n) / 12.0))
    ph = np.cumsum(f) / sr
    # Fundamental + subtle 2nd harmonic warmth so tiny speakers still translate the bassline.
    y = (np.sin(TWO_PI * ph) + 0.14 * np.sin(TWO_PI * ph * 2.0)) * np.exp(-t / max(decay, 1e-3))
    y = drive(y, 1.0 + drive_amount * 0.75, "tube", asym=0.14, oversample=2, sr=sr)
    y = highpass(y, sr, 26.0, 0.707)
    y = lowpass(y, sr, 460.0, 0.707)
    return normalize(y * adsr(n, sr, 0.001, 0.01, 1.0, min(0.06, dur * 0.2)), 0.94)


# Aliases kept short for call sites.
def pluck(freq, dur, sr=SR_DEFAULT, **kw):
    return karplus(freq, dur, sr, **kw)


def bell(freq, dur, sr=SR_DEFAULT, **kw):
    kw.setdefault("ratios", (1.0, 3.01, 4.2))
    kw.setdefault("indices", (1.0, 0.4, 0.2))
    kw.setdefault("index_decays", (0.5, 0.3, 0.2))
    return fm(freq, dur, sr, **kw)
