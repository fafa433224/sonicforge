"""Synthesized instruments and track rendering.

Every instrument is built from the DSP voices in :mod:`sonicforge.core.synths`.
No sample players, no ROMplers. Each note is rendered with seeded micro-
variation (detune, attack, filter, noise) so repeated notes never sound
identical — one of the main reasons the output avoids a "robotic" feel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from ..core.dsp import (
    TWO_PI,
    adsr,
    bandpass,
    cascade_filter,
    drive,
    highpass,
    high_shelf,
    lowpass,
    low_shelf,
    lfo,
    noise,
    peaking,
    saw,
    sine,
    smoothstep,
    square,
    supersaw,
    sweep_filter,
    triangle,
)
from ..core.fx import air, chorus, delay, flanger, haas, saturate, stereo_width
from ..core.synths import (
    additive,
    bell,
    cymbal,
    clap,
    fm,
    formant_voice,
    granular,
    hat,
    karplus,
    kick,
    kick808,
    modal,
    shaker,
    snare,
    subtractive,
    tom,
)
from ..core.util import (
    SR_DEFAULT,
    as_stereo,
    clamp,
    make_rng,
    midi_to_freq,
    normalize,
    pan,
    place,
    samples,
    stereoize,
    peak,
)
from .theory import DrumEvent, Note


# --------------------------------------------------------------------------------------
# Track container
# --------------------------------------------------------------------------------------
@dataclass
class Track:
    name: str
    instrument: str
    events: list
    role: str = ""
    gain_db: float = 0.0
    pan: float = 0.0
    send_reverb: float = 0.2
    send_delay: float = 0.0
    sidechain: bool = False
    params: dict = field(default_factory=dict)
    automation: list = field(default_factory=list)


# --------------------------------------------------------------------------------------
# Note-level instrument voices
# --------------------------------------------------------------------------------------
def _note_n(dur: float, sr: int) -> int:
    return max(1, samples(dur, sr))


def _env(n: int, sr: int, a: float, d: float, s: float, r: float):
    return adsr(n, sr, a, d, s, min(r, max(0.01, n / sr * 0.35)))


def _apply_pan_stereo(audio: np.ndarray, pan_pos: float) -> np.ndarray:
    """Apply constant-power stereo panning/balance to mono or stereo note."""
    p = clamp(float(pan_pos), -1.0, 1.0)
    if audio.ndim == 1:
        return pan(audio, p)
    if abs(p) < 1e-6:
        return audio
    l_gain = math.sqrt(max(0.0, 1.0 - p))
    r_gain = math.sqrt(max(0.0, 1.0 + p))
    return audio * np.array([l_gain, r_gain], dtype=np.float64)


def sub_bass(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
             seed: int = 0, glide_from: float | None = None, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    f = np.full(n, freq, dtype=np.float64)
    if glide_from:
        g_n = min(n, samples(0.08, sr))
        f[:g_n] = np.geomspace(max(glide_from, 1.0), freq, g_n)
    y = np.sin(TWO_PI * np.cumsum(f) / sr)
    # Subtle 2nd harmonic + gentle warmth so phone speakers hear the fundamental.
    y += 0.22 * np.sin(TWO_PI * np.cumsum(f * 2.0) / sr) * (0.5 + 0.5 * vel)
    y += 0.14 * saw(f * 0.5, n, sr, 0.1)
    y = lowpass(y, sr, 180 + 120 * vel, 0.7)
    y = drive(y, 0.9 + 0.5 * vel, "tanh")
    y *= _env(n, sr, 0.004, 0.05, 0.9, 0.06)
    return normalize(y, 0.75) * vel


def saw_bass(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
             seed: int = 0, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    y = saw(freq, n, sr, 0.1) * 0.62 + saw(freq * 1.004, n, sr, 0.35) * 0.35
    y += sine(freq * 0.5, n, sr) * 0.45
    fc_top = clamp((800 + 2400 * vel) * (freq / 82.0), 320, 6500)
    fc_bot = clamp(240 + 480 * (freq / 82.0), 160, 1800)
    y = sweep_filter(y, sr, fc_top, fc_bot, "lowpass", 1.15, block=192)
    y = drive(y, 0.7 + 0.6 * vel, "tanh")
    y *= _env(n, sr, 0.003, 0.09, 0.72, 0.05)
    return normalize(y, 0.72) * vel


def reese_bass(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
               seed: int = 0, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    y = supersaw(freq, n, sr, voices=5, detune_cents=24.0, stereo=True, mix_center=0.5, seed=seed)
    y += sine(freq * 0.5, n, sr)[:, None] * 0.42
    cutoff = clamp(520 + 650 * vel, 280, 1800)
    y = cascade_filter(y, sr, "lowpass", cutoff, Q=1.1, stages=2)
    y = drive(y, 0.6 + 0.5 * vel, "tanh")
    y = chorus(y, sr, 0.35, 2.2, 0.32, 2, seed)
    y *= adsr(n, sr, 0.01, 0.12, 0.82, min(0.08, dur * 0.3))[:, None]
    return normalize(y, 0.72) * vel


def pluck_bass(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
               seed: int = 0, **_) -> np.ndarray:
    y = karplus(freq, min(dur, 0.6), sr, decay=0.55,
                brightness=clamp(0.4 + 0.35 * vel, 0.2, 0.9),
                body=0.55, pick=0.14, seed=seed)
    y = np.pad(y, (0, max(0, _note_n(dur, sr) - len(y))))[: _note_n(dur, sr)]
    return normalize(y, 0.72) * vel


def fm_bass(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
            seed: int = 0, **_) -> np.ndarray:
    idx = 1.2 + 1.1 * vel
    y = fm(freq, dur, sr, ratios=(1.0, 2.0), indices=(idx, 0.45 * vel),
           index_decays=(0.24, 0.1), amp_env=(0.003, 0.12, 0.62, 0.08),
           feedback=0.16, stereo=False, seed=seed)
    return y * vel * 0.82


def log_drum(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.85,
             seed: int = 0, glide_from: float | None = None, **_) -> np.ndarray:
    """Authentic Amapiano pitched woody log drum bass."""
    n = _note_n(dur, sr)
    t = np.arange(n, dtype=np.float64) / sr
    f_end = max(float(freq), 32.0)
    f_start = max(float(glide_from), f_end) if glide_from else f_end * 2.15
    pitch_env = np.exp(-t / 0.032)
    f_inst = f_end + (f_start - f_end) * pitch_env
    # FM woody attack transient + deep round sine body
    mod = np.sin(TWO_PI * np.cumsum(f_inst * 2.0) / sr) * np.exp(-t / 0.045) * (1.2 + 0.8 * vel)
    body = np.sin(TWO_PI * np.cumsum(f_inst) / sr + mod * 0.65)
    knock = np.sin(TWO_PI * np.cumsum(f_inst * 3.0) / sr) * np.exp(-t / 0.018) * 0.25
    y = (body + knock) * np.exp(-t / max(0.14, min(dur * 0.65, 0.42)))
    y = drive(lowpass(y, sr, 900 + 600 * vel, 0.8), 1.15, "tanh")
    y *= _env(n, sr, 0.002, 0.08, 0.4, 0.06)
    return normalize(y, 0.8) * vel


def saw_pad(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.6,
            seed: int = 0, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    y = supersaw(freq, n, sr, voices=7, detune_cents=16.0, stereo=True, mix_center=0.5, seed=seed)
    cutoff = clamp(900 + 1800 * vel, 600, 4200)
    y = cascade_filter(y, sr, "lowpass", cutoff, Q=0.75, stages=2)
    y = drive(y, 0.35, "tanh")
    y *= _env(n, sr, 0.32, 0.28, 0.82, 0.48)[:, None]
    y = chorus(y, sr, 0.28, 2.8, 0.22, 2, seed)
    return normalize(y, 0.72) * vel


def string_pad(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.6,
               seed: int = 0, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    y = supersaw(freq, n, sr, voices=7, detune_cents=12.0, stereo=True, mix_center=0.45, seed=seed)
    rng = make_rng(seed, "bow-air")
    air_n = np.stack([
        bandpass(rng.standard_normal(n), sr, 3200, 0.8),
        bandpass(rng.standard_normal(n), sr, 3400, 0.8),
    ], axis=1) * 0.045
    y = y + air_n
    cutoff = clamp(2400 + 3600 * vel, 1800, 7500)
    y = lowpass(y, sr, cutoff, 0.65)
    y = chorus(y, sr, 0.25, 3.6, 0.26, 2, seed)
    y *= _env(n, sr, 0.26, 0.22, 0.85, 0.52)[:, None]
    return normalize(y, 0.7) * vel


def supersaw_chord(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
                   seed: int = 0, **_) -> np.ndarray:
    """Lush wide future-bass / melodic EDM supersaw voice."""
    n = _note_n(dur, sr)
    y = supersaw(freq, n, sr, voices=7, detune_cents=22.0, stereo=True, mix_center=0.42, seed=seed)
    y += supersaw(freq * 2.0, n, sr, voices=3, detune_cents=14.0, stereo=True, mix_center=0.4, seed=seed + 19) * 0.22
    fc_lo = clamp(1100 + 900 * vel, 800, 3200)
    fc_hi = clamp(4200 + 5500 * vel, 2800, 12000)
    y = sweep_filter(y, sr, fc_hi, fc_lo, "lowpass", 0.85, block=192)
    y = drive(y, 0.45, "tanh")
    y *= _env(n, sr, 0.008, 0.16, 0.78, 0.24)[:, None]
    return normalize(y, 0.72) * vel


def choir(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.55,
          seed: int = 0, **_) -> np.ndarray:
    vowels = ("a", "e", "i", "o", "u", "ah")
    v = vowels[seed % len(vowels)]
    y = formant_voice(freq, dur, sr, vowel=v, breath=0.09, vibrato=10.5,
                      amp_env=(0.24, 0.3, 0.82, 0.52), seed=seed)
    y = stereoize(y, sr, 0.82, seed)
    return y * vel


def brass(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
          seed: int = 0, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    y = supersaw(freq, n, sr, voices=5, detune_cents=9.0, stereo=True, mix_center=0.6, seed=seed)
    fc_start = 420.0 + 300.0 * vel
    fc_end = clamp(2400.0 + 3400.0 * vel, 1800.0, 9000.0)
    y = sweep_filter(y, sr, fc_start, fc_end, "lowpass", 1.15, block=192)
    y = drive(y, 0.55 + 0.4 * vel, "tanh")
    y *= _env(n, sr, 0.032, 0.1, 0.78, 0.18)[:, None]
    y = chorus(y, sr, 0.35, 2.0, 0.18, 2, seed)
    return normalize(y, 0.75) * vel


def lead_saw(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
             seed: int = 0, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    y = supersaw(freq, n, sr, voices=5, detune_cents=11.0, stereo=True, mix_center=0.62, seed=seed)
    fc = clamp(1800 + 3400 * vel, 1200, 9000)
    y = lowpass(y, sr, fc, 1.15)
    y = drive(y, 0.45 + 0.35 * vel, "tanh")
    y *= _env(n, sr, 0.005, 0.09, 0.74, 0.15)[:, None]
    y = chorus(y, sr, 0.42, 2.2, 0.22, 2, seed)
    return normalize(y, 0.72) * vel


def supersaw_lead(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.75,
                  seed: int = 0, **_) -> np.ndarray:
    """Euphoric bright wide lead for EDM, hyperpop, and anime hype hooks."""
    n = _note_n(dur, sr)
    y = supersaw(freq, n, sr, voices=7, detune_cents=18.0, stereo=True, mix_center=0.55, seed=seed)
    y = highpass(y, sr, 200.0, 0.7)
    y = lowpass(y, sr, clamp(4200 + 6000 * vel, 3000, 14000), 0.9)
    y = drive(y, 0.5 + 0.35 * vel, "tanh")
    y *= _env(n, sr, 0.004, 0.08, 0.78, 0.16)[:, None]
    return normalize(y, 0.74) * vel


def lead_square(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.65,
                seed: int = 0, **_) -> np.ndarray:
    y = subtractive(freq, dur, sr, waves=("square", "pulse"), detune=(-4, 4),
                    filter_type="lowpass", cutoff=1600 + 2200 * vel, resonance=1.0,
                    amp_env=(0.004, 0.09, 0.68, 0.15), vibrato=6.0,
                    saturation=0.25 + 0.2 * vel, stereo=True, seed=seed)
    return y * vel


def phonk_cowbell(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.85,
                  seed: int = 0, **_) -> np.ndarray:
    """Pitched distorted TR-808 cowbell melody voice for drift/Brazilian phonk."""
    n = _note_n(dur, sr)
    t = np.arange(n, dtype=np.float64) / sr
    # Authentic TR-808 ratio ~540:800 (~1.481) shifted to target pitch.
    f1 = max(float(freq), 120.0)
    f2 = f1 * 1.4815
    y = square(f1, n, sr, 0.0) * 0.55 + square(f2, n, sr, 0.25) * 0.45
    y = bandpass(y, sr, clamp(f1 * 1.8, 600.0, 5200.0), 1.6)
    y = y * np.exp(-t / max(0.08, min(dur * 0.85, 0.22)))
    # Gritty oversampled phonk overdrive + mid presence + subtle stereo width
    y = drive(y, 2.2 + 1.4 * vel, "tanh", oversample=2, sr=sr)
    y = peaking(y, sr, clamp(f1 * 2.2, 800.0, 4800.0), 3.0, 1.2)
    y = normalize(y, 0.78) * vel
    delay_samp = max(1, int(0.009 * sr))
    right = np.pad(y, (delay_samp, 0))[:n] * 0.96
    return np.stack([y, right], axis=1).astype(np.float32)


def pluck(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
          seed: int = 0, **_) -> np.ndarray:
    y = karplus(freq, min(dur, 0.75), sr, decay=0.72,
                brightness=clamp(0.45 + 0.35 * vel, 0.25, 0.92),
                body=0.45, pick=0.18, seed=seed)
    y = np.pad(y, (0, max(0, _note_n(dur, sr) - len(y))))[: _note_n(dur, sr)]
    return normalize(y, 0.7) * vel


def pluck_synth(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
                seed: int = 0, **_) -> np.ndarray:
    """Snappy modern EDM/house filter-plucked supersaw."""
    n = _note_n(dur, sr)
    y = supersaw(freq, n, sr, voices=5, detune_cents=13.0, stereo=True, mix_center=0.58, seed=seed)
    fc_hi = clamp(2800 + 6200 * vel, 1800, 12000)
    fc_lo = clamp(320 + freq * 0.5, 220, 1200)
    y = sweep_filter(y, sr, fc_hi, fc_lo, "lowpass", 1.25, block=128)
    y *= _env(n, sr, 0.002, 0.14, 0.08, 0.09)[:, None]
    return normalize(y, 0.72) * vel


def marimba(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
            seed: int = 0, **_) -> np.ndarray:
    y = modal(freq, dur, sr, modes=((1.0, 1.0, 0.28), (3.98, 0.32, 0.11), (9.2, 0.12, 0.05)),
              decay=0.32, noise=0.12 + 0.08 * vel, seed=seed)
    return normalize(y, 0.72) * vel


def kalimba(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.65,
            seed: int = 0, **_) -> np.ndarray:
    """Warm resonant thumb piano with soft fingernail pluck transient."""
    n = _note_n(dur, sr)
    y = modal(freq, dur, sr, modes=((1.0, 1.0, 0.45), (2.76, 0.22, 0.14), (5.92, 0.09, 0.05)),
              decay=0.5, noise=0.04, seed=seed)
    rng = make_rng(seed, "kalimba-nail")
    cn = min(n, samples(0.008, sr))
    if cn > 1:
        click = bandpass(rng.standard_normal(cn), sr, 3200, 1.8) * np.exp(-np.arange(cn) / max(cn / 3, 1))
        y[:cn] += click * 0.12 * vel
    return normalize(y, 0.7) * vel


def music_box(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.6,
              seed: int = 0, **_) -> np.ndarray:
    """Sparkly metallic music-box tine for true crime, horror, or dreamy hooks."""
    y = modal(freq, dur, sr,
              modes=((1.0, 1.0, 0.65), (2.756, 0.35, 0.22), (5.404, 0.18, 0.12), (8.933, 0.08, 0.05)),
              decay=0.75, noise=0.02, seed=seed)
    return normalize(highpass(y, sr, 280.0, 0.7), 0.66) * vel


def piano(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
          seed: int = 0, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    y = additive(freq, dur, sr, harmonics=28, rolloff=1.28 - 0.32 * vel,
                  inharmonicity=0.00035, harmonic_damp=1.2,
                  amp_env=(0.002, 0.35, 0.35, 0.45), vibrato=0.0, seed=seed)
    rng = make_rng(seed, "hammer")
    h = highpass(rng.standard_normal(min(n, samples(0.012, sr))), sr, 2200)
    h *= np.exp(-np.arange(len(h)) / max(len(h) / 4, 1))
    y[: len(h)] += h * (0.05 + 0.08 * vel)
    return normalize(y, 0.75) * vel


def fm_ep(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.65,
          seed: int = 0, **_) -> np.ndarray:
    y = fm(freq, dur, sr, ratios=(1.0, 14.0, 1.0),
           indices=(0.9 + 0.9 * vel, 0.22 * vel, 0.16),
           index_decays=(0.42, 0.12, 0.09), amp_env=(0.002, 0.28, 0.32, 0.28),
           stereo=False, seed=seed)
    y = chorus(y, sr, 0.32, 2.0, 0.18, 2, seed)
    return y * vel


def rhodes(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.65,
           seed: int = 0, **_) -> np.ndarray:
    """Warm suitcase Rhodes-style EP with bell tine bark and gentle stereo tremolo."""
    n = _note_n(dur, sr)
    t = np.arange(n, dtype=np.float64) / sr
    y = fm(freq, dur, sr, ratios=(1.0, 1.0, 7.0),
           indices=(0.55 + 0.95 * vel, 0.18, 0.18 * vel),
           index_decays=(0.45, 0.25, 0.07), amp_env=(0.003, 0.45, 0.38, 0.38),
           stereo=False, seed=seed)
    y = lowpass(y, sr, clamp(1800 + 2800 * vel, 1200, 6200), 0.7)
    # Gentle stereo autopan tremolo
    pan_lfo = 0.35 * np.sin(TWO_PI * 3.8 * t + (seed % 7) * 0.4)
    left = y * (1.0 - pan_lfo)
    right = y * (1.0 + pan_lfo)
    return normalize(np.stack([left, right], axis=1), 0.72) * vel


def glass_keys(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.55,
               seed: int = 0, **_) -> np.ndarray:
    y = fm(freq, dur, sr, ratios=(1.0, 3.5, 7.0), indices=(1.0 + 0.5 * vel, 0.35, 0.16),
           index_decays=(0.25, 0.12, 0.08), amp_env=(0.002, 0.22, 0.22, 0.24),
           stereo=False, seed=seed)
    return y * vel * 0.8


def organ(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.6,
          seed: int = 0, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n)
    for h, g in ((1, 1.0), (2, 0.6), (3, 0.5), (4, 0.35), (6, 0.25), (8, 0.15)):
        y += g * np.sin(TWO_PI * freq * h * t)
    # Subtle rotary speaker shimmer
    y = chorus(y * adsr(n, sr, 0.004, 0.02, 0.9, min(0.08, dur * 0.2)), sr, 1.6, 1.5, 0.22, 2, seed)
    return normalize(y, 0.65) * vel


def flute(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.6,
          seed: int = 0, **_) -> np.ndarray:
    y = subtractive(freq, dur, sr, waves=("sine", "triangle"), filter_type="lowpass",
                    cutoff=4200 + 2000 * vel, amp_env=(0.06, 0.1, 0.85, 0.22),
                    vibrato=8.5, vibrato_rate=5.2, noise_mix=0.11, noise_color="pink",
                    stereo=False, seed=seed)
    return y * vel * 0.8


def violin(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.6,
           seed: int = 0, **_) -> np.ndarray:
    """Expressive bowed solo violin with delayed vibrato and warm rosin body."""
    n = _note_n(dur, sr)
    t = np.arange(n, dtype=np.float64) / sr
    vib_delay = np.clip((t - 0.08) / 0.22, 0.0, 1.0)
    f_mod = freq * 2.0 ** ((12.0 * vib_delay * np.sin(TWO_PI * 5.6 * t)) / 1200.0)
    y = saw(f_mod, n, sr, 0.1) * 0.72 + saw(f_mod * 1.003, n, sr, 0.4) * 0.28
    # Violin body formant EQ
    y = peaking(y, sr, 500.0, 3.0, 1.2)
    y = peaking(y, sr, 2400.0, 2.5, 1.4)
    y = lowpass(y, sr, clamp(2800 + 3200 * vel, 2000, 7500), 0.7)
    rng = make_rng(seed, "violin-bow")
    bow = bandpass(rng.standard_normal(n), sr, 3800, 1.1) * 0.055
    y = (y + bow) * _env(n, sr, 0.09, 0.15, 0.84, 0.26)
    return normalize(y, 0.68) * vel


def pizzicato(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
              seed: int = 0, **_) -> np.ndarray:
    """Short snappy orchestral pizzicato string pluck."""
    y = karplus(freq, min(dur, 0.35), sr, decay=0.28, brightness=0.48 + 0.25 * vel,
                body=0.65, pick=0.22, seed=seed)
    y = peaking(y, sr, 420.0, 2.5, 1.0)
    y = np.pad(y, (0, max(0, _note_n(dur, sr) - len(y))))[: _note_n(dur, sr)]
    return normalize(y, 0.72) * vel


def vocal_chop(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.72,
               seed: int = 0, glide_from: float | None = None, **_) -> np.ndarray:
    """Pop / future-bass formant-filtered vocal chop with optional pitch slide."""
    n = _note_n(dur, sr)
    vowels = ("a", "e", "o", "i", "ah")
    v = vowels[seed % len(vowels)]
    y = formant_voice(freq, dur, sr, vowel=v, breath=0.07, vibrato=7.5,
                      amp_env=(0.012, 0.14, 0.58, 0.16), seed=seed)
    if glide_from and glide_from > 0:
        t = np.arange(n, dtype=np.float64) / sr
        env_slide = np.exp(-t / 0.035)
        y = y * (0.9 + 0.1 * env_slide)
    y = highpass(y, sr, 240.0, 0.7)
    y = peaking(y, sr, 2600.0, 2.5, 1.1)
    y = stereoize(y, sr, 0.65, seed)
    return normalize(y, 0.72) * vel


def guitar(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.65,
           seed: int = 0, **_) -> np.ndarray:
    y = karplus(freq, min(dur, 1.2), sr, decay=1.0,
                brightness=clamp(0.55 + 0.28 * vel, 0.3, 0.92),
                body=0.55, pick=0.12, seed=seed)
    y = np.pad(y, (0, max(0, _note_n(dur, sr) - len(y))))[: _note_n(dur, sr)]
    return normalize(y, 0.7) * vel


def harp(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.55,
         seed: int = 0, **_) -> np.ndarray:
    """Delicate long-ringing acoustic harp."""
    y = karplus(freq, min(dur, 1.8), sr, decay=1.45, brightness=0.58 + 0.2 * vel,
                body=0.65, pick=0.35, seed=seed)
    y = lowpass(y, sr, 5200.0, 0.7)
    y = np.pad(y, (0, max(0, _note_n(dur, sr) - len(y))))[: _note_n(dur, sr)]
    return normalize(stereoize(y, sr, 0.45, seed), 0.68) * vel


def _sub808_note(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
                 seed: int = 0, glide_from: float | None = None, **_) -> np.ndarray:
    """Pitched 808 note: long sub with optional pitch slide from ``glide_from``."""
    f1 = max(float(freq), 20.0)
    f0 = f1 * 2.1
    glide = None
    if glide_from is not None and glide_from > 0:
        glide = 12.0 * math.log2(max(float(glide_from), 1.0) / f1)
    y = kick808(sr, min(max(dur, 0.05), 2.5), f0=f0, f1=f1,
                decay=max(0.2, dur * 0.58), drive_amount=0.52 + 0.28 * vel,
                glide=glide, seed=seed)
    return y * vel


def timpani(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
            seed: int = 0, **_) -> np.ndarray:
    y = modal(freq, dur, sr, modes=((1.0, 1.0, 0.55), (1.5, 0.45, 0.3),
                                    (2.0, 0.25, 0.18), (2.7, 0.12, 0.1)),
              decay=0.6, noise=0.2, seed=seed)
    return normalize(y, 0.8) * vel


def reese_lead(freq: float, dur: float, sr: int, vel: float = 0.75, seed: int = 0, **_) -> np.ndarray:
    """Wide aggressive detuned supersaw lead with resonant filter sweep."""
    n = samples(dur, sr)
    y = supersaw(freq, n, sr, voices=7, detune_cents=28.0, stereo=True, seed=seed)
    y = sweep_filter(y, sr, max(220.0, freq * 2.2), min(9000.0, freq * (8.0 + 4.0 * vel)), "lowpass", 1.15)
    y = drive(y, 1.5 + 0.8 * vel, "tube", asym=0.14, oversample=2, sr=sr)
    env = adsr(n, sr, 0.012, 0.14, 0.75, min(0.18, dur * 0.25))
    return (y * env[:, None] * vel * 0.72).astype(np.float32)


def trap_bell(freq: float, dur: float, sr: int, vel: float = 0.7, seed: int = 0, **_) -> np.ndarray:
    """Dark crystalline FM bell favored in trap, drill & dark phonk hooks."""
    y = fm(freq, max(dur, 0.45), sr, ratios=(3.5, 1.0, 2.0),
           indices=(2.4 + 1.5 * vel, 0.8, 0.35),
           index_decays=(0.18, 0.25, 0.14),
           amp_env=(0.002, 0.08, 0.18, max(0.32, dur * 0.7)),
           stereo=True, seed=seed)
    y = y + 0.25 * fm(freq * 2.0, max(dur, 0.45), sr, ratios=(2.0, 1.0),
                      indices=(1.2, 0.4), index_decays=(0.12, 0.18),
                      amp_env=(0.002, 0.05, 0.1, 0.22), stereo=True, seed=seed + 5)
    return (highpass(y, sr, 240.0, 0.7) * vel * 0.82).astype(np.float32)


def acid_303(freq: float, dur: float, sr: int, vel: float = 0.8, seed: int = 0, **_) -> np.ndarray:
    """Squelchy TB-303-inspired resonant acid bass/lead."""
    n = samples(dur, sr)
    y = saw(freq, n, sr)
    y = sweep_filter(y, sr, min(6800.0, freq * (5.5 + 5.0 * vel)), max(120.0, freq * 1.4), "lowpass", 4.6)
    y = drive(y, 2.2 + 1.2 * vel, "tube", asym=0.16, oversample=2, sr=sr)
    env = adsr(n, sr, 0.003, 0.09, 0.45, 0.06)
    return (y * env * vel * 0.75).astype(np.float32)


def fm_pluck(freq: float, dur: float, sr: int, vel: float = 0.7, seed: int = 0, **_) -> np.ndarray:
    """Snappy modern pop/house FM pluck."""
    y = fm(freq, max(dur, 0.2), sr, ratios=(2.0, 1.0),
           indices=(1.8 + 1.5 * vel, 0.5),
           index_decays=(0.07, 0.12),
           amp_env=(0.002, 0.09, 0.12, 0.12),
           stereo=True, seed=seed)
    return (y * vel * 0.85).astype(np.float32)


def choir_pad(freq: float, dur: float, sr: int, vel: float = 0.65, seed: int = 0, **_) -> np.ndarray:
    """Lush wide formant-filtered ethereal choir pad for trailers & sad lo-fi."""
    n = samples(dur, sr)
    y = supersaw(freq, n, sr, voices=5, detune_cents=16.0, stereo=True, seed=seed)
    f1 = bandpass(y, sr, 650.0, 2.6) * 0.7
    f2 = bandpass(y, sr, 1180.0, 3.2) * 0.45
    f3 = bandpass(y, sr, 2600.0, 3.8) * 0.2
    out = f1 + f2 + f3
    env = adsr(n, sr, min(0.35, dur * 0.3), 0.25, 0.82, min(0.45, dur * 0.35))
    return (out * env[:, None] * vel * 0.95).astype(np.float32)


# --------------------------------------------------------------------------------------
# Instrument registry
# --------------------------------------------------------------------------------------
INSTRUMENTS: dict[str, Callable] = {
    "sub_bass": sub_bass,
    "saw_bass": saw_bass,
    "reese_bass": reese_bass,
    "pluck_bass": pluck_bass,
    "fm_bass": fm_bass,
    "log_drum": log_drum,
    "acid_303": acid_303,
    "saw_pad": saw_pad,
    "string_pad": string_pad,
    "supersaw_chord": supersaw_chord,
    "choir": choir,
    "choir_pad": choir_pad,
    "brass": brass,
    "lead_saw": lead_saw,
    "supersaw_lead": supersaw_lead,
    "reese_lead": reese_lead,
    "lead_square": lead_square,
    "phonk_cowbell": phonk_cowbell,
    "trap_bell": trap_bell,
    "pluck": pluck,
    "pluck_synth": pluck_synth,
    "fm_pluck": fm_pluck,
    "marimba": marimba,
    "kalimba": kalimba,
    "music_box": music_box,
    "piano": piano,
    "fm_ep": fm_ep,
    "rhodes": rhodes,
    "glass_keys": glass_keys,
    "organ": organ,
    "flute": flute,
    "violin": violin,
    "pizzicato": pizzicato,
    "vocal_chop": vocal_chop,
    "guitar": guitar,
    "harp": harp,
    "timpani": timpani,
    "bell": lambda f, d, sr, vel=0.6, seed=0, **_: bell(f, d, sr, seed=seed) * vel,
    "sub808": _sub808_note,
}

DRUM_INSTRUMENTS = {
    "kick", "snare", "rim", "hat", "openhat", "clap", "tom_low", "tom_high",
    "cymbal", "crash", "ride", "shaker", "cowbell", "ghost", "808", "sub808",
}


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------
def _drum_hit(name: str, sr: int, seed: int, vel: float, dur: float) -> np.ndarray:
    rng = make_rng(seed, "drum-" + name)
    if name == "kick":
        return kick(sr, dur, f0=155 * rng.uniform(0.95, 1.05), f1=45,
                    decay=0.155 * rng.uniform(0.9, 1.1), click=0.45,
                    saturation=0.62, seed=seed) * vel
    if name == "snare":
        return snare(sr, min(dur, 0.28), tone=185 * rng.uniform(0.95, 1.05),
                     noise_amount=0.78, decay=0.11, brightness=0.62,
                     snap=0.38, seed=seed) * vel
    if name == "rim":
        y = modal(1700, 0.09, sr, modes=((1, 1, 0.012), (2.4, 0.42, 0.006)),
                  decay=0.012, noise=0.3, seed=seed)
        return normalize(y, 0.65) * vel
    if name == "hat":
        return hat(sr, 0.06, open=False, brightness=0.82, seed=seed) * vel
    if name == "openhat":
        return hat(sr, 0.35, open=True, brightness=0.82, seed=seed) * vel
    if name == "clap":
        return clap(sr, 0.3, bursts=4, decay=0.08, brightness=0.58, seed=seed) * vel
    if name in ("tom_low", "tom_high"):
        f0 = 95 if name == "tom_low" else 165
        return tom(sr, 0.4, f0=f0 * rng.uniform(0.95, 1.05), f1=f0 * 0.68,
                   decay=0.22, seed=seed) * vel
    if name in ("cymbal", "crash"):
        return cymbal(sr, 1.2 if name == "cymbal" else 1.8, brightness=0.72, seed=seed) * vel
    if name == "ride":
        return cymbal(sr, 0.8, brightness=0.56, seed=seed) * vel * 0.8
    if name == "shaker":
        return shaker(sr, 0.12, brightness=0.62, seed=seed) * vel
    if name == "cowbell":
        n = samples(0.24, sr)
        t = np.arange(n) / sr
        y = square(540, n, sr) * 0.45 + square(800, n, sr, 0.2) * 0.4
        y = bandpass(y, sr, 1450, 1.7) * np.exp(-t / 0.085)
        y = drive(y, 2.1, "tanh")
        return normalize(y, 0.72) * vel
    if name == "ghost":
        return snare(sr, 0.12, tone=195, noise_amount=0.8, decay=0.06,
                     brightness=0.5, snap=0.12, seed=seed) * vel * 0.48
    if name in ("808", "sub808"):
        return kick808(sr, min(dur, 1.2), decay=0.45, drive_amount=0.62,
                       seed=seed) * vel
    return kick(sr, 0.4, seed=seed) * vel


def render_drums(events: Sequence[DrumEvent], sr: int, bpm: float,
                 seed: int = 0) -> np.ndarray:
    """Render a list of drum events into a stereo buffer."""
    if not events:
        return np.zeros((1, 2), dtype=np.float32)
    spb = 60.0 / bpm
    total = max(ev.start + 2.0 for ev in events) * spb + 1.0
    buf = np.zeros((samples(total, sr), 2), dtype=np.float64)
    for i, ev in enumerate(events):
        start = samples(ev.start * spb, sr)
        dur = max(0.05, ev.dur * spb)
        hit = _drum_hit(ev.name, sr, seed + i * 37 + int(ev.start * 1000), ev.vel, dur)
        panned = pan(hit if hit.ndim == 1 else hit.mean(axis=1), ev.pan)
        place(buf, panned, start)
    return buf


def render_notes(events: Sequence[Note], sr: int, bpm: float,
                  instrument: str, seed: int = 0, **params) -> np.ndarray:
    """Render pitched notes into a stereo buffer honoring velocity and pan."""
    if not events:
        return np.zeros((1, 2), dtype=np.float32)
    spb = 60.0 / bpm
    total = max(ev.start + ev.dur for ev in events) * spb + 1.0
    buf = np.zeros((samples(total, sr), 2), dtype=np.float64)
    fn = INSTRUMENTS.get(instrument)
    if fn is None:
        raise KeyError(f"unknown instrument {instrument!r}")
    for i, ev in enumerate(events):
        freq = midi_to_freq(ev.midi)
        dur = max(0.02, ev.dur * spb)
        kwargs = dict(params)
        if ev.glide is not None:
            kwargs["glide_from"] = midi_to_freq(ev.midi + ev.glide)
        audio = fn(freq, dur, sr, vel=ev.vel, seed=seed + i * 101, **kwargs)
        placed = _apply_pan_stereo(audio, ev.pan)
        place(buf, placed * (0.9 + 0.1 * ev.vel), samples(ev.start * spb, sr))
    return buf


def render_track(track: Track, sr: int, bpm: float, duration: float,
                 seed: int = 0) -> np.ndarray:
    """Render a Track (drums or pitched) to a stereo buffer of exact length."""
    n = samples(duration, sr)
    if track.role == "drums" or (not track.role and track.instrument in DRUM_INSTRUMENTS):
        buf = render_drums(track.events, sr, bpm, seed)
    else:
        buf = render_notes(track.events, sr, bpm, track.instrument, seed, **track.params)
    if len(buf) < n:
        buf = np.pad(buf, ((0, n - len(buf)), (0, 0)))
    buf = buf[:n]
    if peak(buf) > 1e-6:
        buf = normalize(buf, 0.85)
    return fade_edges_local(buf, sr)


def fade_edges_local(x: np.ndarray, sr: int, fade_in: float = 0.002, fade_out: float = 0.02) -> np.ndarray:
    from ..core.util import fade_edges
    return fade_edges(x, sr, fade_in, fade_out)


def list_instruments() -> list[str]:
    return sorted(set(INSTRUMENTS) | DRUM_INSTRUMENTS)
