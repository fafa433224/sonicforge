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
    triangle,
)
from ..core.fx import air, chorus, delay, flanger, haas, stereo_width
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


def sub_bass(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
             seed: int = 0, glide_from: float | None = None, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    t = np.arange(n, dtype=np.float64) / sr
    f = np.full(n, freq, dtype=np.float64)
    if glide_from:
        g_n = min(n, samples(0.08, sr))
        f[:g_n] = np.geomspace(max(glide_from, 1.0), freq, g_n)
    y = np.sin(TWO_PI * np.cumsum(f) / sr)
    y += 0.18 * saw(f * 0.5, n, sr, 0.1)
    y = lowpass(y, sr, 160, 0.7)
    y = drive(y, 1.1, "tanh")
    y *= _env(n, sr, 0.004, 0.05, 0.9, 0.06)
    return normalize(y, 0.75) * vel


def saw_bass(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
             seed: int = 0, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    y = saw(freq, n, sr, 0.1) * 0.6 + sine(freq * 0.5, n, sr) * 0.5
    cutoff = 500 + 1200 * (freq / 110.0)
    y = lowpass(y, sr, clamp(cutoff, 200, 4000), 1.0)
    y = drive(y, 0.8, "tanh")
    y *= _env(n, sr, 0.003, 0.08, 0.75, 0.05)
    return normalize(y, 0.7) * vel


def reese_bass(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
               seed: int = 0, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    left = saw(freq * 2 ** (-0.012), n, sr, 0.1) + 0.4 * saw(freq * 2 ** (0.009), n, sr, 0.3)
    right = saw(freq * 2 ** (0.014), n, sr, 0.2) + 0.4 * saw(freq * 2 ** (-0.007), n, sr, 0.6)
    y = np.stack([left, right], axis=1)
    y = lowpass(y, sr, 700, 0.9)
    y = chorus(y, sr, 0.4, 2.0, 0.35, 2, seed)
    y *= adsr(n, sr, 0.01, 0.1, 0.8, min(0.08, dur * 0.3))[:, None]
    return normalize(y, 0.7) * vel


def pluck_bass(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
               seed: int = 0, **_) -> np.ndarray:
    y = karplus(freq, min(dur, 0.5), sr, decay=0.5, brightness=0.55,
                body=0.5, pick=0.15, seed=seed)
    y = np.pad(y, (0, max(0, _note_n(dur, sr) - len(y))))[: _note_n(dur, sr)]
    return normalize(y, 0.7) * vel


def fm_bass(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
            seed: int = 0, **_) -> np.ndarray:
    y = fm(freq, dur, sr, ratios=(1.0, 2.0), indices=(1.8, 0.5),
           index_decays=(0.25, 0.1), amp_env=(0.003, 0.12, 0.6, 0.08),
           feedback=0.15, stereo=False, seed=seed)
    return y * vel * 0.8


def saw_pad(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.6,
            seed: int = 0, **_) -> np.ndarray:
    from ..core.synths import subtractive
    y = subtractive(freq, dur, sr, waves=("saw", "saw"), detune=(-9, 9),
                    filter_type="lowpass", cutoff=1400, resonance=0.7,
                    amp_env=(0.35, 0.25, 0.8, 0.45), vibrato=4.0,
                    saturation=0.15, stereo=True, seed=seed)
    y = chorus(y, sr, 0.35, 3.0, 0.25, 2, seed)
    return y * vel


def string_pad(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.6,
               seed: int = 0, **_) -> np.ndarray:
    from ..core.synths import subtractive
    y = subtractive(freq, dur, sr, waves=("saw", "saw"), detune=(-11, 11),
                    filter_type="lowpass", cutoff=5000, resonance=0.6,
                    amp_env=(0.25, 0.2, 0.85, 0.5), vibrato=7.0,
                    vibrato_rate=5.3, noise_mix=0.07, noise_color="pink",
                    saturation=0.1, stereo=True, seed=seed)
    y = chorus(y, sr, 0.3, 4.0, 0.3, 2, seed)
    return y * vel


def choir(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.55,
          seed: int = 0, **_) -> np.ndarray:
    vowels = ("a", "e", "i", "o", "u", "ah")
    v = vowels[seed % len(vowels)]
    y = formant_voice(freq, dur, sr, vowel=v, breath=0.08, vibrato=10.0,
                      amp_env=(0.25, 0.3, 0.8, 0.5), seed=seed)
    y = stereoize(y, sr, 0.8, seed)
    return y * vel


def brass(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
          seed: int = 0, **_) -> np.ndarray:
    from ..core.synths import subtractive
    y = subtractive(freq, dur, sr, waves=("saw", "square"), detune=(-4, 4),
                    filter_type="lowpass", cutoff=500, cutoff_end=4200,
                    resonance=1.1, amp_env=(0.035, 0.08, 0.75, 0.15),
                    vibrato=5.0, saturation=0.5, stereo=False, seed=seed)
    y = chorus(y, sr, 0.4, 2.0, 0.2, 2, seed)
    return y * vel


def lead_saw(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
             seed: int = 0, **_) -> np.ndarray:
    from ..core.synths import subtractive
    y = subtractive(freq, dur, sr, waves=("saw",), detune=(-4, 4),
                    filter_type="lowpass", cutoff=3500, resonance=1.2,
                    amp_env=(0.004, 0.08, 0.7, 0.15), vibrato=6.0,
                    saturation=0.4, stereo=False, seed=seed)
    y = chorus(y, sr, 0.45, 2.5, 0.25, 2, seed)
    return y * vel


def lead_square(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.65,
                seed: int = 0, **_) -> np.ndarray:
    from ..core.synths import subtractive
    y = subtractive(freq, dur, sr, waves=("square",), detune=(-3, 3),
                    filter_type="lowpass", cutoff=2800, resonance=0.9,
                    amp_env=(0.004, 0.1, 0.65, 0.15), vibrato=5.0,
                    saturation=0.2, stereo=False, seed=seed)
    y = delay(y, sr, time=0.28, feedback=0.25, mix=0.18)
    return y * vel


def pluck(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
          seed: int = 0, **_) -> np.ndarray:
    y = karplus(freq, min(dur, 0.7), sr, decay=0.7, brightness=0.65,
                body=0.4, pick=0.2, seed=seed)
    y = np.pad(y, (0, max(0, _note_n(dur, sr) - len(y))))[: _note_n(dur, sr)]
    return normalize(y, 0.7) * vel


def marimba(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
            seed: int = 0, **_) -> np.ndarray:
    y = modal(freq, dur, sr, modes=((1.0, 1.0, 0.25), (3.9, 0.3, 0.12), (9.2, 0.12, 0.06)),
              decay=0.3, noise=0.15, seed=seed)
    return normalize(y, 0.7) * vel


def piano(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.7,
          seed: int = 0, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    y = additive(freq, dur, sr, harmonics=28, rolloff=1.15,
                  inharmonicity=0.00035, amp_env=(0.002, 0.35, 0.35, 0.45),
                  vibrato=0.0, seed=seed)
    rng = make_rng(seed, "hammer")
    h = highpass(rng.standard_normal(min(n, samples(0.01, sr))), sr, 2500)
    h *= np.exp(-np.arange(len(h)) / max(len(h) / 4, 1))
    y[: len(h)] += h * 0.08
    return normalize(y, 0.75) * vel


def fm_ep(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.65,
          seed: int = 0, **_) -> np.ndarray:
    y = fm(freq, dur, sr, ratios=(1.0, 14.0, 1.0), indices=(1.3, 0.25, 0.15),
           index_decays=(0.4, 0.12, 0.08), amp_env=(0.002, 0.25, 0.3, 0.25),
           stereo=False, seed=seed)
    y = chorus(y, sr, 0.35, 2.0, 0.2, 2, seed)
    return y * vel


def rhodes(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.65,
           seed: int = 0, **_) -> np.ndarray:
    return fm_ep(freq, dur, sr, vel, seed)


def glass_keys(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.55,
               seed: int = 0, **_) -> np.ndarray:
    y = fm(freq, dur, sr, ratios=(1.0, 3.5, 7.0), indices=(1.2, 0.35, 0.15),
           index_decays=(0.25, 0.12, 0.08), amp_env=(0.002, 0.2, 0.2, 0.2),
           stereo=False, seed=seed)
    return y * vel * 0.8


def organ(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.6,
          seed: int = 0, **_) -> np.ndarray:
    n = _note_n(dur, sr)
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n)
    for h, g in ((1, 1.0), (2, 0.6), (3, 0.5), (4, 0.35), (6, 0.25), (8, 0.15)):
        y += g * np.sin(TWO_PI * freq * h * t)
    y *= adsr(n, sr, 0.004, 0.02, 0.9, min(0.08, dur * 0.2))
    return normalize(y, 0.65) * vel


def flute(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.6,
          seed: int = 0, **_) -> np.ndarray:
    from ..core.synths import subtractive
    y = subtractive(freq, dur, sr, waves=("sine",), filter_type="lowpass",
                    cutoff=6000, amp_env=(0.06, 0.1, 0.85, 0.2),
                    vibrato=8.0, noise_mix=0.12, noise_color="pink",
                    stereo=False, seed=seed)
    return y * vel * 0.8


def violin(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.55,
           seed: int = 0, **_) -> np.ndarray:
    return string_pad(freq, dur, sr, vel, seed)


def guitar(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.65,
           seed: int = 0, **_) -> np.ndarray:
    y = karplus(freq, min(dur, 1.2), sr, decay=1.0, brightness=0.75,
                body=0.5, pick=0.12, seed=seed)
    y = np.pad(y, (0, max(0, _note_n(dur, sr) - len(y))))[: _note_n(dur, sr)]
    return normalize(y, 0.7) * vel


def harp(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.55,
         seed: int = 0, **_) -> np.ndarray:
    return pluck(freq, dur, sr, vel, seed)


def _sub808_note(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
                 seed: int = 0, glide_from: float | None = None, **_) -> np.ndarray:
    """Pitched 808 note: long sub with optional pitch slide from ``glide_from``."""
    f1 = max(float(freq), 20.0)
    f0 = f1 * 2.0
    glide = None
    if glide_from is not None and glide_from > 0:
        glide = 12.0 * math.log2(max(float(glide_from), 1.0) / f1)
    y = kick808(sr, min(max(dur, 0.05), 2.5), f0=f0, f1=f1,
                decay=max(0.18, dur * 0.55), drive_amount=0.55,
                glide=glide, seed=seed)
    return y * vel


def timpani(freq: float, dur: float, sr: int = SR_DEFAULT, vel: float = 0.8,
            seed: int = 0, **_) -> np.ndarray:
    y = modal(freq, dur, sr, modes=((1.0, 1.0, 0.55), (1.5, 0.45, 0.3),
                                    (2.0, 0.25, 0.18), (2.7, 0.12, 0.1)),
              decay=0.6, noise=0.2, seed=seed)
    return normalize(y, 0.8) * vel


# --------------------------------------------------------------------------------------
# Instrument registry
# --------------------------------------------------------------------------------------
INSTRUMENTS: dict[str, Callable] = {
    "sub_bass": sub_bass,
    "saw_bass": saw_bass,
    "reese_bass": reese_bass,
    "pluck_bass": pluck_bass,
    "fm_bass": fm_bass,
    "saw_pad": saw_pad,
    "string_pad": string_pad,
    "choir": choir,
    "brass": brass,
    "lead_saw": lead_saw,
    "lead_square": lead_square,
    "pluck": pluck,
    "marimba": marimba,
    "piano": piano,
    "fm_ep": fm_ep,
    "rhodes": rhodes,
    "glass_keys": glass_keys,
    "organ": organ,
    "flute": flute,
    "violin": violin,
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
        return kick(sr, dur, f0=145 * rng.uniform(0.95, 1.05), f1=45,
                    decay=0.15 * rng.uniform(0.9, 1.1), click=0.4,
                    saturation=0.55, seed=seed) * vel
    if name == "snare":
        return snare(sr, min(dur, 0.28), tone=180 * rng.uniform(0.95, 1.05),
                     noise_amount=0.75, decay=0.11, brightness=0.6,
                     snap=0.35, seed=seed) * vel
    if name == "rim":
        y = modal(1700, 0.09, sr, modes=((1, 1, 0.01), (2.4, 0.4, 0.006)),
                  decay=0.01, noise=0.3, seed=seed)
        return normalize(y, 0.6) * vel
    if name == "hat":
        return hat(sr, 0.06, open=False, brightness=0.8, seed=seed) * vel
    if name == "openhat":
        return hat(sr, 0.35, open=True, brightness=0.8, seed=seed) * vel
    if name == "clap":
        return clap(sr, 0.3, bursts=4, decay=0.075, brightness=0.55, seed=seed) * vel
    if name in ("tom_low", "tom_high"):
        f0 = 95 if name == "tom_low" else 165
        return tom(sr, 0.4, f0=f0 * rng.uniform(0.95, 1.05), f1=f0 * 0.7,
                   decay=0.2, seed=seed) * vel
    if name in ("cymbal", "crash"):
        return cymbal(sr, 1.2 if name == "cymbal" else 1.8, brightness=0.7, seed=seed) * vel
    if name == "ride":
        return cymbal(sr, 0.8, brightness=0.55, seed=seed) * vel * 0.8
    if name == "shaker":
        return shaker(sr, 0.12, brightness=0.6, seed=seed) * vel
    if name == "cowbell":
        n = samples(0.25, sr)
        t = np.arange(n) / sr
        y = square(540, n, sr) * 0.4 + square(800, n, sr, 0.2) * 0.35
        y = bandpass(y, sr, 1500, 2.0) * np.exp(-t / 0.09)
        return normalize(y, 0.6) * vel
    if name == "ghost":
        return snare(sr, 0.12, tone=190, noise_amount=0.8, decay=0.06,
                     brightness=0.5, snap=0.1, seed=seed) * vel * 0.5
    if name in ("808", "sub808"):
        return kick808(sr, min(dur, 1.2), decay=0.45, drive_amount=0.6,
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
    """Render pitched notes into a stereo buffer."""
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
        if audio.ndim == 1:
            placed = np.stack([audio, audio], axis=1)
        else:
            placed = audio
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
    if peak(buf) > 0:
        buf = normalize(buf, 0.85)
    return fade_edges_local(buf, sr)


def fade_edges_local(x: np.ndarray, sr: int, fade_in: float = 0.002, fade_out: float = 0.02) -> np.ndarray:
    from ..core.util import fade_edges
    return fade_edges(x, sr, fade_in, fade_out)


def list_instruments() -> list[str]:
    return sorted(set(INSTRUMENTS) | DRUM_INSTRUMENTS)
