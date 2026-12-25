"""Procedural sound-effect library.

Everything here is synthesized from scratch: oscillators, noise, modal sums,
filtered noise, granular clouds and convolution reverb. There are no samples
and no pre-baked audio files. The named library is a *vocabulary* of parameter
sets, not a template bank — every generator is seeded, every render is unique,
and :mod:`sonicforge.sfx.grammar` can compose brand-new sounds from tags.
"""
from __future__ import annotations

import inspect
import math
from typing import Callable

import numpy as np

from ..core.dsp import (
    TWO_PI,
    adsr,
    bandpass,
    bitcrush,
    dc_block,
    drive,
    exciter,
    expdecay,
    highpass,
    high_shelf,
    lowpass,
    low_shelf,
    lfo,
    mono_below,
    noise,
    peaking,
    perc_env,
    saw,
    sine,
    smoothstep,
    square,
    supersaw,
    sweep_filter,
    triangle,
)
from ..core.fx import (
    air,
    chorus,
    delay,
    duck,
    flanger,
    haas,
    reverb,
    saturate,
    stereo_imager,
    stereo_width,
    stutter_fx,
    tape,
    tape_stop_fx,
    transient,
    vinyl_crackle,
    wow_flutter,
)
from ..core.synths import (
    additive,
    bell,
    cymbal,
    fm,
    formant_voice,
    granular,
    hat,
    kick,
    karplus,
    kick808,
    clap,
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
    normalize,
    pan,
    peak,
    place,
    samples,
    stereoize,
)
from ..core.util import fade_edges


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _n(dur: float, sr: int) -> int:
    return max(0, int(round(dur * sr)))


def _t(n: int, sr: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64) / sr


def _sub_thump(sr: int, dur: float, f_start: float, f_end: float,
               decay: float, gain: float = 1.0, glide: float = 0.06) -> np.ndarray:
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = _t(n, sr)
    p_n = min(n, _n(glide, sr))
    f = np.full(n, max(f_end, 1.0), dtype=np.float64)
    if p_n:
        f[:p_n] = np.geomspace(max(f_start, 1.0), max(f_end, 1.0), p_n)
    y = np.sin(TWO_PI * np.cumsum(f) / sr) * np.exp(-t / max(decay, 1e-3))
    return (y * gain).astype(np.float32)


def _noise_burst(sr: int, dur: float, band: float, q: float, decay: float,
                  color: str = "white", seed: int = 0, gain: float = 1.0,
                  hp: float = 0.0) -> np.ndarray:
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "burst")
    y = noise(n, color, rng, seed)
    if hp > 0:
        y = highpass(y, sr, hp)
    if band > 0:
        y = bandpass(y, sr, band, q)
    t = _t(n, sr)
    y = y * np.exp(-t / max(decay, 1e-4))
    return (y * gain).astype(np.float32)


def _stereo_noise(n: int, sr: int, color: str = "white", seed: int = 0) -> np.ndarray:
    """Two independent noise channels: true stereo width without combing."""
    rng = make_rng(seed, "stereo-noise")
    left = noise(n, color, rng, seed)
    right = noise(n, color, rng, seed + 101)
    return np.stack([left, right], axis=1)


def _pan_sweep(mono: np.ndarray, pan_from: float, pan_to: float) -> np.ndarray:
    n = len(mono)
    p = np.linspace(pan_from, pan_to, n, dtype=np.float64)
    left = np.cos((p + 1.0) * math.pi / 4.0)
    right = np.sin((p + 1.0) * math.pi / 4.0)
    return np.stack([mono * left, mono * right], axis=1)


def _finish(y: np.ndarray, sr: int, peak_target: float = 0.9,
            fades: bool = True, do_normalize: bool = True) -> np.ndarray:
    y = as_stereo(np.asarray(y, dtype=np.float64))
    y = dc_block(y, sr, 20.0)
    if do_normalize:
        # Gently tame isolated ultra-sharp spikes so SFX stay loud & impactful without clipping.
        pk = float(np.max(np.abs(y))) if y.size else 0.0
        rms = float(np.sqrt(np.mean(y * y))) if y.size else 0.0
        if pk > 1e-6 and rms > 1e-6 and (pk / rms) > 6.5:
            y = np.tanh(y / (rms * 4.2)) * (rms * 4.2)
        y = normalize(y, peak_target)
    if fades:
        y = fade_edges(y, sr, 0.003, 0.03)
    return y


def _with_reverb(y: np.ndarray, sr: int, size: str, mix: float, seed: int) -> np.ndarray:
    if mix <= 0:
        return y
    return reverb(y, sr, size=size, mix=mix, seed=seed)


# --------------------------------------------------------------------------------------
# Impacts
# --------------------------------------------------------------------------------------
_MATERIALS = {
    "stone":     dict(base=95, modes=((1.0, 1.0, 0.34), (1.58, 0.55, 0.24), (2.32, 0.4, 0.17), (3.1, 0.22, 0.12)),
                      lp=2000, click=0.5, debris=0.35, color="pink"),
    "concrete":  dict(base=85, modes=((1.0, 1.0, 0.3), (1.7, 0.5, 0.2), (2.9, 0.3, 0.13)),
                      lp=1500, click=0.7, debris=0.4, color="pink"),
    "wood":      dict(base=160, modes=((1.0, 1.0, 0.32), (2.0, 0.5, 0.2), (3.4, 0.3, 0.13)),
                      lp=2400, click=0.4, debris=0.25, color="brown"),
    "metal":     dict(base=220, modes=((1.0, 1.0, 0.6), (2.76, 0.6, 0.4), (5.4, 0.35, 0.26), (8.9, 0.2, 0.17), (13.3, 0.12, 0.11)),
                      lp=7000, click=0.5, debris=0.15, color="white"),
    "glass":     dict(base=700, modes=((1.0, 1.0, 0.5), (2.3, 0.5, 0.3), (4.1, 0.3, 0.2), (6.8, 0.18, 0.12)),
                     lp=12000, click=0.6, debris=0.5, color="white"),
    "ceramic":   dict(base=520, modes=((1.0, 1.0, 0.45), (2.1, 0.5, 0.25), (3.8, 0.25, 0.16)),
                      lp=9000, click=0.6, debris=0.5, color="white"),
    "dirt":      dict(base=75, modes=((1.0, 1.0, 0.25), (1.4, 0.5, 0.18), (2.1, 0.3, 0.12)),
                      lp=700, click=0.3, debris=0.55, color="brown"),
    "flesh":     dict(base=70, modes=((1.0, 1.0, 0.3), (1.6, 0.4, 0.18), (2.4, 0.2, 0.1)),
                      lp=900, click=0.15, debris=0.1, color="pink"),
    "water":     dict(base=110, modes=((1.0, 1.0, 0.3), (1.4, 0.4, 0.2), (2.1, 0.25, 0.12)),
                     lp=1800, click=0.2, debris=0.4, color="white"),
    "ice":       dict(base=900, modes=((1.0, 1.0, 0.4), (2.7, 0.4, 0.25), (5.1, 0.25, 0.16), (9.3, 0.12, 0.1)),
                     lp=14000, click=0.7, debris=0.55, color="white"),
    "rubber":    dict(base=90, modes=((1.0, 1.0, 0.28), (1.8, 0.3, 0.15)),
                      lp=600, click=0.1, debris=0.0, color="brown"),
    "paper":     dict(base=400, modes=((1.0, 1.0, 0.2), (2.2, 0.3, 0.12)),
                      lp=5000, click=0.8, debris=0.5, color="white"),
    "bone":      dict(base=300, modes=((1.0, 1.0, 0.25), (2.4, 0.4, 0.18), (4.7, 0.2, 0.1)),
                      lp=5000, click=0.8, debris=0.45, color="white"),
}


def impact(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 1.1, *,
           material: str = "stone", size: float = 1.0, pitch: float = 1.0,
           brightness: float = 0.5, decay: float = 1.0, debris: float | None = None,
           reverb_mix: float = 0.18, sub: float = 0.9, **_) -> np.ndarray:
    """Layered impact: sub thump + modal body + transient + debris + room tail.

    ``material`` changes the modal ratios and spectral signature, ``size``
    scales pitch/decay and ``brightness`` scales the noise/debris spectrum.
    """
    mat = _MATERIALS.get(material, _MATERIALS["stone"])
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = _t(n, sr)
    size = clamp(size, 0.2, 4.0)
    d = max(0.08, decay * size)
    rng = make_rng(seed, "impact")
    # Sub thump (bigger objects go lower and longer).
    sub_y = _sub_thump(sr, dur, 140 * pitch / max(size, 0.35), 38 * pitch / max(size, 0.35),
                       decay=0.18 * d, gain=sub)
    # Modal body.
    body = modal(mat["base"] * pitch / max(size, 0.4), dur, sr,
                 modes=mat["modes"], decay=d, noise=0.12, seed=seed + 7)
    body = lowpass(body, sr, mat["lp"] * (0.6 + 0.8 * brightness))
    # Click / contact transient.
    click = _noise_burst(sr, 0.012, 2500 + 3500 * brightness, 0.7, 0.003,
                         "white", seed + 11, mat["click"] * 0.6)
    # Debris / particles.
    deb = debris if debris is not None else mat["debris"]
    debris_y = np.zeros(1, dtype=np.float32)
    if deb > 0:
        debris_y = granular(min(0.6, dur * 0.6), sr, density=90 * deb + 15,
                            grain_ms=10, base_freq=1400 * pitch,
                            pitch_spread=0.7, brightness=0.5 + 0.5 * brightness,
                            pan_spread=1.0, seed=seed + 19) * (deb * 0.55)
    # Assemble body mono first, widen, then preserve true stereo debris panning.
    mono = np.zeros(n)
    mono[: len(sub_y)] += sub_y[:n]
    mono[: len(body)] += body[:n] * 0.9
    mono[: len(click)] += click[:n]
    if brightness > 0.5:
        mono = air(mono, sr, (brightness - 0.5) * 3.0)
    out = stereoize(mono, sr, 0.55, seed)
    if len(debris_y):
        d_st = as_stereo(debris_y)[:n]
        out[: len(d_st)] += d_st
    out = drive(out, 1.38, "tube", asym=0.10, oversample=2, sr=sr)
    out = _with_reverb(out, sr, "room" if size < 1.2 else "hall", reverb_mix, seed)
    return _finish(out, sr, 0.95)


# --------------------------------------------------------------------------------------
# Whooshes / risers
# --------------------------------------------------------------------------------------
def whoosh(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 0.75, *,
           f_start: float = 250.0, f_end: float = 3200.0, brightness: float = 0.6,
           q: float = 1.1, air_amount: float = 0.4, ring: float = 0.0,
           tone: float = 0.0, pan_from: float = -1.0, pan_to: float = 1.0,
           reverse: bool = False, **_) -> np.ndarray:
    """Air/blade/fabric whoosh: swept band-passed noise with a stereo pan arc.

    ``ring`` adds a short metallic ring at the end (blade passing an object),
    ``tone`` adds a pitched component for vehicle/energy passes.
    """
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "whoosh")
    t = _t(n, sr)
    u = np.clip(t / max(dur, 1e-3), 0, 1)
    env = np.sin(np.pi * u) ** (0.8 if not reverse else 0.5)
    if reverse:
        env = env[::-1].copy()
    nz = noise(n, "pink", rng, seed)
    body = sweep_filter(nz, sr, f_start, f_end, "bandpass", q, block=192)
    body *= env
    # Air layer.
    air_y = highpass(noise(n, "white", make_rng(seed, "air"), seed + 3), sr, 5000) * env
    body += air_amount * 0.35 * air_y
    # Optional pitched component.
    if tone > 0:
        f = np.geomspace(max(f_start * 0.25, 30), max(f_end * 0.5, 50), n)
        body += tone * 0.35 * np.sin(TWO_PI * np.cumsum(f) / sr) * env
    # Metallic ring at the tail.
    if ring > 0:
        rn = _n(min(0.35, dur * 0.4), sr)
        if rn > 8:
            ring_y = modal(1100 + 900 * brightness, rn / sr, sr,
                           modes=((1.0, 1.0, 0.16), (2.76, 0.6, 0.1), (5.4, 0.3, 0.06)),
                           decay=0.1, noise=0.05, seed=seed + 5)
            start = max(0, n - rn)
            body[start:] += ring * 0.5 * ring_y[: n - start]
    out = _pan_sweep(body, pan_from, pan_to)
    out = _with_reverb(out, sr, "room", 0.12, seed)
    return _finish(out, sr, 0.85)


def riser(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 2.0, *,
           f_start: float = 150.0, f_end: float = 8000.0, curve: float = 1.0,
           tone: float = 0.35, noise_amount: float = 1.0, reverse: bool = False,
           impact_at_end: bool = False, **_) -> np.ndarray:
    """Rising (or falling) noise + tone cluster used before cuts and drops."""
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "riser")
    t = _t(n, sr)
    u = np.clip(t / max(dur, 1e-3), 0, 1)
    env = (u ** curve) if not reverse else ((1 - u) ** curve)
    nz = noise(n, "white", rng, seed)
    body = sweep_filter(nz, sr, f_start, f_end, "bandpass", 0.9)
    body *= env * noise_amount
    if tone > 0:
        f = (np.geomspace(70, 900, n) if not reverse else np.geomspace(900, 70, n))
        tone_y = np.zeros(n)
        for ratio, g in ((1.0, 1.0), (1.5, 0.5), (2.0, 0.35)):
            tone_y += g * np.sin(TWO_PI * np.cumsum(f * ratio) / sr + rng.uniform(0, 6))
        body += tone * 0.4 * tone_y * env
    out = stereoize(body, sr, 0.8, seed)
    out = _with_reverb(out, sr, "hall", 0.18, seed)
    if impact_at_end:
        imp = impact(sr, seed + 31, 0.9, size=0.8, reverb_mix=0.2)
        out = np.pad(out, ((0, max(0, len(imp) - len(out))), (0, 0))) if len(imp) > len(out) else out
        place(out, imp, max(0, len(out) - len(imp)))
    return _finish(out, sr, 0.9)


def down_riser(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 1.6, **kw) -> np.ndarray:
    kw.setdefault("reverse", True)
    kw.setdefault("f_start", 4000)
    kw.setdefault("f_end", 120)
    return riser(sr, seed, dur, **kw)


def reverse_riser(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 1.8, **kw) -> np.ndarray:
    """Reverse cymbal / reverse whoosh: energy grows into the cut."""
    kw.setdefault("reverse", False)
    kw.setdefault("curve", 2.0)
    kw.setdefault("f_start", 300)
    kw.setdefault("f_end", 7000)
    return riser(sr, seed, dur, **kw)


# --------------------------------------------------------------------------------------
# Explosions / booms
# --------------------------------------------------------------------------------------
def explosion(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 2.6, *,
              size: float = 1.0, distance: float = 0.15, tail: float = 0.5,
              debris: float = 0.5, **_) -> np.ndarray:
    """Explosion: sub boom + blast + crack + rumble + debris + long tail."""
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = _t(n, sr)
    rng = make_rng(seed, "explosion")
    size = clamp(size, 0.2, 3.0)
    sub = _sub_thump(sr, dur, 110 / max(size, 0.4), 28 / max(size, 0.4), 0.5 * size, 0.6, 0.09)
    blast = lowpass(noise(n, "pink", rng, seed), sr, 520 * (0.7 + 0.6 * size)) * np.exp(-t / (0.28 * max(size, 0.5)))
    crack = highpass(noise(n, "white", make_rng(seed, "crack"), seed + 1), sr, 2200) * np.exp(-t / 0.045) * 1.0
    air = highpass(noise(n, "white", make_rng(seed, "exp-air"), seed + 3), sr, 3500) * np.exp(-t / 0.06) * 0.3
    rumble = lowpass(noise(n, "brown", make_rng(seed, "rumble"), seed + 2), sr, 130) * np.exp(-t / max(tail, 0.1)) * 0.55
    y = sub * 0.55 + blast * 0.9 + crack * 0.8 + air + rumble
    if debris > 0:
        deb = granular(min(dur, 1.2), sr, density=70 * debris + 10, grain_ms=18,
                       base_freq=700, pitch_spread=0.8, brightness=0.35,
                       seed=seed + 8) * (debris * 0.4)
        y[: len(deb)] += deb.mean(axis=1)[:n]
    if distance > 0:
        y = lowpass(y, sr, 5000 * (1.0 - clamp(distance, 0, 0.9)))
    y = drive(y, 1.55, "tube", asym=0.14, oversample=2, sr=sr)
    out = stereoize(y, sr, 0.72, seed)
    out = _with_reverb(out, sr, "tunnel" if size > 1.2 else "hall", 0.22 + distance * 0.25, seed)
    return _finish(out, sr, 0.95)


# --------------------------------------------------------------------------------------
# Footsteps
# --------------------------------------------------------------------------------------
_SURFACES = {
    "gravel":   dict(band=1800, q=0.7, decay=0.055, low=0.22, grains=True),
    "concrete": dict(band=1300, q=1.0, decay=0.045, low=0.3, ring=False),
    "wood":     dict(band=720, q=2.2, decay=0.09, low=0.5, ring=380),
    "snow":     dict(band=2600, q=0.5, decay=0.11, low=0.08, soft=True),
    "grass":    dict(band=950, q=0.5, decay=0.08, low=0.08, soft=True),
    "sand":     dict(band=1500, q=0.5, decay=0.07, low=0.08),
    "wet":      dict(band=1200, q=0.8, decay=0.12, low=0.2, splash=True),
    "water":    dict(band=800, q=0.6, decay=0.18, low=0.15, splash=True),
    "metal":    dict(band=2200, q=3.0, decay=0.18, low=0.4, ring=1200),
    "leaves":   dict(band=3000, q=0.4, decay=0.09, low=0.05, grains=True),
    "mud":      dict(band=520, q=0.7, decay=0.13, low=0.3, squelch=True),
    "carpet":   dict(band=420, q=0.5, decay=0.05, low=0.1, soft=True),
    "tile":     dict(band=1600, q=1.4, decay=0.06, low=0.2, ring=900),
}


def footstep(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 0.42, *,
             surface: str = "gravel", weight: float = 1.0, heel: bool = True,
             variation: float = 1.0, **_) -> np.ndarray:
    """Two-transient footstep (heel + toe) with surface-specific filtering."""
    spec = _SURFACES.get(surface, _SURFACES["concrete"])
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "footstep")
    mono = np.zeros(n)
    times = [0.0, 0.085 + rng.uniform(-0.01, 0.01)] if heel else [0.0]
    gains = [1.0, 0.65]
    for i, at in enumerate(times):
        start = _n(at, sr)
        ln = min(n - start, _n(0.16, sr))
        if ln <= 2:
            continue
        burst = _noise_burst(sr, ln / sr, spec["band"] * (1 + 0.15 * rng.normal()),
                             spec["q"], spec["decay"] * weight, "pink", seed + i * 7,
                             gains[i] * 0.8)
        mono[start:start + ln] += burst[: ln]
        th = _sub_thump(sr, ln / sr, 85 * weight, 45 * weight, 0.04 * weight, spec["low"] * 0.7)
        mono[start:start + len(th)] += th[: n - start]
        if spec.get("ring"):
            rn = min(n - start, _n(0.3, sr))
            if rn > 8:
                ring_y = modal(spec["ring"] * (1 + rng.normal(0, 0.01)), rn / sr, sr,
                               modes=((1.0, 1.0, 0.12), (2.76, 0.5, 0.08)),
                               decay=0.08, noise=0.0, seed=seed + i)
                mono[start:start + rn] += ring_y[:rn] * 0.25
    if spec.get("grains"):
        gr = granular(min(0.25, dur * 0.6), sr, density=140, grain_ms=8,
                      base_freq=2600, pitch_spread=0.8, brightness=0.6,
                      seed=seed + 21) * (0.18 * weight)
        mono[: len(gr)] += gr.mean(axis=1)[:n]
    if spec.get("splash"):
        sp = granular(min(0.3, dur * 0.7), sr, density=100, grain_ms=12,
                      base_freq=900, pitch_spread=1.0, brightness=0.5,
                      seed=seed + 22) * 0.22
        mono[: len(sp)] += sp.mean(axis=1)[:n]
    if spec.get("soft"):
        mono = lowpass(mono, sr, 3200)
    out = stereoize(mono, sr, 0.35, seed)
    return _finish(out, sr, 0.85)


# --------------------------------------------------------------------------------------
# UI / chimes
# --------------------------------------------------------------------------------------
def ui_tone(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 0.14, *,
            notes=(880.0,), spacing: float = 0.06, decay: float = 0.055,
            wave: str = "sine", click: float = 0.2, harmonics: float = 0.25,
            verb: float = 0.08, **_) -> np.ndarray:
    """Short UI tones: click, beep, confirm, error, notification."""
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "ui")
    y = np.zeros(n)
    for i, f in enumerate(notes):
        start = _n(i * spacing, sr)
        ln = min(n - start, _n(min(0.35, dur), sr))
        if ln <= 2:
            break
        env = np.exp(-np.arange(ln) / max(decay * sr, 1)) * (1 - np.exp(-np.arange(ln) / 8.0))
        if wave == "square":
            tone = square(f, ln, sr, rng.uniform(0, 1))
        elif wave == "triangle":
            tone = triangle(f, ln, sr, rng.uniform(0, 1))
        elif wave == "saw":
            tone = saw(f, ln, sr, rng.uniform(0, 1))
        else:
            tone = sine(f, ln, sr, rng.uniform(0, 1))
        tone = tone + harmonics * sine(f * 2, ln, sr) * 0.5
        y[start:start + ln] += tone * env
    if click > 0:
        c = _noise_burst(sr, 0.004, 3200, 1.0, 0.0015, "white", seed + 3, click * 0.5)
        ln_c = min(len(c), n)
        y[:ln_c] += c[:ln_c]
    out = stereoize(y, sr, 0.2, seed)
    out = _with_reverb(out, sr, "room", verb, seed)
    return _finish(out, sr, 0.6)


def chime(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 1.6, *,
          notes=(1046.5, 1318.5, 1568.0), spacing: float = 0.07,
          decay: float = 0.6, shimmer: float = 0.25, verb: float = 0.25, **_) -> np.ndarray:
    """Bell/FM chime arpeggio for logos, notifications and magical reveals."""
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    y = np.zeros(n)
    for i, f in enumerate(notes):
        start = _n(i * spacing, sr)
        note_len = min(dur - i * spacing, 1.2)
        if note_len <= 0:
            break
        b = fm(f, note_len, sr, ratios=(1.0, 2.01, 3.9), indices=(1.2, 0.5, 0.22),
               index_decays=(0.5, 0.25, 0.15), amp_env=(0.002, 0.3, 0.25, 0.4),
               stereo=False, seed=seed + i)
        place(y, b * (0.8 ** i), start)
    if shimmer > 0:
        sh = granular(dur, sr, density=26, grain_ms=22, base_freq=3200,
                      pitch_spread=0.7, brightness=0.9, seed=seed + 5) * shimmer * 0.35
        y[: len(sh)] += sh.mean(axis=1)[:n]
    out = stereoize(y, sr, 0.7, seed)
    out = _with_reverb(out, sr, "plate", verb, seed)
    return _finish(out, sr, 0.8)


# --------------------------------------------------------------------------------------
# Weapons
# --------------------------------------------------------------------------------------
def gunshot(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 1.4, *,
            size: float = 1.0, distance: float = 0.0, tail: float = 0.3,
            mechanical: float = 0.15, **_) -> np.ndarray:
    """Gunshot: muzzle crack + blast + sub + action + room tail."""
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = _t(n, sr)
    rng = make_rng(seed, "gun")
    size = clamp(size, 0.5, 2.5)
    crack = highpass(noise(n, "white", rng, seed), sr, 1800) * np.exp(-t / (0.012 * size))
    blast = lowpass(noise(n, "pink", make_rng(seed, "blast"), seed + 1), sr, 1800 * size) * np.exp(-t / (0.06 * size))
    sub = _sub_thump(sr, dur, 130 / size, 42 / size, 0.14 * size, 0.55, 0.05)
    high_tail = highpass(noise(n, "white", make_rng(seed, "gun-tail"), seed + 2), sr, 3500) * np.exp(-t / 0.09) * 0.22
    y = crack * 1.05 + blast * 0.85 + sub * 0.65 + high_tail
    if mechanical > 0:
        for i in range(3):
            c = _noise_burst(sr, 0.008, 2600 + 400 * i, 1.2, 0.002, "white",
                             seed + 10 + i, mechanical * 0.5)
            start = _n(0.012 + i * 0.028, sr)
            place(y, c, start)
    if size > 1.6:
        boom = _sub_thump(sr, 0.7, 90, 30, 0.25, 0.6, 0.07)
        y[: len(boom)] += boom[:n]
    if distance > 0:
        y = lowpass(y, sr, 4500 * (1 - clamp(distance, 0, 0.9)))
    out = stereoize(y, sr, 0.5, seed)
    out = _with_reverb(out, sr, "tunnel" if distance > 0.4 else "room", tail, seed)
    return _finish(out, sr, 0.95)


def melee(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 0.6, *,
          kind: str = "sword_swing", **_) -> np.ndarray:
    """Sword swings/clashes, bow shots, punches, knife hits, shield blocks."""
    if kind in ("sword_swing", "blade_swing"):
        return whoosh(sr, seed, dur, f_start=700, f_end=4200, q=0.9,
                     air_amount=0.35, ring=0.35, brightness=0.8)
    if kind in ("sword_clash", "blade_clash"):
        n = _n(dur, sr)
        metal = modal(420, dur, sr,
                      modes=((1.0, 1.0, 0.18), (2.76, 0.7, 0.13), (5.4, 0.4, 0.09),
                             (8.9, 0.25, 0.06), (13.3, 0.12, 0.04)),
                      decay=0.16, noise=0.25, seed=seed)
        nz = _noise_burst(sr, 0.15, 3200, 0.7, 0.02, "white", seed + 1, 0.7)
        mono = metal[:n] if len(metal) >= n else np.pad(metal, (0, n - len(metal)))
        mono[: len(nz)] += nz[:n]
        out = stereoize(mono, sr, 0.7, seed)
        out = _with_reverb(out, sr, "chamber", 0.3, seed)
        return _finish(out, sr, 0.9)
    if kind == "bow":
        twang = karplus(180, dur, sr, decay=0.5, brightness=0.7, seed=seed)
        w = whoosh(sr, seed + 1, dur, f_start=500, f_end=2000, air_amount=0.2)
        y = twang[:len(w)] if len(twang) >= len(w) else np.pad(twang, (0, len(w) - len(twang)))
        out = stereoize(y + 0.35 * w.mean(axis=1), sr, 0.5, seed)
        return _finish(out, sr, 0.8)
    if kind in ("punch", "kick_body", "flesh_hit"):
        return impact(sr, seed, dur, material="flesh", size=0.8, pitch=0.9, decay=0.7)
    if kind in ("knife_stab", "stab"):
        imp = impact(sr, seed, dur, material="flesh", size=0.7, pitch=1.1, decay=0.5)
        nz = _noise_burst(sr, 0.08, 1800, 1.0, 0.02, "pink", seed + 4, 0.3)
        place(imp, nz, 0, 0.5)
        return _finish(imp, sr, 0.9)
    if kind in ("shield_block", "block"):
        n = _n(dur, sr)
        ring = modal(700, dur, sr, modes=((1.0, 1.0, 0.2), (2.76, 0.6, 0.12)),
                     decay=0.15, noise=0.1, seed=seed)
        imp = impact(sr, seed + 2, dur, material="metal", size=0.6, decay=0.5)
        y = ring[:n] * 0.6 + (imp[:n].mean(axis=1) if imp.ndim == 2 else imp[:n]) * 0.7
        out = stereoize(y, sr, 0.6, seed)
        return _finish(_with_reverb(out, sr, "chamber", 0.2, seed), sr, 0.85)
    return impact(sr, seed, dur, material="stone", size=0.8)


# --------------------------------------------------------------------------------------
# Energy / sci-fi
# --------------------------------------------------------------------------------------
def energy(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 0.8, *,
           kind: str = "laser", **_) -> np.ndarray:
    """Lasers, plasma, teleport, magic, force fields, shields."""
    if kind in ("laser", "blaster", "laser_small"):
        n = _n(dur, sr)
        f = np.geomspace(2100, 320, n)
        y = np.sin(TWO_PI * np.cumsum(f) / sr)
        y += 0.3 * np.sin(TWO_PI * np.cumsum(f * 2.01) / sr)
        env = np.exp(-np.arange(n) / max(0.05 * sr, 1))
        y = drive(y * env, 1.6, "tanh")
        nz = _noise_burst(sr, dur, 4200, 0.8, 0.015, "white", seed + 1, 0.15)
        y[: len(nz)] += nz[:n]
        out = stereoize(y, sr, 0.4, seed)
        return _finish(_with_reverb(out, sr, "room", 0.15, seed), sr, 0.8)
    if kind in ("plasma", "plasma_bolt"):
        n = _n(dur, sr)
        f = 300 + 1400 * np.sin(np.linspace(0, math.pi, n)) ** 2
        y = np.sin(TWO_PI * np.cumsum(f) / sr + 2.0 * np.sin(TWO_PI * np.cumsum(f * 1.5) / sr))
        env = np.exp(-np.arange(n) / max(0.12 * sr, 1))
        y = drive(y * env, 1.2, "tanh")
        nz = _noise_burst(sr, dur, 2600, 0.6, 0.06, "pink", seed + 2, 0.25)
        y[: len(nz)] += nz[:n]
        out = stereoize(y, sr, 0.7, seed)
        return _finish(_with_reverb(out, sr, "hall", 0.2, seed), sr, 0.85)
    if kind in ("teleport", "warp"):
        rev = reverse_riser(sr, seed + 1, dur * 0.8, f_start=400, f_end=7000, tone=0.5)
        sh = granular(dur, sr, density=45, grain_ms=25, base_freq=1800,
                      pitch_spread=0.8, brightness=0.9, seed=seed + 3) * 0.3
        y = rev[: len(sh)] + sh[: len(rev)] * 0.8
        out = stereoize(y, sr, 0.9, seed)
        out = _with_reverb(out, sr, "hall", 0.3, seed)
        return _finish(out, sr, 0.85)
    if kind in ("magic", "magic_cast", "spell"):
        n = _n(dur, sr)
        t = _t(n, sr)
        f = np.geomspace(300, 2400, n)
        tone = np.sin(TWO_PI * np.cumsum(f) / sr) * np.exp(-t / 0.25)
        sh = granular(dur, sr, density=55, grain_ms=20, base_freq=2600,
                      pitch_spread=0.9, brightness=1.0, seed=seed + 4) * 0.35
        y = tone * 0.5
        y[: len(sh)] += sh.mean(axis=1)[:n]
        out = stereoize(y, sr, 0.9, seed)
        return _finish(_with_reverb(out, sr, "plate", 0.25, seed), sr, 0.8)
    if kind in ("force_field", "shield_up", "shield_down"):
        n = _n(dur, sr)
        t = _t(n, sr)
        hum = np.sin(TWO_PI * 55 * t) * 0.3 + 0.2 * np.sin(TWO_PI * 110 * t)
        nz = _noise_burst(sr, dur, 1600, 1.4, dur * 0.5, "pink", seed + 5, 0.4)
        pulse = 0.6 + 0.4 * np.sin(TWO_PI * 7 * t)
        y = hum * pulse + nz[:n] * 0.5
        out = stereoize(y, sr, 0.9, seed)
        return _finish(_with_reverb(out, sr, "hall", 0.25, seed), sr, 0.8)
    if kind in ("lightning", "electric_bolt"):
        n = _n(dur, sr)
        y = np.zeros(n)
        rng = make_rng(seed, "lightning")
        for i in range(8):
            start = int(rng.uniform(0, dur * 0.7) * sr)
            ln = min(n - start, _n(0.03, sr))
            if ln <= 0:
                continue
            c = highpass(rng.standard_normal(ln), sr, 2500) * np.exp(-np.arange(ln) / (ln / 4))
            place(y, c, start, rng.uniform(0.3, 0.8))
        sub = _sub_thump(sr, dur, 70, 30, 0.25, 0.6)
        y[: len(sub)] += sub[:n]
        out = stereoize(y, sr, 0.8, seed)
        return _finish(_with_reverb(out, sr, "hall", 0.3, seed), sr, 0.9)
    return energy(sr, seed, dur, kind="laser")


# --------------------------------------------------------------------------------------
# Vehicles
# --------------------------------------------------------------------------------------
def vehicle(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 2.0, *,
            kind: str = "car_pass", **_) -> np.ndarray:
    """Vehicle passes, engines, jets, trains, helicopters, screeches."""
    if kind in ("car_pass", "car_by"):
        n = _n(dur, sr)
        rng = make_rng(seed, "car")
        t = _t(n, sr)
        f = np.concatenate([np.geomspace(240, 620, n // 2), np.geomspace(620, 220, n - n // 2)])
        nz = sweep_filter(noise(n, "pink", rng, seed), sr, 300, 1800, "bandpass", 0.8)
        env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 0.7
        y = nz * env + 0.25 * np.sin(TWO_PI * np.cumsum(f) / sr) * env
        out = _pan_sweep(y, -0.9, 0.9)
        return _finish(out, sr, 0.85)
    if kind in ("engine_loop", "engine"):
        n = _n(dur, sr)
        t = _t(n, sr)
        rpm = 38 + 5 * np.sin(TWO_PI * 0.35 * t)
        y = np.zeros(n)
        for h, g in ((1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)):
            y += g * saw(rpm * h, n, sr, h * 0.13)
        y += 0.15 * lowpass(noise(n, "pink", make_rng(seed, "eng"), seed), sr, 800)
        y *= 0.6 + 0.15 * np.sin(TWO_PI * 3.2 * t)
        out = stereoize(y, sr, 0.4, seed)
        return _finish(out, sr, 0.8)
    if kind in ("jet_flyby", "jet"):
        n = _n(dur, sr)
        t = _t(n, sr)
        rng = make_rng(seed, "jet")
        nz = sweep_filter(noise(n, "white", rng, seed), sr, 300, 2200, "bandpass", 0.6)
        env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 0.5
        rumble = lowpass(noise(n, "brown", make_rng(seed, "jet-low"), seed + 1), sr, 90) * env
        out = _pan_sweep(nz * env + 0.6 * rumble, -0.8, 0.8)
        return _finish(_with_reverb(out, sr, "hall", 0.15, seed), sr, 0.9)
    if kind in ("spaceship", "ship_hum"):
        n = _n(dur, sr)
        t = _t(n, sr)
        y = np.zeros(n)
        for h, g in ((1, 1.0), (1.5, 0.4), (2.0, 0.25), (3.0, 0.15)):
            y += g * np.sin(TWO_PI * 48 * h * t + 0.1 * np.sin(TWO_PI * 0.2 * t))
        y += 0.15 * lowpass(noise(n, "brown", make_rng(seed, "ship"), seed), sr, 500)
        out = stereoize(y, sr, 0.8, seed)
        return _finish(out, sr, 0.8)
    if kind in ("motorcycle", "motorbike"):
        n = _n(dur, sr)
        rpm = np.geomspace(45, 120, n)
        y = saw(rpm, n, sr) * 0.5 + saw(rpm * 2.02, n, sr, 0.2) * 0.25
        y += 0.2 * noise(n, "pink", make_rng(seed, "moto"), seed)
        y *= 0.7 + 0.3 * np.sin(TWO_PI * 4 * _t(n, sr))
        out = stereoize(y, sr, 0.4, seed)
        return _finish(out, sr, 0.8)
    if kind == "train":
        n = _n(dur, sr)
        t = _t(n, sr)
        rumble = lowpass(noise(n, "brown", make_rng(seed, "train"), seed), sr, 110) * 0.5
        horn = 0.15 * (np.sin(TWO_PI * 311 * t) + np.sin(TWO_PI * 466 * t))
        horn *= adsr(n, sr, 0.05, 0.2, 0.7, 0.4)
        out = stereoize(rumble + horn, sr, 0.5, seed)
        return _finish(out, sr, 0.8)
    if kind in ("helicopter", "heli"):
        n = _n(dur, sr)
        t = _t(n, sr)
        nz = lowpass(noise(n, "pink", make_rng(seed, "heli"), seed), sr, 700)
        chop = (0.55 + 0.45 * square(12, n, sr)) ** 2
        thump = _sub_thump(sr, dur, 65, 45, 0.05, 0.5)
        y = nz * chop * 0.6 + thump[:n] * 0.5
        out = stereoize(y, sr, 0.5, seed)
        return _finish(out, sr, 0.85)
    if kind in ("tire_screech", "screech"):
        n = _n(dur, sr)
        t = _t(n, sr)
        f = 900 + 300 * np.sin(TWO_PI * 6 * t) + 200 * np.sin(TWO_PI * 0.7 * t)
        y = np.sin(TWO_PI * np.cumsum(f) / sr) * 0.4
        y += bandpass(noise(n, "white", make_rng(seed, "screech"), seed), sr, 1600, 1.5) * 0.5
        y *= adsr(n, sr, 0.01, 0.1, 0.8, 0.2)
        out = stereoize(y, sr, 0.5, seed)
        return _finish(out, sr, 0.85)
    if kind in ("bicycle", "bike"):
        n = _n(dur, sr)
        y = np.zeros(n)
        rng = make_rng(seed, "bike")
        for i in range(10):
            c = _noise_burst(sr, 0.01, 2800, 1.0, 0.002, "white", seed + i, 0.2)
            place(y, c, _n(rng.uniform(0, dur * 0.9), sr))
        chain = _noise_burst(sr, dur, 3600, 2.0, dur * 0.3, "white", seed + 30, 0.08)
        y[: len(chain)] += chain[:n]
        out = stereoize(y, sr, 0.4, seed)
        return _finish(out, sr, 0.8)
    if kind == "hover":
        n = _n(dur, sr)
        t = _t(n, sr)
        nz = bandpass(noise(n, "pink", make_rng(seed, "hover"), seed), sr, 400, 1.0)
        y = nz * (0.6 + 0.4 * np.sin(TWO_PI * 18 * t)) * adsr(n, sr, 0.05, 0.2, 0.8, 0.3)
        out = stereoize(y, sr, 0.7, seed)
        return _finish(out, sr, 0.8)
    return vehicle(sr, seed, dur, kind="car_pass")


# --------------------------------------------------------------------------------------
# Creatures
# --------------------------------------------------------------------------------------
def creature(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 1.2, *,
             kind: str = "roar", **_) -> np.ndarray:
    """Roars, chirps, barks, meows, howls, insects, monsters and more."""
    rng = make_rng(seed, "creature")
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = _t(n, sr)
    if kind in ("roar", "monster", "dinosaur", "alien_roar"):
        base = 55 if kind != "dinosaur" else 42
        f = base * (1.0 + 0.25 * np.sin(TWO_PI * 0.8 * t))
        form = formant_voice(f, dur, sr, vowel="ah", breath=0.18, vibrato=25,
                             amp_env=(0.08, 0.4, 0.65, 0.4), seed=seed)
        growl = 0.5 + 0.5 * square(24, n, sr)
        form = form * (0.6 + 0.4 * growl)
        nz = bandpass(noise(n, "pink", rng, seed), sr, 500, 0.7) * 0.3
        y = form * 0.8 + nz[:n]
        y = drive(y, 1.4, "tanh")
        out = stereoize(y, sr, 0.8, seed)
        return _finish(_with_reverb(out, sr, "cathedral", 0.3, seed), sr, 0.9)
    if kind in ("growl", "monster_growl"):
        form = formant_voice(48, dur, sr, vowel="o", breath=0.25, vibrato=18,
                             amp_env=(0.15, 0.5, 0.7, 0.5), seed=seed)
        y = form * (0.5 + 0.5 * square(18, n, sr))
        y += 0.2 * lowpass(noise(n, "brown", rng, seed), sr, 300)
        out = stereoize(drive(y, 1.2, "tanh"), sr, 0.7, seed)
        return _finish(out, sr, 0.85)
    if kind in ("bird_chirp", "bird", "chirp"):
        y = np.zeros(n)
        for i in range(rng.integers(2, 5)):
            start = _n(rng.uniform(0, dur * 0.7), sr)
            ln = min(n - start, _n(rng.uniform(0.04, 0.12), sr))
            if ln <= 2:
                continue
            f0 = rng.uniform(2200, 3600)
            f1 = f0 * rng.uniform(1.2, 2.0)
            f = np.geomspace(f0, f1, ln) * (1 + 0.1 * np.sin(np.linspace(0, 20, ln)))
            chirp = np.sin(TWO_PI * np.cumsum(f) / sr) * np.exp(-np.arange(ln) / (ln * 0.7))
            place(y, chirp * rng.uniform(0.4, 0.8), start)
        out = stereoize(y, sr, 0.7, seed)
        return _finish(_with_reverb(out, sr, "hall", 0.15, seed), sr, 0.7)
    if kind in ("insect", "cricket", "bug"):
        y = np.zeros(n)
        rate = 40 if kind == "insect" else 18
        for i in range(int(dur * rate)):
            start = _n(i / rate, sr)
            ln = min(n - start, _n(0.008, sr))
            if ln <= 1:
                break
            f = 4200 if kind == "insect" else 3400
            tone = np.sin(TWO_PI * f * np.arange(ln) / sr) * np.exp(-np.arange(ln) / (ln * 0.3))
            place(y, tone * 0.25, start)
        out = stereoize(y, sr, 0.6, seed)
        return _finish(out, sr, 0.6)
    if kind in ("dog_bark", "bark"):
        y = np.zeros(n)
        for i in range(2):
            start = _n(i * 0.14, sr)
            ln = min(n - start, _n(0.12, sr))
            if ln <= 0:
                break
            burst = formant_voice(180, ln / sr, sr, vowel="a", breath=0.35,
                                  amp_env=(0.005, 0.05, 0.3, 0.08), seed=seed + i)
            nz = highpass(rng.standard_normal(ln), sr, 900) * np.exp(-np.arange(ln) / (ln * 0.4))
            place(y, burst[:ln] * 0.6 + 0.2 * nz, start)
        out = stereoize(drive(y, 1.2, "tanh"), sr, 0.6, seed)
        return _finish(out, sr, 0.8)
    if kind in ("cat_meow", "meow"):
        f = 520 * (1 + 0.35 * np.sin(np.pi * np.clip(t / dur, 0, 1)))
        form = formant_voice(f, dur, sr, vowel="i", breath=0.12, vibrato=20,
                            amp_env=(0.04, 0.25, 0.5, 0.35), seed=seed)
        out = stereoize(form, sr, 0.5, seed)
        return _finish(out, sr, 0.7)
    if kind in ("wolf_howl", "howl"):
        f = 280 + 180 * np.sin(np.pi * np.clip(t / dur, 0, 1)) - 60 * np.clip(t / dur - 0.7, 0, 0.3)
        form = formant_voice(f, dur, sr, vowel="u", breath=0.2, vibrato=8,
                            amp_env=(0.15, 0.5, 0.7, 0.6), seed=seed)
        out = stereoize(form, sr, 0.9, seed)
        return _finish(_with_reverb(out, sr, "cathedral", 0.4, seed), sr, 0.7)
    if kind in ("snake_hiss", "hiss"):
        y = highpass(noise(n, "white", rng, seed), sr, 3000) * adsr(n, sr, 0.02, 0.2, 0.7, 0.3)
        y *= 0.5 + 0.5 * lfo(n, sr, 22, "sine", seed=seed)
        out = stereoize(y, sr, 0.8, seed)
        return _finish(out, sr, 0.55)
    if kind in ("screech", "creature_screech"):
        f = 1400 * (1 + 0.4 * np.sin(TWO_PI * 9 * t))
        y = np.sin(TWO_PI * np.cumsum(f) / sr) * adsr(n, sr, 0.005, 0.1, 0.6, 0.2)
        y += 0.3 * highpass(noise(n, "white", rng, seed), sr, 4000) * np.exp(-t / (dur * 0.4))
        out = stereoize(drive(y, 1.3, "tanh"), sr, 0.7, seed)
        return _finish(out, sr, 0.75)
    if kind in ("zombie", "groan"):
        f = 90 + 20 * np.sin(TWO_PI * 0.4 * t)
        form = formant_voice(f, dur, sr, vowel="o", breath=0.4, vibrato=10,
                             amp_env=(0.1, 0.4, 0.6, 0.5), seed=seed)
        y = form * (0.7 + 0.3 * lfo(n, sr, 5, "sine", seed=seed))
        out = stereoize(y, sr, 0.5, seed)
        return _finish(out, sr, 0.7)
    if kind in ("bubble", "bubbles"):
        y = np.zeros(n)
        for i in range(int(dur * 20)):
            start = _n(rng.uniform(0, dur * 0.95), sr)
            ln = min(n - start, _n(rng.uniform(0.02, 0.06), sr))
            if ln <= 2:
                continue
            f = rng.uniform(500, 1400) * np.geomspace(1.4, 0.8, ln)
            tone = np.sin(TWO_PI * np.cumsum(f) / sr) * np.sin(np.linspace(0, math.pi, ln))
            place(y, tone * 0.3, start)
        out = stereoize(y, sr, 0.6, seed)
        return _finish(out, sr, 0.55)
    if kind in ("owl", "hoot"):
        y = np.zeros(n)
        for i in range(2):
            start = _n(i * 0.35, sr)
            ln = min(n - start, _n(0.25, sr))
            if ln <= 2:
                break
            f = 340 - 30 * np.arange(ln) / ln
            tone = sine(f, ln, sr) * adsr(ln, sr, 0.02, 0.1, 0.7, 0.15)
            place(y, tone * 0.4, start)
        out = stereoize(y, sr, 0.5, seed)
        return _finish(out, sr, 0.6)
    if kind in ("whale", "whale_call"):
        f = 90 + 70 * np.sin(np.pi * np.clip(t / dur, 0, 1))
        y = np.sin(TWO_PI * np.cumsum(f) / sr) * adsr(n, sr, 0.1, 0.4, 0.6, 0.5)
        out = stereoize(y, sr, 1.0, seed)
        return _finish(_with_reverb(out, sr, "cathedral", 0.4, seed), sr, 0.7)
    if kind in ("bee", "buzz"):
        f = 180 + 25 * np.sin(TWO_PI * 8 * t)
        y = saw(f, n, sr) * 0.4 + saw(f * 1.01, n, sr, 0.2) * 0.2
        y *= 0.7 + 0.3 * lfo(n, sr, 12, "sine", seed=seed)
        out = stereoize(y, sr, 0.6, seed)
        return _finish(out, sr, 0.5)
    if kind in ("mosquito", "whine"):
        f = 620 + 60 * np.sin(TWO_PI * 0.6 * t)
        y = np.sin(TWO_PI * np.cumsum(f) / sr) * 0.35
        y *= 0.6 + 0.4 * np.sin(TWO_PI * 3 * t)
        out = stereoize(y, sr, 0.7, seed)
        return _finish(out, sr, 0.35)
    if kind in ("frog", "croak"):
        y = np.zeros(n)
        for i in range(4):
            start = _n(i * 0.16, sr)
            ln = min(n - start, _n(0.09, sr))
            if ln <= 2:
                break
            f = 120 * (1 + 0.3 * np.sin(np.linspace(0, 30, ln)))
            tone = saw(f, ln, sr) * 0.4 + 0.2 * square(f * 0.5, ln, sr)
            tone *= adsr(ln, sr, 0.005, 0.03, 0.6, 0.05)
            place(y, tone * 0.4, start)
        out = stereoize(y, sr, 0.4, seed)
        return _finish(out, sr, 0.55)
    if kind in ("pig", "grunt"):
        y = formant_voice(85, dur, sr, vowel="o", breath=0.3, vibrato=15,
                          amp_env=(0.03, 0.15, 0.5, 0.25), seed=seed)
        y *= 0.6 + 0.4 * lfo(n, sr, 9, "sine", seed=seed)
        out = stereoize(y, sr, 0.4, seed)
        return _finish(out, sr, 0.6)
    if kind in ("horse_neigh", "neigh"):
        f = 300 * (1 + 0.25 * np.sin(TWO_PI * 5 * t))
        form = formant_voice(f, dur, sr, vowel="e", breath=0.25, vibrato=30,
                             amp_env=(0.05, 0.3, 0.5, 0.4), seed=seed)
        y = form * (0.6 + 0.4 * lfo(n, sr, 14, "sine", seed=seed))
        out = stereoize(y, sr, 0.6, seed)
        return _finish(out, sr, 0.65)
    if kind in ("cow_moo", "moo"):
        f = 160 * (1 + 0.15 * np.sin(np.pi * np.clip(t / dur, 0, 1)))
        form = formant_voice(f, dur, sr, vowel="oo", breath=0.15, vibrato=10,
                             amp_env=(0.1, 0.5, 0.7, 0.5), seed=seed)
        out = stereoize(form, sr, 0.5, seed)
        return _finish(out, sr, 0.65)
    if kind in ("sheep_baa", "baa"):
        f = 350 * (1 + 0.08 * np.sin(TWO_PI * 6 * t))
        form = formant_voice(f, dur, sr, vowel="a", breath=0.25, vibrato=20,
                             amp_env=(0.05, 0.3, 0.6, 0.35), seed=seed)
        out = stereoize(form, sr, 0.5, seed)
        return _finish(out, sr, 0.6)
    if kind in ("chicken_cluck", "cluck"):
        y = np.zeros(n)
        for i in range(3):
            start = _n(i * 0.1, sr)
            ln = min(n - start, _n(0.06, sr))
            if ln <= 2:
                break
            f = 900 * np.geomspace(1.2, 0.7, ln)
            tone = np.sin(TWO_PI * np.cumsum(f) / sr) * np.exp(-np.arange(ln) / (ln * 0.4))
            place(y, tone * 0.4, start)
        out = stereoize(y, sr, 0.4, seed)
        return _finish(out, sr, 0.55)
    if kind in ("rooster", "crow"):
        y = np.zeros(n)
        for i, f in enumerate((700, 900, 1200, 800)):
            start = _n(i * 0.12, sr)
            ln = min(n - start, _n(0.18, sr))
            if ln <= 2:
                break
            tone = saw(f, ln, sr) * 0.25 + 0.2 * square(f * 0.5, ln, sr)
            tone *= adsr(ln, sr, 0.01, 0.05, 0.6, 0.08)
            place(y, tone * 0.4, start)
        out = stereoize(y, sr, 0.5, seed)
        return _finish(out, sr, 0.65)
    return creature(sr, seed, dur, kind="roar")


# --------------------------------------------------------------------------------------
# Ambiences / beds
# --------------------------------------------------------------------------------------
def ambience(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 8.0, *,
             kind: str = "wind", intensity: float = 1.0, **_) -> np.ndarray:
    """Long, loopable ambience beds: wind, rain, fire, forests, crowds, rooms.

    These are generated at the requested duration and fade in/out. For a
    seamless loop, render with ``loop=True`` or use the export crossfade.
    """
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = _t(n, sr)
    rng = make_rng(seed, "ambience-" + kind)
    intensity = clamp(intensity, 0.1, 2.0)
    if kind in ("wind", "desert_wind"):
        nz = _stereo_noise(n, sr, "pink", seed)
        base = lowpass(nz, sr, 650 + 200 * intensity, 0.5)
        gust = 0.55 + 0.45 * lfo(n, sr, 0.09, "sine", seed=seed)
        gust *= 0.8 + 0.2 * lfo(n, sr, 0.37, "sine", seed=seed + 2)
        y = base * gust[:, None]
        y = lowpass(y, sr, 1800)
    elif kind in ("rain", "rain_light", "rain_tent"):
        nz = _stereo_noise(n, sr, "white", seed)
        y = highpass(lowpass(nz, sr, 7500), sr, 450)
        y *= (0.7 + 0.3 * lfo(n, sr, 0.2, "sine", seed=seed))[:, None]
        drops = granular(dur, sr, density=45, grain_ms=9, base_freq=2600,
                         pitch_spread=0.8, brightness=0.9, seed=seed + 4) * 0.25
        y += drops
        if kind == "rain_tent":
            y = lowpass(y, sr, 2500) + 0.3 * lowpass(_stereo_noise(n, sr, "brown", seed + 1), sr, 120)
    elif kind in ("fire", "fireplace", "campfire"):
        nz = _stereo_noise(n, sr, "pink", seed)
        y = lowpass(nz, sr, 1400) * (0.8 + 0.2 * lfo(n, sr, 1.7, "random", seed=seed))[:, None]
        crackle = np.zeros((n, 2))
        for i in range(int(dur * 14)):
            start = _n(rng.uniform(0, dur * 0.98), sr)
            ln = min(n - start, _n(rng.uniform(0.005, 0.03), sr))
            if ln <= 1:
                continue
            c = highpass(rng.standard_normal((ln, 2)), sr, 1800) * np.exp(-np.arange(ln) / (ln * 0.3))[:, None]
            crackle[start:start + ln] += c * rng.uniform(0.1, 0.4)
        y += crackle * 0.5
    elif kind in ("forest", "forest_day", "jungle"):
        nz = _stereo_noise(n, sr, "pink", seed)
        y = lowpass(nz, sr, 900) * 0.35 * (0.6 + 0.4 * lfo(n, sr, 0.12, "sine", seed=seed))[:, None]
        for i in range(int(dur * (4 if kind == "jungle" else 2))):
            start = _n(rng.uniform(0, dur * 0.95), sr)
            ln = min(n - start, _n(rng.uniform(0.06, 0.18), sr))
            if ln <= 2:
                continue
            f0 = rng.uniform(2200, 3800)
            f = np.geomspace(f0, f0 * rng.uniform(1.2, 1.9), ln)
            chirp = np.sin(TWO_PI * np.cumsum(f) / sr) * np.exp(-np.arange(ln) / (ln * 0.6))
            panpos = rng.uniform(-0.8, 0.8)
            place(y, pan(chirp * rng.uniform(0.05, 0.16), panpos), start)
        if kind == "jungle":
            y += 0.08 * highpass(_stereo_noise(n, sr, "white", seed + 3), sr, 4000) * (
                0.5 + 0.5 * lfo(n, sr, 11, "square", seed=seed + 4))[:, None]
    elif kind in ("crowd", "crowd_walla", "party"):
        y = bandpass(_stereo_noise(n, sr, "pink", seed), sr, 700, 0.5) * 0.25
        for i in range(14):
            start = _n(rng.uniform(0, dur * 0.85), sr)
            ln = min(n - start, _n(rng.uniform(0.2, 0.6), sr))
            if ln <= 2:
                continue
            f = rng.uniform(90, 180)
            mumble = formant_voice(f, ln / sr, sr, vowel=rng.choice(list("aeiou")),
                                   breath=0.15, vibrato=8,
                                   amp_env=(0.05, 0.2, 0.6, 0.3), seed=seed + i)
            place(y, pan(mumble * rng.uniform(0.05, 0.14), rng.uniform(-0.9, 0.9)), start)
        y *= (0.8 + 0.2 * lfo(n, sr, 0.2, "sine", seed=seed))[:, None]
        if kind == "party":
            y += 0.08 * lowpass(_stereo_noise(n, sr, "white", seed + 7), sr, 2000) * (
                0.6 + 0.4 * lfo(n, sr, 2.0, "sine", seed=seed + 8))[:, None]
    elif kind in ("ocean", "waves", "beach"):
        nz = _stereo_noise(n, sr, "brown", seed)
        y = lowpass(nz, sr, 900)
        wave = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(TWO_PI * 0.09 * t + 0.5 * np.sin(TWO_PI * 0.03 * t)))
        y *= wave[:, None]
        y += 0.12 * bandpass(_stereo_noise(n, sr, "white", seed + 2), sr, 1800, 0.6) * wave[:, None]
    elif kind in ("cave", "cavern"):
        y = 0.12 * lowpass(_stereo_noise(n, sr, "brown", seed), sr, 300)
        for i in range(int(dur * 3)):
            start = _n(rng.uniform(0, dur * 0.95), sr)
            ln = min(n - start, _n(0.25, sr))
            if ln <= 2:
                continue
            f = rng.uniform(900, 1600) * np.geomspace(1.2, 0.8, ln)
            drip = np.sin(TWO_PI * np.cumsum(f) / sr) * np.exp(-np.arange(ln) / (0.05 * sr))
            y[start:start + ln, 0] += drip * rng.uniform(0.1, 0.3)
            y[start:start + ln, 1] += np.roll(drip, int(0.008 * sr))[:ln] * rng.uniform(0.05, 0.15)
        y = _with_reverb(y, sr, "cathedral", 0.35, seed)
    elif kind in ("city", "street", "traffic"):
        y = bandpass(_stereo_noise(n, sr, "brown", seed), sr, 300, 0.5) * 0.5
        y += 0.12 * bandpass(_stereo_noise(n, sr, "pink", seed + 1), sr, 1200, 0.5)
        for i in range(int(dur * 2)):
            start = _n(rng.uniform(0, dur * 0.8), sr)
            ln = min(n - start, _n(0.4, sr))
            if ln <= 2:
                continue
            horn = saw(rng.uniform(280, 420), ln, sr) * 0.15 + saw(rng.uniform(280, 420), ln, sr) * 0.1
            horn *= adsr(ln, sr, 0.01, 0.05, 0.7, 0.1)
            place(y, pan(horn, rng.uniform(-0.8, 0.8)), start)
    elif kind in ("space", "space_drone", "void"):
        y = np.zeros((n, 2))
        for h, g in ((1, 0.5), (1.5, 0.25), (2.0, 0.2), (3.0, 0.12)):
            y += g * np.sin(TWO_PI * 42 * h * t[:, None] + 0.2 * np.sin(TWO_PI * 0.07 * t[:, None]))
        y += 0.15 * lowpass(_stereo_noise(n, sr, "brown", seed), sr, 400)
    elif kind in ("machine_room", "engine_room", "factory"):
        y = 0.2 * lowpass(_stereo_noise(n, sr, "brown", seed), sr, 500)
        for h in (1, 2, 3):
            y += 0.08 * saw(55 * h, n, sr)[:, None]
        y *= 0.8 + 0.2 * lfo(n, sr, 2.5, "sine", seed=seed)[:, None]
    elif kind in ("waterfall", "river", "stream"):
        y = lowpass(_stereo_noise(n, sr, "white", seed), sr, 3500) * 0.5
        y *= (0.8 + 0.2 * lfo(n, sr, 0.3, "sine", seed=seed))[:, None]
        if kind != "waterfall":
            y = bandpass(y, sr, 1400, 0.4)
            for i in range(int(dur * 12)):
                start = _n(rng.uniform(0, dur * 0.97), sr)
                ln = min(n - start, _n(0.05, sr))
                if ln <= 2:
                    continue
                f = rng.uniform(500, 1200) * np.geomspace(1.3, 0.8, ln)
                blip = np.sin(TWO_PI * np.cumsum(f) / sr) * np.sin(np.linspace(0, math.pi, ln))
                place(y, pan(blip * 0.08, rng.uniform(-0.7, 0.7)), start)
    elif kind in ("swamp", "marsh"):
        y = lowpass(_stereo_noise(n, sr, "pink", seed), sr, 800) * 0.2
        for i in range(int(dur * 5)):
            start = _n(rng.uniform(0, dur * 0.95), sr)
            ln = min(n - start, _n(0.12, sr))
            if ln <= 2:
                continue
            f = 110 * (1 + 0.3 * np.sin(np.linspace(0, 30, ln)))
            croak = saw(f, ln, sr) * adsr(ln, sr, 0.005, 0.03, 0.6, 0.05)
            place(y, pan(croak * 0.12, rng.uniform(-0.8, 0.8)), start)
    elif kind in ("haunted", "horror_drone", "eerie"):
        y = 0.25 * lowpass(_stereo_noise(n, sr, "brown", seed), sr, 250)
        y += 0.12 * np.sin(TWO_PI * 55 * t[:, None]) * (0.6 + 0.4 * np.sin(TWO_PI * 0.1 * t[:, None]))
        for i in range(int(dur * 2)):
            start = _n(rng.uniform(0, dur * 0.9), sr)
            ln = min(n - start, _n(0.6, sr))
            if ln <= 2:
                continue
            f = rng.uniform(220, 480)
            whisper = bandpass(rng.standard_normal((ln, 2)), sr, 1400 + f, 1.8)
            whisper += 0.35 * np.sin(TWO_PI * f * np.arange(ln) / sr)[:, None] * 0.2
            whisper *= (adsr(ln, sr, 0.1, 0.2, 0.5, 0.3) * 0.06)[:, None]
            place(y, whisper, start)
    elif kind in ("battle", "war_zone"):
        y = lowpass(_stereo_noise(n, sr, "brown", seed), sr, 400) * 0.3
        for i in range(int(dur * 1.5)):
            start = _n(rng.uniform(0, dur * 0.9), sr)
            ln = min(n - start, _n(1.0, sr))
            if ln <= 2:
                continue
            boom = explosion(sr, seed + i, ln / sr, size=0.7, distance=0.5, debris=0.2)
            place(y, boom * rng.uniform(0.1, 0.3), start)
    elif kind in ("room_tone", "office", "quiet_room"):
        y = 0.06 * lowpass(_stereo_noise(n, sr, "pink", seed), sr, 1200)
        y += 0.02 * lowpass(_stereo_noise(n, sr, "brown", seed + 1), sr, 200)
    elif kind in ("storm", "thunderstorm"):
        y = lowpass(_stereo_noise(n, sr, "pink", seed), sr, 1200) * 0.5
        y *= (0.7 + 0.3 * lfo(n, sr, 0.15, "sine", seed=seed))[:, None]
        y += 0.3 * highpass(_stereo_noise(n, sr, "white", seed + 2), sr, 900)
        for i in range(max(1, int(dur * 0.4))):
            start = _n(rng.uniform(0, dur * 0.7), sr)
            ln = min(n - start, _n(1.5, sr))
            if ln <= 2:
                continue
            thunder = lowpass(rng.standard_normal((ln, 2)), sr, 180) * np.exp(-np.arange(ln) / (ln * 0.25))[:, None]
            place(y, thunder * 0.5, start)
    elif kind == "vinyl":
        y = vinyl_crackle(n, sr, dust=0.65, hiss=0.08, seed=seed)
    elif kind == "lofi_room":
        y = 0.08 * lowpass(_stereo_noise(n, sr, "pink", seed), sr, 850)
        y += vinyl_crackle(n, sr, dust=0.55, hiss=0.07, seed=seed + 3) * 0.75
        rain_soft = bandpass(_stereo_noise(n, sr, "pink", seed + 7), sr, 1500, 0.4) * 0.12
        y += rain_soft
    elif kind == "cyberpunk_rain":
        y = 0.32 * bandpass(_stereo_noise(n, sr, "pink", seed), sr, 2200, 0.45)
        y += 0.16 * highpass(_stereo_noise(n, sr, "white", seed + 2), sr, 5000)
        drone = supersaw(55.0, n, sr, voices=3, detune_cents=14.0, stereo=True, seed=seed + 5)
        drone = lowpass(drone, sr, 240.0, 0.9) * 0.22
        y += drone
        y = _with_reverb(y, sr, "tunnel", 0.22, seed)
    elif kind == "coffee_shop":
        y = bandpass(_stereo_noise(n, sr, "pink", seed), sr, 650, 0.45) * 0.22
        for i in range(max(4, int(dur * 2.2))):
            start = _n(rng.uniform(0, dur * 0.85), sr)
            ln = min(n - start, _n(rng.uniform(0.18, 0.55), sr))
            if ln <= 4:
                continue
            mumble = formant_voice(rng.uniform(95, 220), ln / sr, sr,
                                   vowel=rng.choice(list("aeou")), breath=0.22,
                                   amp_env=(0.04, 0.15, 0.5, 0.25), seed=seed + i)
            place(y, pan(mumble * rng.uniform(0.05, 0.12), rng.uniform(-0.8, 0.8)), start)
        for i in range(max(1, int(dur * 0.7))):
            start = _n(rng.uniform(0, dur * 0.92), sr)
            clink = modal(rng.uniform(1800, 3200), 0.18, sr, modes=((1.0, 1.0, 0.08), (2.7, 0.4, 0.04)),
                          decay=0.06, noise=0.05, seed=seed + 90 + i)
            place(y, pan(clink * 0.09, rng.uniform(-0.7, 0.7)), start)
    elif kind == "night_crickets":
        y = 0.04 * lowpass(_stereo_noise(n, sr, "brown", seed), sr, 420)
        for c_idx in range(4):
            cf = rng.uniform(3700, 4800)
            c_pan = rng.uniform(-0.85, 0.85)
            pulse_rate = rng.uniform(12.0, 18.0)
            burst_env = (0.5 + 0.5 * np.sin(TWO_PI * (0.8 + c_idx * 0.17) * t + c_idx)) ** 3
            chirp = np.sin(TWO_PI * cf * t) * (0.5 + 0.5 * np.sin(TWO_PI * pulse_rate * t)) ** 2 * burst_env
            y += pan(chirp * 0.08, c_pan)
    else:
        y = 0.2 * lowpass(_stereo_noise(n, sr, "pink", seed), sr, 1200)
    y = np.asarray(y) * intensity
    y = _finish(y, sr, 0.75, fades=True)
    return y


# --------------------------------------------------------------------------------------
# Textures / foley surfaces
# --------------------------------------------------------------------------------------
def texture(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 0.9, *,
            kind: str = "gravel", intensity: float = 1.0, **_) -> np.ndarray:
    """Surface textures: gravel, snow, grass, splashes, glass, paper, metal..."""
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = make_rng(seed, "texture")
    if kind in ("gravel", "gravel_walk", "rocks"):
        y = granular(dur, sr, density=160, grain_ms=9, base_freq=1800,
                     pitch_spread=1.0, brightness=0.5, seed=seed) * 0.6
        y = bandpass(y, sr, 1400, 0.7)
    elif kind in ("snow_crunch", "snow"):
        y = granular(dur, sr, density=90, grain_ms=18, base_freq=900,
                     pitch_spread=0.6, brightness=0.35, seed=seed) * 0.5
        y = lowpass(y, sr, 2500)
    elif kind in ("grass", "leaves"):
        y = granular(dur, sr, density=120, grain_ms=14, base_freq=2400,
                     pitch_spread=1.1, brightness=0.5, seed=seed) * 0.35
        y = highpass(y, sr, 600)
    elif kind in ("water_splash", "splash"):
        y = _noise_burst(sr, dur, 1200, 0.6, 0.12, "white", seed, 0.7)
        y += granular(dur, sr, density=90, grain_ms=12, base_freq=800,
                      pitch_spread=1.2, brightness=0.5, seed=seed + 1).mean(axis=1) * 0.3
    elif kind in ("glass_shatter", "shatter"):
        y = as_stereo(modal(1800, dur, sr, modes=((1.0, 1.0, 0.25), (2.3, 0.5, 0.2), (4.1, 0.35, 0.15)),
                  decay=0.2, noise=0.3, seed=seed)) * 0.5
        y += granular(dur, sr, density=180, grain_ms=8, base_freq=4200,
                      pitch_spread=0.9, brightness=1.0, seed=seed + 1) * 0.4
        y = _with_reverb(stereoize(y, sr, 0.8, seed), sr, "chamber", 0.25, seed)
    elif kind in ("paper", "paper_crinkle", "page_turn"):
        y = np.zeros(n)
        for i in range(int(dur * 25)):
            start = _n(rng.uniform(0, dur * 0.95), sr)
            ln = min(n - start, _n(0.02, sr))
            if ln <= 1:
                continue
            c = highpass(rng.standard_normal(ln), sr, 2500) * np.exp(-np.arange(ln) / (ln * 0.3))
            place(y, c * rng.uniform(0.1, 0.35), start)
        y = stereoize(y, sr, 0.5, seed)
    elif kind in ("fabric", "cloth", "cloth_rustle"):
        y = bandpass(_noise_burst(sr, dur, 900, 0.5, 0.1, "pink", seed, 0.6), sr, 900, 0.5)
        y *= 0.6 + 0.4 * lfo(n, sr, 7, "random", seed=seed)
        y = stereoize(y, sr, 0.7, seed)
    elif kind in ("metal_scrape", "scrape"):
        y = bandpass(noise(n, "white", rng, seed), sr, 2600, 3.0) * adsr(n, sr, 0.05, 0.1, 0.7, 0.2)
        y += 0.2 * modal(1400, dur, sr, modes=((1.0, 1, 0.15), (2.76, 0.5, 0.1)),
                         decay=0.12, noise=0.05, seed=seed + 1)
        y = stereoize(y, sr, 0.5, seed)
    elif kind in ("wood_break", "branch_break"):
        crack = _noise_burst(sr, 0.05, 2200, 1.0, 0.01, "white", seed, 0.8)
        body = modal(220, dur, sr, modes=((1.0, 1, 0.2), (2.0, 0.5, 0.12), (3.4, 0.3, 0.08)),
                     decay=0.15, noise=0.2, seed=seed + 1) * 0.6
        y = body.copy()
        ln_c = min(len(crack), n)
        y[:ln_c] += crack[:ln_c]
        y = stereoize(y, sr, 0.5, seed)
    elif kind in ("rock_slide", "landslide"):
        y = granular(dur, sr, density=80, grain_ms=25, base_freq=500,
                     pitch_spread=0.8, brightness=0.25, seed=seed) * 0.5
        y = lowpass(y, sr, 700)
        y += (0.2 * lowpass(noise(n, "brown", rng, seed), sr, 300) * np.exp(-np.arange(n) / (n * 0.4)))[:, None]
    elif kind in ("sand", "sand_walk"):
        y = granular(dur, sr, density=140, grain_ms=12, base_freq=2800,
                     pitch_spread=0.7, brightness=0.45, seed=seed) * 0.35
        y = highpass(y, sr, 1200)
    elif kind in ("mud", "squelch"):
        y = _noise_burst(sr, dur, 500, 0.8, 0.1, "brown", seed, 0.7)
        y += 0.2 * np.sin(TWO_PI * np.cumsum(np.geomspace(180, 60, n)) / sr) * np.exp(-np.arange(n) / 0.08)
        y = stereoize(y, sr, 0.3, seed)
    elif kind in ("ice_crack", "ice"):
        y = granular(dur, sr, density=100, grain_ms=10, base_freq=3800,
                     pitch_spread=0.8, brightness=1.0, seed=seed) * 0.4
        y += as_stereo(modal(2400, dur, sr, modes=((1.0, 1, 0.1), (3.1, 0.4, 0.06)),
                   decay=0.08, noise=0.1, seed=seed + 1)) * 0.25
        y = stereoize(y, sr, 0.8, seed)
    elif kind in ("bone_break", "snap"):
        y = _noise_burst(sr, 0.08, 1800, 1.0, 0.02, "white", seed, 0.8)
        y = np.pad(y, (0, n - len(y))) if len(y) < n else y[:n]
        y += modal(500, dur, sr, modes=((1.0, 1, 0.15), (2.4, 0.4, 0.08)),
                   decay=0.1, noise=0.15, seed=seed + 2)[:n] * 0.4
        y = stereoize(y, sr, 0.4, seed)
    elif kind in ("sizzle", "fry"):
        y = highpass(noise(n, "white", rng, seed), sr, 3500) * 0.3
        y *= 0.6 + 0.4 * lfo(n, sr, 15, "random", seed=seed)
    elif kind in ("sparks", "embers"):
        y = granular(dur, sr, density=200, grain_ms=6, base_freq=3200,
                     pitch_spread=1.2, brightness=1.0, seed=seed) * 0.35
    elif kind in ("smoke", "steam", "mist"):
        y = highpass(_noise_burst(sr, dur, 1800, 0.4, 0.15, "pink", seed, 0.4), sr, 800)
        y = stereoize(y, sr, 0.9, seed)
    elif kind in ("magic_shimmer", "shimmer", "sparkle"):
        y = granular(dur, sr, density=70, grain_ms=25, base_freq=3000,
                     pitch_spread=0.9, brightness=1.0, seed=seed) * 0.5
        y += 0.2 * as_stereo(bell(2200, dur, sr, seed=seed + 1))
        y = _with_reverb(stereoize(y, sr, 0.9, seed), sr, "plate", 0.3, seed)
    else:
        y = granular(dur, sr, density=100, grain_ms=12, base_freq=1500,
                     pitch_spread=0.8, brightness=0.5, seed=seed) * 0.4
    y = np.asarray(y) * clamp(intensity, 0.1, 2.0)
    return _finish(y, sr, 0.8)


# --------------------------------------------------------------------------------------
# Stingers / musical FX
# --------------------------------------------------------------------------------------
def stinger(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 2.5, *,
            kind: str = "braam", **_) -> np.ndarray:
    """Cinematic stingers: braams, hits, logo chimes, sub drops, tape stops."""
    if kind in ("braam", "brass_hit", "trailer_braam"):
        n = _n(dur, sr)
        t = _t(n, sr)
        y = np.zeros((n, 2), dtype=np.float64)
        # Lip-buzz overshoot gives massive real brass-horn growl instead of static saw buzz.
        lip = 2.0 ** ((26.0 * np.exp(-t / 0.042)) / 1200.0)
        for f, g, det in ((36.7, 0.55, 16.0), (73.4, 0.85, 22.0), (110.0, 0.62, 18.0), (146.8, 0.45, 14.0), (220.0, 0.25, 12.0)):
            y += g * supersaw(f * lip, n, sr, voices=5, detune_cents=det, stereo=True, seed=seed + int(f))
        sub = _sub_thump(sr, dur, 92.0, 36.0, dur * 0.42, 0.52, 0.08)
        y += sub[:, None]
        env = adsr(n, sr, 0.065, 0.30, 0.78, min(1.3, dur * 0.55))
        y = sweep_filter(y, sr, 480.0, 6800.0, "lowpass", 1.18, block=160)
        y = highpass(y, sr, 34.0, 0.707)
        y = peaking(y, sr, 260.0, -2.2, 1.0)
        y = peaking(y, sr, 1180.0, 3.0, 1.1)
        y = peaking(y, sr, 2550.0, 3.4, 1.1)
        y = high_shelf(y, sr, 5200.0, 2.4, 0.7)
        y = drive(y * env[:, None], 1.45, "tube", asym=0.10, oversample=2, sr=sr)
        y += 0.10 * bandpass(_stereo_noise(n, sr, "pink", seed + 17), sr, 1800.0, 0.7) * env[:, None]
        out = mono_below(y, sr, 125.0)
        out = _with_reverb(out, sr, "cathedral", 0.34, seed)
        return _finish(out, sr, 0.95)
    if kind in ("sting", "horror_sting", "dissonant_sting"):
        n = _n(dur, sr)
        t = _t(n, sr)
        y = np.zeros((n, 2), dtype=np.float64)
        for i, f in enumerate((220.0, 233.1, 311.1, 466.1, 622.3)):
            glide = f * (1.0 + 0.018 * np.sin(TWO_PI * 5.2 * t + i) + 0.03 * (t / max(dur, 1e-3)))
            y += 0.26 * supersaw(glide.mean(), n, sr, voices=3, detune_cents=15.0, stereo=True, seed=seed + i)
        bow = bandpass(_stereo_noise(n, sr, "white", seed + 29), sr, 3200.0, 1.3) * 0.14
        env = adsr(n, sr, 0.008, 0.22, 0.4, min(1.2, dur * 0.68))
        out = sweep_filter((y + bow) * env[:, None], sr, 600.0, 7200.0, "lowpass", 1.1, block=192)
        out = drive(out, 1.35, "tanh", oversample=2, sr=sr)
        return _finish(_with_reverb(out, sr, "hall", 0.42, seed), sr, 0.92)
    if kind in ("logo", "logo_chime", "ident"):
        return chime(sr, seed, dur, notes=(523.25, 659.25, 783.99, 1046.5),
                     spacing=0.09, decay=0.7, shimmer=0.32, verb=0.32)
    if kind in ("sub_drop", "drop"):
        n = _n(dur, sr)
        t = _t(n, sr)
        f = np.geomspace(150.0, 26.0, n)
        ph = TWO_PI * np.cumsum(f) / sr
        env = np.exp(-t / max(0.36 * dur, 0.08))
        # Add warm harmonics + punch click + subtle air drop so phone speakers feel it!
        y = (np.sin(ph) + 0.34 * np.sin(ph * 2.0) + 0.16 * np.sin(ph * 3.0)) * env
        click = _noise_burst(sr, 0.025, 2200, 0.7, 0.008, "white", seed, 0.68)
        air_whoosh = sweep_filter(noise(n, "pink", make_rng(seed, "sd-air"), seed + 9), sr, 4200.0, 320.0, "bandpass", 1.2) * env * 0.32
        ln_c = min(len(click), n)
        y[:ln_c] += click[:ln_c]
        y = y + air_whoosh
        y = drive(y, 1.45, "tube", asym=0.10, oversample=2, sr=sr)
        out = stereo_imager(stereoize(y, sr, 0.42, seed), sr, width=1.15, bass_mono_hz=120.0)
        return _finish(out, sr, 0.95)
    if kind in ("boom", "hit_boom", "deep_boom"):
        return impact(sr, seed, dur, material="stone", size=1.8, pitch=0.7,
                      decay=1.4, reverb_mix=0.3)
    if kind in ("reverse_cymbal", "reverse_swell"):
        n = _n(dur, sr)
        c = cymbal(sr, dur * 0.9, brightness=0.75, seed=seed)
        c = c[::-1]
        c = c[:n] if len(c) >= n else np.pad(c, (0, n - len(c)))
        env = (np.linspace(0, 1, n) ** 2.2)
        y = c * env
        return _finish(stereoize(y, sr, 0.9, seed), sr, 0.85)
    if kind in ("orchestral_hit", "timpani_hit"):
        timp = modal(85, dur, sr, modes=((1.0, 1, 0.4), (1.5, 0.5, 0.25), (2.0, 0.3, 0.15)),
                     decay=0.5, noise=0.15, seed=seed) * 0.8
        braam = stinger(sr, seed + 1, dur * 0.8, kind="braam") * 0.55
        timp = as_stereo(timp)
        y = timp[:len(braam)] if len(timp) >= len(braam) else np.pad(timp, ((0, len(braam) - len(timp)), (0, 0)))
        return _finish(y + braam, sr, 0.92)
    if kind in ("trailer_hit", "epic_hit"):
        b = stinger(sr, seed, dur, kind="braam") * 0.8
        imp = impact(sr, seed + 1, dur * 0.8, size=1.4, reverb_mix=0.3) * 0.65
        y = b[:len(imp)] if len(b) >= len(imp) else np.pad(b, ((0, len(imp) - len(b)), (0, 0)))
        return _finish(y + imp, sr, 0.95)
    if kind in ("transition", "whoosh_hit"):
        w = whoosh(sr, seed, dur * 0.6, f_start=400, f_end=6500, air_amount=0.65)
        imp = impact(sr, seed + 1, dur * 0.55, size=0.95, reverb_mix=0.22)
        y = np.zeros((max(len(w), len(imp) + int(len(w) * 0.5)), 2))
        place(y, w, 0)
        place(y, imp, max(0, len(w) - len(imp) // 2))
        return _finish(y, sr, 0.92)
    if kind in ("tape_stop", "tape_slow"):
        n = _n(dur, sr)
        src = supersaw(220.0, n, sr, voices=5, detune_cents=16.0, stereo=True, seed=seed) * 0.5
        src += supersaw(329.63, n, sr, voices=3, detune_cents=12.0, stereo=True, seed=seed + 3) * 0.35
        src += supersaw(440.0, n, sr, voices=3, detune_cents=14.0, stereo=True, seed=seed + 7) * 0.25
        src = lowpass(src, sr, 4800.0, 0.8)
        y = tape_stop_fx(src, sr, start_frac=0.08, curve=1.8)
        return _finish(tape(y, sr, 1.15, wow=True), sr, 0.88)
    if kind in ("glitch", "digital_glitch"):
        n = _n(dur, sr)
        rng = make_rng(seed, "glitch")
        y = np.zeros((n, 2), dtype=np.float64)
        for i in range(max(6, int(dur * 26))):
            start = _n(rng.uniform(0, max(dur - 0.02, 0.01)), sr)
            ln = min(n - start, _n(rng.uniform(0.008, 0.045), sr))
            if ln <= 4:
                continue
            mode = int(rng.integers(0, 3))
            if mode == 0:
                seg = square(rng.uniform(180, 3200), ln, sr)
                seg = bitcrush(seg, bits=5.0, downsample=int(rng.integers(4, 14)))
            elif mode == 1:
                f = np.geomspace(rng.uniform(600, 4200), rng.uniform(120, 900), ln)
                seg = np.sin(TWO_PI * np.cumsum(f) / sr + 2.5 * np.sin(TWO_PI * np.cumsum(f * 1.4) / sr))
            else:
                seg = bitcrush(rng.standard_normal(ln), bits=4.0, downsample=int(rng.integers(6, 18)))
            place(y, pan(seg * rng.uniform(0.2, 0.75), rng.uniform(-0.95, 0.95)), start)
        y = stutter_fx(y, sr, bpm=150.0, division=0.125, repeats=4, start_frac=float(rng.uniform(0.2, 0.6)))
        return _finish(highpass(y, sr, 180.0), sr, 0.85)
    if kind in ("tension", "tension_drone"):
        n = _n(dur, sr)
        y = supersaw(55.0, n, sr, voices=3, detune_cents=22.0, stereo=True, seed=seed) * 0.42
        y += 0.25 * np.sin(TWO_PI * 58.3 * _t(n, sr))[:, None]
        y += 0.16 * _stereo_noise(n, sr, "brown", seed + 9)
        y = lowpass(y, sr, 650.0, 0.8) * adsr(n, sr, 0.2, 0.5, 0.72, min(1.5, dur * 0.5))[:, None]
        return _finish(y, sr, 0.84)
    return stinger(sr, seed, dur, kind="braam")


# --------------------------------------------------------------------------------------
# Foley / everyday objects
# --------------------------------------------------------------------------------------
def foley(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 0.8, *,
          kind: str = "door_open", **_) -> np.ndarray:
    """Doors, locks, keys, paper, camera, water, chains, zippers, balloons..."""
    rng = make_rng(seed, "foley")
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = _t(n, sr)
    if kind in ("door_open", "door_creak"):
        f = 160 + 90 * np.sin(np.linspace(0, 7, n)) + 40 * np.sin(np.linspace(0, 23, n))
        creak = saw(f, n, sr) * 0.25
        creak *= adsr(n, sr, 0.03, 0.2, 0.6, min(0.3, dur * 0.4))
        creak = bandpass(creak, sr, 900, 2.0)
        latch = _noise_burst(sr, 0.03, 2400, 1.5, 0.006, "white", seed, 0.5)
        place(creak, latch, int(0.72 * dur * sr))
        y = creak
    elif kind in ("door_close", "door_slam"):
        imp = impact(sr, seed, dur, material="wood", size=0.9, decay=0.6)
        latch = _noise_burst(sr, 0.015, 3000, 2.0, 0.004, "white", seed + 1, 0.4)
        place(imp, latch, int(0.03 * sr))
        y = imp
    elif kind in ("lock", "unlock", "door_lock"):
        y = np.zeros(n)
        for i in range(3):
            c = _noise_burst(sr, 0.01, 2800, 2.0, 0.003, "white", seed + i, 0.5)
            place(y, c, int((0.01 + i * 0.06) * sr))
        y += 0.1 * modal(1800, dur, sr, modes=((1, 1, 0.08), (2.4, 0.4, 0.04)),
                         decay=0.06, noise=0.1, seed=seed)[:n]
    elif kind in ("knock", "door_knock"):
        y = np.zeros(n)
        for i in range(3):
            th = _sub_thump(sr, 0.12, 160, 80, 0.05, 0.6, 0.01)
            place(y, th, int((i * 0.13 + 0.01) * sr))
        y += 0.2 * noise(n, "pink", make_rng(seed, "knock"), seed)[:n] * np.exp(-t / 0.05)
    elif kind in ("drawer", "drawer_open"):
        scrape = bandpass(noise(n, "pink", rng, seed), sr, 1200, 1.0) * adsr(n, sr, 0.05, 0.1, 0.5, 0.1)
        thud = impact(sr, seed + 1, dur * 0.5, material="wood", size=0.6, decay=0.4)
        y = as_stereo(scrape[:n] * 0.4)
        place(y, thud, int(0.6 * dur * sr), 0.5)
    elif kind in ("window_break", "glass_break"):
        return texture(sr, seed, dur, kind="glass_shatter", intensity=1.0)
    elif kind in ("paper", "page_turn"):
        return texture(sr, seed, dur, kind="paper", intensity=0.8)
    elif kind in ("keys", "key_jingle"):
        y = np.zeros(n)
        for i in range(6):
            start = _n(rng.uniform(0, dur * 0.8), sr)
            ln = min(n - start, _n(0.12, sr))
            if ln <= 2:
                continue
            f = rng.uniform(1800, 4200)
            k = modal(f, ln / sr, sr, modes=((1, 1, 0.06), (2.76, 0.4, 0.03)),
                      decay=0.05, noise=0.05, seed=seed + i)
            place(y, k * rng.uniform(0.15, 0.35), start)
        y = stereoize(y, sr, 0.7, seed)
        y = _with_reverb(y, sr, "room", 0.15, seed)
    elif kind in ("coin", "coin_drop"):
        y = modal(2400, dur, sr, modes=((1, 1, 0.1), (1.5, 0.4, 0.06)),
                  decay=0.08, noise=0.05, seed=seed)[:n] * 0.5
        nz = _noise_burst(sr, 0.02, 4000, 2.0, 0.003, "white", seed + 1, 0.2)
        ln_c = min(len(nz), n)
        y[:ln_c] += nz[:ln_c]
        y = stereoize(y, sr, 0.3, seed)
    elif kind in ("glass_clink", "clink"):
        y = modal(1200, dur, sr, modes=((1, 1, 0.15), (2.76, 0.5, 0.09)),
                  decay=0.1, noise=0.08, seed=seed)[:n] * 0.6
        y = stereoize(y, sr, 0.2, seed)
    elif kind in ("camera", "camera_shutter"):
        y = np.zeros(n)
        for i, at in enumerate((0.0, 0.06, 0.14)):
            c = _noise_burst(sr, 0.012, 3000 + i * 500, 1.5, 0.004, "white", seed + i, 0.6)
            place(y, c, int(at * sr))
        y += 0.15 * modal(900, dur, sr, modes=((1, 1, 0.05),), decay=0.04,
                          noise=0.05, seed=seed + 8)[:n]
        y = stereoize(y, sr, 0.3, seed)
    elif kind in ("water_pour", "pour"):
        y = bandpass(noise(n, "white", rng, seed), sr, 1400, 0.6) * adsr(n, sr, 0.08, 0.3, 0.8, 0.25)
        for i in range(int(dur * 25)):
            start = _n(rng.uniform(0, dur * 0.95), sr)
            ln = min(n - start, _n(0.04, sr))
            if ln <= 1:
                continue
            f = rng.uniform(500, 1300) * np.geomspace(1.3, 0.8, ln)
            b = np.sin(TWO_PI * np.cumsum(f) / sr) * np.sin(np.linspace(0, math.pi, ln))
            place(y, b * 0.12, start)
        y = stereoize(y, sr, 0.4, seed)
    elif kind in ("chain", "chains"):
        y = np.zeros(n)
        for i in range(18):
            start = _n(rng.uniform(0, dur * 0.95), sr)
            ln = min(n - start, _n(0.08, sr))
            if ln <= 2:
                continue
            f = rng.uniform(900, 3200)
            c = modal(f, ln / sr, sr, modes=((1, 1, 0.05), (2.76, 0.4, 0.03)),
                      decay=0.04, noise=0.02, seed=seed + i)
            place(y, c * rng.uniform(0.1, 0.3), start)
        y = stereoize(y, sr, 0.9, seed)
    elif kind in ("switch", "toggle"):
        y = _noise_burst(sr, 0.008, 2600, 2.0, 0.003, "white", seed, 0.6)
        y = np.pad(y, (0, max(0, n - len(y))))[:n]
        y += 0.2 * modal(1400, dur, sr, modes=((1, 1, 0.03),), decay=0.02,
                         noise=0.02, seed=seed)[:n]
        y = stereoize(y, sr, 0.2, seed)
    elif kind in ("zipper", "zip"):
        y = np.zeros(n)
        steps = int(dur * 80)
        for i in range(steps):
            start = int(i / 80 * sr)
            if start >= n:
                break
            ln = min(n - start, _n(0.006, sr))
            c = highpass(rng.standard_normal(ln), sr, 2500) * np.exp(-np.arange(ln) / (ln * 0.3))
            y[start:start + ln] += c * 0.25
        y = stereoize(y, sr, 0.3, seed)
    elif kind in ("balloon_pop", "pop"):
        y = _noise_burst(sr, 0.06, 1200, 0.5, 0.006, "white", seed, 0.9)
        y = np.pad(y, (0, n - len(y))) if len(y) < n else y[:n]
        y += 0.25 * modal(300, dur, sr, modes=((1, 1, 0.08),), decay=0.05,
                          noise=0.05, seed=seed)[:n]
        y = stereoize(y, sr, 0.4, seed)
    elif kind in ("whistle", "referee_whistle"):
        f = 1800 + 300 * np.sin(TWO_PI * 4 * t)
        y = np.sin(TWO_PI * np.cumsum(f) / sr) * adsr(n, sr, 0.02, 0.1, 0.8, 0.1)
        y += 0.15 * highpass(noise(n, "white", rng, seed), sr, 3000) * np.exp(-t / 0.1)
        y = stereoize(y, sr, 0.3, seed)
    elif kind in ("heartbeat", "heart"):
        y = np.zeros(n)
        for i in range(2):
            start = int(i * 0.18 * sr)
            ln = min(n - start, _n(0.16, sr))
            if ln <= 2:
                break
            th = _sub_thump(sr, ln / sr, 70, 45, 0.05, 0.7)
            y[start:start + ln] += th[:ln]
        y = lowpass(y, sr, 250)
        y = stereoize(y, sr, 0.2, seed)
    elif kind in ("breath", "sigh"):
        y = bandpass(noise(n, "pink", rng, seed), sr, 1000, 0.6)
        y *= adsr(n, sr, 0.08, 0.25, 0.6, min(0.4, dur * 0.5))
        y = stereoize(y, sr, 0.4, seed)
    elif kind in ("clock_tick", "tick"):
        y = np.zeros(n)
        for i in range(int(dur * 4)):
            start = int(i * 0.25 * sr)
            ln = min(n - start, _n(0.01, sr))
            if ln <= 1:
                break
            c = highpass(rng.standard_normal(ln), sr, 3000) * np.exp(-np.arange(ln) / (ln * 0.2))
            y[start:start + ln] += c * 0.4
        y = stereoize(y, sr, 0.2, seed)
    elif kind in ("phone_vibrate", "vibrate"):
        y = 0.4 * square(28, n, sr) * (0.6 + 0.4 * square(3, n, sr))
        y = lowpass(y, sr, 600)
        y = stereoize(y, sr, 0.3, seed)
    elif kind in ("match_light", "match"):
        y = _noise_burst(sr, 0.12, 2200, 0.8, 0.03, "white", seed, 0.6)
        y = np.pad(y, (0, n - len(y))) if len(y) < n else y[:n]
        y += 0.15 * lowpass(noise(n, "pink", rng, seed), sr, 1200)[:n] * np.exp(-t / 0.2)
        y = stereoize(y, sr, 0.3, seed)
    elif kind in ("candle_blow", "blow_out"):
        y = bandpass(noise(n, "pink", rng, seed), sr, 800, 0.5)
        y *= adsr(n, sr, 0.03, 0.1, 0.8, 0.1)
        y = stereoize(y, sr, 0.4, seed)
    elif kind in ("steam", "steam_hiss"):
        y = highpass(noise(n, "white", rng, seed), sr, 2500) * adsr(n, sr, 0.01, 0.2, 0.7, 0.2)
        y = stereoize(y, sr, 0.6, seed)
    elif kind in ("hydraulic", "air_hydraulic"):
        y = lowpass(noise(n, "pink", rng, seed), sr, 700) * adsr(n, sr, 0.02, 0.1, 0.7, 0.2)
        y += 0.3 * highpass(noise(n, "white", rng, seed), sr, 3000)[:n] * np.exp(-t / 0.1)
        y = stereoize(y, sr, 0.5, seed)
    elif kind in ("elevator", "elevator_ding"):
        y = 0.3 * np.sin(TWO_PI * 880 * t) * adsr(n, sr, 0.005, 0.1, 0.5, 0.3)
        y += 0.15 * np.sin(TWO_PI * 1320 * t)[:n] * adsr(n, sr, 0.005, 0.1, 0.5, 0.3)
        y = stereoize(y, sr, 0.2, seed)
    elif kind in ("gate", "gate_close"):
        scrape = bandpass(noise(n, "pink", rng, seed), sr, 1600, 2.0) * adsr(n, sr, 0.02, 0.2, 0.6, 0.2)
        clank = modal(420, dur, sr, modes=((1, 1, 0.15), (2.76, 0.5, 0.1)),
                      decay=0.15, noise=0.2, seed=seed)[:n] * 0.6
        y = scrape[:n] * 0.3 + clank
    elif kind in ("safe", "vault"):
        y = np.zeros(n)
        for i, at in enumerate((0.0, 0.08, 0.16)):
            c = _noise_burst(sr, 0.02, 2000 + i * 300, 2.0, 0.005, "white", seed + i, 0.5)
            place(y, c, int(at * sr))
        thud = impact(sr, seed + 9, dur * 0.6, material="metal", size=0.7, decay=0.5)
        y = as_stereo(y)
        place(y, thud, int(0.3 * dur * sr))
        y = stereoize(y, sr, 0.4, seed)
    elif kind in ("confetti", "confetti_pop"):
        y = granular(dur, sr, density=150, grain_ms=8, base_freq=2600,
                     pitch_spread=1.0, brightness=1.0, seed=seed).mean(axis=1) * 0.5
        nz = _noise_burst(sr, 0.03, 1500, 0.8, 0.01, "white", seed + 1, 0.4)
        ln_c = min(len(nz), n)
        y[:ln_c] += nz[:ln_c]
        y = stereoize(y, sr, 0.9, seed)
    elif kind in ("applause", "clap_crowd"):
        y = np.zeros((n, 2))
        for i in range(int(dur * 45)):
            start = _n(rng.uniform(0, dur * 0.98), sr)
            ln = min(n - start, _n(0.03, sr))
            if ln <= 1:
                continue
            c = bandpass(rng.standard_normal((ln, 2)), sr, 1600, 1.2) * np.exp(-np.arange(ln) / (ln * 0.3))[:, None]
            y[start:start + ln] += c * rng.uniform(0.05, 0.15)
        y = _with_reverb(y, sr, "hall", 0.2, seed)
    elif kind in ("laugh", "laughter"):
        y = np.zeros(n)
        for i in range(4):
            start = int(i * 0.16 * sr)
            ln = min(n - start, _n(0.12, sr))
            if ln <= 2:
                break
            burst = formant_voice(220, ln / sr, sr, vowel="a", breath=0.3,
                                  amp_env=(0.005, 0.05, 0.5, 0.08), seed=seed + i)
            place(y, burst * 0.3, start)
        y = stereoize(y, sr, 0.4, seed)
    elif kind in ("cough", "sneeze"):
        y = bandpass(noise(n, "white", rng, seed), sr, 1200, 0.7) * adsr(n, sr, 0.01, 0.05, 0.4, 0.08)
        y += 0.2 * formant_voice(180, dur, sr, vowel="e", breath=0.4,
                                 amp_env=(0.005, 0.05, 0.3, 0.1), seed=seed)[:n]
        y = stereoize(y, sr, 0.3, seed)
    elif kind in ("hiccup", "yawn", "sigh_soft"):
        f = 250 * (1 + 0.3 * np.sin(np.linspace(0, math.pi, n)))
        y = np.sin(TWO_PI * np.cumsum(f) / sr) * adsr(n, sr, 0.01, 0.05, 0.5, 0.1)
        y = stereoize(y, sr, 0.3, seed)
    else:
        y = _noise_burst(sr, dur, 1500, 0.7, 0.08, "pink", seed, 0.5)
    return _finish(np.asarray(y), sr, 0.75)


# --------------------------------------------------------------------------------------
# Viral social media / YouTube creator SFX
# --------------------------------------------------------------------------------------
def viral_sfx(sr: int = SR_DEFAULT, seed: int = 0, dur: float = 0.8, *,
              kind: str = "vine_boom", **_) -> np.ndarray:
    """High-impact procedural sound effects tuned for TikTok, Reels & YouTube edits."""
    n = _n(dur, sr)
    if n <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    t = _t(n, sr)
    rng = make_rng(seed, "viral-" + kind)

    if kind == "vine_boom":
        f = np.geomspace(132.0, 32.0, n)
        ph = TWO_PI * np.cumsum(f) / sr
        env = np.exp(-t / max(dur * 0.48, 0.12))
        y = (np.sin(ph) + 0.38 * np.sin(ph * 2.0) + 0.15 * np.sin(ph * 3.0)) * env
        punch = _noise_burst(sr, 0.025, 420.0, 0.9, 0.009, "pink", seed, 0.7)
        ln_p = min(len(punch), n)
        y[:ln_p] += punch[:ln_p]
        y = drive(y, 2.8, "tanh")
        out = stereo_imager(stereoize(y, sr, 0.42, seed), sr, width=1.15, bass_mono_hz=110.0)
        return _finish(_with_reverb(out, sr, "tight_room", 0.24, seed), sr, 0.96)

    if kind == "bass_boost_hit":
        f = np.geomspace(165.0, 34.0, n)
        ph = TWO_PI * np.cumsum(f) / sr
        y = np.sin(ph) * np.exp(-t / max(dur * 0.45, 0.1))
        y += 0.45 * supersaw(55.0, n, sr, voices=3, detune_cents=18.0, stereo=False, seed=seed) * np.exp(-t / 0.18)
        y = drive(lowpass(y, sr, 1800.0), 3.6, "tube", asym=0.14)
        out = _with_reverb(stereoize(y, sr, 0.3, seed), sr, "gated", 0.18, seed)
        return _finish(out, sr, 0.96)

    if kind == "bubble_pop":
        f = np.geomspace(240.0, 1180.0, n)
        y = np.sin(TWO_PI * np.cumsum(f) / sr) * np.exp(-t / max(dur * 0.28, 0.015))
        y = y * (1.0 - np.exp(-t / 0.002))
        return _finish(stereoize(y, sr, 0.25, seed), sr, 0.85)

    if kind == "pop_crisp":
        f = np.geomspace(190.0, 740.0, min(n, _n(0.06, sr)))
        y = np.zeros(n)
        y[:len(f)] = np.sin(TWO_PI * np.cumsum(f) / sr) * np.exp(-np.arange(len(f)) / max(0.014 * sr, 1))
        ck = _noise_burst(sr, 0.012, 2600.0, 1.1, 0.003, "white", seed, 0.7)
        y[:min(len(ck), n)] += ck[:min(len(ck), n)]
        return _finish(stereoize(y, sr, 0.2, seed), sr, 0.9)

    if kind == "cash_register":
        # Drawer clunk + bright dual bell cha-ching!
        y = np.zeros(n)
        cl = _noise_burst(sr, 0.06, 1400.0, 0.9, 0.018, "pink", seed, 0.6)
        y[:min(len(cl), n)] += cl[:min(len(cl), n)]
        for idx, (at, freq) in enumerate(((0.08, 1318.5), (0.14, 1975.5))):
            s = _n(at, sr)
            if s >= n:
                break
            b = modal(freq, max(0.1, (n - s) / sr), sr,
                      modes=((1.0, 1.0, 0.6), (2.756, 0.45, 0.35), (5.4, 0.22, 0.18)),
                      decay=0.5, noise=0.04, seed=seed + idx)
            place(y, b * 0.85, s)
        return _finish(_with_reverb(stereoize(y, sr, 0.45, seed), sr, "room", 0.2, seed), sr, 0.9)

    if kind == "subscribe_bell":
        return chime(sr, seed, dur, notes=(1046.5, 1318.5, 1568.0, 2093.0),
                     spacing=0.055, decay=0.65, shimmer=0.35, verb=0.32)

    if kind == "record_scratch":
        # Expressive forward-back vinyl chirp scratch.
        rate = np.sin(TWO_PI * 3.8 * t / max(dur, 0.15)) * (1.0 - 0.35 * t / max(dur, 0.15))
        f = 420.0 + 980.0 * np.abs(rate)
        y = saw(f, n, sr) * 0.55 + square(f * 0.5, n, sr) * 0.35
        y = bandpass(y, sr, 1250.0, 0.85) * (0.65 + 0.35 * np.abs(rate))
        y += 0.2 * vinyl_crackle(n, sr, dust=0.6, hiss=0.08, seed=seed).mean(axis=1)
        return _finish(drive(stereoize(y, sr, 0.35, seed), 1.4, "tanh"), sr, 0.9)

    if kind == "vhs_rewind":
        f = np.geomspace(220.0, 2400.0, n) * (1.0 + 0.12 * np.sin(TWO_PI * 28.0 * t))
        y = saw(f, n, sr) * 0.35 + highpass(noise(n, "pink", rng, seed), sr, 1400.0) * 0.55
        y = bandpass(y, sr, 1800.0, 0.65)
        y = bitcrush(y, bits=9.0, downsample=3)
        return _finish(stereoize(y, sr, 0.6, seed), sr, 0.82)

    if kind == "censor_bleep":
        y = np.sin(TWO_PI * 1000.0 * t) * adsr(n, sr, 0.004, 0.01, 0.95, 0.01)
        return _finish(stereoize(y, sr, 0.1, seed), sr, 0.82)

    if kind == "airhorn":
        # Classic viral multi-horn detuned brass blast!
        chord = (392.0, 493.88, 587.33, 783.99)
        y = np.zeros((n, 2), dtype=np.float64)
        for i, f in enumerate(chord):
            y += supersaw(f, n, sr, voices=5, detune_cents=26.0, stereo=True, seed=seed + i) * 0.32
        env = adsr(n, sr, 0.008, 0.05, 0.88, min(0.18, dur * 0.25))
        y = bandpass(drive(y * env[:, None], 2.4, "tanh"), sr, 1800.0, 0.45)
        return _finish(_with_reverb(y, sr, "stadium", 0.28, seed), sr, 0.94)

    if kind == "camera_flash":
        snap = _noise_burst(sr, 0.018, 3400.0, 1.3, 0.004, "white", seed, 0.95)
        y = np.zeros(n)
        y[:min(len(snap), n)] += snap[:min(len(snap), n)]
        # Iconic subtle capacitor recharge whine after flash.
        whine_start = min(n, _n(0.05, sr))
        if n - whine_start > 16:
            ln_w = n - whine_start
            wf = np.geomspace(2200.0, 6800.0, ln_w)
            wenv = np.sin(np.linspace(0, math.pi, ln_w)) * 0.09
            y[whine_start:] += np.sin(TWO_PI * np.cumsum(wf) / sr) * wenv
        return _finish(stereoize(y, sr, 0.3, seed), sr, 0.9)

    if kind == "keyboard_typing":
        y = np.zeros((n, 2), dtype=np.float64)
        cur = 0.01
        i = 0
        while cur < dur - 0.04:
            k_dur = rng.uniform(0.014, 0.025)
            ck = _noise_burst(sr, k_dur, rng.uniform(2200, 4200), 1.6, 0.004, "white", seed + i, rng.uniform(0.45, 0.85))
            body = modal(rng.uniform(260, 420), 0.022, sr, modes=((1.0, 1.0, 0.012),), decay=0.01, noise=0.1, seed=seed + i) * 0.3
            ln_k = max(len(ck), len(body))
            key = np.zeros(ln_k)
            key[:len(ck)] += ck
            key[:len(body)] += body
            place(y, pan(key, rng.uniform(-0.3, 0.3)), _n(cur, sr))
            cur += rng.uniform(0.065, 0.14)
            i += 1
        return _finish(y, sr, 0.85)

    if kind == "mouse_click":
        y = np.zeros(n)
        down = _noise_burst(sr, 0.008, 3600.0, 2.0, 0.002, "white", seed, 0.85)
        up = _noise_burst(sr, 0.006, 4200.0, 2.2, 0.0018, "white", seed + 1, 0.55)
        place(y, down, _n(0.0, sr))
        place(y, up, _n(0.055, sr))
        return _finish(stereoize(y, sr, 0.12, seed), sr, 0.88)

    if kind == "discord_ping":
        return chime(sr, seed, dur, notes=(587.33, 880.0, 1174.66), spacing=0.065,
                     decay=0.35, shimmer=0.18, verb=0.22)

    if kind == "level_up":
        return chime(sr, seed, dur, notes=(523.25, 659.25, 783.99, 1046.5, 1318.5),
                     spacing=0.065, decay=0.55, shimmer=0.35, verb=0.32)

    if kind == "achievement":
        return chime(sr, seed, dur, notes=(659.25, 830.61, 987.77, 1318.5),
                     spacing=0.08, decay=0.75, shimmer=0.4, verb=0.38)

    if kind == "correct_chime":
        return chime(sr, seed, dur, notes=(659.25, 987.77), spacing=0.08,
                     decay=0.45, shimmer=0.2, verb=0.24)

    if kind == "wrong_buzzer":
        y = saw(130.8, n, sr) * 0.5 + saw(138.6, n, sr) * 0.45 + square(98.0, n, sr) * 0.25
        y = lowpass(drive(y, 1.8, "tanh"), sr, 1400.0)
        y *= adsr(n, sr, 0.005, 0.04, 0.9, min(0.12, dur * 0.25))
        return _finish(stereoize(y, sr, 0.25, seed), sr, 0.85)

    if kind == "countdown_beep":
        y = np.sin(TWO_PI * 1174.66 * t) + 0.25 * np.sin(TWO_PI * 2349.32 * t)
        y *= adsr(n, sr, 0.003, 0.04, 0.5, min(0.08, dur * 0.4))
        return _finish(stereoize(y, sr, 0.15, seed), sr, 0.82)

    if kind == "drum_roll":
        y = np.zeros((n, 2), dtype=np.float64)
        cur = 0.0
        idx = 0
        while cur < dur - 0.03:
            u = cur / max(dur, 0.1)
            hit = snare(sr, 0.12, tone=195.0, noise_amount=0.82, decay=0.06,
                        brightness=0.55 + 0.35 * u, snap=0.35, seed=seed + idx)
            place(y, pan(hit * (0.25 + 0.75 * (u ** 1.4)), rng.uniform(-0.25, 0.25)), _n(cur, sr))
            cur += max(0.032, 0.095 - 0.055 * u)
            idx += 1
        return _finish(_with_reverb(y, sr, "tight_room", 0.22, seed), sr, 0.78)

    if kind == "riser_tension":
        u = np.clip(t / max(dur, 1e-3), 0, 1)
        f_rise = np.geomspace(130.0, 1180.0, n)
        y = supersaw(f_rise, n, sr, voices=5, detune_cents=24.0, stereo=True, seed=seed) * 0.36
        y += np.sin(TWO_PI * np.cumsum(f_rise * 1.5) / sr)[:, None] * 0.24
        y += sweep_filter(_stereo_noise(n, sr, "pink", seed + 5), sr, 380.0, 13200.0, "bandpass", 1.15) * 1.15
        y = highpass(y, sr, 180.0, 0.707)
        y = high_shelf(y, sr, 6000.0, 2.2, 0.7)
        y = drive(y * (u ** 1.85)[:, None], 1.2, "tube", asym=0.08, oversample=2, sr=sr)
        return _finish(_with_reverb(y, sr, "hall", 0.28, seed), sr, 0.78)

    if kind == "shimmer_swell":
        u = np.clip(t / max(dur, 1e-3), 0, 1)
        env = np.sin(math.pi * u) ** 1.4
        y = np.zeros((n, 2), dtype=np.float64)
        for i, f in enumerate((261.63, 392.0, 523.25, 659.25)):
            y += supersaw(f, n, sr, voices=5, detune_cents=16.0, stereo=True, seed=seed + i) * 0.25
        y = lowpass(y * env[:, None], sr, 6000.0, 0.7)
        y = reverb(y, sr, size="shimmer", mix=0.58, seed=seed)
        return _finish(y, sr, 0.9)

    if kind == "whoosh_swirl":
        u = np.clip(t / max(dur, 1e-3), 0, 1)
        env = np.sin(math.pi * u) ** 0.9
        nz = noise(n, "pink", rng, seed)
        body = sweep_filter(nz, sr, 240.0, 6200.0, "bandpass", 1.6, block=192) * env
        body += 0.3 * highpass(noise(n, "white", make_rng(seed, "swirl-air"), seed + 3), sr, 4200.0) * env
        pan_lfo = np.sin(TWO_PI * 2.2 * u) * 0.95
        left = body * np.cos((pan_lfo + 1.0) * math.pi / 4.0)
        right = body * np.sin((pan_lfo + 1.0) * math.pi / 4.0)
        return _finish(_with_reverb(np.stack([left, right], axis=1), sr, "shimmer", 0.24, seed), sr, 0.88)

    if kind == "heart_slowmo":
        y = np.zeros(n)
        for at, f0 in ((0.0, 74.0), (0.28, 62.0), (0.85, 66.0), (1.15, 52.0)):
            if at < dur:
                th = _sub_thump(sr, min(0.32, dur - at), f0, f0 * 0.52, 0.11, 0.9, 0.04)
                place(y, th, _n(at, sr))
        return _finish(lowpass(stereoize(y, sr, 0.35, seed), sr, 220.0), sr, 0.92)

    if kind == "page_flip":
        u = np.clip(t / max(dur, 1e-3), 0, 1)
        env = np.sin(math.pi * u) ** 1.3
        nz = noise(n, "white", rng, seed)
        y = sweep_filter(nz, sr, 1200.0, 5800.0, "bandpass", 0.85, block=128) * env
        return _finish(stereoize(y, sr, 0.45, seed), sr, 0.82)

    if kind == "marker_write":
        y = bandpass(noise(n, "pink", rng, seed), sr, 2600.0, 2.2)
        mod = (0.35 + 0.65 * np.abs(np.sin(TWO_PI * 7.5 * t + rng.uniform(0, 3))))
        return _finish(stereoize(y * mod, sr, 0.2, seed), sr, 0.72)

    if kind == "notification_modern":
        return chime(sr, seed, dur, notes=(783.99, 1174.66, 1567.98), spacing=0.055,
                     decay=0.4, shimmer=0.22, verb=0.26)

    if kind == "bruh_horn":
        # Classic comedic low downward brass/saw groan.
        f = np.geomspace(118.0, 68.0, n)
        y = supersaw(118.0, n, sr, voices=5, detune_cents=24.0, stereo=True, seed=seed) * 0.45
        y += np.sin(TWO_PI * np.cumsum(f) / sr)[:, None] * 0.75
        y = lowpass(drive(y, 2.2, "tube", asym=0.16, oversample=2, sr=sr), sr, 680.0, 1.4)
        env = np.sin(math.pi * np.clip(t / max(dur, 0.05), 0.0, 1.0)) ** 0.55
        return _finish(_with_reverb(y * env[:, None], sr, "tight_room", 0.2, seed), sr, 0.9)

    if kind == "sad_trombone":
        # Wah-wah-wah-waaaah downward comedic brass progression.
        y = np.zeros((n, 2), dtype=np.float64)
        notes = [(0.0, 0.22, 233.08, 220.0), (0.24, 0.22, 220.0, 207.65),
                 (0.48, 0.22, 207.65, 196.0), (0.72, max(0.35, dur - 0.74), 196.0, 174.61)]
        for idx, (st, nd, f0, f1) in enumerate(notes):
            sn = _n(nd, sr)
            if sn < 8:
                continue
            tt = np.arange(sn) / sr
            fc = np.geomspace(f0, f1, sn) if idx == 3 else np.full(sn, f0)
            if idx == 3:
                fc = fc * (1.0 + 0.018 * np.sin(TWO_PI * 5.2 * tt))
            ph = TWO_PI * np.cumsum(fc) / sr
            sig = np.sin(ph) * 0.55 + np.sin(2 * ph) * 0.32 + np.sin(3 * ph) * 0.18 + np.sin(4 * ph) * 0.08
            sig = sweep_filter(sig, sr, 1650.0, 950.0, "lowpass", 1.3)
            env = (1.0 - np.exp(-tt / 0.018)) * np.exp(-tt / max(nd * (1.2 if idx == 3 else 0.9), 0.08))
            place(y, stereoize(sig * env, sr, 0.3, seed + idx), _n(st, sr))
        return _finish(_with_reverb(y, sr, "hall", 0.24, seed), sr, 0.88)

    if kind == "tada_fanfare":
        return chime(sr, seed, dur, notes=(523.25, 659.25, 783.99, 1046.5), spacing=0.06,
                     decay=0.85, shimmer=0.32, verb=0.34)

    if kind == "sparkle_magic":
        y = np.zeros((n, 2), dtype=np.float64)
        scale_f = (1046.5, 1174.66, 1318.5, 1567.98, 1760.0, 2093.0, 2637.0, 3135.96)
        for i in range(12):
            st = rng.uniform(0.0, max(0.05, dur * 0.68))
            f = float(rng.choice(scale_f))
            gn = max(16, min(n - _n(st, sr), _n(rng.uniform(0.18, 0.5), sr)))
            if gn < 16:
                continue
            tt = np.arange(gn) / sr
            sig = (np.sin(TWO_PI * f * tt) + 0.35 * np.sin(TWO_PI * f * 2.0 * tt)) * np.exp(-tt / 0.12)
            sig *= (1.0 - np.exp(-tt / 0.004))
            place(y, pan(sig * rng.uniform(0.25, 0.65), rng.uniform(-0.85, 0.85)), _n(st, sr))
        return _finish(reverb(y, sr, size="shimmer", mix=0.52, seed=seed), sr, 0.86)

    if kind == "heartbeat_fast":
        y = np.zeros(n, dtype=np.float64)
        period = max(0.28, dur / 4.2)
        cur = 0.0
        while cur < dur - 0.12:
            for offset, f0, amp in ((0.0, 82.0, 1.0), (0.13, 68.0, 0.72)):
                st = _n(cur + offset, sr)
                ln = min(n - st, _n(0.18, sr))
                if ln > 8 and st < n:
                    tt = np.arange(ln) / sr
                    f = np.geomspace(f0, 34.0, ln)
                    hit = np.sin(TWO_PI * np.cumsum(f) / sr) * np.exp(-tt / 0.055) * (1.0 - np.exp(-tt / 0.004))
                    y[st:st + ln] += hit * amp
            cur += period
        y = lowpass(drive(y, 1.8, "tanh", oversample=2, sr=sr), sr, 240.0, 0.8)
        return _finish(stereoize(y, sr, 0.18, seed), sr, 0.9)

    if kind == "applause_burst":
        y = np.zeros((n, 2), dtype=np.float64)
        n_claps = max(24, int(dur * 65))
        for i in range(n_claps):
            st = _n(rng.uniform(0.0, max(0.05, dur * 0.88)), sr)
            if st >= n - 16:
                continue
            c = clap(sr, 0.11, bursts=2, decay=0.04, brightness=rng.uniform(0.4, 0.85), seed=seed + i)
            env_g = math.sin(math.pi * min(1.0, (st / max(1, n)))) ** 0.5
            place(y, pan(c * env_g * rng.uniform(0.25, 0.75), rng.uniform(-0.9, 0.9)), st)
        return _finish(_with_reverb(y, sr, "hall", 0.34, seed), sr, 0.85)

    if kind == "glass_shatter_hit":
        y = np.zeros((n, 2), dtype=np.float64)
        burst = highpass(noise(min(n, _n(0.14, sr)), "white", rng, seed), sr, 2200.0)
        burst *= np.exp(-np.arange(len(burst)) / (0.03 * sr))
        place(y, stereoize(burst * 0.9, sr, 0.8, seed), 0)
        for i in range(28):
            st = _n(rng.uniform(0.0, max(0.04, dur * 0.72)), sr)
            ln = min(n - st, _n(rng.uniform(0.04, 0.28), sr))
            if ln < 8:
                continue
            f = rng.uniform(2200.0, 7600.0)
            tt = np.arange(ln) / sr
            shard = (np.sin(TWO_PI * f * tt) + 0.45 * np.sin(TWO_PI * f * 1.63 * tt)) * np.exp(-tt / rng.uniform(0.015, 0.08))
            place(y, pan(shard * rng.uniform(0.15, 0.45), rng.uniform(-0.95, 0.95)), st)
        return _finish(_with_reverb(y, sr, "tight_room", 0.24, seed), sr, 0.88)

    if kind == "glitch_transition":
        src = supersaw(196.0, n, sr, voices=5, detune_cents=26.0, stereo=True, seed=seed) * 0.45
        src += sweep_filter(_stereo_noise(n, sr, "white", seed + 4), sr, 300.0, 9500.0, "bandpass", 1.1) * 0.55
        src = bitcrush(src, bits=5.5, downsample=5, mix=0.72)
        src = stutter_fx(src, sr, bpm=150.0, division=0.125, repeats=6, start_frac=0.25)
        u = np.clip(t / max(dur, 1e-3), 0.0, 1.0)
        env = np.sin(math.pi * u) ** 0.7
        return _finish(stereo_imager(src * env[:, None], sr, width=1.35, bass_mono_hz=120.0), sr, 0.88)

    if kind == "whip_pan":
        w = whoosh(sr, seed, dur, f_start=320.0, f_end=6400.0, curve=1.8, air_amount=0.85,
                   pan_from=-0.95, pan_to=0.95)
        return _finish(stereo_imager(w, sr, width=1.3, bass_mono_hz=110.0), sr, 0.88)

    if kind == "swoosh_soft":
        w = whoosh(sr, seed, dur, f_start=240.0, f_end=2600.0, curve=1.3, air_amount=0.65,
                   pan_from=-0.65, pan_to=0.65)
        return _finish(lowpass(w, sr, 4200.0, 0.7), sr, 0.8)

    if kind == "phone_vibrate":
        y = np.zeros(n, dtype=np.float64)
        for st_s, en_s in ((0.0, 0.36), (0.5, 0.86)):
            i0, i1 = _n(st_s, sr), min(n, _n(en_s, sr))
            if i1 > i0 + 8:
                tt = np.arange(i1 - i0) / sr
                buzz = (np.sin(TWO_PI * 165.0 * tt) + 0.4 * np.sin(TWO_PI * 330.0 * tt))
                buzz *= (0.7 + 0.3 * np.sin(TWO_PI * 28.0 * tt))
                buzz *= np.sin(math.pi * np.linspace(0.0, 1.0, len(tt))) ** 0.25
                y[i0:i1] += buzz
        return _finish(stereoize(bandpass(y, sr, 240.0, 1.2), sr, 0.15, seed), sr, 0.85)

    if kind == "sms_sent":
        u = np.clip(t / max(dur, 0.05), 0.0, 1.0)
        f = np.geomspace(460.0, 1680.0, n)
        y = np.sin(TWO_PI * np.cumsum(f) / sr) * np.sin(math.pi * u) ** 0.85
        return _finish(stereoize(y, sr, 0.25, seed), sr, 0.82)

    if kind == "money_rain":
        y = np.zeros((n, 2), dtype=np.float64)
        for i in range(14):
            st = _n(rng.uniform(0.0, max(0.05, dur * 0.78)), sr)
            ln = min(n - st, _n(rng.uniform(0.16, 0.38), sr))
            if ln < 8:
                continue
            tt = np.arange(ln) / sr
            f = rng.uniform(2100.0, 4800.0)
            coin = (np.sin(TWO_PI * f * tt) + 0.55 * np.sin(TWO_PI * f * 1.49 * tt)) * np.exp(-tt / 0.09)
            place(y, pan(coin * rng.uniform(0.2, 0.55), rng.uniform(-0.85, 0.85)), st)
        return _finish(_with_reverb(y, sr, "plate", 0.26, seed), sr, 0.84)

    if kind == "slot_jackpot":
        y = np.zeros((n, 2), dtype=np.float64)
        freqs = (523.25, 659.25, 783.99, 1046.5, 1318.5, 1567.98)
        step = max(0.045, (dur * 0.6) / len(freqs))
        for i, f in enumerate(freqs):
            st = _n(i * step, sr)
            ln = min(n - st, _n(0.45, sr))
            if ln < 8:
                continue
            tt = np.arange(ln) / sr
            sig = (np.sin(TWO_PI * f * tt) + 0.4 * np.sin(TWO_PI * f * 2.0 * tt)) * np.exp(-tt / 0.16)
            place(y, pan(sig * 0.7, -0.5 + 1.0 * i / max(1, len(freqs) - 1)), st)
        return _finish(_with_reverb(y, sr, "plate", 0.32, seed), sr, 0.85)

    if kind == "boing_cartoon":
        f = 180.0 + 420.0 * np.exp(-t / max(dur * 0.45, 0.05)) * (0.5 + 0.5 * np.sin(TWO_PI * 14.0 * t))
        y = np.sin(TWO_PI * np.cumsum(f) / sr) * np.exp(-t / max(dur * 0.55, 0.08))
        return _finish(stereoize(y, sr, 0.25, seed), sr, 0.88)

    if kind == "bonk_hit":
        f = np.geomspace(640.0, 210.0, n)
        body = np.sin(TWO_PI * np.cumsum(f) / sr) * np.exp(-t / 0.082)
        knock = 0.62 * np.sin(TWO_PI * 980.0 * t) * np.exp(-t / 0.036)
        snap = 0.38 * np.sin(TWO_PI * 1960.0 * t) * np.exp(-t / 0.018)
        wood = bandpass(noise(n, "white", rng, seed), sr, 2400.0, 1.4) * np.exp(-t / 0.014) * 0.52
        y = drive((body * 1.1 + knock + snap + wood) * 1.25, 1.9, "tanh", oversample=2, sr=sr)
        return _finish(_with_reverb(stereoize(y, sr, 0.28, seed), sr, "tight_room", 0.16, seed), sr, 0.94)

    if kind == "slap_punch":
        burst = bandpass(noise(n, "white", rng, seed), sr, 1850.0, 0.8) * np.exp(-t / 0.025)
        thump = np.sin(TWO_PI * np.cumsum(np.geomspace(190.0, 52.0, n)) / sr) * np.exp(-t / 0.065)
        y = drive(burst * 0.95 + thump * 0.8, 2.2, "tanh", oversample=2, sr=sr)
        return _finish(_with_reverb(stereoize(y, sr, 0.35, seed), sr, "tight_room", 0.2, seed), sr, 0.92)

    if kind == "thunder_crack":
        # Fierce stereo lightning crack + massive rolling mid-low thunder body.
        crack_hi = highpass(noise(n, "pink", rng, seed), sr, 1400.0) * np.exp(-t / 0.16)
        crack_mid = bandpass(noise(n, "white", rng, seed + 2), sr, 950.0, 0.65) * np.exp(-t / 0.24)
        crack_raw = np.tanh((crack_hi * 3.8 + crack_mid * 3.2)) * 0.85
        bolt2_at = min(n - 1, _n(0.10, sr))
        bolt2 = np.zeros(n, dtype=np.float64)
        b_len = n - bolt2_at
        if b_len > 16:
            tb = np.arange(b_len, dtype=np.float64) / sr
            bolt2[bolt2_at:] = np.tanh(bandpass(noise(b_len, "white", rng, seed + 4), sr, 2100.0, 0.75) * 3.8) * np.exp(-tb / 0.13) * 0.78
        rumble = lowpass(noise(n, "brown", rng, seed + 1), sr, 420.0, 0.75) * np.exp(-t / max(dur * 0.85, 0.8))
        rumble = np.tanh(rumble * 3.4) * 1.15
        sub_boom = _sub_thump(sr, dur, 95.0, 34.0, max(dur * 0.55, 0.6), 0.72, 0.10)
        mod = 0.72 + 0.28 * np.sin(TWO_PI * 3.1 * t + rng.uniform(0, 6))
        y = crack_raw + bolt2 + rumble * mod + sub_boom[:n]
        y = np.tanh(y * 1.55) * 0.92
        out = stereoize(y, sr, 0.92, seed)
        out = _with_reverb(out, sr, "stadium", 0.34, seed)
        return _finish(out, sr, 0.95)

    if kind == "radio_tune":
        nz = bandpass(noise(n, "white", rng, seed), sr, 1800.0, 1.5) * 0.45
        sweep_f = 600.0 + 1800.0 * np.abs(np.sin(TWO_PI * 2.8 * t))
        whistle = np.sin(TWO_PI * np.cumsum(sweep_f) / sr) * 0.35
        y = bitcrush(nz + whistle, bits=6.5, downsample=3, mix=0.55)
        return _finish(stereoize(bandpass(y, sr, 1650.0, 0.9), sr, 0.4, seed), sr, 0.8)

    if kind == "power_chord_hit":
        from ..music.instruments import power_guitar
        y = power_guitar(110.0, dur, sr, vel=0.95, seed=seed)
        return _finish(_with_reverb(y, sr, "stadium", 0.26, seed), sr, 0.94)

    if kind == "anvil_clang":
        from ..music.instruments import anvil_hit
        y = anvil_hit(740.0 * rng.uniform(0.95, 1.05), dur, sr, vel=0.95, seed=seed)
        return _finish(_with_reverb(y, sr, "tunnel", 0.36, seed), sr, 0.94)

    if kind == "war_horn_blast":
        from ..music.instruments import war_horn
        y = war_horn(73.42, dur, sr, vel=0.95, seed=seed)
        return _finish(_with_reverb(y, sr, "cathedral", 0.40, seed), sr, 0.95)

    if kind == "dhol_slam":
        from ..music.instruments import dhol
        y = dhol(72.0, dur, sr, vel=0.96, seed=seed)
        return _finish(_with_reverb(stereoize(y, sr, 0.48, seed), sr, "stadium", 0.26, seed), sr, 0.95)

    if kind == "taiko_boom":
        from ..music.instruments import taiko_hit
        y = taiko_hit(52.0, dur, sr, vel=0.96, seed=seed)
        return _finish(_with_reverb(stereoize(y, sr, 0.55, seed), sr, "cathedral", 0.34, seed), sr, 0.95)

    if kind == "crowd_stomp":
        y = np.zeros((n, 2), dtype=np.float64)
        for i in range(6):
            off = _n(rng.uniform(0.0, 0.024), sr)
            ln = min(n - off, _n(0.45, sr))
            if ln <= 16:
                continue
            tl = np.arange(ln, dtype=np.float64) / sr
            th = np.sin(TWO_PI * np.cumsum(np.geomspace(135.0 * rng.uniform(0.88, 1.12), 42.0, ln)) / sr) * np.exp(-tl / 0.14)
            gr = bandpass(noise(ln, "pink", rng, seed + i * 11), sr, 1150.0, 0.7) * np.exp(-tl / 0.075) * 0.92
            grit = highpass(noise(ln, "white", rng, seed + i * 17), sr, 2800.0) * np.exp(-tl / 0.032) * 0.45
            place(y, pan(th * 0.9 + gr + grit, rng.uniform(-0.7, 0.7)), off)
        y = drive(y, 1.4, "tube", asym=0.09, oversample=2, sr=sr)
        return _finish(_with_reverb(y, sr, "stadium", 0.30, seed), sr, 0.94)

    if kind == "fire_roar":
        u = np.clip(t / max(dur, 1e-3), 0, 1)
        env = np.sin(math.pi * np.clip(u, 0, 1)) ** 0.42
        low = np.tanh(lowpass(noise(n, "brown", rng, seed), sr, 380.0, 0.7) * 3.0) * 0.92
        mid = np.tanh(bandpass(noise(n, "pink", rng, seed + 2), sr, 1250.0, 0.55) * 2.8) * 0.95
        crackle = highpass(noise(n, "white", rng, seed + 7), sr, 3600.0) * (rng.random(n) > 0.992).astype(np.float64)
        crackle = np.tanh(crackle * 3.2) * 0.55
        y = (low + mid + crackle) * env
        y = highpass(y, sr, 42.0, 0.707)
        y = np.tanh(y * 1.45) * 0.9
        return _finish(_with_reverb(stereoize(y, sr, 0.85, seed), sr, "hall", 0.24, seed), sr, 0.82)

    return viral_sfx(sr, seed, dur, kind="vine_boom")


# --------------------------------------------------------------------------------------
# Named library (vocabulary of parameter sets, not fixed samples)
# --------------------------------------------------------------------------------------
SFX_LIBRARY: dict[str, tuple[Callable, dict]] = {}
ALIASES: dict[str, str] = {}
SFX_TAGS: dict[str, list[str]] = {}


def _sfx(name: str, fn: Callable, tags: list[str] | None = None, **params) -> None:
    SFX_LIBRARY[name] = (fn, params)
    if tags:
        SFX_TAGS[name] = tags


def _alias(alias: str, target: str) -> None:
    ALIASES[alias] = target


# --- impacts / booms ---
_sfx("impact", impact, ["impact"], material="stone", size=1.0)
_sfx("impact_deep", impact, ["impact", "deep"], material="stone", size=1.35, pitch=0.82, brightness=1.0, debris=0.9, decay=1.6, sub=0.7)
_sfx("impact_soft", impact, ["impact", "soft"], material="flesh", size=0.7, pitch=1.0, decay=0.6)
_sfx("impact_hard", impact, ["impact", "hard"], material="concrete", size=1.2, brightness=0.9)
_sfx("boom", impact, ["impact", "boom"], material="stone", size=2.2, pitch=0.6, decay=2.0, reverb_mix=0.3)
_sfx("deep_boom", impact, ["impact", "boom"], material="stone", size=2.8, pitch=0.5, decay=2.4, reverb_mix=0.35)
_sfx("metal_impact", impact, ["impact", "metal"], material="metal", size=1.0)
_sfx("metal_hit", impact, ["impact", "metal"], material="metal", size=0.8, brightness=0.9)
_sfx("metal_clang", impact, ["impact", "metal"], material="metal", size=1.2, brightness=1.0, decay=1.3)
_sfx("wood_impact", impact, ["impact", "wood"], material="wood", size=1.0)
_sfx("wood_hit", impact, ["impact", "wood"], material="wood", size=0.8, brightness=0.4)
_sfx("glass_impact", impact, ["impact", "glass"], material="glass", size=0.9)
_sfx("glass_hit", impact, ["impact", "glass"], material="glass", size=0.7, brightness=0.8)
_sfx("stone_impact", impact, ["impact", "stone"], material="stone", size=1.1)
_sfx("stone_hit", impact, ["impact", "stone"], material="stone", size=0.8)
_sfx("concrete_impact", impact, ["impact", "concrete"], material="concrete", size=1.2)
_sfx("dirt_impact", impact, ["impact", "dirt"], material="dirt", size=1.0)
_sfx("flesh_impact", impact, ["impact", "flesh"], material="flesh", size=0.8)
_sfx("body_hit", impact, ["impact", "flesh"], material="flesh", size=0.7, pitch=0.9)
_sfx("punch", impact, ["impact", "flesh"], material="flesh", size=0.65, pitch=1.1, decay=0.5)
_sfx("kick_body", impact, ["impact", "flesh"], material="flesh", size=0.6, pitch=0.8, decay=0.45)
_sfx("sub808", kick808, ["drum", "808"], dur=0.9)
_sfx("808", kick808, ["drum", "808"], dur=0.9)
_sfx("808_long", kick808, ["drum", "808"], dur=1.8, decay=1.0)
_sfx("808_slide", kick808, ["drum", "808"], dur=1.0, glide=-5.0)
_sfx("kick_drum", kick, ["drum"], dur=0.4)
_sfx("snare_drum", snare, ["drum"], dur=0.25)
_sfx("hat_closed", hat, ["drum"], dur=0.06)
_sfx("hat_open", hat, ["drum"], dur=0.35, open=True)
_sfx("clap_drum", clap, ["drum"], dur=0.3)
_sfx("tom_drum", tom, ["drum"], dur=0.4)
_sfx("cymbal_drum", cymbal, ["drum"], dur=1.4)
_sfx("shaker_drum", shaker, ["drum"], dur=0.12)
_sfx("water_impact", impact, ["impact", "water"], material="water", size=1.0)
_sfx("ice_impact", impact, ["impact", "ice"], material="ice", size=1.0)
_sfx("ceramic_impact", impact, ["impact", "ceramic"], material="ceramic", size=1.0)
_sfx("rubber_impact", impact, ["impact", "rubber"], material="rubber", size=0.8)
_sfx("bone_impact", impact, ["impact", "bone"], material="bone", size=0.9)
_sfx("paper_impact", impact, ["impact", "paper"], material="paper", size=0.8, brightness=0.9)

# --- whooshes ---
_sfx("whoosh", whoosh, ["whoosh"], f_start=250, f_end=3200, air_amount=0.4)
_sfx("whoosh_air", whoosh, ["whoosh", "air"], f_start=500, f_end=4500, air_amount=0.7, q=0.7)
_sfx("whoosh_blade", whoosh, ["whoosh", "blade"], f_start=900, f_end=5200, q=0.8, ring=0.4)
_sfx("whoosh_fabric", whoosh, ["whoosh", "fabric"], f_start=180, f_end=900, q=0.5, air_amount=0.2)
_sfx("whoosh_vehicle", whoosh, ["whoosh", "vehicle"], f_start=200, f_end=1400, q=0.8, air_amount=0.2)
_sfx("whoosh_fast", whoosh, ["whoosh", "fast"], dur=0.35, f_start=500, f_end=5000, air_amount=0.5)
_sfx("whoosh_slow", whoosh, ["whoosh", "slow"], dur=1.6, f_start=200, f_end=1800, air_amount=0.4)
_sfx("whoosh_reverse", whoosh, ["whoosh", "reverse"], reverse=True, f_start=800, f_end=400, air_amount=0.4)
_sfx("swish", whoosh, ["whoosh"], f_start=400, f_end=3000, air_amount=0.5)
_alias("swoosh", "whoosh")
_alias("swish_air", "whoosh_air")

# --- risers ---
_sfx("riser", riser, ["riser"], f_start=150, f_end=8000, tone=0.35)
_sfx("riser_air", riser, ["riser", "air"], f_start=400, f_end=10000, tone=0.1, noise_amount=1.2)
_sfx("riser_tone", riser, ["riser", "tone"], f_start=120, f_end=5000, tone=0.6)
_sfx("riser_impact", riser, ["riser", "impact"], impact_at_end=True)
_sfx("down_riser", down_riser, ["riser", "down"])
_sfx("reverse_riser", reverse_riser, ["riser", "reverse"])
_sfx("reverse_cymbal", stinger, ["riser"], kind="reverse_cymbal", dur=1.8)

# --- explosions ---
_sfx("explosion", explosion, ["explosion"], size=1.0)
_sfx("explosion_big", explosion, ["explosion", "big"], size=1.55, tail=0.9, debris=0.85, distance=0.1)
_sfx("explosion_small", explosion, ["explosion", "small"], size=0.6, tail=0.25)
_sfx("explosion_distant", explosion, ["explosion", "distant"], size=1.2, distance=0.5)
_sfx("blast", explosion, ["explosion"], size=0.9, debris=0.3)
_sfx("dynamite", explosion, ["explosion"], size=1.4, debris=0.7)

# --- footsteps ---
for _surface in _SURFACES:
    _sfx(f"footstep_{_surface}", footstep, ["footstep"], surface=_surface)
_sfx("footstep", footstep, ["footstep"], surface="gravel")
_sfx("footsteps", footstep, ["footstep"], surface="concrete", dur=0.5)
_alias("step", "footstep")

# --- UI / chimes ---
_sfx("ui_click", ui_tone, ["ui"], notes=(1200.0,), decay=0.02, click=0.5)
_sfx("ui_tap", ui_tone, ["ui"], notes=(900.0,), decay=0.03, click=0.3)
_sfx("ui_beep", ui_tone, ["ui"], notes=(880.0,), decay=0.09, click=0.1)
_sfx("ui_confirm", ui_tone, ["ui"], notes=(784.0, 1174.7), spacing=0.09, decay=0.08)
_sfx("ui_error", ui_tone, ["ui"], notes=(220.0, 185.0), spacing=0.1, decay=0.08, wave="square")
_sfx("ui_notification", chime, ["ui"], notes=(880.0, 1174.7, 1568.0), spacing=0.07, decay=0.35, shimmer=0.15)
_sfx("ui_popup", ui_tone, ["ui"], notes=(1568.0,), decay=0.05, click=0.1)
_sfx("ui_toggle", ui_tone, ["ui"], notes=(660.0, 990.0), spacing=0.04, decay=0.03)
_sfx("ui_keyboard", ui_tone, ["ui"], notes=(2400.0,), decay=0.01, click=0.6)
_sfx("ui_power_up", ui_tone, ["ui"], notes=(440.0, 660.0, 880.0, 1320.0), spacing=0.05, decay=0.12)
_sfx("ui_power_down", ui_tone, ["ui"], notes=(1320.0, 880.0, 660.0, 440.0), spacing=0.05, decay=0.12)
_sfx("ui_heartbeat", ui_tone, ["ui"], notes=(110.0, 110.0), spacing=0.16, decay=0.06, wave="sine")
_sfx("ui_alarm", ui_tone, ["ui"], notes=(1000.0, 800.0, 1000.0, 800.0), spacing=0.09, decay=0.06, wave="square")
_sfx("ui_coin", ui_tone, ["ui"], notes=(1975.0, 2637.0), spacing=0.06, decay=0.07)
_sfx("chime", chime, ["chime"])
_sfx("chime_soft", chime, ["chime", "soft"], notes=(659.25, 783.99), decay=0.5, shimmer=0.1)
_sfx("chime_magic", chime, ["chime", "magic"], notes=(1046.5, 1318.5, 1568.0, 2093.0), shimmer=0.35, verb=0.35)
_sfx("bell", chime, ["chime"], notes=(880.0,), decay=0.8, shimmer=0.0)
_sfx("ding", ui_tone, ["ui"], notes=(1320.0,), decay=0.25, click=0.0, harmonics=0.5)
_sfx("sonar", chime, ["ui"], notes=(740.0,), decay=0.5, verb=0.4, shimmer=0.0)

# --- weapons ---
_sfx("gunshot", gunshot, ["weapon"], size=1.0)
_sfx("gunshot_pistol", gunshot, ["weapon"], size=0.85, tail=0.2)
_sfx("gunshot_rifle", gunshot, ["weapon"], size=1.2, tail=0.35)
_sfx("gunshot_shotgun", gunshot, ["weapon"], size=1.45, tail=0.4, mechanical=0.3)
_sfx("gunshot_distant", gunshot, ["weapon", "distant"], size=1.1, distance=0.5, tail=0.5)
_sfx("gunshot_suppressed", gunshot, ["weapon"], size=0.55, tail=0.1, mechanical=0.1, distance=0.2)
_sfx("sword_swing", melee, ["weapon"], kind="sword_swing")
_sfx("sword_clash", melee, ["weapon"], kind="sword_clash")
_sfx("sword_draw", melee, ["weapon"], kind="sword_swing")
_sfx("bow_release", melee, ["weapon"], kind="bow")
_sfx("arrow_hit", melee, ["weapon"], kind="knife_stab", dur=0.4)
_sfx("knife_stab", melee, ["weapon"], kind="knife_stab")
_sfx("punch_hit", melee, ["weapon"], kind="punch")
_sfx("kick_hit", melee, ["weapon"], kind="punch")
_sfx("shield_block", melee, ["weapon"], kind="shield_block")
_sfx("reload", gunshot, ["weapon"], size=0.4, tail=0.05, mechanical=0.9, dur=0.6)

# --- energy / sci-fi ---
_sfx("laser", energy, ["energy"], kind="laser")
_sfx("laser_small", energy, ["energy"], kind="laser", dur=0.12)
_sfx("laser_plasma", energy, ["energy"], kind="plasma")
_sfx("plasma_bolt", energy, ["energy"], kind="plasma")
_sfx("teleport", energy, ["energy"], kind="teleport")
_sfx("magic_cast", energy, ["energy"], kind="magic")
_sfx("spell", energy, ["energy"], kind="magic")
_sfx("force_field", energy, ["energy"], kind="force_field")
_sfx("shield_up", energy, ["energy"], kind="force_field", dur=1.4)
_sfx("lightning", energy, ["energy"], kind="lightning")
_sfx("electric_bolt", energy, ["energy"], kind="lightning")
_sfx("warp", energy, ["energy"], kind="teleport", dur=1.6)

# --- vehicles ---
_sfx("car_pass", vehicle, ["vehicle"], kind="car_pass")
_sfx("engine_loop", vehicle, ["vehicle"], kind="engine_loop", dur=2.0)
_sfx("jet_flyby", vehicle, ["vehicle"], kind="jet_flyby", dur=3.0)
_sfx("spaceship_hum", vehicle, ["vehicle"], kind="spaceship", dur=4.0)
_sfx("motorcycle", vehicle, ["vehicle"], kind="motorcycle", dur=2.0)
_sfx("train_pass", vehicle, ["vehicle"], kind="train", dur=4.0)
_sfx("helicopter", vehicle, ["vehicle"], kind="helicopter", dur=3.0)
_sfx("tire_screech", vehicle, ["vehicle"], kind="tire_screech", dur=1.2)
_sfx("bicycle", vehicle, ["vehicle"], kind="bicycle", dur=1.0)
_sfx("hover", vehicle, ["vehicle"], kind="hover", dur=2.0)
_alias("car", "car_pass")

# --- creatures ---
for _kind, _name in (
    ("roar", "roar"), ("monster", "monster"), ("dinosaur", "dinosaur"),
    ("growl", "growl"), ("bird_chirp", "bird_chirp"), ("insect", "insect"),
    ("dog_bark", "dog_bark"), ("cat_meow", "cat_meow"), ("wolf_howl", "wolf_howl"),
    ("snake_hiss", "snake_hiss"), ("screech", "screech"), ("zombie", "zombie"),
    ("bubble", "bubble"), ("owl", "owl"), ("whale", "whale"), ("bee", "bee"),
    ("mosquito", "mosquito"), ("frog", "frog"), ("pig", "pig"),
    ("horse_neigh", "horse_neigh"), ("cow_moo", "cow_moo"), ("sheep_baa", "sheep_baa"),
    ("chicken_cluck", "chicken_cluck"), ("rooster", "rooster"),
):
    _sfx(f"creature_{_name}", creature, ["creature"], kind=_kind)
    _alias(_name, f"creature_{_name}")

# --- ambiences ---
for _kind, _name in (
    ("wind", "wind"), ("rain", "rain"), ("rain_light", "rain_light"),
    ("rain_tent", "rain_tent"), ("fire", "fire"), ("fireplace", "fireplace"),
    ("campfire", "campfire"), ("forest", "forest"), ("jungle", "jungle"),
    ("crowd", "crowd"), ("party", "party"), ("ocean", "ocean"), ("waves", "waves"),
    ("beach", "beach"), ("cave", "cave"), ("city", "city"), ("traffic", "traffic"),
    ("space", "space"), ("machine_room", "machine_room"), ("factory", "factory"),
    ("waterfall", "waterfall"), ("river", "river"), ("stream", "stream"),
    ("swamp", "swamp"), ("haunted", "haunted"), ("battle", "battle"),
    ("room_tone", "room_tone"), ("office", "office"), ("storm", "storm"),
    ("desert", "desert_wind"),
):
    _sfx(f"ambience_{_name}", ambience, ["ambience"], kind=_kind, dur=8.0)
    _alias(f"amb_{_name}", f"ambience_{_name}")

# --- textures ---
for _kind, _name in (
    ("gravel", "gravel"), ("snow_crunch", "snow_crunch"), ("grass", "grass"),
    ("water_splash", "water_splash"), ("glass_shatter", "glass_shatter"),
    ("paper", "paper"), ("fabric", "fabric"), ("metal_scrape", "metal_scrape"),
    ("wood_break", "wood_break"), ("rock_slide", "rock_slide"), ("sand", "sand"),
    ("mud", "mud"), ("ice_crack", "ice_crack"), ("bone_break", "bone_break"),
    ("sizzle", "sizzle"), ("sparks", "sparks"), ("steam", "steam"),
    ("magic_shimmer", "magic_shimmer"),
):
    _sfx(f"texture_{_name}", texture, ["texture"], kind=_kind)
_alias("shatter", "texture_glass_shatter")
_alias("splash", "texture_water_splash")
_alias("sparkle", "texture_magic_shimmer")

# --- stingers ---
_sfx("braam", stinger, ["stinger"], kind="braam", dur=2.6)
_sfx("sting", stinger, ["stinger"], kind="sting", dur=1.6)
_sfx("logo_chime", stinger, ["stinger"], kind="logo", dur=1.8)
_sfx("sub_drop", stinger, ["stinger"], kind="sub_drop", dur=1.8)
_sfx("orchestral_hit", stinger, ["stinger"], kind="orchestral_hit", dur=2.2)
_sfx("trailer_hit", stinger, ["stinger"], kind="trailer_hit", dur=2.4)
_sfx("transition_hit", stinger, ["stinger"], kind="transition", dur=1.6)
_sfx("tape_stop", stinger, ["stinger"], kind="tape_stop", dur=1.5)
_sfx("glitch", stinger, ["stinger"], kind="glitch", dur=0.8)
_sfx("tension_drone", stinger, ["stinger"], kind="tension", dur=4.0)

# --- foley ---
for _kind, _name in (
    ("door_open", "door_open"), ("door_close", "door_close"), ("lock", "lock"),
    ("knock", "knock"), ("drawer", "drawer"), ("window_break", "window_break"),
    ("paper", "paper"), ("keys", "keys"), ("coin", "coin"), ("glass_clink", "glass_clink"),
    ("camera", "camera"), ("water_pour", "water_pour"), ("chain", "chain"),
    ("switch", "switch"), ("zipper", "zipper"), ("balloon_pop", "balloon_pop"),
    ("whistle", "whistle"), ("heartbeat", "heartbeat"), ("breath", "breath"),
    ("clock_tick", "clock_tick"), ("phone_vibrate", "phone_vibrate"),
    ("match_light", "match_light"), ("candle_blow", "candle_blow"),
    ("steam_hiss", "steam_hiss"), ("hydraulic", "hydraulic"),
    ("elevator_ding", "elevator"), ("gate_close", "gate"), ("safe", "safe"),
    ("confetti_pop", "confetti"), ("applause", "applause"), ("laugh", "laugh"),
    ("cough", "cough"), ("hiccup", "hiccup"),
):
    _sfx(f"foley_{_name}", foley, ["foley"], kind=_kind, dur=0.8)
_alias("door", "foley_door_close")
_alias("applause", "foley_applause")
_alias("camera_shutter", "foley_camera")

# Generic aliases
_alias("hit", "impact")
_alias("boom_deep", "deep_boom")
_alias("explosion_large", "explosion_big")
_alias("glass_break", "texture_glass_shatter")
_alias("magic", "magic_cast")

# --- viral social media / YouTube creator SFX ---
_sfx("vine_boom", viral_sfx, ["viral", "impact", "boom"], kind="vine_boom", dur=1.2)
_sfx("bass_boost_hit", viral_sfx, ["viral", "impact", "boom"], kind="bass_boost_hit", dur=0.95)
_sfx("whoosh_hit", stinger, ["viral", "whoosh", "impact"], kind="whoosh_hit", dur=1.2)
_sfx("whoosh_swirl", viral_sfx, ["viral", "whoosh"], kind="whoosh_swirl", dur=1.1)
_sfx("bubble_pop", viral_sfx, ["viral", "ui", "pop"], kind="bubble_pop", dur=0.18)
_sfx("pop_crisp", viral_sfx, ["viral", "ui", "pop"], kind="pop_crisp", dur=0.14)
_sfx("cash_register", viral_sfx, ["viral", "foley", "chime"], kind="cash_register", dur=1.1)
_sfx("subscribe_bell", viral_sfx, ["viral", "chime", "ui"], kind="subscribe_bell", dur=1.6)
_sfx("record_scratch", viral_sfx, ["viral", "stinger"], kind="record_scratch", dur=0.65)
_sfx("vhs_rewind", viral_sfx, ["viral", "stinger"], kind="vhs_rewind", dur=1.1)
_sfx("censor_bleep", viral_sfx, ["viral", "ui"], kind="censor_bleep", dur=0.55)
_sfx("airhorn", viral_sfx, ["viral", "stinger"], kind="airhorn", dur=0.95)
_sfx("camera_flash", viral_sfx, ["viral", "foley"], kind="camera_flash", dur=0.7)
_sfx("keyboard_typing", viral_sfx, ["viral", "foley"], kind="keyboard_typing", dur=1.4)
_sfx("mouse_click", viral_sfx, ["viral", "ui", "foley"], kind="mouse_click", dur=0.14)
_sfx("discord_ping", viral_sfx, ["viral", "ui", "chime"], kind="discord_ping", dur=0.8)
_sfx("level_up", viral_sfx, ["viral", "chime"], kind="level_up", dur=1.5)
_sfx("achievement", viral_sfx, ["viral", "chime"], kind="achievement", dur=1.7)
_sfx("correct_chime", viral_sfx, ["viral", "ui", "chime"], kind="correct_chime", dur=0.85)
_sfx("wrong_buzzer", viral_sfx, ["viral", "ui"], kind="wrong_buzzer", dur=0.55)
_sfx("countdown_beep", viral_sfx, ["viral", "ui"], kind="countdown_beep", dur=0.22)
_sfx("drum_roll", viral_sfx, ["viral", "stinger"], kind="drum_roll", dur=1.8)
_sfx("riser_tension", viral_sfx, ["viral", "riser"], kind="riser_tension", dur=2.2)
_sfx("shimmer_swell", viral_sfx, ["viral", "riser", "chime"], kind="shimmer_swell", dur=2.4)
_sfx("heart_slowmo", viral_sfx, ["viral", "foley"], kind="heart_slowmo", dur=1.8)
_sfx("page_flip", viral_sfx, ["viral", "foley"], kind="page_flip", dur=0.35)
_sfx("marker_write", viral_sfx, ["viral", "foley"], kind="marker_write", dur=0.8)
_sfx("notification_modern", viral_sfx, ["viral", "ui", "chime"], kind="notification_modern", dur=0.95)
_sfx("bruh_horn", viral_sfx, ["viral", "comedy", "meme"], kind="bruh_horn", dur=0.85)
_sfx("sad_trombone", viral_sfx, ["viral", "comedy", "meme"], kind="sad_trombone", dur=1.65)
_sfx("tada_fanfare", viral_sfx, ["viral", "chime", "stinger"], kind="tada_fanfare", dur=1.6)
_sfx("sparkle_magic", viral_sfx, ["viral", "chime", "magic"], kind="sparkle_magic", dur=1.5)
_sfx("heartbeat_fast", viral_sfx, ["viral", "foley", "tension"], kind="heartbeat_fast", dur=1.8)
_sfx("applause_burst", viral_sfx, ["viral", "crowd", "comedy"], kind="applause_burst", dur=1.8)
_sfx("glass_shatter_hit", viral_sfx, ["viral", "impact", "glass"], kind="glass_shatter_hit", dur=1.1)
_sfx("glitch_transition", viral_sfx, ["viral", "transition", "glitch"], kind="glitch_transition", dur=0.75)
_sfx("whip_pan", viral_sfx, ["viral", "transition", "whoosh"], kind="whip_pan", dur=0.45)
_sfx("swoosh_soft", viral_sfx, ["viral", "transition", "whoosh"], kind="swoosh_soft", dur=0.55)
_sfx("phone_vibrate", viral_sfx, ["viral", "ui", "foley"], kind="phone_vibrate", dur=1.0)
_sfx("sms_sent", viral_sfx, ["viral", "ui", "pop"], kind="sms_sent", dur=0.25)
_sfx("money_rain", viral_sfx, ["viral", "chime", "foley"], kind="money_rain", dur=1.2)
_sfx("slot_jackpot", viral_sfx, ["viral", "chime", "game"], kind="slot_jackpot", dur=1.4)
_sfx("boing_cartoon", viral_sfx, ["viral", "comedy", "meme"], kind="boing_cartoon", dur=0.65)
_sfx("bonk_hit", viral_sfx, ["viral", "comedy", "meme", "impact"], kind="bonk_hit", dur=0.35)
_sfx("slap_punch", viral_sfx, ["viral", "impact", "comedy"], kind="slap_punch", dur=0.4)
_sfx("thunder_crack", viral_sfx, ["viral", "impact", "weather"], kind="thunder_crack", dur=2.2)
_sfx("radio_tune", viral_sfx, ["viral", "transition", "glitch"], kind="radio_tune", dur=1.0)
_sfx("power_chord_hit", viral_sfx, ["viral", "impact", "stinger"], kind="power_chord_hit", dur=1.4)
_sfx("anvil_clang", viral_sfx, ["cinema", "impact", "metal"], kind="anvil_clang", dur=1.5)
_sfx("war_horn_blast", viral_sfx, ["cinema", "stinger", "brass"], kind="war_horn_blast", dur=2.6)
_sfx("dhol_slam", viral_sfx, ["cinema", "drum", "impact"], kind="dhol_slam", dur=0.9)
_sfx("taiko_boom", viral_sfx, ["cinema", "drum", "impact"], kind="taiko_boom", dur=1.4)
_sfx("crowd_stomp", viral_sfx, ["cinema", "impact", "crowd"], kind="crowd_stomp", dur=1.0)
_sfx("fire_roar", viral_sfx, ["cinema", "ambience", "impact"], kind="fire_roar", dur=2.4)
_alias("cha_ching", "cash_register")
_alias("bleep", "censor_bleep")
_alias("scratch", "record_scratch")
_alias("rewind", "vhs_rewind")
_alias("pop_bubble", "bubble_pop")
_alias("typing", "keyboard_typing")
_alias("correct", "correct_chime")
_alias("wrong", "wrong_buzzer")
_alias("buzzer", "wrong_buzzer")
_alias("levelup", "level_up")
_alias("bruh", "bruh_horn")
_alias("tada", "tada_fanfare")
_alias("sparkle", "sparkle_magic")
_alias("bonk", "bonk_hit")
_alias("slap", "slap_punch")
_alias("boing", "boing_cartoon")
_alias("whip", "whip_pan")

# --- viral creator ambiences ---
for _kind, _name in (
    ("vinyl", "vinyl"),
    ("lofi_room", "lofi_room"),
    ("cyberpunk_rain", "cyberpunk_rain"),
    ("coffee_shop", "coffee_shop"),
    ("night_crickets", "night_crickets"),
):
    _sfx(f"ambience_{_name}", ambience, ["ambience", "viral"], kind=_kind, dur=8.0)
    _alias(f"amb_{_name}", f"ambience_{_name}")


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def _default_duration(fn: Callable) -> float:
    try:
        p = inspect.signature(fn).parameters.get("dur")
        if p is not None and p.default is not inspect.Parameter.empty:
            return float(p.default)
    except (ValueError, TypeError):
        pass
    return 1.0


def generate_sfx(name: str, seed: int = 0, duration: float | None = None,
                 intensity: float = 1.0, sr: int = SR_DEFAULT, **overrides) -> np.ndarray:
    """Render a named SFX. Unknown names raise ``KeyError`` with suggestions.

    ``duration`` overrides the generator's default. ``intensity`` scales the
    output (clamped 0.05-2.0) before a safety peak normalisation. Extra
    keyword arguments are passed to the underlying generator.
    """
    key = ALIASES.get(name, name)
    if key not in SFX_LIBRARY:
        raise KeyError(f"unknown SFX {name!r}; use list_sfx() or sfx_catalog()")
    fn, defaults = SFX_LIBRARY[key]
    params = dict(defaults)
    params.update(overrides)
    default_dur = float(params.pop("dur", _default_duration(fn)))
    dur = float(duration) if duration is not None else default_dur
    audio = fn(sr=sr, seed=seed, dur=dur, **params)
    audio = as_stereo(np.asarray(audio, dtype=np.float64))
    audio *= clamp(intensity, 0.05, 2.0)
    from ..core.fx import limit_true_peak
    if peak(audio) > 0.72:
        audio = limit_true_peak(audio, sr, ceiling_db=-1.0, oversample=4)
        from ..core.util import db_to_lin
        from ..render.export import true_peak_db
        tp = true_peak_db(audio, sr)
        if tp > -1.0:
            audio = audio * db_to_lin(-1.0 - tp - 0.05)
    return fade_edges(audio, sr, 0.002, 0.02)


def list_sfx() -> list[str]:
    return sorted(SFX_LIBRARY)


def sfx_catalog() -> dict[str, dict]:
    """Machine-readable catalog: name, generator, default parameters, tags."""
    out = {}
    for name, (fn, params) in SFX_LIBRARY.items():
        out[name] = {
            "generator": getattr(fn, "__name__", "unknown"),
            "params": {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool, tuple, list))},
            "tags": SFX_TAGS.get(name, []),
            "aliases": [a for a, t in ALIASES.items() if t == name],
        }
    return out


def list_tags() -> dict[str, list[str]]:
    tags: dict[str, list[str]] = {}
    for name, ts in SFX_TAGS.items():
        for tag in ts:
            tags.setdefault(tag, []).append(name)
    return tags


def random_sfx(seed: int = 0, sr: int = SR_DEFAULT, categories: list[str] | None = None,
                duration: float | None = None) -> tuple[str, np.ndarray]:
    """Pick a random named SFX (optionally within categories) and render it."""
    rng = np.random.default_rng(seed if seed is not None else None)
    if categories:
        pool = [n for n, t in SFX_TAGS.items() if any(c in t for c in categories)]
    else:
        pool = list(SFX_LIBRARY)
    pool = pool or list(SFX_LIBRARY)
    name = str(rng.choice(pool))
    return name, generate_sfx(name, seed=seed, duration=duration, sr=sr)
