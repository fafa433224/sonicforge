"""Mixdown and mastering: render tracks, sends, sidechain, bus and master chain.

The chain is deliberately transparent: per-track gain/pan, optional convolution
send and delay send, optional kick-keyed sidechain, bus compression, gentle
air EQ, short fades, loudness normalisation and a brickwall limiter. Every
stage is measurable with :func:`sonicforge.render.export.analyze`.
"""
from __future__ import annotations

import math
from typing import Union

import numpy as np

from ..core.dsp import exciter, high_shelf, highpass, lowpass, peaking, sweep_filter, tilt_eq
from ..core.fx import (
    compress,
    convolve_reverb,
    delay,
    duck,
    limit,
    limit_true_peak,
    make_ir,
    multiband_duck,
    saturate,
    stereo_imager,
    transient_shaper,
    vinyl_crackle,
)
from ..core.pro_dsp import pedalboard_studio_polish
from ..core.util import (
    SR_DEFAULT,
    as_stereo,
    db_to_lin,
    fade_edges,
    normalize,
    peak,
    place,
    samples,
)
from ..sfx.library import generate_sfx
from ..music.instruments import Track, render_track
from .composer import Score
from ..render.export import measure_lufs, normalize_lufs, true_peak_db


# --------------------------------------------------------------------------------------
# Automation / pan
# --------------------------------------------------------------------------------------
def apply_automation(audio: np.ndarray, sr: int, bpm: float,
                    points: list[tuple[float, float]]) -> np.ndarray:
    """Apply a piecewise-linear gain envelope in beats."""
    if not points or len(audio) == 0:
        return audio
    pts = sorted(points, key=lambda p: p[0])
    beats = np.array([p[0] for p in pts], dtype=np.float64)
    gains = np.array([p[1] for p in pts], dtype=np.float64)
    spb = 60.0 / bpm
    t_beats = np.arange(len(audio), dtype=np.float64) / sr / spb
    env = np.interp(t_beats, beats, gains, left=gains[0], right=gains[-1])
    out = audio * (env[:, None] if audio.ndim == 2 else env)
    return out.astype(np.float32)


def pan_stereo(x: np.ndarray, pan: float) -> np.ndarray:
    """Constant-power balance for a stereo buffer (0 = unchanged)."""
    if abs(pan) < 1e-9:
        return x
    p = max(-1.0, min(1.0, float(pan)))
    left = math.sqrt(max(0.0, 1.0 - p))
    right = math.sqrt(max(0.0, 1.0 + p))
    return (x * np.array([left, right], dtype=np.float64)).astype(np.float32)


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------
def render_score(score: Score, sr: int = SR_DEFAULT, stems: bool = False,
                 seed: int | None = None, verbose: bool = False) -> Union[np.ndarray, tuple[np.ndarray, dict]]:
    """Render a complete :class:`Score` to audio.

    Returns stereo float32 audio. With ``stems=True`` returns ``(master, stems)``
    where ``stems`` maps track names to post-gain/pre-master stereo buffers.
    """
    seed = int(seed if seed is not None else score.seed)
    n = samples(score.duration, sr)
    if n <= 0:
        return (np.zeros((1, 2), dtype=np.float32), {}) if stems else np.zeros((1, 2), dtype=np.float32)
    total = np.zeros((n, 2), dtype=np.float64)
    stem_out: dict[str, np.ndarray] = {}
    processed: list[tuple[Track, np.ndarray]] = []
    drums_audio: np.ndarray | None = None
    has_lead = any(t.role == "lead" for t in score.tracks)
    master = score.master
    reverb_size = master.get("reverb", "hall")
    ir = None
    if any(t.send_reverb > 0 for t in score.tracks):
        ir = make_ir(sr, reverb_size, decay=1.0, predelay=0.02, seed=seed)

    for ti, track in enumerate(score.tracks):
        audio = render_track(track, sr, score.bpm, score.duration, seed + ti * 97)
        audio = apply_automation(audio, sr, score.bpm, track.automation)
        # Spectral masking EQ & per-role punch so elements sit cleanly together.
        if track.role == "drums":
            audio = transient_shaper(audio, sr, attack_gain=0.18, sustain_gain=-0.04)
        elif track.role == "bass":
            audio = peaking(audio, sr, 820.0, 1.8, 1.0)
        elif track.role in ("pad", "keys"):
            audio = peaking(audio, sr, 260.0, -2.5, 1.1)
            if has_lead:
                audio = peaking(audio, sr, 2400.0, -1.6, 1.2)
        elif track.role == "arp" and has_lead:
            audio = peaking(audio, sr, 2600.0, -1.2, 1.3)
        elif track.role == "lead":
            audio = peaking(audio, sr, 2900.0, 1.8, 1.0)
        audio = audio * db_to_lin(track.gain_db)
        audio = pan_stereo(audio, track.pan)
        audio = highpass(audio, sr, 22.0 if track.role == "bass" else 28.0, 0.7)
        if track.send_reverb > 0 and ir is not None:
            # High-pass send at ~220 Hz to prevent low-end mud.
            send_src = highpass(audio, sr, 220.0, 0.7) if track.role != "bass" else highpass(audio, sr, 380.0, 0.7)
            wet = convolve_reverb(send_src, sr, ir, 1.0)
            audio = audio + wet * track.send_reverb
        if track.send_delay > 0:
            # Tempo-synced ping-pong dotted-8th delay send.
            send_src = highpass(audio, sr, 240.0, 0.7)
            wet = delay(send_src, sr, time=0.32, feedback=0.34, mix=1.0,
                        damping=0.45, pingpong=True, bpm=score.bpm, sync_beats=0.75)
            audio = audio + wet * track.send_delay
        if track.role == "drums":
            drums_audio = audio
        processed.append((track, audio))
        stem_out[track.name] = audio
        total += audio
        if verbose:
            print(f"  rendered {track.name} ({track.role}, {len(track.events)} events)")

    # Kick-keyed multiband sidechain: carves low-end space cleanly while keeping top-end airy.
    sc = float(master.get("sidechain", 0.0))
    if sc > 0 and drums_audio is not None:
        any_explicit = any(t.sidechain for t, _ in processed)
        key = lowpass(drums_audio, sr, 140.0, 0.7)
        for i, (track, audio) in enumerate(processed):
            should_duck = track.sidechain if any_explicit else track.role in ("bass", "pad", "arp", "keys")
            if should_duck and track.role != "drums":
                if track.role == "bass":
                    audio = duck(audio, key, sr, depth=min(0.85, sc * 0.9),
                                 attack=0.004, release=0.12)
                else:
                    audio = multiband_duck(audio, key, sr, split_hz=230.0,
                                           low_depth=min(0.86, sc * 0.92),
                                           high_depth=min(0.32, sc * 0.34),
                                           attack=0.004, release=0.13)
                processed[i] = (track, audio)
                stem_out[track.name] = audio
        total = np.zeros((n, 2), dtype=np.float64)
        for _, audio in processed:
            total += audio

    # Optional subtle vinyl crackle ambience bed for lo-fi / true-crime genres.
    if master.get("vinyl"):
        crackle = vinyl_crackle(n, sr, dust=0.35, hiss=0.05, seed=seed + 777)
        total += crackle * 0.14

    # Optional macro filter sweep on intro/build/break for dynamic viral tension.
    if master.get("macro_filter") and score.duration >= 6.0:
        b_intro = int(n * 0.22)
        if b_intro > 64:
            total[:b_intro] = sweep_filter(total[:b_intro], sr, 1400.0, min(16000.0, sr * 0.44), "lowpass", 0.72)

    # Optional pre-drop micro-breath before main_2 (keeps risers/impacts ringing over it).
    if master.get("pre_drop_breath") and score.duration >= 10.0:
        drop_sec = score.bars * 4.0 * 0.625 * (60.0 / score.bpm)
        gap_end = min(n, samples(drop_sec, sr))
        gap_len = max(64, int(0.32 * (60.0 / score.bpm) * sr))
        gap_start = max(0, gap_end - gap_len)
        if gap_end > gap_start + 32:
            env = np.linspace(1.0, 0.08, gap_end - gap_start)
            total[gap_start:gap_end] *= env[:, None]

    # FX layer (risers, impacts, braams, sub drops).
    for ev in score.fx:
        params = dict(ev.get("params", {}))
        dur = params.pop("dur", None)
        try:
            fx = generate_sfx(ev["name"], seed=seed + int(ev["at"] * 1000) + 13,
                              duration=dur, sr=sr, **params)
        except KeyError:
            continue
        place(total, fx, samples(float(ev["at"]), sr), float(ev.get("gain", 0.25)))

    # Master chain: clean sub, glue compression, oversampled warmth, harmonic air, optional JUCE polish, loudness & true-peak ISP limit.
    total = highpass(total, sr, 24.0, 0.7)
    total = compress(total, sr, float(master.get("bus_threshold", -18.0)),
                     float(master.get("bus_ratio", 2.5)), attack=0.012,
                     release=0.16, knee_db=6.0)
    total = saturate(total, sr, drive_db=1.8, color="warm", mix=0.30, oversample=2)
    bright_v = float(master.get("brightness", 0.55))
    total = exciter(total, sr, cutoff=3800.0, amount=0.07 + 0.13 * max(0.0, min(1.0, bright_v)))
    eq_high = float(master.get("eq_high", 0.0))
    if abs(eq_high) > 0.05:
        total = high_shelf(total, sr, min(8000.0, sr * 0.45), eq_high, 0.7)
    # Subtle optional JUCE studio polish (transparent no-op if pedalboard isn't installed).
    total = pedalboard_studio_polish(
        total, sr,
        reverb_wet=float(master.get("glue_reverb", 0.04)),
        room_size=0.42,
        comp_threshold_db=-14.0,
        comp_ratio=1.6,
        air_db=0.6 if bright_v > 0.6 else 0.0,
        warm_db=0.5,
    )
    total = stereo_imager(total, sr, width=float(master.get("width", 1.14)), bass_mono_hz=120.0)
    total = fade_edges(total, sr, 0.02, min(0.5, max(0.05, score.duration * 0.06)))
    target = float(master.get("lufs", -14.0))
    ceiling = float(master.get("ceiling", 0.95))
    if measure_lufs(total, sr) > -70.0:
        total = normalize_lufs(total, sr, target, ceiling)
    tp_target = float(master.get("true_peak", -1.0))
    total = limit_true_peak(total, sr, ceiling_db=tp_target, oversample=4)
    tp = true_peak_db(total, sr)
    if tp > tp_target:
        total = total * db_to_lin(tp_target - tp - 0.05)
    total = as_stereo(total.astype(np.float32))
    if verbose:
        from ..render.export import analyze
        print(f"  master: {analyze(total, sr)}")
    if stems:
        return total, stem_out
    return total


def render_and_export(score: Score, path: str, sr: int = SR_DEFAULT,
                      fmt: str = "wav", bitrate: str = "192k",
                      stems_dir: str | None = None, verbose: bool = False) -> dict:
    """Render a score, export the master and optionally the stems."""
    from ..render.export import analyze, export_audio, export_stems
    if stems_dir:
        audio, stems = render_score(score, sr=sr, stems=True, verbose=verbose)
        export_stems(stems_dir, stems, sr, fmt="wav", bitrate=bitrate)
    else:
        audio = render_score(score, sr=sr, verbose=verbose)
    out = export_audio(path, audio, sr, fmt=fmt, bitrate=bitrate, seed=score.seed)
    return {"path": str(out), "analysis": analyze(audio, sr), "stems": stems_dir or None}
