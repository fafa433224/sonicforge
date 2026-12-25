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

from ..core.dsp import exciter, high_shelf, highpass, low_shelf, lowpass, peaking, sweep_filter, tilt_eq
from ..core.fx import (
    _PB_REVERB_MAP,
    compress,
    convolve_reverb,
    delay,
    duck,
    limit,
    limit_true_peak,
    make_ir,
    multiband_duck,
    reverb,
    saturate,
    stereo_imager,
    transient_shaper,
    vinyl_crackle,
)
from ..core.pro_dsp import HAVE_PEDALBOARD, pedalboard_studio_polish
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
    use_pb_rev = HAVE_PEDALBOARD and (reverb_size in _PB_REVERB_MAP)

    for ti, track in enumerate(score.tracks):
        audio = render_track(track, sr, score.bpm, score.duration, seed + ti * 97)
        audio = apply_automation(audio, sr, score.bpm, track.automation)
        # Per-role spectral carving so every instrument occupies a clean frequency lane.
        if track.role == "drums":
            audio = transient_shaper(audio, sr, attack_gain=0.22, sustain_gain=-0.05)
            audio = highpass(audio, sr, 30.0, 0.707)
            audio = peaking(audio, sr, 280.0, -1.8, 1.0)
            audio = high_shelf(audio, sr, min(7200.0, sr * 0.42), 2.0, 0.7)
        elif track.role == "bass":
            audio = highpass(audio, sr, 26.0, 0.707)
            audio = peaking(audio, sr, 240.0, -1.8, 1.0)
            audio = peaking(audio, sr, 760.0, 2.2, 1.0)
            audio = lowpass(audio, sr, 1300.0, 0.707)
        elif track.role == "keys":
            audio = highpass(audio, sr, 105.0, 0.707)
            audio = peaking(audio, sr, 280.0, -2.4, 1.0)
            if has_lead:
                audio = peaking(audio, sr, 2500.0, -1.5, 1.2)
            else:
                audio = peaking(audio, sr, 2600.0, 1.4, 1.0)
            audio = high_shelf(audio, sr, min(6800.0, sr * 0.42), 1.4, 0.7)
        elif track.role == "pad":
            audio = highpass(audio, sr, 145.0, 0.707)
            audio = peaking(audio, sr, 300.0, -3.0, 1.0)
            if has_lead:
                audio = peaking(audio, sr, 2400.0, -2.2, 1.2)
            audio = high_shelf(audio, sr, min(6000.0, sr * 0.42), 2.0, 0.7)
        elif track.role in ("arp", "pluck"):
            audio = highpass(audio, sr, 165.0, 0.707)
            audio = peaking(audio, sr, 300.0, -1.6, 1.0)
            if has_lead:
                audio = peaking(audio, sr, 2600.0, -1.2, 1.3)
            audio = high_shelf(audio, sr, min(5500.0, sr * 0.42), 1.6, 0.7)
        elif track.role == "lead":
            audio = highpass(audio, sr, 175.0, 0.707)
            audio = peaking(audio, sr, 320.0, -1.6, 1.0)
            audio = peaking(audio, sr, 2650.0, 2.4, 0.9)
            audio = high_shelf(audio, sr, min(7000.0, sr * 0.42), 2.0, 0.7)
        else:
            audio = highpass(audio, sr, 34.0, 0.707)
        audio = audio * db_to_lin(track.gain_db)
        audio = pan_stereo(audio, track.pan)
        if track.send_reverb > 0:
            # Abbey Road reverb send: HPF mud & LPF hiss before smooth algorithmic hall.
            hp_fc = 380.0 if track.role == "bass" else 250.0
            send_src = lowpass(highpass(audio, sr, hp_fc, 0.7), sr, min(8500.0, sr * 0.42), 0.7)
            wet = reverb(send_src, sr, size=reverb_size, mix=1.0, decay=1.0, seed=seed)
            if use_pb_rev:
                wet = wet - send_src * 0.65
            audio = audio + wet * (track.send_reverb * 0.78)
        if track.send_delay > 0:
            # Tempo-synced ping-pong dotted-8th delay send.
            send_src = lowpass(highpass(audio, sr, 260.0, 0.7), sr, min(6800.0, sr * 0.42), 0.7)
            wet = delay(send_src, sr, time=0.32, feedback=0.32, mix=1.0,
                        damping=0.48, pingpong=True, bpm=score.bpm, sync_beats=0.75)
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

    # Master chain: clean sub, tonal clarity EQ, transparent single-stage glue, subtle warmth & air, true-peak ISP limit.
    total = highpass(total, sr, 28.0, 0.707)
    # Remove boxy mud and open up upper-mid presence/clarity across every genre.
    total = peaking(total, sr, 295.0, -2.0, 0.9)
    bright_v = max(0.0, min(1.0, float(master.get("brightness", 0.55))))
    total = peaking(total, sr, 2500.0, 1.6 + 0.9 * bright_v, 0.75)
    total = compress(total, sr, float(master.get("bus_threshold", -18.0)),
                     min(2.8, float(master.get("bus_ratio", 2.4))), attack=0.018,
                     release=0.18, knee_db=8.0)
    total = saturate(total, sr, drive_db=1.1, color="warm", mix=0.18, oversample=2)
    total = exciter(total, sr, cutoff=4200.0, amount=0.03 + 0.05 * bright_v, drive_amt=1.55)
    eq_high = float(master.get("eq_high", 0.0))
    air_shelf = eq_high + 1.4 * bright_v
    if abs(air_shelf) > 0.05:
        total = high_shelf(total, sr, min(8000.0, sr * 0.44), air_shelf, 0.68)
    # Keep JUCE polish focused on gentle shelf air only (avoids muddy double-compression/reverb).
    total = pedalboard_studio_polish(
        total, sr,
        reverb_wet=0.0,
        comp_ratio=1.0,
        air_db=0.8 if bright_v > 0.55 else 0.0,
        warm_db=0.0,
    )
    total = stereo_imager(total, sr, width=float(master.get("width", 1.16)), bass_mono_hz=125.0)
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
