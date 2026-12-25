"""Generative composer: turns a genre/mood/duration brief into a multi-track score.

The composer never reuses a fixed MIDI template. For every seed it builds a new
progression, melody, bass line, drum performance, arrangement arc and FX plan,
then hands the tracks to :mod:`sonicforge.music.mixdown` for rendering.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np

from ..core.util import NOTE_NAMES, clamp, make_rng
from .genres import GENRES, get_genres, get_moods, resolve_genre, resolve_mood
from .instruments import Track
from .theory import (
    DrumEvent,
    Note,
    bars_for_duration,
    generate_arp,
    generate_bass,
    generate_comping,
    generate_drums,
    generate_melody,
    generate_pads,
    generate_progression,
    humanize,
    key_root,
    resolve_scale,
    scale_pcs,
)


# --------------------------------------------------------------------------------------
# Score
# --------------------------------------------------------------------------------------
@dataclass
class Score:
    bpm: float
    beats_per_bar: float
    bars: int
    duration: float
    key_root: int
    scale: str
    genre: str
    mood: str
    seed: int
    tracks: list[Track]
    fx: list[dict] = field(default_factory=list)
    sections: list[dict] = field(default_factory=list)
    master: dict = field(default_factory=dict)
    title: str = ""
    markers: list[dict] = field(default_factory=list)

    def export_markers(self, path: str) -> str:
        """Write beat, section, drop, and FX sync markers as JSON for video editors."""
        import json
        from pathlib import Path
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "title": self.title,
            "bpm": round(self.bpm, 3),
            "duration": round(self.duration, 4),
            "bars": self.bars,
            "genre": self.genre,
            "mood": self.mood,
            "markers": self.markers,
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return str(out)

    def to_dict(self) -> dict:
        return {
            "bpm": self.bpm,
            "beats_per_bar": self.beats_per_bar,
            "bars": self.bars,
            "duration": self.duration,
            "key": NOTE_NAMES[self.key_root % 12],
            "scale": self.scale,
            "genre": self.genre,
            "mood": self.mood,
            "seed": self.seed,
            "title": self.title,
            "sections": self.sections,
            "markers": self.markers,
            "master": self.master,
            "fx": self.fx,
            "tracks": [
                {
                    "name": t.name,
                    "instrument": t.instrument,
                    "role": t.role,
                    "gain_db": t.gain_db,
                    "pan": t.pan,
                    "reverb": t.send_reverb,
                    "delay": t.send_delay,
                    "sidechain": t.sidechain,
                    "automation": t.automation,
                    "events": [asdict(e) for e in t.events],
                }
                for t in self.tracks
            ],
        }


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _parse_key(key: str | None) -> int | None:
    if not key:
        return None
    m = re.match(r"^([A-Ga-g])([#b]?)", key.strip())
    if not m:
        return None
    name = (m.group(1).upper() + m.group(2)).replace("b", "b")
    return key_root(name)


def _sections(total_beats: float, arc: Sequence[float]) -> list[dict]:
    bounds = (0.0, 0.125, 0.25, 0.5, 0.625, 0.875, 1.0)
    names = ("intro", "build", "main", "break", "main_2", "outro")
    out = []
    for i in range(6):
        out.append({
            "name": names[i],
            "start_beat": bounds[i] * total_beats,
            "end_beat": bounds[i + 1] * total_beats,
            "energy": float(arc[i]) if i < len(arc) else 1.0,
        })
    return out


def _automation(role: str, total_beats: float, arc: Sequence[float]) -> list[tuple[float, float]]:
    bounds = (0.0, 0.125, 0.25, 0.5, 0.625, 0.875, 1.0)
    mult = {
        "pad":      (0.55, 0.75, 1.0, 0.7, 1.0, 0.55),
        "bass":     (0.0, 0.65, 1.0, 0.25, 1.0, 0.35),
        "drums":    (0.0, 0.55, 1.0, 0.25, 1.0, 0.25),
        "arp":      (0.0, 0.55, 1.0, 0.45, 1.0, 0.35),
        "lead":     (0.0, 0.35, 1.0, 0.0, 1.0, 0.35),
        "keys":     (0.45, 0.65, 1.0, 0.6, 1.0, 0.45),
        "texture":  (0.55, 0.7, 0.85, 0.55, 0.85, 0.5),
        "hit":      (0.0, 0.5, 0.9, 0.0, 0.9, 0.0),
        "pluck":    (0.3, 0.55, 0.9, 0.4, 0.9, 0.3),
    }.get(role, (0.6, 0.7, 1.0, 0.6, 1.0, 0.5))
    points = []
    for i in range(6):
        start = bounds[i] * total_beats
        end = bounds[i + 1] * total_beats
        g = mult[i] * (0.55 + 0.45 * (arc[i] if i < len(arc) else 1.0))
        prev_g = (
            mult[i - 1] * (0.55 + 0.45 * (arc[i - 1] if i - 1 < len(arc) else 1.0))
            if i > 0 else g
        )
        # Short ramp-in avoids harsh step pops between sections.
        ramp = min(0.5, (end - start) * 0.15)
        if i > 0 and ramp > 0:
            points.append((start, prev_g))
            points.append((start + ramp, g))
        else:
            points.append((start, g))
        if i < 5:
            points.append((max(start + ramp, end - 0.05), g))
        else:
            # Smooth outro taper rather than an instantaneous cliff drop.
            fade_len = min(4.0, (end - start) * 0.5)
            points.append((max(start, end - fade_len), g))
            points.append((end, 0.0))
    return points


def _apply_automation(audio: np.ndarray, sr: int, bpm: float,
                      points: list[tuple[float, float]]) -> np.ndarray:
    if not points:
        return audio
    n = len(audio)
    if n == 0:
        return audio
    beats = np.array([p[0] for p in points], dtype=np.float64)
    gains = np.array([p[1] for p in points], dtype=np.float64)
    if np.any(np.diff(beats) < 0):
        order = np.argsort(beats, kind="stable")
        beats, gains = beats[order], gains[order]
    spb = 60.0 / bpm
    t_beats = np.arange(n, dtype=np.float64) / sr / spb
    env = np.interp(t_beats, beats, gains, left=gains[0], right=gains[-1])
    return (audio * env[:, None] if audio.ndim == 2 else audio * env).astype(np.float32)


def _generate_808(rng: np.random.Generator, chords: Sequence[dict], bars: int) -> list[Note]:
    """Trap/drill 808 line: long sub notes with occasional pitch slides."""
    events: list[Note] = []
    for bar in range(bars):
        chord = chords[bar % len(chords)]
        root = 36 + (chord["bass_pc"] % 12)
        bar_start = bar * 4.0
        events.append(Note(bar_start, 1.4, root, 0.9))
        if rng.random() < 0.6:
            events.append(Note(bar_start + 2.0, 1.2, root, 0.75))
        if rng.random() < 0.4:
            events.append(Note(bar_start + 3.0, 0.9, root, 0.6,
                               glide=float(rng.choice([-5, -3, 3, 5, 7]))))
    return events


# --------------------------------------------------------------------------------------
# Composer
# --------------------------------------------------------------------------------------
def compose(genre: str = "cinematic_score", mood: str = "epic", duration: float = 30.0,
           seed: int = 0, tempo: float | None = None, key: str | None = None,
           scale: str | None = None, energy: float | None = None,
           density: float | None = None, brightness: float | None = None,
           structure: Sequence[float] | None = None,
           instruments: list[dict] | None = None, **_) -> Score:
    """Compose a complete multi-track cue.

    Parameters
    ----------
    genre : str
        One of ``GENRES`` (see ``get_genres()``). Unknown names fall back to
        cinematic score with fuzzy matching.
    mood : str
        One of ``MOODS``; blends energy/brightness/density/tempo/scale/reverb.
    duration : float
        Target duration in seconds. The score is arranged to fill it; the
        renderer trims or pads to exactly this length.
    tempo, key, scale : optional overrides
        ``tempo`` in BPM, ``key`` like ``"D"``/``"F#"``/``"Dm"``, ``scale``
        like ``"minor"``, ``"dorian"``, ``"lydian"``.
    structure : sequence of 6 floats, optional
        Energy multipliers for intro/build/main/break/main-2/outro.
    instruments : list of dicts, optional
        Override the genre palette. Each dict needs ``name``, ``instrument``,
        ``role`` and optional ``gain_db``, ``pan``, ``reverb``, ``delay``,
        ``sidechain``, ``rate``, ``pattern``.
    """
    rng = make_rng(seed, "compose")
    genre_key, profile = resolve_genre(genre)
    mood_key = (mood or "").strip().lower().replace(" ", "_").replace("-", "_")
    mood_spec = resolve_mood(mood_key)

    scale_name = resolve_scale(
        scale or (profile["scale"] if profile.get("lock_scale") else (mood_spec.get("scale") or profile["scale"]))
    )
    root_pc = _parse_key(key)
    if root_pc is None:
        # Weighted common keys; darker moods bias toward flatter keys.
        choices = np.array([0, 2, 3, 5, 7, 9, 10])
        weights = np.array([1.2, 1.0, 0.7, 1.0, 1.1, 0.8, 0.7])
        root_pc = int(rng.choice(choices, p=weights / weights.sum()))

    tempo_lo, tempo_hi = profile["tempo"]
    tempo_mult = float(mood_spec.get("tempo_mult", 1.0))
    bpm = float(tempo if tempo else rng.uniform(tempo_lo, tempo_hi) * tempo_mult)
    bpm = clamp(bpm, 40.0, 220.0)

    base_energy = float(profile["energy"])
    base_density = float(profile["density"])
    base_bright = float(profile["brightness"])
    energy_v = float(energy if energy is not None else
                     base_energy + (float(mood_spec.get("energy", base_energy)) - base_energy) * 0.75)
    density_v = float(density if density is not None else
                      base_density + (float(mood_spec.get("density", base_density)) - base_density) * 0.75)
    bright_v = float(brightness if brightness is not None else
                     base_bright + (float(mood_spec.get("brightness", base_bright)) - base_bright) * 0.75)
    energy_v = clamp(energy_v, 0.05, 1.2)
    density_v = clamp(density_v, 0.05, 1.1)
    bright_v = clamp(bright_v, 0.0, 1.0)

    reverb = mood_spec.get("reverb", profile["reverb"])
    arc = list(structure) if structure and len(structure) == 6 else list(profile.get("arc", (0.4, 0.6, 1.0, 0.45, 1.0, 0.4)))

    bars = max(1, bars_for_duration(max(2.0, duration), bpm))
    total_beats = bars * 4.0
    chords = generate_progression(rng, root_pc, scale_name, bars,
                                  cadence=True, sevenths=bool(profile.get("sevenths", False)))

    sections = _sections(total_beats, arc)
    palette = instruments if instruments else profile["instruments"]
    tracks: list[Track] = []
    for spec in palette:
        role = spec.get("role", "pad")
        inst = spec.get("instrument", "string_pad")
        if role == "drums" and profile.get("drums") == "none":
            continue
        if role == "drums":
            events = generate_drums(rng, profile.get("drums", "pop"), bars,
                                    energy=energy_v, fills=True)
            events = humanize(events, bpm, rng, swing=profile.get("swing", 0.0),
                              timing_ms=6.0, vel_jitter=0.07)
        elif role == "bass":
            style = profile.get("bass", "root_fifth")
            if style == "808":
                events = _generate_808(rng, chords, bars)
                events = humanize(events, bpm, rng, swing=0.0, timing_ms=3.0)
            else:
                events = generate_bass(rng, chords, bars, style=style,
                                        octave=int(spec.get("octave", 36)))
                events = humanize(events, bpm, rng, swing=profile.get("swing", 0.0),
                                  timing_ms=5.0, vel_jitter=0.06)
        elif role == "pad":
            events = generate_pads(chords, bars, int(spec.get("low", 48)),
                                   int(spec.get("high", 76)), vel=0.45 + 0.1 * energy_v)
            events = humanize(events, bpm, rng, swing=0.0, timing_ms=3.0,
                              vel_jitter=0.04)
        elif role == "arp":
            events = generate_arp(rng, chords, bars, rate=float(spec.get("rate", 0.25)),
                                  octave=int(spec.get("octave", 60)),
                                  pattern=spec.get("pattern", "up"), vel=0.4 + 0.1 * energy_v)
            events = humanize(events, bpm, rng, swing=profile.get("swing", 0.0),
                              timing_ms=4.0, vel_jitter=0.06)
        elif role == "hit":
            events = []
            for bar in range(bars):
                if bar % 2 == 0:
                    events.append(Note(bar * 4.0, 2.5, 36 + (root_pc % 12), 0.75))
            events = humanize(events, bpm, rng, swing=0.0, timing_ms=4.0)
        elif role == "texture":
            events = generate_melody(rng, chords, scale_name, root_pc, bars,
                                     register=(72, 96), density=0.18, syncopation=0.1)
            events = [Note(e.start, e.dur * 1.5, e.midi, e.vel * 0.55) for e in events]
        elif role == "keys":
            reg = tuple(spec.get("register", (52, 74)))
            comp_style = spec.get("comp_style")
            if not comp_style:
                if genre_key in ("lofi_hiphop", "hip_hop", "podcast_bed", "amapiano"):
                    comp_style = "lofi"
                elif genre_key in ("house", "chill_house", "uk_garage", "hyperpop"):
                    comp_style = "house"
                elif genre_key in ("brazilian_phonk", "reggae"):
                    comp_style = "offbeat"
                elif genre_key in ("future_bass", "jersey_club", "tech_review", "vlog", "anime_hype", "boss_battle"):
                    comp_style = "bounce"
                else:
                    comp_style = "chords"
            events = generate_comping(rng, chords, bars, style=comp_style,
                                      register=reg, vel=0.5 + 0.14 * energy_v)
            events = humanize(events, bpm, rng, swing=profile.get("swing", 0.0) * 0.5,
                              timing_ms=8.0, vel_jitter=0.06)
        else:  # lead and any unknown role -> melody
            reg = tuple(spec.get("register", profile.get("melody_register", (60, 86))))
            events = generate_melody(rng, chords, scale_name, root_pc, bars,
                                     register=reg, density=0.4 + 0.35 * density_v,
                                     syncopation=0.25)
            events = humanize(events, bpm, rng, swing=profile.get("swing", 0.0),
                              timing_ms=10.0, vel_jitter=0.08)
        if not events:
            continue
        tracks.append(Track(
            name=spec.get("name", inst), instrument=inst, events=events,
            role=role, gain_db=float(spec.get("gain_db", 0.0)),
            pan=float(spec.get("pan", 0.0)),
            send_reverb=float(spec.get("reverb", 0.2)),
            send_delay=float(spec.get("delay", 0.0)),
            sidechain=bool(spec.get("sidechain", False)),
            params=dict(spec.get("params", {})),
            automation=_automation(role, total_beats, arc),
        ))

    # FX plan aligned to actual section boundaries: main (0.25) and main_2 (0.625).
    total_sec = total_beats * 60.0 / bpm
    fx: list[dict] = []
    electronic = genre_key in {
        "trap", "drill", "phonk", "brazilian_phonk", "meme_phonk", "house", "chill_house",
        "techno", "drum_and_bass", "synthwave", "synthwave_drive", "dark_synth", "cyberpunk",
        "hip_hop", "future_bass", "hyperpop", "jersey_club", "uk_garage",
        "amapiano", "tech_review", "fitness_hype", "luxury_fashion", "corporate_tech",
    }
    if genre_key in {"epic_trailer", "cinematic_score", "boss_battle", "horror_trailer", "mass_action"}:
        fx.append({"at": 0.0, "name": "braam" if genre_key != "mass_action" else "war_horn_blast",
                   "gain": 0.34, "params": {"dur": 2.5}})
    for boundary, name in ((0.25, "main"), (0.625, "main_2")):
        at = boundary * total_sec
        if electronic or genre_key in {"anime_hype", "motivational", "epic_trailer", "boss_battle", "mass_action"}:
            fx.append({"at": max(0.0, at - 1.4), "name": "riser_tension" if genre_key == "mass_action" else "riser",
                       "gain": 0.28, "params": {"dur": 1.4}})
        fx.append({"at": at, "name": "impact_deep" if genre_key == "mass_action" else ("impact" if not electronic else "impact_soft"),
                   "gain": 0.26 if genre_key == "mass_action" else 0.24, "params": {"dur": 0.9}})
    if electronic or genre_key == "mass_action":
        fx.append({"at": 0.625 * total_sec, "name": "sub_drop", "gain": 0.24,
                   "params": {"dur": 1.6}})
    if genre_key in {"horror", "true_crime", "horror_trailer"}:
        fx.append({"at": 0.0, "name": "sting", "gain": 0.24, "params": {"dur": 1.4}})
    fx = [e for e in fx if e["at"] < duration + 0.5]

    master = dict(profile.get("master", {}))
    master["reverb"] = reverb
    master["brightness"] = bright_v
    if profile.get("vinyl"):
        master["vinyl"] = True
    if electronic and duration >= 8.0:
        master.setdefault("macro_filter", True)
    if genre_key in {
        "phonk", "brazilian_phonk", "meme_phonk", "future_bass", "hyperpop",
        "jersey_club", "fitness_hype", "trap", "drill", "mass_action",
    }:
        if duration >= 10.0:
            master.setdefault("pre_drop_breath", True)
        master.setdefault("width", 1.28)
    # Blend user/mood brightness into subtle tilt EQ.
    base_eq_high = float(master.get("eq_high", 0.0))
    master["eq_high"] = base_eq_high + (bright_v - base_bright) * 4.0
    master.setdefault("lufs", -14.0)
    master.setdefault("ceiling", 0.95)
    master.setdefault("sidechain", 0.0)

    # Build creator video-edit sync markers (sections, drops, FX hits, bar downbeats).
    spb = 60.0 / bpm
    markers: list[dict] = []
    for sec in sections:
        t_sec = round(sec["start_beat"] * spb, 4)
        if t_sec <= duration:
            kind = "drop" if sec["name"] in ("main", "main_2") else "section"
            markers.append({"time": t_sec, "type": kind, "label": sec["name"]})
    for ev in fx:
        t_fx = round(float(ev["at"]), 4)
        if t_fx <= duration:
            markers.append({"time": t_fx, "type": "fx", "label": ev["name"]})
    for bar in range(bars):
        t_bar = round(bar * 4.0 * spb, 4)
        if t_bar <= duration:
            markers.append({"time": t_bar, "type": "bar", "label": f"bar_{bar + 1}"})
    markers.sort(key=lambda m: m["time"])

    title = f"{mood_key.replace('_', ' ').title() or 'Cinematic'} {genre_key.replace('_', ' ').title()} Cue in {NOTE_NAMES[root_pc % 12]} {scale_name.replace('_', ' ').title()}"
    return Score(
        bpm=bpm, beats_per_bar=4.0, bars=bars, duration=float(duration),
        key_root=root_pc, scale=scale_name, genre=genre_key, mood=mood_key,
        seed=int(seed), tracks=tracks, fx=fx, sections=sections, master=master,
        title=title, markers=markers,
    )


def list_capabilities() -> dict:
    from .theory import DRUM_STYLES, SCALES
    return {
        "genres": get_genres(),
        "moods": get_moods(),
        "scales": sorted(SCALES),
        "drum_styles": sorted(DRUM_STYLES),
    }
