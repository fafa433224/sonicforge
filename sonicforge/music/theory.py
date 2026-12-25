"""Music theory and generative composition primitives.

The goal is *musical*, not random: functional-harmony transition tables choose
chord progressions, voice leading keeps parts smooth, melodies follow contour
and motif rules, and every event is humanised with timing and velocity jitter.
Everything is seeded, so a cue is reproducible while still feeling performed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Iterable, Sequence

import numpy as np

from ..core.util import NOTE_NAMES, clamp, make_rng, midi_to_freq


# --------------------------------------------------------------------------------------
# Event types
# --------------------------------------------------------------------------------------
@dataclass
class Note:
    """A pitched note on a beat timeline (beats are quarter notes)."""
    start: float          # absolute beats
    dur: float            # beats
    midi: int
    vel: float = 0.8
    pan: float = 0.0
    glide: float | None = None


@dataclass
class DrumEvent:
    start: float          # absolute beats
    name: str             # kick, snare, hat, openhat, clap, tom_low, ...
    vel: float = 0.8
    pan: float = 0.0
    dur: float = 0.25


# --------------------------------------------------------------------------------------
# Scales
# --------------------------------------------------------------------------------------
SCALES: dict[str, tuple[int, ...]] = {
    "major":            (0, 2, 4, 5, 7, 9, 11),
    "minor":            (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor":   (0, 2, 3, 5, 7, 8, 11),
    "melodic_minor":     (0, 2, 3, 5, 7, 9, 11),
    "dorian":            (0, 2, 3, 5, 7, 9, 10),
    "phrygian":          (0, 1, 3, 5, 7, 8, 10),
    "lydian":            (0, 2, 4, 6, 7, 9, 11),
    "mixolydian":        (0, 2, 4, 5, 7, 9, 10),
    "aeolian":           (0, 2, 3, 5, 7, 8, 10),
    "locrian":           (0, 1, 3, 5, 6, 8, 10),
    "pentatonic_major":  (0, 2, 4, 7, 9),
    "pentatonic_minor":  (0, 3, 5, 7, 10),
    "blues":             (0, 3, 5, 6, 7, 10),
    "whole_tone":        (0, 2, 4, 6, 8, 10),
    "diminished":        (0, 2, 3, 5, 6, 8, 9, 11),
    "phrygian_dominant": (0, 1, 4, 5, 7, 8, 10),
    "hungarian_minor":   (0, 2, 3, 6, 7, 8, 11),
    "hirajoshi":         (0, 2, 3, 7, 8),
    "in_scale":          (0, 1, 5, 7, 8),
    "yo":                (0, 2, 5, 7, 9),
    "major_pentatonic":  (0, 2, 4, 7, 9),
    "minor_pentatonic":  (0, 3, 5, 7, 10),
}
SCALE_ALIASES = {
    "min": "minor", "maj": "major", "nat_minor": "minor", "natural_minor": "minor",
    "harm_minor": "harmonic_minor", "mel_minor": "melodic_minor",
    "penta_major": "pentatonic_major", "penta_minor": "pentatonic_minor",
    "pentatonic": "pentatonic_minor", "gypsy": "hungarian_minor",
    "spanish": "phrygian_dominant", "jewish": "phrygian_dominant",
    "rock": "blues", "major_blues": "blues",
}

# Chord quality -> semitone intervals from root.
CHORD_TYPES: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "dom7": (0, 4, 7, 10),
    "dim7": (0, 3, 6, 9),
    "dimMaj7": (0, 3, 6, 11),
    "m7b5": (0, 3, 6, 10),
    "mMaj7": (0, 3, 7, 11),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "7sus4": (0, 5, 7, 10),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "6/9": (0, 4, 7, 9, 14),
    "add9": (0, 4, 7, 14),
    "madd9": (0, 3, 7, 14),
    "9": (0, 4, 7, 10, 14),
    "maj9": (0, 4, 7, 11, 14),
    "min9": (0, 3, 7, 10, 14),
    "11": (0, 4, 7, 10, 14, 17),
    "13": (0, 4, 7, 10, 14, 17, 21),
    "7b9": (0, 4, 7, 10, 13),
    "7#5": (0, 4, 8, 10),
    "7#9": (0, 4, 7, 10, 15),
    "maj7#11": (0, 4, 7, 11, 18),
    "aug7": (0, 4, 8, 10),
    "power": (0, 7),
    "octave": (0, 12),
}
SUFFIX = {
    "maj": "", "min": "m", "dim": "dim", "aug": "aug", "maj7": "maj7",
    "min7": "m7", "dom7": "7", "dim7": "dim7", "dimMaj7": "dim(maj7)",
    "m7b5": "m7b5", "mMaj7": "m(maj7)", "sus2": "sus2", "sus4": "sus4",
    "7sus4": "7sus4", "6": "6", "m6": "m6", "6/9": "6/9", "add9": "add9",
    "madd9": "m(add9)", "9": "9", "maj9": "maj9", "min9": "m9", "11": "11",
    "13": "13", "7b9": "7b9", "7#5": "7#5", "7#9": "7#9", "maj7#11": "maj7#11",
    "aug7": "aug7", "power": "5", "octave": "8",
}


def resolve_scale(name: str) -> str:
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    key = SCALE_ALIASES.get(key, key)
    return key if key in SCALES else "minor"


def scale_pcs(root_pc: int, scale_name: str) -> list[int]:
    root_pc = int(root_pc) % 12
    return [(root_pc + iv) % 12 for iv in SCALES[resolve_scale(scale_name)]]


def scale_notes_midi(root_pc: int, scale_name: str, low: int = 48, high: int = 84) -> list[int]:
    pcs = set(scale_pcs(root_pc, scale_name))
    return [m for m in range(int(low), int(high) + 1) if m % 12 in pcs]


def note_name(pc: int, octave: int | None = None) -> str:
    name = NOTE_NAMES[int(pc) % 12]
    return name if octave is None else f"{name}{octave}"


def key_root(name: str) -> int:
    return {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
            "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10,
            "Bb": 10, "B": 11}.get(name.strip().capitalize(), 0)


def _quality(third: int, fifth: int, seventh: int | None) -> str:
    if third == 4 and fifth == 7:
        base = "maj"
    elif third == 3 and fifth == 7:
        base = "min"
    elif third == 3 and fifth == 6:
        base = "dim"
    elif third == 4 and fifth == 8:
        base = "aug"
    else:
        base = "min" if third == 3 else "maj"
    if seventh is None:
        return base
    if seventh == 11:
        return {"maj": "maj7", "min": "mMaj7", "dim": "dimMaj7", "aug": "aug7"}[base]
    if seventh == 10:
        return {"maj": "dom7", "min": "min7", "dim": "m7b5", "aug": "aug7"}[base]
    if seventh == 9:
        return "6" if base == "maj" else "m6"
    if seventh == 8:
        return "aug7"
    return base


def chord_from_degree(root_pc: int, scale_name: str, degree: int,
                      sevenths: bool = False) -> dict:
    """Build a diatonic chord on a scale degree (0 = tonic)."""
    pcs = scale_pcs(root_pc, scale_name)
    d = int(degree) % 7
    root = pcs[d]
    third = (pcs[(d + 2) % 7] - root) % 12
    fifth = (pcs[(d + 4) % 7] - root) % 12
    seventh = (pcs[(d + 6) % 7] - root) % 12 if sevenths else None
    quality = _quality(third, fifth, seventh)
    intervals = CHORD_TYPES.get(quality, (0, 4 if third == 4 else 3, 7))
    chord_pcs = [(root + iv) % 12 for iv in intervals]
    return {
        "degree": d,
        "root_pc": root,
        "quality": quality,
        "pcs": chord_pcs,
        "intervals": list(intervals),
        "bass_pc": root,
        "symbol": f"{NOTE_NAMES[root]}{SUFFIX.get(quality, '')}",
        "roman": roman_numeral(d, quality),
    }


def roman_numeral(degree: int, quality: str) -> str:
    names = ("I", "II", "III", "IV", "V", "VI", "VII")
    name = names[int(degree) % 7]
    if quality.startswith(("min", "dim", "m", "mMaj7", "m7b5", "m6", "m9")):
        name = name.lower()
    if quality.startswith("dim"):
        name += "°"
    return name


def chord_from_symbol(symbol: str) -> list[int]:
    """Very small chord-symbol parser: ``"Cmaj7"``, ``"Am"``, ``"F#m7b5"``."""
    s = symbol.strip()
    root = ""
    for i, ch in enumerate(s):
        if ch.isalpha() or ch in "#b":
            root += ch
        else:
            break
    root = root.replace("b", "b")
    pc = key_root(root) if root else 0
    rest = s[len(root):].replace(" ", "")
    for q, suf in sorted(SUFFIX.items(), key=lambda kv: -len(kv[1])):
        if suf and rest.startswith(suf):
            return [(pc + iv) % 12 for iv in CHORD_TYPES[q]]
    # Fallback: bare minor/major.
    if rest.startswith("m"):
        return [(pc + iv) % 12 for iv in CHORD_TYPES["min"]]
    return [(pc + iv) % 12 for iv in CHORD_TYPES["maj"]]


# --------------------------------------------------------------------------------------
# Progressions
# --------------------------------------------------------------------------------------
# Functional transition tables by tonic quality (major-ish / minor-ish).
_TRANSITIONS = {
    "major": {
        0: [4, 5, 3, 1, 2],
        1: [4, 0, 5],
        2: [5, 3, 0],
        3: [0, 4, 1, 5],
        4: [0, 5, 3, 1],
        5: [3, 1, 4, 0],
        6: [0, 4, 5],
    },
    "minor": {
        0: [5, 6, 3, 4, 2],
        1: [4, 0, 6],
        2: [5, 3, 6, 0],
        3: [0, 6, 4, 1],
        4: [0, 5, 3],
        5: [2, 3, 6, 0],
        6: [0, 5, 3],
    },
}


def _family(scale_name: str) -> str:
    pcs = scale_pcs(0, scale_name)
    return "major" if 4 in pcs else "minor"


_VIRAL_PROGRESSIONS = {
    "major": [
        (0, 4, 5, 3),  # I - V - vi - IV (pop/vlog/uplift anthem)
        (5, 3, 0, 4),  # vi - IV - I - V (emotional viral hook)
        (0, 5, 3, 4),  # I - vi - IV - V (classic nostalgic)
        (3, 0, 4, 5),  # IV - I - V - vi (cinematic lift)
        (0, 2, 3, 4),  # I - iii - IV - V (bright anime/corporate)
        (1, 4, 0, 5),  # ii - V - I - vi (smooth jazz/lofi)
        (3, 4, 2, 5),  # IV - V - iii - vi (royal road / J-pop / anime hype)
    ],
    "minor": [
        (0, 5, 2, 6),  # i - VI - III - VII (epic viral minor)
        (0, 6, 5, 4),  # i - VII - VI - V (Andalusian / phonk / hype)
        (0, 3, 6, 2),  # i - iv - VII - III (dramatic cinematic)
        (0, 5, 3, 4),  # i - VI - iv - v (emotional trap/rnb)
        (0, 6, 5, 6),  # i - VII - VI - VII (driving synthwave/action)
        (0, 3, 5, 4),  # i - iv - VI - v (dark drill/trap)
        (5, 6, 0, 0),  # VI - VII - i - i (heroic resolve)
    ],
    "phrygian": [
        (0, 1, 0, 6),  # i - II - i - VII (menacing phonk/cyberpunk/drill)
        (0, 1, 6, 0),  # i - II - VII - i (dark tension)
        (0, 5, 1, 0),  # i - VI - II - i (exotic cinematic)
    ],
    "dorian": [
        (0, 3, 0, 3),  # i - IV - i - IV (smooth lofi/house/amapiano)
        (0, 2, 3, 0),  # i - III - IV - i (soulful rnb/garage)
        (0, 6, 3, 0),  # i - VII - IV - i (groovy funk/chill)
    ],
}


def generate_progression(rng: np.random.Generator, root_pc: int, scale_name: str,
                         length: int = 4, cadence: bool = True,
                         sevenths: bool = False) -> list[dict]:
    """Generate a functional chord progression (one chord per bar).

    For cues of 4+ bars, builds a catchy repeating 4-bar viral hook loop
    (with subtle turnaround variation) instead of a wandering random walk.
    Always resolves to the tonic when ``cadence=True``.
    """
    n_bars = max(1, int(length))
    res_scale = resolve_scale(scale_name)
    family = _family(res_scale)

    if n_bars >= 4:
        if res_scale in ("phrygian", "phrygian_dominant") and rng.random() < 0.75:
            bank = _VIRAL_PROGRESSIONS["phrygian"]
        elif res_scale == "dorian" and rng.random() < 0.75:
            bank = _VIRAL_PROGRESSIONS["dorian"]
        else:
            bank = _VIRAL_PROGRESSIONS[family]
        base = list(bank[int(rng.integers(0, len(bank)))])
        degrees: list[int] = []
        for i in range(n_bars):
            d = base[i % 4]
            if i % 8 == 7 and not (cadence and i == n_bars - 1):
                d = 4 if family == "major" else int(rng.choice([4, 6]))
            degrees.append(d)
    else:
        table = _TRANSITIONS[family]
        degree = 0
        degrees = []
        for i in range(n_bars):
            degrees.append(degree)
            if i == n_bars - 1:
                break
            options = [d for d in table.get(degree, [0]) if d != degree] or [0]
            weights = [1.0] * len(options)
            if cadence and i == n_bars - 2:
                if 4 in options:
                    weights[options.index(4)] = 2.0
                if 3 in options:
                    weights[options.index(3)] = 1.5
            degree = int(rng.choice(options, p=np.array(weights) / sum(weights)))

    if cadence and len(degrees) > 1:
        degrees[-1] = 0
    return [chord_from_degree(root_pc, res_scale, d, sevenths) for d in degrees]


# --------------------------------------------------------------------------------------
# Voice leading
# --------------------------------------------------------------------------------------
def _midi_for_pc(pc: int, low: int, high: int) -> list[int]:
    return [m for m in range(int(low), int(high) + 1) if m % 12 == int(pc) % 12]


def voice_chord(chord_pcs: Sequence[int], bass_pc: int, prev: Sequence[int] | None = None,
                low: int = 48, high: int = 76) -> list[int]:
    """Choose a smooth voicing for a chord, given the previous voicing."""
    bass_candidates = _midi_for_pc(bass_pc, 36, 55)
    if not bass_candidates:
        bass_candidates = [36 + int(bass_pc) % 12]
    target_bass = prev[0] if prev else 43
    bass = min(bass_candidates, key=lambda m: abs(m - target_bass))
    notes = [bass]
    for pc in chord_pcs:
        if pc == bass % 12:
            continue
        cands = _midi_for_pc(pc, low, high)
        if not cands:
            continue
        if prev:
            score = lambda m: min(abs(m - p) for p in prev) + 0.03 * abs(m - (low + high) / 2)
        else:
            score = lambda m: abs(m - (low + high) / 2)
        notes.append(min(cands, key=score))
    if len(notes) < 3:
        notes.append(bass + 12)
    return sorted(set(notes))


# --------------------------------------------------------------------------------------
# Melody
# --------------------------------------------------------------------------------------
_MELODY_CELLS = {
    "sparse": ((0.0, 2.0), (2.0, 1.0), (3.0, 1.0)),
    "medium": ((0.0, 1.0), (1.0, 0.5), (1.5, 0.5), (2.0, 1.0), (3.0, 0.5), (3.5, 0.5)),
    "busy": ((0.0, 0.5), (0.5, 0.5), (1.0, 0.5), (1.5, 0.5),
             (2.0, 0.5), (2.5, 0.5), (3.0, 0.5), (3.5, 0.5)),
    "syncopated": ((0.0, 0.75), (0.75, 0.25), (1.5, 0.5), (2.0, 0.5), (3.0, 1.0)),
    "ballad": ((0.0, 1.5), (1.5, 0.5), (2.5, 1.5)),
    "anthemic": ((0.0, 1.0), (1.0, 1.0), (2.0, 2.0)),
}


def _choose_cells(rng: np.random.Generator, density: float, syncopation: float):
    pool = ["sparse", "medium", "busy", "syncopated", "ballad", "anthemic"]
    weights = [0.25, 0.3, 0.1, 0.12, 0.13, 0.1]
    weights[1] *= 0.6 + density
    weights[2] *= 0.4 + density * 1.2
    weights[3] *= 0.4 + syncopation * 1.6
    weights[0] *= 1.4 - density * 0.5
    name = str(rng.choice(pool, p=np.array(weights) / sum(weights)))
    cells = list(_MELODY_CELLS[name])
    if rng.random() < 0.35:
        # Drop or shorten a cell for breathing room.
        idx = int(rng.integers(0, len(cells)))
        cells.pop(idx)
    return cells


def _nearest_chord_tone(pcs: Sequence[int], center: float, low: int, high: int) -> int:
    cands = [m for m in range(low, high + 1) if m % 12 in pcs]
    if not cands:
        return int(clamp(round(center), low, high))
    return min(cands, key=lambda m: abs(m - center))


def _fit_scale(midi: int, pcs: Sequence[int], low: int, high: int) -> int:
    midi = int(clamp(round(midi), low, high))
    if midi % 12 in pcs:
        return midi
    best = min((m for m in range(low, high + 1) if m % 12 in pcs),
               key=lambda m: (abs(m - midi), m))
    return best


def generate_melody(rng: np.random.Generator, chords: Sequence[dict], scale_name: str,
                    root_pc: int, bars: int, register: tuple[int, int] = (60, 84),
                    density: float = 0.6, syncopation: float = 0.25,
                    motif: bool = True) -> list[Note]:
    """Generate a catchy, singable motif-driven melody following the chords."""
    low, high = register
    pcs_scale = scale_pcs(root_pc, scale_name)
    events: list[Note] = []
    prev: int | None = None
    base_cells = _choose_cells(rng, density, syncopation)
    alt_cells = _choose_cells(rng, density, syncopation)
    motif_steps: list[int] = [
        int(rng.choice([-3, -2, -2, -1, 0, 1, 1, 2, 2, 3, 4, -4]))
        for _ in range(max(len(base_cells), len(alt_cells)) + 2)
    ]

    for bar in range(int(bars)):
        chord = chords[bar % len(chords)]
        phrase_bar = bar % 4
        cells = (base_cells if phrase_bar in (0, 2) else alt_cells) if motif else _choose_cells(rng, density, syncopation)
        bar_start = bar * 4.0
        for ci, (beat, dur) in enumerate(cells):
            strong = abs(beat - round(beat)) < 1e-6
            if prev is None:
                midi = _nearest_chord_tone(chord["pcs"], (low + high) * 0.52, low, high)
            elif motif and phrase_bar == 2 and ci < len(motif_steps):
                cand = _fit_scale(prev + motif_steps[ci], pcs_scale, low, high)
                midi = _nearest_chord_tone(chord["pcs"], cand, low, high) if strong else cand
            elif strong and rng.random() < 0.72:
                midi = _nearest_chord_tone(chord["pcs"], prev, low, high)
            else:
                step = motif_steps[ci % len(motif_steps)] if motif else int(
                    rng.choice([-3, -2, -2, -1, -1, 1, 1, 2, 2, 3, 4, -4, 5, -5])
                )
                midi = _fit_scale(prev + step, pcs_scale, low, high)
            if phrase_bar == 3 and ci == len(cells) - 1:
                midi = _nearest_chord_tone(chord["pcs"], midi, low, high)
            if prev is not None and abs(midi - prev) > 9:
                midi = _fit_scale(prev + (2 if midi > prev else -2), pcs_scale, low, high)
            prev = midi
            vel = 0.68 + 0.12 * (1.0 if strong else 0.45) + rng.normal(0, 0.05)
            events.append(Note(bar_start + beat, max(0.25, dur * 0.92),
                               int(midi), clamp(vel, 0.15, 1.0)))
    return events


def generate_comping(rng: np.random.Generator, chords: Sequence[dict], bars: int,
                     style: str = "chords", register: tuple[int, int] = (52, 74),
                     vel: float = 0.58) -> list[Note]:
    """Generate rhythmic chord comping / broken chords so keys complement the lead."""
    low, high = register
    events: list[Note] = []
    prev: list[int] | None = None
    patterns = {
        "chords": ((0.0, 1.8), (2.0, 1.8)),
        "offbeat": ((0.5, 0.45), (1.5, 0.45), (2.5, 0.45), (3.5, 0.45)),
        "bounce": ((0.0, 0.7), (1.5, 0.45), (2.0, 0.7), (3.25, 0.55)),
        "lofi": ((0.0, 2.25), (2.5, 1.4)),
        "house": ((0.0, 0.4), (0.75, 0.4), (1.5, 0.4), (2.5, 0.4), (3.25, 0.4)),
        "broken": ((0.0, 0.9), (0.5, 0.9), (1.0, 0.9), (2.0, 0.9), (2.5, 0.9), (3.0, 0.9)),
    }
    pat = patterns.get(style, patterns["chords"])
    for bar in range(int(bars)):
        chord = chords[bar % len(chords)]
        voicing = voice_chord(chord["pcs"], chord["bass_pc"], prev, low, high)
        prev = voicing
        upper = voicing[1:] if len(voicing) > 3 else voicing
        bar_start = bar * 4.0
        if style == "broken" and upper:
            for i, (beat, dur) in enumerate(pat):
                midi = upper[i % len(upper)]
                v = clamp(vel * (0.95 if i % 3 == 0 else 0.75) + rng.normal(0, 0.04), 0.15, 1.0)
                events.append(Note(bar_start + beat, dur, int(midi), v,
                                   pan=float(np.clip(-0.18 + 0.12 * (i % len(upper)), -0.45, 0.45))))
        else:
            for bi, (beat, dur) in enumerate(pat):
                accent = 1.0 if bi == 0 else 0.82
                for vi, midi in enumerate(upper):
                    strum = vi * 0.014
                    v = clamp(vel * accent * (0.9 + 0.1 * (vi / max(len(upper), 1))) + rng.normal(0, 0.04), 0.15, 1.0)
                    events.append(Note(bar_start + beat + strum, max(0.2, dur - strum),
                                       int(midi), v, pan=float(np.clip(-0.2 + 0.15 * vi, -0.4, 0.4))))
    return events


# --------------------------------------------------------------------------------------
# Bass
# --------------------------------------------------------------------------------------
_BASS_STYLES = ("root_fifth", "walking", "syncopated", "sub", "arpeggio", "drone", "house_offbeat", "log_drum")


def generate_bass(rng: np.random.Generator, chords: Sequence[dict], bars: int,
                  style: str = "root_fifth", octave: int = 36) -> list[Note]:
    """Generate a bass line that supports the progression and genre."""
    if style not in _BASS_STYLES:
        style = "root_fifth"
    events: list[Note] = []
    for bar in range(int(bars)):
        chord = chords[bar % len(chords)]
        root = _midi_for_pc(chord["bass_pc"], octave, octave + 11)
        root = root[0] if root else 36
        fifth_pc = (chord["bass_pc"] + 7) % 12
        fifth = (_midi_for_pc(fifth_pc, octave, octave + 11) or [root + 7])[0]
        bar_start = bar * 4.0
        if style == "sub":
            events.append(Note(bar_start, 4.0, root, 0.85))
        elif style == "house_offbeat":
            for beat in (0.5, 1.5, 2.5, 3.5):
                midi = root if beat in (0.5, 1.5, 2.5) else (fifth if rng.random() < 0.4 else root)
                events.append(Note(bar_start + beat, 0.42, midi, 0.84))
        elif style == "log_drum":
            pattern = ((0.0, 0.65, root), (0.75, 0.45, root), (1.5, 0.5, fifth),
                       (2.5, 0.65, root), (3.25, 0.45, root + 12 if rng.random() < 0.35 else fifth))
            for beat, dur, midi in pattern:
                events.append(Note(bar_start + beat, dur, midi, 0.86 + rng.normal(0, 0.04)))
        elif style == "walking":
            for beat in range(4):
                if beat == 0:
                    midi = root
                elif beat == 2:
                    midi = fifth
                else:
                    chromatic = list(range(12))
                    midi = _fit_scale(root + int(rng.choice([-2, -1, 1, 2, 3])),
                                      chromatic, octave, octave + 12)
                events.append(Note(bar_start + beat, 0.95, midi, 0.78 + rng.normal(0, 0.04)))
        elif style == "syncopated":
            pattern = ((0.0, 1.0), (1.5, 0.5), (2.5, 0.5), (3.0, 1.0))
            for beat, dur in pattern:
                midi = root if beat in (0.0, 1.5) else fifth
                events.append(Note(bar_start + beat, dur * 0.9, midi, 0.78))
        elif style == "arpeggio":
            tones = [root, fifth, root + 12, fifth + 12]
            for i, beat in enumerate((0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)):
                midi = tones[i % len(tones)]
                events.append(Note(bar_start + beat, 0.45, midi, 0.62))
        elif style == "drone":
            events.append(Note(bar_start, 4.0, root, 0.7))
            events.append(Note(bar_start, 4.0, root + 12, 0.35))
        else:  # root_fifth
            events.append(Note(bar_start, 1.5, root, 0.82))
            events.append(Note(bar_start + 2.0, 1.2, fifth, 0.72))
            if rng.random() < 0.35:
                events.append(Note(bar_start + 3.5, 0.5, root, 0.55))
    return events


# --------------------------------------------------------------------------------------
# Pads / arpeggios
# --------------------------------------------------------------------------------------
def generate_pads(chords: Sequence[dict], bars: int, low: int = 48, high: int = 76,
                  vel: float = 0.5) -> list[Note]:
    """Sustained chord voicings, one per bar, with voice leading."""
    events: list[Note] = []
    prev: list[int] | None = None
    for bar in range(int(bars)):
        chord = chords[bar % len(chords)]
        voicing = voice_chord(chord["pcs"], chord["bass_pc"], prev, low, high)
        for midi in voicing:
            events.append(Note(bar * 4.0, 3.95, midi, vel + 0.05 * (midi - low) / max(high - low, 1)))
        prev = voicing
    return events


def generate_arp(rng: np.random.Generator, chords: Sequence[dict], bars: int,
                 rate: float = 0.25, octave: int = 60, pattern: str = "up",
                 vel: float = 0.45) -> list[Note]:
    """Arpeggio from chord tones in a two-octave window."""
    events: list[Note] = []
    for bar in range(int(bars)):
        chord = chords[bar % len(chords)]
        pool = sorted(m for m in range(octave, octave + 24) if m % 12 in chord["pcs"])
        if not pool:
            pool = [octave, octave + 7]
        if pattern == "down":
            seq = pool[::-1]
        elif pattern == "updown":
            seq = pool + pool[-2:0:-1]
        elif pattern == "random":
            seq = [pool[int(i)] for i in rng.integers(0, len(pool), size=len(pool) * 2)]
        else:
            seq = pool
        n_steps = int(4.0 / max(rate, 0.0625))
        for i in range(n_steps):
            midi = seq[i % len(seq)]
            beat = bar * 4.0 + i * rate
            accent = 1.0 if i % 4 == 0 else 0.8
            events.append(Note(beat, rate * 0.85, int(midi), clamp(vel * accent + rng.normal(0, 0.03), 0.1, 1.0)))
    return events


# --------------------------------------------------------------------------------------
# Drums
# --------------------------------------------------------------------------------------
# 16-step probability maps (one bar = 16 sixteenth notes).
DRUM_STYLES: dict[str, dict] = {
    "boom_bap": {
        "kick": {0: 0.95, 7: 0.55, 10: 0.45},
        "snare": {4: 1.0, 12: 1.0},
        "hat": {i: 0.55 for i in range(0, 16, 2)},
        "openhat": {6: 0.22, 14: 0.35},
        "swing": 0.10,
    },
    "trap": {
        "kick": {0: 0.95, 7: 0.45, 10: 0.4, 13: 0.15},
        "snare": {8: 1.0},
        "hat": {i: 0.8 for i in range(16)},
        "openhat": {14: 0.2},
        "rolls": True,
        "swing": 0.0,
    },
    "phonk": {
        "kick": {0: 0.95, 7: 0.5, 10: 0.55, 14: 0.2},
        "snare": {8: 1.0},
        "hat": {i: 0.75 for i in range(16)},
        "cowbell": {0: 0.8, 6: 0.4, 8: 0.8, 14: 0.4},
        "swing": 0.06,
    },
    "lofi": {
        "kick": {0: 0.9, 7: 0.5, 10: 0.3},
        "snare": {4: 1.0, 12: 1.0},
        "hat": {i: 0.45 for i in range(0, 16, 2)},
        "swing": 0.14,
    },
    "house": {
        "kick": {0: 1.0, 4: 1.0, 8: 1.0, 12: 1.0},
        "clap": {4: 1.0, 12: 1.0},
        "hat": {2: 0.6, 6: 0.6, 10: 0.6, 14: 0.6},
        "openhat": {2: 0.4, 6: 0.4, 10: 0.4, 14: 0.4},
        "swing": 0.0,
    },
    "techno": {
        "kick": {0: 1.0, 4: 1.0, 8: 1.0, 12: 1.0},
        "clap": {4: 0.8, 12: 0.8},
        "hat": {i: 0.5 for i in range(16)},
        "openhat": {2: 0.5, 6: 0.5, 10: 0.5, 14: 0.5},
        "swing": 0.0,
    },
    "dnb": {
        "kick": {0: 1.0, 10: 0.85},
        "snare": {4: 1.0, 12: 1.0},
        "hat": {i: 0.55 for i in range(16)},
        "ghost": True,
        "swing": 0.0,
    },
    "cinematic": {
        "kick": {0: 1.0, 8: 0.9},
        "snare": {12: 0.6},
        "tom_low": {0: 0.5, 6: 0.4, 10: 0.5},
        "tom_high": {6: 0.25, 14: 0.3},
        "cymbal": {0: 0.5, 8: 0.3, 12: 0.25},
        "swing": 0.0,
    },
    "pop": {
        "kick": {0: 0.95, 8: 0.9, 6: 0.3},
        "snare": {4: 1.0, 12: 1.0},
        "hat": {i: 0.5 for i in range(0, 16, 2)},
        "clap": {4: 0.5, 12: 0.5},
        "swing": 0.0,
    },
    "rock": {
        "kick": {0: 0.95, 6: 0.5, 10: 0.7},
        "snare": {4: 1.0, 12: 1.0},
        "hat": {i: 0.5 for i in range(0, 16, 2)},
        "crash": {0: 0.4},
        "swing": 0.0,
    },
    "afro": {
        "kick": {0: 0.9, 3: 0.6, 6: 0.7, 10: 0.8, 13: 0.4},
        "snare": {4: 0.7, 12: 0.8},
        "hat": {i: 0.4 for i in range(16)},
        "shaker": {i: 0.5 for i in range(0, 16, 2)},
        "swing": 0.08,
    },
    "jazz": {
        "kick": {0: 0.4, 10: 0.3},
        "snare": {4: 0.5, 12: 0.5, 7: 0.25, 15: 0.25},
        "ride": {i: 0.55 for i in range(0, 16, 2)},
        "swing": 0.22,
    },
    "reggae": {
        "kick": {0: 0.8, 8: 0.7},
        "snare": {4: 0.7, 12: 0.7},
        "rim": {2: 0.5, 6: 0.5, 10: 0.5, 14: 0.5},
        "hat": {i: 0.4 for i in range(0, 16, 2)},
        "swing": 0.05,
    },
    "half_time": {
        "kick": {0: 0.9},
        "snare": {8: 1.0},
        "hat": {i: 0.6 for i in range(16)},
        "openhat": {14: 0.25},
        "swing": 0.0,
    },
    "jersey_club": {
        "kick": {0: 1.0, 4: 0.95, 8: 0.95, 11: 0.92, 14: 0.92},
        "clap": {4: 0.85, 12: 0.85},
        "hat": {i: 0.45 for i in range(0, 16, 2)},
        "swing": 0.04,
    },
    "uk_garage": {
        "kick": {0: 0.95, 10: 0.82},
        "snare": {4: 0.95, 12: 0.95},
        "hat": {2: 0.8, 6: 0.8, 7: 0.45, 10: 0.8, 14: 0.8, 15: 0.45},
        "openhat": {2: 0.35, 10: 0.35},
        "shaker": {i: 0.4 for i in range(16)},
        "ghost": True,
        "swing": 0.16,
    },
    "brazilian_phonk": {
        "kick": {0: 1.0, 3: 0.9, 6: 0.9, 8: 0.95, 11: 0.88, 14: 0.85},
        "snare": {4: 0.75, 12: 0.85},
        "cowbell": {0: 0.85, 3: 0.65, 6: 0.75, 10: 0.8, 13: 0.55},
        "hat": {i: 0.65 for i in range(0, 16, 2)},
        "swing": 0.03,
    },
    "amapiano": {
        "kick": {0: 0.92, 4: 0.82, 8: 0.92, 12: 0.82},
        "rim": {3: 0.7, 6: 0.7, 10: 0.6, 14: 0.65},
        "shaker": {i: 0.85 for i in range(16)},
        "clap": {12: 0.55},
        "swing": 0.09,
    },
    "future_bass": {
        "kick": {0: 0.95, 6: 0.5, 10: 0.55},
        "snare": {8: 1.0},
        "clap": {8: 0.85},
        "hat": {i: 0.6 for i in range(0, 16, 2)},
        "openhat": {14: 0.45},
        "rolls": True,
        "swing": 0.02,
    },
    "hyperpop": {
        "kick": {0: 1.0, 3: 0.75, 6: 0.65, 10: 0.8, 13: 0.5},
        "snare": {4: 0.95, 12: 0.95},
        "clap": {4: 0.75, 12: 0.75},
        "hat": {i: 0.88 for i in range(16)},
        "openhat": {2: 0.35, 10: 0.4},
        "rolls": True,
        "swing": 0.0,
    },
    "mass_action": {
        "kick": {0: 1.0, 6: 0.85, 8: 0.95, 14: 0.7},
        "dhol": {0: 1.0, 3: 0.78, 6: 0.92, 8: 0.96, 11: 0.76, 14: 0.9},
        "taiko": {0: 0.95, 8: 0.9, 12: 0.75},
        "stomp": {0: 0.85, 4: 0.75, 8: 0.9, 12: 0.8},
        "anvil": {4: 0.55, 12: 0.85},
        "snare": {4: 0.82, 12: 0.95},
        "cymbal": {0: 0.5, 8: 0.35},
        "swing": 0.0,
    },
}


def generate_drums(rng: np.random.Generator, style: str, bars: int,
                   energy: float = 0.7, fills: bool = True,
                   humanize_swing: float | None = None) -> list[DrumEvent]:
    """Generate a drum performance for a style, with velocity variation and fills."""
    spec = DRUM_STYLES.get(style, DRUM_STYLES["pop"])
    events: list[DrumEvent] = []
    energy = clamp(energy, 0.1, 1.3)
    for bar in range(int(bars)):
        bar_start = bar * 4.0
        # Subtle crash cymbal on section downbeats after a fill bar.
        if fills and bar > 0 and bar % 4 == 0 and style in (
            "pop", "rock", "house", "techno", "future_bass", "hyperpop",
            "cinematic", "dnb", "jersey_club", "brazilian_phonk", "trap",
        ):
            events.append(DrumEvent(bar_start, "crash", clamp(0.45 + 0.25 * energy, 0.25, 0.8), 0.28))
        for drum, probs in spec.items():
            if not isinstance(probs, dict):
                continue
            for step, p in probs.items():
                if step >= 16:
                    continue
                if rng.random() < p * energy:
                    # Musical 16th-note velocity groove: strong downbeats, lighter off-beats.
                    step_mod = 1.0 if step % 4 == 0 else (0.86 if step % 2 == 0 else 0.72)
                    vel = clamp((0.62 + p * 0.3) * step_mod + rng.normal(0, 0.05), 0.15, 1.0)
                    alt = 1.0 if (step + bar) % 2 == 0 else -1.0
                    pan = {
                        "hat": 0.28 * alt,
                        "openhat": 0.36 * alt,
                        "ride": 0.38,
                        "tom_low": -0.32,
                        "tom_high": 0.32,
                        "clap": 0.14 * alt,
                        "cymbal": 0.25,
                        "shaker": 0.34 * alt,
                        "cowbell": 0.26 * alt,
                        "rim": -0.24 * alt,
                        "dhol": 0.22 * alt,
                        "taiko": -0.18 * alt,
                        "anvil": 0.42 * alt,
                        "stomp": 0.0,
                    }.get(drum, 0.0)
                    events.append(DrumEvent(bar_start + step * 0.25, drum, vel, pan))
        if spec.get("ghost") and rng.random() < 0.55:
            step = int(rng.integers(1, 15))
            events.append(DrumEvent(bar_start + step * 0.25, "ghost", 0.18 + rng.uniform(0, 0.08),
                                    float(rng.uniform(-0.22, 0.22))))
        # Crescendo panned hi-hat rolls (triplet / 32nd feel).
        if spec.get("rolls") and rng.random() < 0.6:
            roll_steps = 6 if rng.random() < 0.45 else 4
            roll_dt = 0.5 / roll_steps if roll_steps == 6 else 0.125
            roll_start = bar_start + (3.5 if roll_steps == 6 else 3.0)
            for i in range(roll_steps):
                u = i / max(1, roll_steps - 1)
                events.append(DrumEvent(roll_start + i * roll_dt, "hat",
                                        clamp(0.22 + 0.5 * u, 0.15, 0.85), -0.45 + 0.9 * u))
        if fills and bar % 4 == 3:
            for i, step in enumerate(range(8, 16)):
                if rng.random() < 0.5 + i * 0.05:
                    events.append(DrumEvent(bar_start + step * 0.25,
                                            "tom_low" if i % 2 else "tom_high",
                                            clamp(0.45 + i * 0.04, 0.2, 0.92),
                                            -0.38 if i % 2 else 0.38))
            if rng.random() < 0.65:
                events.append(DrumEvent(bar_start + 3.75, "snare", 0.58, 0.0))
    return events


def humanize(events: Sequence[Note | DrumEvent], bpm: float, rng: np.random.Generator,
             swing: float = 0.0, timing_ms: float = 8.0,
             vel_jitter: float = 0.08) -> list:
    """Apply timing/velocity humanisation in place and return the events."""
    beat_per_sec = bpm / 60.0
    out = []
    for ev in events:
        start = ev.start
        if swing > 0:
            frac = start % 0.5
            if abs(frac - 0.25) < 0.02:
                start += swing * 0.25
        jitter = rng.normal(0, timing_ms / 1000.0) * beat_per_sec
        if abs(start % 4.0) < 1e-6:
            jitter *= 0.25
        new_start = max(0.0, start + jitter)
        new_vel = clamp(ev.vel * (1.0 + rng.normal(0, vel_jitter)), 0.05, 1.0)
        out.append(replace(ev, start=new_start, vel=new_vel))
    return out


def bars_for_duration(duration: float, bpm: float, beats_per_bar: float = 4.0) -> int:
    return max(1, int(math.ceil(duration / (beats_per_bar * 60.0 / bpm))))


def beats_to_seconds(beats: float, bpm: float) -> float:
    return beats * 60.0 / bpm
