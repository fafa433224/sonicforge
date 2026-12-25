"""Expressive original cinematic theme composers.

These multi-movement cues showcase SonicForge's full orchestral, brass, choir,
South-Indian percussion, and sound-design stack with genuine motivic
development, call-and-response phrasing, dynamic pre-drop breaths, and
editor-ready sync markers.

Every melody here is 100% original — inspired by broad cinema traditions
(e.g., South-Indian mass-action epics in Phrygian Dominant) without copying
or transcribing copyrighted works.
"""
from __future__ import annotations

from typing import Sequence

from ..core.util import NOTE_NAMES, clamp
from .composer import Score
from .instruments import Track
from .theory import DrumEvent, Note, key_root


def _transpose_motif(pattern: Sequence[tuple[float, float, int, float, float | None]],
                     bar_offset: float, semitone_shift: int,
                     vel_mult: float = 1.0, pan: float = 0.0) -> list[Note]:
    out: list[Note] = []
    for beat, dur, midi, vel, glide in pattern:
        out.append(Note(
            start=bar_offset + beat,
            dur=dur,
            midi=int(midi + semitone_shift),
            vel=clamp(vel * vel_mult, 0.08, 1.0),
            pan=pan,
            glide=glide,
        ))
    return out


def compose_goldmine_theme(duration: float = 92.0, seed: int = 7,
                           bpm: float = 90.0, key: str = "D") -> Score:
    """Compose an original ~92-second mass-action cinema theme in Phrygian Dominant.

    Inspired by the sweeping dark-heroic energy of South-Indian goldmine mass
    action scores (deep war horns, anvil clangs, dhol/taiko drums, male war
    choir, distorted drop-tuned power riffs, solo violin/sitar breaks, and a
    soaring nadaswaram climax). Completely original leitmotif and harmony.

    Structure at 90 BPM (34 bars ≈ 90.67s + ring-out = 92.0s):
      - Bars  0-3  (0.0s - 10.7s):  Mine Forge Intro (thunder, fire, anvil, solo sitar)
      - Bars  4-9  (10.7s - 26.7s): Rising Underworld (war horn swells, choir drone, drum ramp)
      - Bars 10-17 (26.7s - 48.0s): Mass Drop #1 (full theme in unison brass, guitar & dhol)
      - Bars 18-22 (48.0s - 61.3s): Emotional Mythic Break (solo violin & sitar call-response)
      - Bars 23-24 (61.3s - 66.7s): War Drum Escalation & Pre-Drop Silence
      - Bars 25-31 (66.7s - 85.3s): Mass Drop #2 Climax (octave lift + nadaswaram + war choir)
      - Bars 32-34 (85.3s - 92.0s): Sovereign Finale & Cathedral Ring-Out
    """
    bpm = float(clamp(bpm, 68.0, 128.0))
    spb = 60.0 / bpm
    root_pc = key_root(key)
    shift = root_pc - 2  # Authored natively in D Phrygian Dominant (D=2)
    bars = 34
    total_beats = bars * 4.0
    total_sec = max(float(duration), total_beats * spb)

    # Original 4-bar heroic-dark Phrygian Dominant leitmotif (D3 = MIDI 50)
    # (beat_offset, dur, midi, vel, glide_semitones)
    call_a = [
        (0.0,  0.90, 50, 0.96, None),   # D3 punch
        (1.0,  0.46, 50, 0.84, None),   # D3 pulse
        (1.5,  0.46, 51, 0.90, -1.0),   # Eb3 menacing snap
        (2.0,  1.20, 54, 0.98, -3.0),   # F#3 fierce Phrygian-Dominant major 3rd
        (3.25, 0.70, 51, 0.86, 3.0),    # Eb3 fall
    ]
    call_b = [
        (0.0,  1.40, 50, 0.95, 1.0),    # D3 resolve
        (1.5,  0.46, 48, 0.84, None),   # C3 drop
        (2.0,  0.95, 46, 0.92, None),   # Bb2 ominous weight
        (3.0,  0.95, 45, 0.96, None),   # A2 dominant suspension
    ]
    answer_a = [
        (0.0,  0.70, 50, 0.95, None),   # D3 launch
        (0.75, 0.45, 54, 0.90, None),   # F#3
        (1.25, 0.70, 55, 0.94, None),   # G3
        (2.0,  1.40, 57, 1.00, -2.0),   # A3 soaring heroic peak
        (3.5,  0.45, 55, 0.84, None),   # G3 breath
    ]
    answer_b = [
        (0.0,  0.95, 54, 0.94, None),   # F#3
        (1.0,  0.95, 51, 0.92, 3.0),    # Eb3 bite
        (2.0,  1.90, 50, 1.00, 1.0),    # D3 thunderous arrival
    ]
    phrase_4 = [call_a, call_b, answer_a, answer_b]

    # Collect per-instrument note/drum lists.
    horn_notes: list[Note] = []
    brass_notes: list[Note] = []
    guitar_notes: list[Note] = []
    choir_notes: list[Note] = []
    choir_pad_notes: list[Note] = []
    string_notes: list[Note] = []
    sitar_notes: list[Note] = []
    violin_notes: list[Note] = []
    nadaswaram_notes: list[Note] = []
    sub_notes: list[Note] = []
    drum_events: list[DrumEvent] = []

    # ------------------------------------------------------------------
    # Bars 0-3: MINE FORGE INTRO (sitar motif + anvil clangs + sub drone)
    # ------------------------------------------------------------------
    for b in range(4):
        bs = b * 4.0
        if b >= 2:
            sub_notes.append(Note(bs, 3.95, 38 + shift, 0.38 if b == 2 else 0.50))
            drum_events.append(DrumEvent(bs + 0.0, "taiko", 0.52 + 0.12 * (b - 2), 0.0, 1.2))
        drum_events.append(DrumEvent(bs + 2.0, "anvil", 0.64 + 0.08 * b, -0.35 if b % 2 else 0.35, 1.2))
        if b == 3:
            drum_events.append(DrumEvent(bs + 3.0, "anvil", 0.84, 0.0, 1.3))
    # Haunting solo sitar unveils the Call motif an octave above.
    sitar_notes.extend(_transpose_motif(call_a, 0.0, 12 + shift, 0.78, -0.18))
    sitar_notes.extend(_transpose_motif(call_b, 4.0, 12 + shift, 0.76, 0.16))
    sitar_notes.extend(_transpose_motif(answer_a, 8.0, 12 + shift, 0.84, -0.14))
    sitar_notes.extend(_transpose_motif(answer_b, 12.0, 12 + shift, 0.82, 0.14))
    choir_pad_notes.extend([
        Note(8.0, 7.8, 50 + shift, 0.42),
        Note(8.0, 7.8, 57 + shift, 0.36),
    ])

    # ------------------------------------------------------------------
    # Bars 4-9: RISING UNDERWORLD (war horn swells, choir drone, drum ramp)
    # ------------------------------------------------------------------
    for b in range(4, 10):
        bs = b * 4.0
        is_eb = b in (6, 8)
        root_m = (39 if is_eb else 38) + shift
        sub_notes.append(Note(bs, 3.85, root_m, 0.68 + 0.05 * (b - 4)))
        horn_notes.append(Note(bs, 3.6, root_m, 0.55 + 0.07 * (b - 4)))
        choir_notes.append(Note(bs, 3.7, root_m + 12, 0.52 + 0.06 * (b - 4)))
        if b >= 6:
            string_notes.extend([
                Note(bs, 3.8, root_m + 12, 0.48 + 0.07 * (b - 6)),
                Note(bs, 3.8, root_m + 19, 0.42 + 0.06 * (b - 6)),
            ])
        # Accelerating war percussion build.
        if b < 7:
            drum_events.append(DrumEvent(bs + 0.0, "taiko", 0.66 + 0.06 * (b - 4), -0.15, 1.0))
            drum_events.append(DrumEvent(bs + 2.5, "dhol", 0.60 + 0.05 * (b - 4), 0.20, 0.6))
            drum_events.append(DrumEvent(bs + 2.0, "anvil", 0.62, 0.38 if b % 2 else -0.38, 1.0))
        elif b in (7, 8):
            for step, nm, v, pn in (
                (0.0, "taiko", 0.78, -0.2), (0.75, "dhol", 0.68, 0.25),
                (1.5, "dhol", 0.72, -0.25), (2.0, "taiko", 0.84, 0.15),
                (2.0, "anvil", 0.70, 0.35), (3.0, "dhol", 0.80, -0.22),
                (3.5, "dhol", 0.86, 0.22),
            ):
                drum_events.append(DrumEvent(bs + step, nm, v, pn, 0.7))
        else:
            # Bar 9: thunderous roll leaving beat 3.5..4.0 BREATH silence!
            for i in range(12):
                st = i * 0.25
                u = i / 11.0
                drum_events.append(DrumEvent(
                    bs + st, "dhol" if i % 2 else "taiko",
                    0.56 + 0.38 * u, -0.35 + 0.7 * (i % 2), 0.45,
                ))
            drum_events.append(DrumEvent(bs + 3.0, "anvil", 0.92, 0.0, 0.42))
            # Cut horn/sub early on bar 9 for crisp dramatic silence gap before drop!
            horn_notes[-1].dur = 3.2
            sub_notes[-1].dur = 3.2
            choir_notes[-1].dur = 3.2
            string_notes[-2].dur = 3.2
            string_notes[-1].dur = 3.2

    # ------------------------------------------------------------------
    # Bars 10-17: MASS DROP #1 (full motif 2x through in D Phrygian Dominant)
    # ------------------------------------------------------------------
    for b in range(10, 18):
        bs = b * 4.0
        idx = (b - 10) % 4
        pat = phrase_4[idx]
        # Harmony pedal bass (D -> Eb tension on bar 1/3 turnaround).
        chord_root = 39 if idx == 1 else (34 if idx == 3 else 38)
        if idx == 3:
            sub_notes.append(Note(bs, 1.9, 34 + shift, 0.92))
            sub_notes.append(Note(bs + 2.0, 1.9, 33 + shift, 0.94))
        else:
            sub_notes.append(Note(bs, 1.85, chord_root + shift, 0.94))
            sub_notes.append(Note(bs + 2.0, 1.45, chord_root + shift, 0.88))
            sub_notes.append(Note(bs + 3.5, 0.45, 38 + shift, 0.78, glide=-1.0 if idx == 1 else None))

        # Power unison motif across war horn, power guitar & brass!
        horn_notes.extend(_transpose_motif(pat, bs, -12 + shift, 0.92, 0.0))
        brass_notes.extend(_transpose_motif(pat, bs, 0 + shift, 0.94, 0.08))
        # Chugging drop-D power guitar doubling motif rhythm.
        guitar_notes.extend(_transpose_motif(pat, bs, -12 + shift, 0.92, -0.14))
        if b >= 14:
            # Second pass layers brooding war choir + sitar sparkle + string power!
            choir_notes.extend([
                Note(bs, 3.85, chord_root + 12 + shift, 0.82),
                Note(bs, 3.85, chord_root + 19 + shift, 0.70),
            ])
            sitar_notes.extend(_transpose_motif(pat, bs, 12 + shift, 0.62, 0.25))
            string_notes.extend([
                Note(bs, 3.9, chord_root + 24 + shift, 0.62),
                Note(bs, 3.9, chord_root + 31 + shift, 0.54),
            ])
        else:
            choir_notes.append(Note(bs, 3.85, chord_root + 12 + shift, 0.68))

        # Thunderous mass-action drum groove!
        groove = [
            (0.0, "kick", 1.00, 0.0), (0.0, "taiko", 0.95, -0.12), (0.0, "dhol", 0.92, 0.22),
            (0.0, "stomp", 0.88, 0.0),
            (0.75, "dhol", 0.76, -0.26),
            (1.0, "snare", 0.84, 0.0), (1.0, "anvil", 0.62, 0.36),
            (1.5, "kick", 0.86, 0.0), (1.5, "dhol", 0.88, 0.26),
            (2.0, "kick", 0.96, 0.0), (2.0, "taiko", 0.92, 0.14), (2.0, "stomp", 0.92, 0.0),
            (2.75, "dhol", 0.78, -0.26),
            (3.0, "snare", 0.96, 0.0), (3.0, "anvil", 0.78, -0.36),
            (3.5, "dhol", 0.90, 0.24),
        ]
        if b in (10, 14):
            drum_events.append(DrumEvent(bs, "crash", 0.82, 0.28, 1.8))
        for st, nm, v, pn in groove:
            drum_events.append(DrumEvent(bs + st, nm, v, pn, 0.45 if nm != "taiko" else 0.9))
        if b in (13, 17):
            # Fiery 16th dhol fill on bar 4 turnaround.
            for k in range(4):
                drum_events.append(DrumEvent(bs + 3.0 + k * 0.25, "dhol", 0.76 + 0.06 * k, -0.3 + 0.6 * (k % 2), 0.3))

    # ------------------------------------------------------------------
    # Bars 18-22: EMOTIONAL MYTHIC BREAK (solo violin + sitar + choir pad)
    # ------------------------------------------------------------------
    break_chords = [
        (38, (50, 57, 62, 66)),  # D major (dark regal tonic)
        (34, (46, 53, 58, 62)),  # Bb major (tragic grand lift)
        (31, (43, 50, 55, 58)),  # G minor (aching warmth)
        (39, (51, 55, 58, 63)),  # Eb major (Phrygian tension)
        (38, (50, 57, 62, 66)),  # D resolve
    ]
    for i, (br, voicing) in enumerate(break_chords):
        bs = (18 + i) * 4.0
        sub_notes.append(Note(bs, 3.8, br + shift, 0.32 if i < 3 else 0.42))
        for vm in voicing:
            choir_pad_notes.append(Note(bs, 3.9, vm + shift, 0.52))
            string_notes.append(Note(bs, 3.9, vm + shift + (12 if vm < 55 else 0), 0.46))
        if i % 2 == 0:
            drum_events.append(DrumEvent(bs + 2.0, "anvil", 0.50, -0.45 if i == 0 else 0.45, 1.4))
    # Expressive solo violin variation (high lyrical octave with glides!).
    violin_notes.extend([
        Note(18 * 4.0 + 0.0, 2.2, 62 + shift, 0.84, 0.12, glide=-2.0),  # D4
        Note(18 * 4.0 + 2.5, 1.3, 63 + shift, 0.88, 0.12, glide=-1.0),  # Eb4
        Note(19 * 4.0 + 0.0, 2.0, 66 + shift, 0.94, 0.12, glide=-3.0),  # F#4 soar
        Note(19 * 4.0 + 2.2, 1.6, 62 + shift, 0.82, 0.12, glide=4.0),   # D4
        Note(20 * 4.0 + 0.0, 1.8, 67 + shift, 0.96, 0.12, glide=-2.0),  # G4 peak ache
        Note(20 * 4.0 + 2.0, 1.8, 69 + shift, 1.00, 0.12, glide=-2.0),  # A4
        Note(21 * 4.0 + 0.0, 1.8, 66 + shift, 0.90, 0.12, glide=3.0),   # F#4
        Note(21 * 4.0 + 2.0, 1.8, 63 + shift, 0.86, 0.12, glide=3.0),   # Eb4
        Note(22 * 4.0 + 0.0, 3.6, 62 + shift, 0.92, 0.12, glide=1.0),   # D4 linger
    ])
    # Sitar counter-melody answers softly.
    sitar_notes.extend([
        Note(18 * 4.0 + 1.5, 0.9, 69 + shift, 0.62, -0.28),
        Note(19 * 4.0 + 3.0, 0.9, 63 + shift, 0.64, -0.28, glide=-1.0),
        Note(20 * 4.0 + 3.0, 0.9, 62 + shift, 0.68, -0.28),
        Note(21 * 4.0 + 3.0, 0.9, 69 + shift, 0.70, -0.28),
        Note(22 * 4.0 + 2.0, 1.8, 74 + shift, 0.72, -0.28, glide=-2.0),
    ])

    # ------------------------------------------------------------------
    # Bars 23-24: WAR DRUM ESCALATION & PRE-DROP SILENCE
    # ------------------------------------------------------------------
    for b in (23, 24):
        bs = b * 4.0
        steps = 8 if b == 23 else 12  # leaves final 1-beat dead breath before drop #2!
        for k in range(steps):
            u = k / max(1, steps - 1)
            dt = 0.5 if b == 23 else 0.25
            nm = "dhol" if k % 2 else "taiko"
            drum_events.append(DrumEvent(bs + k * dt, nm, 0.62 + 0.38 * u, -0.4 + 0.8 * (k % 2), 0.45))
        if b == 23:
            horn_notes.append(Note(bs, 3.8, 38 + shift, 0.76))
            horn_notes.append(Note(bs, 3.8, 45 + shift, 0.68))
            choir_notes.append(Note(bs, 3.8, 50 + shift, 0.72))
        else:
            horn_notes.append(Note(bs, 2.95, 39 + shift, 0.92))
            horn_notes.append(Note(bs, 2.95, 46 + shift, 0.84))
            choir_notes.append(Note(bs, 2.95, 51 + shift, 0.88))
            drum_events.append(DrumEvent(bs + 2.5, "anvil", 0.98, 0.0, 0.45))

    # ------------------------------------------------------------------
    # Bars 25-31: MASS DROP #2 — ELEVATED CLIMAX (nadaswaram + full orchestra!)
    # ------------------------------------------------------------------
    for b in range(25, 32):
        bs = b * 4.0
        idx = (b - 25) % 4
        pat = phrase_4[idx]
        chord_root = 39 if idx == 1 else (34 if idx == 3 else 38)
        if idx == 3:
            sub_notes.append(Note(bs, 1.9, 34 + shift, 0.96))
            sub_notes.append(Note(bs + 2.0, 1.9, 33 + shift, 0.98))
        else:
            sub_notes.append(Note(bs, 1.85, chord_root + shift, 1.00))
            sub_notes.append(Note(bs + 2.0, 1.45, chord_root + shift, 0.94))
            sub_notes.append(Note(bs + 3.5, 0.45, 38 + shift, 0.88, glide=-1.0))

        # Full ferocious wall of sound!
        horn_notes.extend(_transpose_motif(pat, bs, -12 + shift, 1.00, 0.0))
        guitar_notes.extend(_transpose_motif(pat, bs, -12 + shift, 0.98, -0.18))
        brass_notes.extend(_transpose_motif(pat, bs, 0 + shift, 0.98, 0.14))
        nadaswaram_notes.extend(_transpose_motif(pat, bs, 12 + shift, 0.96, 0.06))
        sitar_notes.extend(_transpose_motif(pat, bs, 12 + shift, 0.72, -0.26))
        # Roaring stacked male war choir chords.
        choir_notes.extend([
            Note(bs, 3.88, chord_root + 12 + shift, 0.96),
            Note(bs, 3.88, chord_root + 19 + shift, 0.88),
            Note(bs, 3.88, chord_root + 24 + shift, 0.78),
        ])
        string_notes.extend([
            Note(bs, 3.9, chord_root + 24 + shift, 0.74),
            Note(bs, 3.9, chord_root + 31 + shift, 0.66),
        ])
        # Relentless double-time dhol/taiko/anvil fury.
        if b in (25, 29):
            drum_events.append(DrumEvent(bs, "crash", 0.92, 0.25, 2.0))
            drum_events.append(DrumEvent(bs, "crash", 0.78, -0.35, 1.8))
        for st, nm, v, pn in (
            (0.0, "kick", 1.00, 0.0), (0.0, "taiko", 1.00, -0.1), (0.0, "stomp", 0.98, 0.0),
            (0.0, "dhol", 0.96, 0.22), (0.5, "dhol", 0.80, -0.26), (0.75, "dhol", 0.84, 0.26),
            (1.0, "snare", 0.96, 0.0), (1.0, "anvil", 0.82, 0.36), (1.5, "kick", 0.92, 0.0),
            (1.5, "dhol", 0.92, -0.24), (2.0, "kick", 1.00, 0.0), (2.0, "taiko", 0.98, 0.14),
            (2.0, "stomp", 0.98, 0.0), (2.5, "dhol", 0.84, 0.26), (2.75, "dhol", 0.88, -0.26),
            (3.0, "snare", 1.00, 0.0), (3.0, "anvil", 0.92, -0.36),
            (3.25, "dhol", 0.86, 0.22), (3.5, "dhol", 0.92, -0.24), (3.75, "dhol", 0.96, 0.28),
        ):
            drum_events.append(DrumEvent(bs + st, nm, v, pn, 0.42 if nm != "taiko" else 0.95))

    # ------------------------------------------------------------------
    # Bars 32-34: SOVEREIGN FINALE & CATHEDRAL RING-OUT
    # ------------------------------------------------------------------
    f_bs = 32 * 4.0
    for off, root_m, dur_h, v in (
        (0.0, 38 + shift, 0.95, 0.98),
        (1.0, 39 + shift, 0.95, 0.96),
        (2.0, 38 + shift, 5.6, 1.00),
    ):
        t_pos = f_bs + off
        horn_notes.append(Note(t_pos, dur_h, root_m, v))
        horn_notes.append(Note(t_pos, dur_h, root_m + 12, v * 0.92))
        guitar_notes.append(Note(t_pos, dur_h, root_m, v * 0.95))
        brass_notes.append(Note(t_pos, dur_h, root_m + 12, v * 0.94))
        choir_notes.append(Note(t_pos, dur_h, root_m + 12, v * 0.92))
        choir_notes.append(Note(t_pos, dur_h, root_m + 19, v * 0.84))
        string_notes.append(Note(t_pos, dur_h, root_m + 24, v * 0.80))
        sub_notes.append(Note(t_pos, min(dur_h, 4.2), root_m, v * 0.96))
        drum_events.append(DrumEvent(t_pos, "taiko", v, 0.0, 1.8))
        drum_events.append(DrumEvent(t_pos, "dhol", v, 0.2, 0.9))
        drum_events.append(DrumEvent(t_pos, "anvil", v, -0.3, 1.8))
        drum_events.append(DrumEvent(t_pos, "stomp", v, 0.0, 0.8))
    drum_events.append(DrumEvent(f_bs + 2.0, "crash", 0.95, 0.2, 2.4))

    tracks = [
        Track("drums", "dhol", drum_events, role="drums", gain_db=0.0, pan=0.0, send_reverb=0.18),
        Track("sub808", "sub808", sub_notes, role="bass", gain_db=-5.6, pan=0.0, send_reverb=0.0, sidechain=True),
        Track("war_horn", "war_horn", horn_notes, role="keys", gain_db=-3.0, pan=0.0, send_reverb=0.26, sidechain=True),
        Track("power_guitar", "power_guitar", guitar_notes, role="keys", gain_db=-3.4, pan=-0.28, send_reverb=0.14, sidechain=True),
        Track("brass", "brass", brass_notes, role="lead", gain_db=-2.2, pan=0.18, send_reverb=0.24),
        Track("war_choir", "war_choir", choir_notes, role="pad", gain_db=-4.6, pan=0.0, send_reverb=0.38, sidechain=True),
        Track("choir_pad", "choir_pad", choir_pad_notes, role="pad", gain_db=-6.2, pan=0.0, send_reverb=0.46),
        Track("strings", "string_pad", string_notes, role="pad", gain_db=-5.8, pan=0.0, send_reverb=0.40),
        Track("sitar", "sitar_pluck", sitar_notes, role="pluck", gain_db=-3.2, pan=-0.26, send_reverb=0.28, send_delay=0.16),
        Track("violin", "violin", violin_notes, role="lead", gain_db=-1.6, pan=0.14, send_reverb=0.34, send_delay=0.12),
        Track("nadaswaram", "nadaswaram_lead", nadaswaram_notes, role="lead", gain_db=-2.6, pan=0.06, send_reverb=0.28, send_delay=0.14),
    ]

    # Cinematic FX layer aligned to exact bar boundaries.
    fx = [
        {"at": 0.0, "name": "thunder_crack", "gain": 0.36, "params": {"dur": 3.4}},
        {"at": 0.2, "name": "fire_roar", "gain": 0.16, "params": {"dur": 8.0}},
        {"at": 9 * 4.0 * spb - 1.6, "name": "riser_tension", "gain": 0.38, "params": {"dur": 2.4}},
        {"at": 10 * 4.0 * spb, "name": "impact_deep", "gain": 0.38, "params": {"dur": 1.8}},
        {"at": 10 * 4.0 * spb, "name": "sub_drop", "gain": 0.22, "params": {"dur": 1.8}},
        {"at": 10 * 4.0 * spb, "name": "war_horn_blast", "gain": 0.26, "params": {"dur": 2.6}},
        {"at": 18 * 4.0 * spb, "name": "thunder_crack", "gain": 0.26, "params": {"dur": 3.0}},
        {"at": 18 * 4.0 * spb, "name": "fire_roar", "gain": 0.12, "params": {"dur": 10.0}},
        {"at": 24 * 4.0 * spb - 1.4, "name": "riser_tension", "gain": 0.42, "params": {"dur": 2.8}},
        {"at": 25 * 4.0 * spb, "name": "explosion_big", "gain": 0.40, "params": {"dur": 2.6}},
        {"at": 25 * 4.0 * spb, "name": "sub_drop", "gain": 0.24, "params": {"dur": 2.0}},
        {"at": 25 * 4.0 * spb, "name": "crowd_stomp", "gain": 0.32, "params": {"dur": 1.2}},
        {"at": 32 * 4.0 * spb + 2.0 * spb, "name": "explosion_big", "gain": 0.38, "params": {"dur": 3.2}},
        {"at": 32 * 4.0 * spb + 2.0 * spb, "name": "war_horn_blast", "gain": 0.32, "params": {"dur": 4.2}},
    ]

    sections = [
        {"name": "forge_intro",     "start_beat": 0.0,   "end_beat": 16.0,  "energy": 0.35},
        {"name": "underworld_rise", "start_beat": 16.0,  "end_beat": 40.0,  "energy": 0.72},
        {"name": "mass_drop_1",     "start_beat": 40.0,  "end_beat": 72.0,  "energy": 1.00},
        {"name": "mythic_break",    "start_beat": 72.0,  "end_beat": 92.0,  "energy": 0.45},
        {"name": "war_drum_build",  "start_beat": 92.0,  "end_beat": 100.0, "energy": 0.88},
        {"name": "mass_drop_2",     "start_beat": 100.0, "end_beat": 128.0, "energy": 1.00},
        {"name": "sovereign_end",   "start_beat": 128.0, "end_beat": 136.0, "energy": 0.85},
    ]

    markers: list[dict] = []
    for sec in sections:
        markers.append({
            "time": round(sec["start_beat"] * spb, 4),
            "type": "drop" if "drop" in sec["name"] else "section",
            "label": sec["name"],
        })
    for ev in fx:
        markers.append({"time": round(ev["at"], 4), "type": "fx", "label": ev["name"]})
    for bar in range(bars):
        markers.append({"time": round(bar * 4.0 * spb, 4), "type": "bar", "label": f"bar_{bar + 1}"})
    markers.sort(key=lambda m: m["time"])

    master = {
        "lufs": -12.2,
        "reverb": "cathedral",
        "sidechain": 0.28,
        "bus_threshold": -16.0,
        "bus_ratio": 2.4,
        "eq_high": 1.6,
        "ceiling": 0.95,
        "true_peak": -1.0,
        "brightness": 0.78,
        "width": 1.28,
        "glue_reverb": 0.0,
    }

    return Score(
        bpm=bpm,
        beats_per_bar=4.0,
        bars=bars,
        duration=total_sec,
        key_root=root_pc,
        scale="phrygian_dominant",
        genre="mass_action",
        mood="epic",
        seed=int(seed),
        tracks=tracks,
        fx=fx,
        sections=sections,
        master=master,
        title=f"Goldmine Mass Action Theme (Original Tribute) in {NOTE_NAMES[root_pc % 12]} Phrygian Dominant",
        markers=markers,
    )
