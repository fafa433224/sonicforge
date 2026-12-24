import json

import numpy as np
import pytest

from sonicforge.music import compose, get_genres, get_moods, render_score
from sonicforge.music.theory import (
    DRUM_STYLES,
    SCALES,
    generate_arp,
    generate_bass,
    generate_drums,
    generate_melody,
    generate_pads,
    generate_progression,
    humanize,
)
from sonicforge.render.export import analyze


@pytest.mark.parametrize("genre", ["cinematic_score", "trap", "lofi_hiphop", "jazz", "house"])
def test_compose_and_render_short(genre):
    score = compose(genre, "epic" if genre != "lofi_hiphop" else "chill", 4.0, seed=4, tempo=100)
    assert score.bars >= 1
    assert len(score.tracks) >= 3
    audio = render_score(score, 22050)
    assert audio.shape == (int(4.0 * 22050), 2)
    assert np.all(np.isfinite(audio))
    a = analyze(audio, 22050)
    assert a["lufs"] < 0
    assert a["true_peak_dbtp"] <= -0.9


def test_render_stems_and_metadata():
    score = compose("cinematic_score", "epic", 4.0, seed=6, tempo=100)
    audio, stems = render_score(score, 22050, stems=True)
    assert len(stems) >= 3
    for name, stem in stems.items():
        assert len(stem) == len(audio)
        assert np.all(np.isfinite(stem))
    data = score.to_dict()
    assert data["bpm"] > 0
    assert data["tracks"]
    # The score must be JSON-serialisable (agents/HTTP metadata).
    json.dumps(data, default=str)


def test_progressions_end_on_tonic_with_cadence():
    rng = np.random.default_rng(2)
    for scale in ("minor", "major", "dorian", "lydian"):
        prog = generate_progression(rng, 2, scale, length=4, cadence=True, sevenths=True)
        assert len(prog) == 4
        assert prog[-1]["degree"] == 0
        assert prog[-1]["root_pc"] == 2
        assert prog[-1]["symbol"].startswith("D")
        assert prog[-1]["roman"] in ("i", "I", "I", "i")


def test_voice_leading_is_bounded():
    rng = np.random.default_rng(3)
    chords = generate_progression(rng, 0, "minor", length=4, cadence=True, sevenths=True)
    pads = generate_pads(chords, 4, 48, 76)
    assert pads
    for note in pads:
        assert 36 <= note.midi <= 80


def test_melody_bass_drums_arp_generate_events():
    rng = np.random.default_rng(5)
    chords = generate_progression(rng, 0, "minor", length=4, cadence=True, sevenths=False)
    melody = generate_melody(rng, chords, "minor", 0, 4)
    assert melody
    assert all(50 <= n.midi <= 90 for n in melody)
    bass = generate_bass(rng, chords, 4, "root_fifth")
    assert bass and all(30 <= n.midi <= 55 for n in bass)
    drums = generate_drums(rng, "boom_bap", 4, energy=0.7)
    assert drums and all(ev.start >= 0 for ev in drums)
    arp = generate_arp(rng, chords, 4, rate=0.25, octave=60)
    assert arp and all(55 <= n.midi <= 90 for n in arp)


def test_humanize_preserves_events_and_velocity_bounds():
    rng = np.random.default_rng(7)
    chords = generate_progression(rng, 0, "minor", 4)
    notes = generate_melody(rng, chords, "minor", 0, 2)
    out = humanize(notes, 100, rng, swing=0.1, timing_ms=10, vel_jitter=0.1)
    assert len(out) == len(notes)
    assert all(0.0 <= n.start and 0.0 <= n.vel <= 1.0 for n in out)


def test_scales_and_drum_styles_catalog():
    assert "minor" in SCALES and "lydian" in SCALES and "phrygian" in SCALES
    assert "trap" in DRUM_STYLES and "boom_bap" in DRUM_STYLES
    assert len(get_genres()) >= 20
    assert len(get_moods()) >= 30
