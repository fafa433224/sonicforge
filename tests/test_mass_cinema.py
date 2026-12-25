"""Tests for the deep acoustics/creativity overhaul, mass-action instruments,
upgraded SFX loudness/realism, and original 92-second Goldmine mass theme.
"""
from __future__ import annotations

import numpy as np
import pytest

from sonicforge.music import (
    DRUM_STYLES,
    GENRES,
    INSTRUMENTS,
    compose,
    compose_goldmine_theme,
    render_score,
)
from sonicforge.music.instruments import DRUM_INSTRUMENTS, choir
from sonicforge.render.export import analyze, measure_lufs, true_peak_db
from sonicforge.sfx.library import SFX_LIBRARY, generate_sfx


SR = 44100


class TestUpgradedAcoustics:
    @pytest.mark.parametrize("name", [
        "brass", "string_pad", "choir", "piano", "violin",
        "war_choir", "war_horn", "dhol", "taiko_hit", "anvil_hit",
        "sitar_pluck", "power_guitar", "nadaswaram_lead",
    ])
    def test_instrument_renders_finite_and_audible(self, name: str):
        assert name in INSTRUMENTS
        fn = INSTRUMENTS[name]
        y = fn(146.83 if "guitar" in name or "horn" in name or "dhol" in name or "taiko" in name else 293.66,
               0.8, SR, vel=0.85, seed=7)
        assert y.size > 0
        assert np.all(np.isfinite(y))
        assert float(np.max(np.abs(y))) > 0.05

    def test_choir_holds_consistent_vowel_across_seeds(self):
        # Consecutive notes with different seeds should share the same formant envelope
        # (no random a/e/i/o/u gibberish flipping).
        a = choir(220.0, 0.7, SR, vel=0.8, seed=1)
        b = choir(220.0, 0.7, SR, vel=0.8, seed=2)
        sa = np.abs(np.fft.rfft(a.mean(axis=1)))
        sb = np.abs(np.fft.rfft(b.mean(axis=1)))
        corr = float(np.corrcoef(sa, sb)[0, 1])
        assert corr > 0.85, f"choir spectral correlation across seeds too low: {corr:.3f}"

    def test_new_drum_instruments_registered(self):
        for drum in ("dhol", "taiko", "anvil", "stomp"):
            assert drum in DRUM_INSTRUMENTS
        assert "mass_action" in DRUM_STYLES


class TestUpgradedSFX:
    @pytest.mark.parametrize("name", [
        "anvil_clang", "war_horn_blast", "dhol_slam",
        "taiko_boom", "crowd_stomp", "fire_roar",
    ])
    def test_new_mass_cinema_sfx(self, name: str):
        assert name in SFX_LIBRARY
        y = generate_sfx(name, seed=3, sr=SR)
        assert y.ndim == 2 and y.shape[1] == 2
        assert np.all(np.isfinite(y))
        stats = analyze(y, SR)
        assert stats["rms_dbfs"] > -30.0
        assert stats["true_peak_dbtp"] <= -0.95

    @pytest.mark.parametrize("name", ["thunder_crack", "bonk_hit", "braam", "impact_deep", "explosion_big", "riser_tension"])
    def test_upgraded_sfx_punch_and_safety(self, name: str):
        y = generate_sfx(name, seed=0, sr=SR)
        stats = analyze(y, SR)
        assert np.all(np.isfinite(y))
        assert stats["true_peak_dbtp"] <= -0.95
        # Fix regression where thunder_crack had -33 dBFS RMS / tiny energy.
        assert stats["rms_dbfs"] > -24.0, f"{name} too quiet: {stats['rms_dbfs']} dBFS"


class TestMassActionAndGoldmineTheme:
    def test_mass_action_genre_composes_and_renders(self):
        assert "mass_action" in GENRES
        score = compose(genre="mass_action", mood="epic", duration=12.0, seed=42, key="D")
        assert score.scale == "phrygian_dominant"
        audio = render_score(score, sr=22050)
        assert audio.ndim == 2 and audio.shape[1] == 2
        assert np.all(np.isfinite(audio))
        assert true_peak_db(audio, 22050) <= -0.95

    def test_goldmine_theme_long_arrangement(self):
        score = compose_goldmine_theme(duration=92.0, seed=7, bpm=90.0, key="D")
        assert score.scale == "phrygian_dominant"
        assert score.bars >= 32
        assert len(score.tracks) >= 10
        assert len(score.markers) >= 40
        assert any(m["type"] == "drop" for m in score.markers)
        # Render fast smoke check at 22050 Hz verifying full 92s audio integrity.
        audio = render_score(score, sr=22050)
        assert audio.ndim == 2 and audio.shape[1] == 2
        assert abs(len(audio) / 22050.0 - 92.0) < 0.25
        assert np.all(np.isfinite(audio))
        lufs = measure_lufs(audio, 22050)
        tp = true_peak_db(audio, 22050)
        assert -15.5 <= lufs <= -9.5, f"unexpected LUFS: {lufs}"
        assert tp <= -0.95, f"true peak exceeded -1 dBTP: {tp}"
        # Healthy stereo width (not collapsed mono).
        corr = float(np.corrcoef(audio[:, 0], audio[:, 1])[0, 1])
        assert corr < 0.96, f"stereo image too narrow: corr={corr:.3f}"
