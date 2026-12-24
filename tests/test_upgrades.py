"""Regression and feature tests for SonicForge audio engine upgrades."""
from __future__ import annotations

import numpy as np
import pytest

from sonicforge.core import dsp, fx, synths
from sonicforge.music import composer, genres, instruments, mixdown, theory
from sonicforge.music.mixdown import true_peak_db
from sonicforge.sfx import grammar, library

SR = 48000


class TestCoreDSPFixes:
    def test_triangle_and_pulse_glide_phase_continuity(self) -> None:
        n = int(0.4 * SR)
        freqs = np.geomspace(110.0, 880.0, n)
        tri = dsp.triangle(freqs, n, SR)
        pls = dsp.pulse(freqs, n, SR, width=0.35)
        for sig in (tri, pls):
            assert sig.shape == (n,)
            assert np.all(np.isfinite(sig))
            # A pitch glide must cross zero far more often at the end than the start.
            zc_start = int(np.sum(np.diff(np.signbit(sig[: n // 4]))))
            zc_end = int(np.sum(np.diff(np.signbit(sig[-n // 4 :]))))
            assert zc_end > zc_start * 3

    def test_wavetable_zero_amplitude_no_crash(self) -> None:
        out = synths.wavetable(220.0, 0.25, SR, table_a=(0.0, 0.0), table_b=(0.0, 0.0))
        assert out.size > 0
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) < 1e-6

    def test_reverb_spaces_and_width(self) -> None:
        rng = np.random.default_rng(0)
        imp = np.zeros(int(0.5 * SR), dtype=np.float32)
        imp[100] = 0.8
        imp[1000:1200] = rng.standard_normal(200).astype(np.float32) * 0.1
        for size in ("tight_room", "stadium", "gated", "shimmer"):
            wet = fx.reverb(imp, SR, size=size, mix=1.0, width=1.0, seed=1)
            assert wet.ndim == 2 and wet.shape[1] == 2
            assert np.all(np.isfinite(wet))
            side_rms = float(np.sqrt(np.mean((wet[:, 0] - wet[:, 1]) ** 2)))
            assert side_rms > 1e-4, f"{size} should produce stereo reverb tail"

    def test_wow_flutter_bounded_drift(self) -> None:
        n = int(2.0 * SR)
        t = np.arange(n) / SR
        sig = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        out = fx.wow_flutter(sig, SR, rate=0.7, depth=0.002)
        assert out.shape == sig.shape
        assert np.all(np.isfinite(out))
        # Ensure output stays energetic throughout the full clip (no runaway delay drift).
        tail_rms = float(np.sqrt(np.mean(out[-int(0.3 * SR) :] ** 2)))
        assert tail_rms > 0.5

    def test_compress_attack_sensitivity_and_mix(self) -> None:
        n = int(0.4 * SR)
        x = np.zeros(n, dtype=np.float32)
        x[: int(0.05 * SR)] = 0.1
        x[int(0.05 * SR) : int(0.2 * SR)] = 0.9
        fast = fx.compress(x, SR, threshold_db=-20.0, ratio=6.0, attack=0.001, release=0.1, lookahead=0.0)
        slow = fx.compress(x, SR, threshold_db=-20.0, ratio=6.0, attack=0.04, release=0.1, lookahead=0.0)
        s0, s1 = int(0.05 * SR), int(0.065 * SR)
        assert float(np.sqrt(np.mean(fast[s0:s1] ** 2))) < float(np.sqrt(np.mean(slow[s0:s1] ** 2)))
        dry_mix = fx.compress(x, SR, threshold_db=-24.0, ratio=10.0, mix=0.0)
        assert np.allclose(dry_mix, x, atol=1e-4)

    def test_delay_bpm_sync_and_pingpong(self) -> None:
        n = int(1.5 * SR)
        imp = np.zeros(n, dtype=np.float32)
        imp[100] = 1.0
        # 120 BPM dotted-8th = 0.375s = 18000 samples
        y = fx.delay(imp, SR, feedback=0.45, mix=1.0, pingpong=True, bpm=120.0, sync_beats=0.75)
        assert y.ndim == 2 and y.shape[1] == 2
        tap1 = y[17000:19500]
        tap2 = y[35000:37500]
        e1_l, e1_r = float(np.sum(tap1[:, 0] ** 2)), float(np.sum(tap1[:, 1] ** 2))
        e2_l, e2_r = float(np.sum(tap2[:, 0] ** 2)), float(np.sum(tap2[:, 1] ** 2))
        # Tap 1 and tap 2 should alternate across L/R.
        assert (e1_l > e1_r and e2_r > e2_l) or (e1_r > e1_l and e2_l > e2_r)

    def test_new_viral_fx_helpers(self) -> None:
        n = int(0.8 * SR)
        t = np.arange(n) / SR
        sig = np.column_stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 220 * t)]).astype(np.float32) * 0.5
        sat = fx.saturate(sig, SR, drive_db=4.0, color="warm", mix=0.8)
        img = fx.stereo_imager(sig, SR, width=1.25, bass_mono_hz=120.0)
        crk = fx.vinyl_crackle(n, SR, dust=0.4, hiss=0.05, seed=2)
        tstop = fx.tape_stop_fx(sig, SR, start_frac=0.2, curve=2.0)
        stut = fx.stutter_fx(sig, SR, bpm=140.0, division=0.25, repeats=3, start_frac=0.3)
        for out in (sat, img, crk, tstop, stut):
            assert np.all(np.isfinite(out))
            assert float(np.sqrt(np.mean(out ** 2))) > 1e-4


class TestMusicUpgrades:
    def test_progression_four_bar_hook_and_cadence(self) -> None:
        rng = np.random.default_rng(12)
        chords = theory.generate_progression(rng, 0, "minor", length=8, cadence=True)
        assert len(chords) == 8
        # Bars 0..2 repeat as the hook in bars 4..6.
        assert [c["degree"] for c in chords[:3]] == [c["degree"] for c in chords[4:7]]
        assert chords[-1]["degree"] == 0

    def test_generate_comping_styles(self) -> None:
        rng = np.random.default_rng(5)
        chords = theory.generate_progression(rng, 5, "major", length=4)
        for style in ("chords", "offbeat", "bounce", "lofi", "house", "broken"):
            notes = theory.generate_comping(rng, chords, bars=4, style=style)
            assert len(notes) > 0
            assert all(0 <= n.midi <= 127 and n.dur > 0 for n in notes)

    def test_render_and_export_relative_import_fix(self, tmp_path) -> None:
        sc = composer.compose(genre="phonk", duration=4.0, seed=1, sr=SR)
        out = tmp_path / "phonk_test.wav"
        info = mixdown.render_and_export(sc, str(out), sr=SR, fmt="wav")
        assert out.exists() and out.stat().st_size > 1000
        assert isinstance(info, dict)

    def test_fx_placement_targets_main_sections_not_outro(self) -> None:
        sc = composer.compose(genre="phonk", duration=16.0, seed=42, sr=SR)
        impacts = [e["at"] for e in sc.fx if "impact" in e["name"] or e["name"] == "sub_drop"]
        assert impacts, "expected drop FX events"
        # None of the impacts should sit right at the 0.875 outro mark.
        assert all(t < 16.0 * 0.82 for t in impacts)
        assert any(16.0 * 0.50 <= t <= 16.0 * 0.78 for t in impacts)

    @pytest.mark.parametrize(
        "genre",
        [
            "future_bass", "hyperpop", "jersey_club", "uk_garage",
            "brazilian_phonk", "amapiano", "chill_house", "true_crime",
            "podcast_bed", "tech_review", "anime_hype", "arcade_retro",
            "boss_battle", "motivational", "dark_synth",
        ],
    )
    def test_new_viral_genres_compose_and_render(self, genre: str) -> None:
        assert genre in genres.GENRES
        sc = composer.compose(genre=genre, duration=4.0, seed=9, sr=24000)
        y = mixdown.render_score(sc)
        assert y.ndim == 2 and y.shape[1] == 2
        assert np.all(np.isfinite(y))
        assert float(np.sqrt(np.mean(y ** 2))) > 1e-3
        assert true_peak_db(y, 24000) <= -0.5

    @pytest.mark.parametrize(
        "inst",
        [
            "log_drum", "supersaw_chord", "supersaw_lead", "phonk_cowbell",
            "pluck_synth", "kalimba", "music_box", "pizzicato", "vocal_chop",
        ],
    )
    def test_new_instruments_render_and_respect_pan(self, inst: str) -> None:
        assert inst in instruments.INSTRUMENTS
        notes = [theory.Note(start=0.0, dur=0.45, midi=62, vel=0.82, pan=-0.75)]
        y = instruments.render_notes(notes, SR, 120.0, inst, seed=3)
        assert y.ndim == 2 and y.shape[1] == 2
        assert np.all(np.isfinite(y))
        l_energy = float(np.sum(y[:, 0] ** 2))
        r_energy = float(np.sum(y[:, 1] ** 2))
        assert l_energy > r_energy, f"{inst} should respect negative pan"

    def test_mixdown_respects_track_sidechain_flag(self) -> None:
        sc = composer.compose(genre="house", duration=4.0, seed=4, sr=24000)
        for t in sc.tracks:
            if t.role != "drums":
                t.sidechain = False
        y_off = mixdown.render_score(sc)
        for t in sc.tracks:
            if t.role in ("bass", "pad"):
                t.sidechain = True
        y_on = mixdown.render_score(sc)
        assert y_off.shape == y_on.shape
        assert not np.allclose(y_off, y_on, atol=1e-4)


class TestSFXAndGrammarUpgrades:
    def test_cave_drip_decay_and_impact_stereo_width(self) -> None:
        cave = library.ambience(SR, 3, dur=2.0, kind="cave")
        assert np.all(np.isfinite(cave))
        assert float(np.sqrt(np.mean(cave ** 2))) > 1e-2

        imp = library.generate_sfx("impact", seed=7, sr=SR)
        assert imp.ndim == 2 and imp.shape[1] == 2
        side_rms = float(np.sqrt(np.mean((imp[:, 0] - imp[:, 1]) ** 2)))
        assert side_rms > 1e-3

    @pytest.mark.parametrize("name", ["ui_beep", "texture_wood_break", "foley_coin", "foley_confetti"])
    def test_short_duration_sfx_no_slice_crash(self, name: str) -> None:
        y = library.generate_sfx(name, seed=1, duration=0.05, sr=SR)
        assert y.size > 0
        assert np.all(np.isfinite(y))

    @pytest.mark.parametrize(
        "name",
        [
            "vine_boom", "bass_boost_hit", "whoosh_hit", "whoosh_swirl",
            "bubble_pop", "pop_crisp", "cash_register", "subscribe_bell",
            "record_scratch", "vhs_rewind", "censor_bleep", "airhorn",
            "camera_flash", "keyboard_typing", "mouse_click", "discord_ping",
            "level_up", "achievement", "correct_chime", "wrong_buzzer",
            "countdown_beep", "drum_roll", "riser_tension", "shimmer_swell",
            "heart_slowmo", "page_flip", "marker_write", "notification_modern",
            "tape_stop", "braam", "sting", "sub_drop", "glitch",
        ],
    )
    def test_viral_and_upgraded_sfx_render_clean(self, name: str) -> None:
        y = library.generate_sfx(name, seed=7, sr=SR)
        assert y.ndim == 2 and y.shape[1] == 2
        assert np.all(np.isfinite(y))
        assert float(np.sqrt(np.mean(y ** 2))) > 1e-3
        assert true_peak_db(y, SR) <= 0.0

    def test_grammar_universal_post_fx_and_no_double_reverse(self) -> None:
        rev = grammar.sfx_from_description("reverse whoosh", seed=2, sr=SR)
        fwd = grammar.sfx_from_description("whoosh", seed=2, sr=SR)
        # A native-reverse whoosh swells toward the end (second half louder than first half).
        half = len(rev) // 2
        assert float(np.sqrt(np.mean(rev[half:] ** 2))) > float(np.sqrt(np.mean(rev[:half] ** 2))) * 0.8
        assert fwd.shape[0] > 0

        for desc in ("crushed glitch", "punchy vine boom", "shimmery chime", "distant airhorn", "reverse cash register"):
            y = grammar.sfx_from_description(desc, seed=3, sr=SR)
            assert y.size > 0
            assert np.all(np.isfinite(y))
            assert float(np.sqrt(np.mean(y ** 2))) > 1e-3
