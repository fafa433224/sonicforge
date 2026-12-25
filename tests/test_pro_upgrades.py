"""Tests for pro DSP libraries, ISP limiting, masking EQ, packs, sync markers & new assets."""
from __future__ import annotations

import json

import numpy as np
import pytest

import sonicforge as sf
from sonicforge.core import dsp, fx, pro_dsp
from sonicforge.music import composer, genres, instruments, mixdown, theory
from sonicforge.render.export import export_audio, true_peak_db
from sonicforge.sfx import library, packs

SR = 48000


class TestProDSPBridgeAndEffects:
    def test_pro_capabilities_shape(self) -> None:
        caps = sf.pro_capabilities()
        assert set(caps) == {"soxr", "pyloudnorm", "pedalboard", "soundfile"}
        assert all(isinstance(v, bool) for v in caps.values())

    def test_oversampled_drive_preserves_length_and_shape(self) -> None:
        n = int(0.25 * SR)
        t = np.arange(n) / SR
        mono = np.sin(2.0 * np.pi * 1200.0 * t).astype(np.float32) * 0.8
        stereo = np.column_stack([mono, mono * 0.7])
        y_m = dsp.drive(mono, 3.2, "tube", asym=0.16, oversample=2, sr=SR)
        y_s = dsp.drive(stereo, 3.2, "tanh", oversample=4, sr=SR)
        assert y_m.shape == mono.shape and np.all(np.isfinite(y_m))
        assert y_s.shape == stereo.shape and np.all(np.isfinite(y_s))

    def test_limit_true_peak_holds_ceiling(self) -> None:
        n = int(0.4 * SR)
        t = np.arange(n) / SR
        # Hot multi-tone signal designed to create inter-sample peaks.
        hot = (np.sin(2 * np.pi * 1100 * t) + 0.9 * np.sin(2 * np.pi * 4300 * t)).astype(np.float32) * 1.4
        limited = fx.limit_true_peak(hot, SR, ceiling_db=-1.0, oversample=4)
        assert limited.shape == hot.shape
        assert np.all(np.isfinite(limited))
        assert true_peak_db(limited, SR) <= -0.5

    def test_multiband_duck_preserves_more_highs_than_lows(self) -> None:
        n = int(0.6 * SR)
        t = np.arange(n) / SR
        sig = (np.sin(2 * np.pi * 90 * t) + np.sin(2 * np.pi * 4000 * t)).astype(np.float32) * 0.4
        key = np.zeros(n, dtype=np.float32)
        key[int(0.1 * SR) : int(0.25 * SR)] = 1.0
        out = fx.multiband_duck(sig, key, SR, split_hz=250.0, low_depth=0.9, high_depth=0.1)
        win = slice(int(0.12 * SR), int(0.24 * SR))
        low_out = dsp.lowpass(out, SR, 200.0)[win]
        hi_out = dsp.highpass(out, SR, 1200.0)[win]
        assert float(np.sqrt(np.mean(hi_out ** 2))) > float(np.sqrt(np.mean(low_out ** 2))) * 2.0

    def test_transient_shaper_boosts_attack(self) -> None:
        n = int(0.4 * SR)
        t = np.arange(n) / SR
        hit = (np.sin(2 * np.pi * 180 * t) * np.exp(-t / 0.08)).astype(np.float32)
        boosted = fx.transient_shaper(hit, SR, attack_gain=0.6, sustain_gain=0.0)
        assert boosted.shape == hit.shape
        assert float(np.max(np.abs(boosted[: int(0.03 * SR)]))) >= float(np.max(np.abs(hit[: int(0.03 * SR)])))

    def test_soundfile_flac_and_ogg_export(self, tmp_path) -> None:
        x = sf.generate_sfx("bubble_pop", seed=1, sr=SR)
        for fmt in ("flac", "ogg"):
            p = export_audio(tmp_path / f"test.{fmt}", x, SR, fmt=fmt)
            assert p.exists() and p.stat().st_size > 200

    def test_capabilities_reports_pro_libraries(self) -> None:
        caps = sf.capabilities()
        assert "pro_libraries" in caps
        assert caps["sfx_count"] >= 300
        assert len(caps["genres"]) >= 50


class TestNewAssetsAndSyncMarkers:
    @pytest.mark.parametrize(
        "name",
        [
            "bruh_horn", "sad_trombone", "tada_fanfare", "sparkle_magic",
            "heartbeat_fast", "applause_burst", "glass_shatter_hit",
            "glitch_transition", "whip_pan", "swoosh_soft", "phone_vibrate",
            "sms_sent", "money_rain", "slot_jackpot", "boing_cartoon",
            "bonk_hit", "slap_punch", "thunder_crack", "radio_tune",
            "power_chord_hit",
        ],
    )
    def test_new_creator_sfx_render_clean(self, name: str) -> None:
        y = library.generate_sfx(name, seed=11, sr=SR)
        assert y.ndim == 2 and y.shape[1] == 2
        assert np.all(np.isfinite(y))
        assert float(np.sqrt(np.mean(y ** 2))) > 1e-3
        assert true_peak_db(y, SR) <= 0.1

    @pytest.mark.parametrize("inst", ["reese_lead", "trap_bell", "acid_303", "fm_pluck", "choir_pad"])
    def test_new_pro_instruments(self, inst: str) -> None:
        notes = [theory.Note(start=0.0, dur=0.5, midi=60, vel=0.85, pan=-0.5)]
        y = instruments.render_notes(notes, SR, 120.0, inst, seed=4)
        assert y.ndim == 2 and y.shape[1] == 2
        assert np.all(np.isfinite(y))
        assert float(np.sqrt(np.mean(y ** 2))) > 1e-3

    @pytest.mark.parametrize(
        "genre",
        [
            "sad_lofi", "corporate_tech", "cooking_jazz", "fitness_hype",
            "horror_trailer", "luxury_fashion", "indie_travel",
            "meme_phonk", "synthwave_drive", "study_piano",
        ],
    )
    def test_new_social_genres_and_markers(self, genre: str, tmp_path) -> None:
        assert genre in genres.GENRES
        sc = composer.compose(genre=genre, duration=8.0, seed=17)
        assert len(sc.markers) >= 4
        mfile = sc.export_markers(str(tmp_path / f"{genre}.json"))
        data = json.loads(open(mfile, encoding="utf-8").read())
        assert data["genre"] == genre and data["markers"]
        y = mixdown.render_score(sc, sr=24000)
        assert y.ndim == 2 and y.shape[1] == 2
        assert np.all(np.isfinite(y))
        assert true_peak_db(y, 24000) <= -0.95

    def test_render_pack_exports_bundle(self, tmp_path) -> None:
        assert "viral_hooks" in packs.list_packs()
        assert "comedy_memes" in packs.list_packs()
        written = packs.render_pack("transitions", tmp_path / "transitions", sr=24000, fmt="wav", seed=3)
        assert len(written) == len(packs.SFX_PACKS["transitions"])
        assert all((tmp_path / "transitions" / p.split("/")[-1]).exists() for p in written)


class TestFinalPolish:
    def test_drums_stereo_pan_and_bar4_crash(self) -> None:
        rng = np.random.default_rng(7)
        events = theory.generate_drums(rng, "brazilian_phonk", bars=8, energy=0.9, fills=True)
        pans = {round(e.pan, 2) for e in events if e.name in ("hat", "cowbell")}
        assert any(p < 0 for p in pans) and any(p > 0 for p in pans)
        assert any(e.name == "crash" and e.start >= 15.9 for e in events)

    def test_viral_drop_genres_enable_pre_drop_breath_and_wide_master(self) -> None:
        for g in ("phonk", "meme_phonk", "fitness_hype", "brazilian_phonk"):
            sc = composer.compose(genre=g, duration=12.0, seed=5)
            assert sc.master.get("pre_drop_breath") is True
            assert sc.master.get("macro_filter") is True
            assert float(sc.master.get("width", 1.0)) >= 1.2
            assert any(e["name"] == "sub_drop" for e in sc.fx)

    def test_hot_sfx_stay_under_minus_1_dbtp(self) -> None:
        for name in ("thunder_crack", "bass_boost_hit", "vine_boom", "whoosh_hit", "airhorn"):
            y = library.generate_sfx(name, seed=10, sr=SR)
            assert true_peak_db(y, SR) <= -0.95, f"{name} exceeded -1.0 dBTP"

    def test_cli_pack_and_bgm_markers(self, tmp_path) -> None:
        from sonicforge.cli import main as cli_main
        assert cli_main(["pack", "--list"]) == 0
        pdir = tmp_path / "p_out"
        assert cli_main(["pack", "lofi_beds", "--out", str(pdir), "--sr", "24000", "--quiet"]) == 0
        assert len(list(pdir.glob("*.wav"))) == len(packs.SFX_PACKS["lofi_beds"])
        bwav = tmp_path / "cue.wav"
        mjson = tmp_path / "cue_markers.json"
        assert cli_main([
            "bgm", "--genre", "phonk", "--duration", "4", "--sr", "24000",
            "--out", str(bwav), "--markers", str(mjson), "--quiet",
        ]) == 0
        assert bwav.exists() and mjson.exists()
        assert json.loads(mjson.read_text(encoding="utf-8"))["markers"]
