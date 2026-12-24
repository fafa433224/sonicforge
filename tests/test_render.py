import io
import json
import math
import wave

import numpy as np
import pytest

from sonicforge.agents import AudioBuffer, SonicForge
from sonicforge.render import (
    analyze,
    capabilities,
    export_audio,
    measure_lufs,
    normalize_lufs,
    render_music,
    render_recipe,
    render_scene,
    render_sfx,
    schema_help,
    validate_recipe,
    true_peak_db,
)
from sonicforge.render.schema import SCHEMA


def test_sfx_recipe_render_and_analysis():
    audio, sr, meta = render_recipe({
        "kind": "sfx", "seed": 1, "sr": 22050,
        "sfx": {"description": "deep wet stone impact", "duration": 0.4},
    })
    assert audio.ndim == 2 and np.all(np.isfinite(audio))
    assert meta["kind"] == "sfx"
    assert meta["analysis"]["lufs"] < 0


def test_music_recipe_render_and_score_metadata():
    audio, sr, meta = render_recipe({
        "kind": "music", "seed": 2, "sr": 22050,
        "music": {"genre": "epic_trailer", "mood": "heroic", "duration": 3.0, "tempo": 110},
    })
    assert audio.shape == (int(3.0 * 22050), 2)
    assert meta["score"]["tracks"]
    assert meta["score"]["bpm"] == 110
    assert meta["analysis"]["true_peak_dbtp"] <= -0.9


def test_scene_recipe_render():
    recipe = {
        "kind": "scene", "seed": 3, "sr": 22050,
        "scene": {
            "duration": 3.0,
            "music": {"genre": "horror", "mood": "eerie", "duration": 3.0, "tempo": 70},
            "events": [
                {"at": 0.5, "sfx": "whoosh", "gain": 0.7},
                {"at": 1.5, "desc": "deep stone impact", "gain": 0.6},
            ],
            "duck": 0.3,
        },
    }
    audio, sr, meta = render_recipe(recipe)
    assert audio.shape == (int(3.0 * 22050), 2)
    assert meta["kind"] == "scene"
    assert meta["events"] == 2
    assert np.all(np.isfinite(audio))


def test_render_sfx_music_scene_helpers():
    a, sr, m = render_sfx(name="impact", duration=0.2, sr=22050)
    assert a.ndim == 2
    b, sr, m = render_music(genre="cinematic_score", mood="epic", duration=2.0, sr=22050, tempo=90)
    assert b.shape[0] == int(2.0 * 22050)
    c, sr, m = render_scene(2.0, [{"at": 0.5, "sfx": "impact"}], sr=22050, music={"genre": "ambient", "mood": "calm"})
    assert c.shape[0] == int(2.0 * 22050)


def test_validate_recipe_errors_and_defaults():
    with pytest.raises(ValueError):
        validate_recipe({"kind": "nonsense"})
    with pytest.raises(ValueError):
        validate_recipe({"kind": "sfx", "sfx": {}})
    with pytest.raises(ValueError):
        validate_recipe({"kind": "scene", "scene": {"events": [{"at": 1}]}})
    r = validate_recipe({"kind": "music", "music": {"genre": "jazz"}})
    assert r["sr"] == 48000
    assert r["music"]["duration"] == 30.0


def test_schema_help_is_complete():
    help_ = schema_help()
    assert help_["schema"]["title"] == "SonicForgeRecipe"
    assert set(help_["kinds"]) == {"sfx", "music", "scene"}
    assert help_["tips"]


def test_capabilities_is_large():
    caps = capabilities()
    assert caps["sfx_count"] >= 200
    assert len(caps["genres"]) >= 20
    assert len(caps["moods"]) >= 30
    assert "instruments" in caps and "schema" in caps


def test_loudness_meter_sine_and_normalise():
    sr = 48000
    t = np.arange(int(2.0 * sr)) / sr
    x = np.stack([0.1 * np.sin(2 * math.pi * 997 * t)] * 2, axis=1)
    lufs = measure_lufs(x, sr)
    # 0.1 amplitude stereo, -0.691 offset => about -20.7 LUFS.
    assert -25.0 < lufs < -18.0
    y = normalize_lufs(x, sr, -14.0, 0.95)
    assert abs(measure_lufs(y, sr) - (-14.0)) < 2.0
    assert true_peak_db(y, sr) <= 0.0


def test_analyze_returns_expected_fields():
    sr = 22050
    rng = np.random.default_rng(1)
    x = rng.standard_normal((10000, 2)) * 0.1
    a = analyze(x, sr)
    for key in ("lufs", "true_peak_dbtp", "spectral_centroid_hz", "stereo_correlation",
                "crest_factor_db", "peak_dbfs"):
        assert key in a
    assert a["sample_rate"] == sr


def test_export_wav_flac_mp3_and_read(tmp_path):
    sr = 22050
    t = np.arange(int(0.5 * sr)) / sr
    x = np.stack([0.5 * np.sin(2 * math.pi * 440 * t)] * 2, axis=1)
    wav = export_audio(tmp_path / "a.wav", x, sr, "wav", bits=16)
    assert wav.exists() and wav.stat().st_size > 100
    from sonicforge.core.util import read_wav
    y, sr2 = read_wav(wav)
    assert sr2 == sr and abs(len(y) - len(x)) < 2
    for fmt in ("flac", "mp3"):
        p = export_audio(tmp_path / f"a.{fmt}", x, sr, fmt, "128k")
        assert p.exists() and p.stat().st_size > 100, fmt


def test_audio_buffer_wav_bytes_bits(tmp_path):
    sr = 8000
    data = np.zeros((800, 2), dtype=np.float32)
    data[:, 0] = 0.5
    for bits in (16, 24, 32):
        b = AudioBuffer(data, sr).wav_bytes(bits)
        with wave.open(io.BytesIO(b), "rb") as wf:
            assert wf.getsampwidth() == bits // 8
            assert wf.getnchannels() == 2
            assert wf.getframerate() == sr


def test_sdk_workflow(tmp_path):
    sf = SonicForge(sr=22050)
    buf = sf.sfx(name="impact", duration=0.2, seed=1)
    assert isinstance(buf, AudioBuffer)
    assert buf.duration > 0
    path = buf.save(tmp_path / "hit.wav")
    assert path.exists()
    bgm = sf.bgm("lofi_hiphop", "chill", 2.0, seed=2)
    assert bgm.duration > 0
    scene = sf.scene(2.0, [{"at": 0.5, "sfx": "whoosh"}], music={"genre": "horror", "mood": "eerie"})
    assert scene.duration > 0
    assert sf.analyze(buf.data)["lufs"] < 0
    caps = sf.capabilities()
    assert caps["sfx_count"] >= 200
