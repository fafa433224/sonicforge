import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args, check=True):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        [sys.executable, "-m", "sonicforge", *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=90, check=check,
    )


def test_cli_sfx_json(tmp_path):
    out = tmp_path / "hit.wav"
    p = run("sfx", "impact", "--duration", "0.2", "--sr", "22050", "--seed", "3",
            "--out", str(out), "--json")
    data = json.loads(p.stdout)
    assert data["kind"] == "sfx"
    assert data["analysis"]["lufs"] < 0
    assert out.exists() and out.stat().st_size > 100


def test_cli_sfx_description(tmp_path):
    out = tmp_path / "desc.wav"
    p = run("sfx", "--desc", "deep wet stone impact", "--duration", "0.2",
            "--sr", "22050", "--out", str(out), "--json")
    data = json.loads(p.stdout)
    assert data["name"].startswith("deep wet stone impact")
    assert out.exists()


def test_cli_bgm_and_analyze(tmp_path):
    out = tmp_path / "cue.wav"
    run("bgm", "--genre", "lofi_hiphop", "--mood", "chill", "--duration", "2",
        "--tempo", "80", "--sr", "22050", "--seed", "4", "--out", str(out), "--quiet")
    assert out.exists() and out.stat().st_size > 1000
    p = run("analyze", str(out))
    assert "lufs" in p.stdout and "true_peak_dbtp" in p.stdout


def test_cli_bgm_stems(tmp_path):
    out = tmp_path / "cue.wav"
    stems = tmp_path / "stems"
    run("bgm", "--genre", "trap", "--duration", "2", "--tempo", "120", "--sr", "22050",
        "--seed", "5", "--out", str(out), "--stems", str(stems), "--quiet")
    assert out.exists()
    assert any(p.suffix == ".wav" for p in stems.iterdir())


def test_cli_scene_and_recipe(tmp_path):
    out = tmp_path / "scene.wav"
    events = json.dumps([{"at": 0.5, "sfx": "whoosh", "gain": 0.7}])
    run("scene", "--duration", "2", "--events", events, "--music-genre", "horror",
        "--music-mood", "eerie", "--sr", "22050", "--seed", "6", "--out", str(out), "--quiet")
    assert out.exists()

    recipe = {"kind": "sfx", "seed": 1, "sr": 22050,
              "sfx": {"description": "bright glassy impact", "duration": 0.3}}
    rpath = tmp_path / "recipe.json"
    rpath.write_text(json.dumps(recipe))
    out2 = tmp_path / "recipe.wav"
    run("render", str(rpath), "--out", str(out2), "--json")
    data = json.loads(run("render", str(rpath), "--out", str(tmp_path / "recipe2.wav"), "--json").stdout)
    assert data["kind"] == "sfx"
    assert out2.exists()


def test_cli_catalog_and_capabilities(tmp_path):
    p = run("catalog", "--tag", "impact")
    assert "impact" in p.stdout
    cap_out = tmp_path / "caps.json"
    run("capabilities", "--out", str(cap_out), "--quiet")
    caps = json.loads(cap_out.read_text())
    assert caps["sfx_count"] >= 200
    assert len(caps["genres"]) >= 20


def test_cli_version():
    p = run("version")
    assert "sonicforge" in p.stdout
    assert "1.0.0" in p.stdout
