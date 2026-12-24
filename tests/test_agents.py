import json
import os
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from sonicforge.agents import AudioBuffer, SonicForge
from sonicforge.agents.http_server import make_server
from sonicforge.render import capabilities

ROOT = Path(__file__).resolve().parents[1]


def test_sdk_basics(tmp_path):
    sf = SonicForge(sr=22050)
    sfx = sf.sfx(name="impact", duration=0.2, seed=1)
    assert isinstance(sfx, AudioBuffer)
    assert sfx.channels == 2
    assert np.all(np.isfinite(sfx.data))
    path = sfx.save(tmp_path / "hit.wav")
    assert path.exists()
    assert sfx.analyze()["lufs"] < 0
    bgm = sf.bgm("jazz", "smooth", 2.0, seed=2)
    assert bgm.duration > 0
    scene = sf.scene(2.0, [{"at": 0.4, "sfx": "whoosh"}],
                     music={"genre": "horror", "mood": "eerie"}, seed=3)
    assert scene.duration > 0
    assert sf.capabilities()["sfx_count"] >= 200


def test_sdk_stems(tmp_path):
    sf = SonicForge(sr=22050)
    sf.bgm("trap", "aggressive", 2.0, seed=4, stems_dir=str(tmp_path / "stems"))
    assert any(p.suffix == ".wav" for p in (tmp_path / "stems").iterdir())


def _http_json(base, path, payload=None):
    if payload is None:
        req = urllib.request.Request(base + path)
    else:
        req = urllib.request.Request(
            base + path, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_http_api_endpoints():
    server = make_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        health = _http_json(base, "/health")
        assert health["status"] == "ok"
        caps = _http_json(base, "/v1/capabilities")
        assert caps["sfx_count"] >= 200
        meta = _http_json(base, "/v1/sfx?meta=1",
                          {"name": "impact", "duration": 0.2, "seed": 1, "sr": 22050})
        assert meta["kind"] == "sfx" and meta["analysis"]["lufs"] < 0
        bgm = _http_json(base, "/v1/bgm?meta=1",
                         {"genre": "cinematic_score", "mood": "epic",
                          "duration": 2, "seed": 2, "sr": 22050, "tempo": 100})
        assert bgm["kind"] == "music" and bgm["score"]["tracks"]
        scene = _http_json(base, "/v1/scene?meta=1",
                           {"duration": 2, "sr": 22050, "seed": 3,
                            "events": [{"at": 0.5, "sfx": "whoosh"}],
                            "music": {"genre": "horror", "mood": "eerie", "duration": 2}})
        assert scene["kind"] == "scene" and scene["events"] == 1
        req = urllib.request.Request(
            base + "/v1/sfx", data=json.dumps({"name": "impact", "duration": 0.2,
                                               "seed": 4, "sr": 22050}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            assert resp.headers.get_content_type() == "audio/wav"
            body = resp.read()
            assert body[:4] == b"RIFF"
            assert int(resp.headers["Content-Length"]) == len(body)
    finally:
        server.shutdown()
        server.server_close()


def test_mcp_stdio_handshake_and_tools(tmp_path):
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "sonicforge_capabilities", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "sonicforge_sfx",
            "arguments": {"name": "impact", "duration": 0.2, "seed": 1, "sr": 22050,
                          "save_path": str(tmp_path / "mcp.wav")}}},
        {"jsonrpc": "2.0", "id": 5, "method": "ping"},
    ]
    stdin = "\n".join(json.dumps(m) for m in msgs) + "\n"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    p = subprocess.run([sys.executable, "-m", "sonicforge", "mcp"], cwd=str(ROOT),
                       env=env, input=stdin, text=True, capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr
    lines = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
    assert len(lines) == 5
    by_id = {m["id"]: m for m in lines}
    assert by_id[1]["result"]["serverInfo"]["name"] == "sonicforge"
    tools = by_id[2]["result"]["tools"]
    names = {t["name"] for t in tools}
    assert {"sonicforge_sfx", "sonicforge_bgm", "sonicforge_scene",
            "sonicforge_render", "sonicforge_capabilities"} <= names
    caps = json.loads(by_id[3]["result"]["content"][0]["text"])
    assert caps["sfx_count"] >= 200
    sfx = json.loads(by_id[4]["result"]["content"][0]["text"])
    assert sfx["path"].endswith(".wav")
    assert Path(sfx["path"]).exists()
    assert by_id[5]["result"] == {}
