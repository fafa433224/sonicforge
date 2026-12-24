"""Minimal zero-dependency HTTP API for SonicForge.

Endpoints (JSON in, WAV out by default):

GET  /health
GET  /v1/capabilities
GET  /v1/catalog
POST /v1/sfx        {"name": "impact", "duration": 1.0, "seed": 7}
POST /v1/bgm        {"genre": "epic_trailer", "mood": "heroic", "duration": 30}
POST /v1/scene      {"duration": 20, "events": [{"at": 2, "sfx": "whoosh"}], "music": {...}}
POST /v1/render     any full recipe

Add ``?meta=1`` to receive JSON metadata instead of audio. ``?format=mp3``
(or flac/ogg) returns compressed audio via ffmpeg; WAV is always available.
"""
from __future__ import annotations

import json
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .._version import __version__
from ..render.engine import capabilities, render_music, render_recipe, render_scene, render_sfx
from ..render.export import export_audio
from ..sfx import sfx_catalog


MAX_BODY = 8 * 1024 * 1024
CONTENT_TYPES = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac",
                 "ogg": "audio/ogg", "opus": "audio/opus"}


def _error_json(message: str) -> dict:
    return {"error": message}


class SonicHandler(BaseHTTPRequestHandler):
    server_version = f"SonicForge/{__version__}"

    # ------------------------------------------------------------------ helpers
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, obj, status: int = 200):
        body = json.dumps(obj, default=str, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_audio(self, audio: np.ndarray, sr: int, meta: dict, fmt: str = "wav"):
        if fmt == "wav":
            from .sdk import AudioBuffer
            body = AudioBuffer(audio, sr, meta).wav_bytes(16)
        else:
            with tempfile.TemporaryDirectory(prefix="sonicforge-") as d:
                path = Path(d) / f"out.{fmt}"
                export_audio(path, audio, sr, fmt=fmt)
                body = path.read_bytes()
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", CONTENT_TYPES.get(fmt, "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-SonicForge-Version", __version__)
        self.send_header("X-SonicForge-Duration", f"{meta.get('duration', 0):.3f}")
        analysis = meta.get("analysis") or {}
        self.send_header("X-SonicForge-LUFS", f"{analysis.get('lufs', 'n/a')}")
        self.send_header("X-SonicForge-TruePeak", f"{analysis.get('true_peak_dbtp', 'n/a')}")
        self.send_header("Content-Disposition", f'attachment; filename="sonicforge.{fmt}"')
        self.end_headers()
        self.wfile.write(body)

    def _body_json(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            raise ValueError("request body is empty")
        if length > MAX_BODY:
            raise ValueError(f"request body exceeds {MAX_BODY} bytes")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _query(self):
        parsed = urlparse(self.path)
        return parse_qs(parsed.query), parsed.path

    def _wants_meta(self, query):
        return query.get("meta", ["0"])[0] in ("1", "true", "yes")

    def _format(self, query):
        fmt = query.get("format", ["wav"])[0].lower()
        if fmt not in CONTENT_TYPES:
            raise ValueError(f"unsupported format {fmt!r}")
        return fmt

    # ------------------------------------------------------------------ GET
    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):  # noqa: N802
        query, path = self._query()
        try:
            if path in ("/", "/health"):
                self._send_json({"status": "ok", "version": __version__,
                                 "engine": "procedural", "sample_free": True})
            elif path == "/v1/capabilities":
                self._send_json(capabilities())
            elif path == "/v1/catalog":
                self._send_json(sfx_catalog())
            elif path == "/v1/genres":
                from ..music import get_genres, get_moods
                self._send_json({"genres": get_genres(), "moods": get_moods()})
            else:
                self._send_json(_error_json(f"unknown path {path}"), 404)
        except Exception as exc:  # pragma: no cover
            self._send_json(_error_json(str(exc)), 500)

    # ------------------------------------------------------------------ POST
    def do_POST(self):  # noqa: N802
        query, path = self._query()
        try:
            data = self._body_json()
            fmt = self._format(query)
            if path == "/v1/sfx":
                audio, sr, meta = render_sfx(
                    name=data.get("name"), description=data.get("description") or data.get("desc"),
                    duration=data.get("duration"), intensity=float(data.get("intensity", 1.0)),
                    seed=int(data.get("seed", 0)), sr=int(data.get("sr", 48000)),
                    **(data.get("params") or {}))
            elif path == "/v1/bgm":
                audio, sr, meta = render_music(
                    genre=data.get("genre", "cinematic_score"),
                    mood=data.get("mood", "epic"),
                    duration=float(data.get("duration", 30)),
                    seed=int(data.get("seed", 0)), sr=int(data.get("sr", 48000)),
                    tempo=data.get("tempo"), key=data.get("key"), scale=data.get("scale"),
                    energy=data.get("energy"), density=data.get("density"),
                    brightness=data.get("brightness"),
                    structure=data.get("structure"), instruments=data.get("instruments"))
            elif path == "/v1/scene":
                audio, sr, meta = render_scene(
                    float(data.get("duration", 30)), data.get("events", []),
                    music=data.get("music"), seed=int(data.get("seed", 0)),
                    sr=int(data.get("sr", 48000)), duck_amount=float(data.get("duck", 0.0)),
                    lufs=data.get("lufs"))
            elif path == "/v1/render":
                audio, sr, meta = render_recipe(data)
            else:
                self._send_json(_error_json(f"unknown path {path}"), 404)
                return
            if self._wants_meta(query):
                self._send_json(meta)
            else:
                self._send_audio(audio, sr, meta, fmt)
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json(_error_json(str(exc)), 400)
        except Exception as exc:  # pragma: no cover
            self._send_json(_error_json(f"internal error: {exc}"), 500)

    def log_message(self, fmt, *args):  # noqa: A003
        # Keep logs short; rendering can take seconds and the default handler is noisy.
        pass


def make_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, int(port)), SonicHandler)


def serve(host: str = "127.0.0.1", port: int = 8080) -> None:
    server = make_server(host, port)
    print(f"SonicForge HTTP API v{__version__} listening on http://{host}:{port}")
    print("POST /v1/sfx  POST /v1/bgm  POST /v1/scene  POST /v1/render")
    print("GET  /health  GET /v1/capabilities  GET /v1/catalog")
    try:
        server.serve_forever()
    finally:
        server.server_close()
