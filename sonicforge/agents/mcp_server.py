"""MCP stdio server: exposes SonicForge as tools for AI agents.

Speaks JSON-RPC 2.0 over stdio (newline-delimited, with a fallback for
Content-Length framing). Tools:

* ``sonicforge_sfx``         render one SFX (named or free-text description)
* ``sonicforge_bgm``         compose and render a music cue
* ``sonicforge_scene``       music bed + timed SFX
* ``sonicforge_render``      render any full JSON recipe
* ``sonicforge_analyze``     measure an audio file
* ``sonicforge_capabilities`` genres, moods, SFX catalog, schema

Audio is written to ``save_path`` (or the current working directory) and the
tool returns JSON with the path, duration, analysis and any warnings.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .._version import __version__
from ..core.util import read_wav
from ..render.engine import (
    capabilities,
    render_music,
    render_recipe,
    render_scene,
    render_sfx,
)
from ..render.export import analyze, export_audio, export_stems
from ..sfx import sfx_catalog


_TOOLS = [
    {
        "name": "sonicforge_sfx",
        "description": "Render a procedural sound effect. Use 'name' for a catalog SFX or 'description' for free text.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Catalog SFX name, e.g. impact, whoosh, ui_beep, explosion."},
                "description": {"type": "string", "description": "Free text, e.g. 'deep wet stone impact'."},
                "duration": {"type": "number", "description": "Seconds."},
                "intensity": {"type": "number", "description": "0.05-2.0."},
                "seed": {"type": "integer", "description": "Deterministic seed."},
                "params": {"type": "object", "description": "Generator overrides."},
                "save_path": {"type": "string", "description": "Output path (WAV). Default: sonicforge_sfx.wav."},
            },
        },
    },
    {
        "name": "sonicforge_bgm",
        "description": "Compose and render a procedural music cue (no samples, no AI model).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "genre": {"type": "string", "description": "See sonicforge_capabilities."},
                "mood": {"type": "string", "description": "See sonicforge_capabilities."},
                "duration": {"type": "number", "description": "Seconds (default 30)."},
                "seed": {"type": "integer"},
                "tempo": {"type": "number"},
                "key": {"type": "string"},
                "scale": {"type": "string"},
                "energy": {"type": "number"},
                "density": {"type": "number"},
                "brightness": {"type": "number"},
                "structure": {"type": "array", "items": {"type": "number"},
                              "description": "6 section energy values."},
                "stems": {"type": "boolean", "description": "Also write per-track stems."},
                "stem_dir": {"type": "string"},
                "save_path": {"type": "string"},
            },
        },
    },
    {
        "name": "sonicforge_scene",
        "description": "Render a timed scene: optional music bed plus SFX events.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "duration": {"type": "number"},
                "events": {"type": "array", "items": {"type": "object"},
                            "description": "[{at, sfx|desc, gain, duration, params}]"},
                "music": {"type": ["object", "boolean"]},
                "duck": {"type": "number", "description": "Duck music under SFX (0-1)."},
                "seed": {"type": "integer"},
                "save_path": {"type": "string"},
            },
            "required": ["duration", "events"],
        },
    },
    {
        "name": "sonicforge_render",
        "description": "Render a full SonicForge recipe (kind sfx/music/scene).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "recipe": {"type": "object", "description": "Full recipe JSON."},
                "save_path": {"type": "string"},
            },
            "required": ["recipe"],
        },
    },
    {
        "name": "sonicforge_analyze",
        "description": "Measure a WAV file: LUFS, true peak, spectrum, width.",
        "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}},
                        "required": ["path"]},
    },
    {
        "name": "sonicforge_capabilities",
        "description": "List genres, moods, SFX, instruments, scales and the recipe schema.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _save(audio, sr: int, name: str, save_path: str | None = None) -> Path:
    if save_path:
        path = Path(save_path)
        if not path.suffix:
            path = path.with_suffix(".wav")
    else:
        path = Path.cwd() / name
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return export_audio(path, audio, sr, fmt=path.suffix.lstrip(".").lower() or "wav")
    except OSError:
        import tempfile
        path = Path(tempfile.gettempdir()) / path.name
        return export_audio(path, audio, sr, fmt="wav")


def _tool_sfx(args: dict) -> dict:
    audio, sr, meta = render_sfx(
        name=args.get("name"), description=args.get("description") or args.get("desc"),
        duration=args.get("duration"), intensity=float(args.get("intensity", 1.0)),
        seed=int(args.get("seed", 0)), sr=int(args.get("sr", 48000)),
        **(args.get("params") or {}))
    name = args.get("name") or "description"
    path = _save(audio, sr, f"sonicforge_{name}.wav", args.get("save_path"))
    return {**meta, "path": str(path), "analysis": analyze(audio, sr)}


def _tool_bgm(args: dict) -> dict:
    stems = bool(args.get("stems"))
    audio, sr, meta = render_music(
        genre=args.get("genre", "cinematic_score"), mood=args.get("mood", "epic"),
        duration=float(args.get("duration", 30)), seed=int(args.get("seed", 0)),
        sr=int(args.get("sr", 48000)), tempo=args.get("tempo"), key=args.get("key"),
        scale=args.get("scale"), energy=args.get("energy"), density=args.get("density"),
        brightness=args.get("brightness"), structure=args.get("structure"),
        instruments=args.get("instruments"), stems=stems)
    stem_buffers = meta.pop("_stems", {})
    if stems and stem_buffers:
        stem_dir = args.get("stem_dir") or str(Path(args.get("save_path", "sonicforge_bgm.wav")).parent / "stems")
        paths = export_stems(stem_dir, stem_buffers, sr, fmt="wav")
        meta["stems"] = [str(p) for p in paths]
    path = _save(audio, sr, "sonicforge_bgm.wav", args.get("save_path"))
    meta = {**meta, "path": str(path), "analysis": analyze(audio, sr)}
    score = meta.get("score") or {}
    meta["title"] = score.get("title")
    meta["score_summary"] = {
        "bpm": score.get("bpm"), "key": score.get("key"), "scale": score.get("scale"),
        "bars": score.get("bars"), "tracks": [t.get("name") for t in score.get("tracks", [])],
    }
    meta.pop("score", None)
    return meta


def _tool_scene(args: dict) -> dict:
    audio, sr, meta = render_scene(
        float(args.get("duration", 30)), args.get("events", []), music=args.get("music"),
        seed=int(args.get("seed", 0)), sr=int(args.get("sr", 48000)),
        duck_amount=float(args.get("duck", 0.0)), lufs=args.get("lufs"))
    path = _save(audio, sr, "sonicforge_scene.wav", args.get("save_path"))
    return {**meta, "path": str(path)}


def _tool_render(args: dict) -> dict:
    audio, sr, meta = render_recipe(args.get("recipe") or {})
    path = _save(audio, sr, "sonicforge_render.wav", args.get("save_path"))
    meta = dict(meta)
    meta.pop("_stems", None)
    return {**meta, "path": str(path)}


def _tool_analyze(args: dict) -> dict:
    data, sr = read_wav(args["path"])
    return {"path": args["path"], "analysis": analyze(data, sr)}


def _dispatch(name: str, args: dict) -> dict:
    if name == "sonicforge_sfx":
        return _tool_sfx(args)
    if name == "sonicforge_bgm":
        return _tool_bgm(args)
    if name == "sonicforge_scene":
        return _tool_scene(args)
    if name == "sonicforge_render":
        return _tool_render(args)
    if name == "sonicforge_analyze":
        return _tool_analyze(args)
    if name == "sonicforge_capabilities":
        return capabilities()
    raise ValueError(f"unknown tool {name!r}")


def _content(obj, is_error: bool = False) -> dict:
    return {
        "content": [{"type": "text",
                     "text": json.dumps(obj, indent=2, default=str, ensure_ascii=False)}],
        "isError": bool(is_error),
    }


def _response(msg_id, result):
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _error(msg_id, code: int, message: str, data=None):
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": err}


def _initialize() -> dict:
    return {
        "protocolVersion": "2024-11-05",
        "capabilities": {"tools": {}},
        "serverInfo": {"name": "sonicforge", "version": __version__},
    }


def _handle(msg: dict) -> dict | None:
    method = msg.get("method")
    msg_id = msg.get("id")
    if method == "initialize":
        return _response(msg_id, _initialize())
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return _response(msg_id, {})
    if method == "tools/list":
        return _response(msg_id, {"tools": _TOOLS})
    if method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            return _response(msg_id, _content(_dispatch(name, args)))
        except Exception as exc:
            return _response(msg_id, _content({"error": str(exc)}, is_error=True))
    if method and method.startswith("notifications/"):
        return None
    return _error(msg_id, -32601, f"method not found: {method}")


def _read_messages(stream):
    """Yield JSON-RPC messages; supports newline-delimited and Content-Length."""
    while True:
        line = stream.readline()
        if not line:
            return
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            try:
                length = int(stripped.split(b":", 1)[1].strip())
            except ValueError:
                continue
            stream.readline()  # blank line
            body = stream.read(length)
            if not body:
                return
            yield json.loads(body.decode("utf-8"))
        else:
            try:
                yield json.loads(stripped.decode("utf-8"))
            except json.JSONDecodeError:
                print(f"sonicforge-mcp: ignoring non-JSON line: {stripped[:80]!r}", file=sys.stderr)


def serve_stdio() -> int:
    for msg in _read_messages(sys.stdin.buffer):
        if not isinstance(msg, dict):
            continue
        response = _handle(msg)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(serve_stdio())
