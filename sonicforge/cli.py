"""SonicForge command-line interface.

Examples
--------
sonicforge sfx impact --duration 1.2 --seed 42 --out hit.wav
sonicforge sfx --desc "deep wet stone impact" --out hit.wav
sonicforge bgm --genre epic_trailer --mood heroic --duration 30 --out trailer.wav
sonicforge bgm --genre trap --duration 20 --stems stems/ --lufs -12
sonicforge scene --duration 20 --events '[{"at":2,"sfx":"whoosh"}]' --music '{"genre":"horror","mood":"eerie"}'
sonicforge render recipe.json --out scene.wav
sonicforge analyze hit.wav
sonicforge capabilities
sonicforge serve --port 8080
sonicforge mcp
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ._version import __version__
from .core.util import SR_DEFAULT, read_wav
from .render.engine import capabilities, render_music, render_recipe, render_scene, render_sfx
from .render.export import analyze, export_stems, normalize_lufs, true_peak_db
from .sfx import list_sfx, list_tags, sfx_catalog


def _json_loads(text: str, what: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"error: invalid JSON for {what}: {exc}") from exc


def _parse_structure(text: str | None):
    if not text:
        return None
    try:
        values = [float(x.strip()) for x in text.split(",")]
    except ValueError as exc:
        raise SystemExit(f"error: --structure must be 6 comma-separated numbers") from exc
    if len(values) != 6:
        raise SystemExit("error: --structure needs exactly 6 numbers")
    return values


def _sanitize(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name).strip("_") or "audio"


def _summary(kind: str, meta: dict, sr: int, path: Path, json_mode: bool, quiet: bool) -> None:
    if quiet:
        return
    a = meta.get("analysis", {})
    if json_mode:
        print(json.dumps({**meta, "path": str(path), "format": path.suffix.lstrip(".")},
                         indent=2, default=str))
        return
    title = meta.get("music_title") or meta.get("name") or meta.get("kind", kind)
    print(f"SonicForge {__version__} | {kind} | {title} | "
          f"{meta.get('duration', 0):.2f}s | {sr} Hz | "
          f"{a.get('lufs', 'n/a')} LUFS | {a.get('true_peak_dbtp', 'n/a')} dBTP | "
          f"{path}")


def _export(audio, sr: int, out: str | None, default_name: str, fmt: str,
            bitrate: str, bits: int, kind: str, meta: dict, json_mode: bool, quiet: bool) -> int:
    from .render.export import export_audio
    if out is None:
        out = f"sonicforge_{_sanitize(default_name)}.{fmt}"
    path = Path(out)
    try:
        path = export_audio(path, audio, sr, fmt=fmt, bitrate=bitrate, bits=bits,
                            seed=int(meta.get("seed", 0)))
    except (OSError, ValueError) as exc:
        print(f"error: could not export {out}: {exc}", file=sys.stderr)
        return 2
    meta = dict(meta)
    meta["path"] = str(path)
    meta["format"] = fmt
    _summary(kind, meta, sr, path, json_mode, quiet)
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--sr", type=int, default=SR_DEFAULT,
                        help="sample rate (default 48000)")
    common.add_argument("--seed", type=int, default=0,
                        help="deterministic seed (same seed = same audio)")
    common.add_argument("--json", action="store_true", help="machine-readable JSON output")
    common.add_argument("--quiet", action="store_true", help="suppress summary")

    p = argparse.ArgumentParser(
        prog="sonicforge",
        description="Procedural SFX and BGM engine. No samples, no AI models.",
    )
    p.add_argument("--version", action="version", version=f"sonicforge {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # sfx
    sp = sub.add_parser("sfx", parents=[common], help="render a sound effect")
    sp.add_argument("name", nargs="?", help="named SFX (see 'sonicforge catalog')")
    sp.add_argument("--desc", help="free-language description (grammar-generated)")
    sp.add_argument("--duration", type=float, help="duration in seconds")
    sp.add_argument("--intensity", type=float, default=1.0, help="0.05-2.0 amplitude/character")
    sp.add_argument("--params", help='JSON object of generator overrides')
    sp.add_argument("--out", help="output file (default sonicforge_<name>.wav)")
    sp.add_argument("--format", default="wav", choices=["wav", "flac", "ogg", "mp3", "opus"])
    sp.add_argument("--bitrate", default="192k")
    sp.add_argument("--bits", type=int, default=16, choices=[16, 24, 32])

    # bgm
    bp = sub.add_parser("bgm", parents=[common], help="compose and render a music cue")
    bp.add_argument("--genre", default="cinematic_score", help="genre (see capabilities)")
    bp.add_argument("--mood", default="epic", help="mood (see capabilities)")
    bp.add_argument("--duration", type=float, default=30.0, help="seconds")
    bp.add_argument("--tempo", type=float, help="BPM override")
    bp.add_argument("--key", help="key, e.g. D, F#, Bb")
    bp.add_argument("--scale", help="scale, e.g. minor, dorian, lydian")
    bp.add_argument("--energy", type=float, help="0.05-1.2 energy override")
    bp.add_argument("--density", type=float, help="0.05-1.1 density override")
    bp.add_argument("--brightness", type=float, help="0-1 brightness override")
    bp.add_argument("--structure", help="6 comma-separated section energy values")
    bp.add_argument("--lufs", type=float, help="final loudness target")
    bp.add_argument("--stems", help="directory for per-track WAV stems")
    bp.add_argument("--markers", help="write beat/drop/FX video-sync markers JSON to this path")
    bp.add_argument("--out", help="output file")
    bp.add_argument("--format", default="wav", choices=["wav", "flac", "ogg", "mp3", "opus"])
    bp.add_argument("--bitrate", default="192k")
    bp.add_argument("--bits", type=int, default=16, choices=[16, 24, 32])

    # scene
    cp = sub.add_parser("scene", parents=[common], help="music bed + timed SFX")
    cp.add_argument("--duration", type=float, default=30.0)
    cp.add_argument("--events", help='JSON array, e.g. [{"at":1.5,"sfx":"whoosh","gain":0.8}]')
    cp.add_argument("--recipe", help="JSON file with a scene recipe")
    cp.add_argument("--music", help="JSON music recipe, or 'none'")
    cp.add_argument("--music-genre", help="convenience: music genre")
    cp.add_argument("--music-mood", help="convenience: music mood")
    cp.add_argument("--duck", type=float, default=0.0, help="duck music under SFX (0-1)")
    cp.add_argument("--lufs", type=float, help="final loudness target")
    cp.add_argument("--out", help="output file")
    cp.add_argument("--format", default="wav", choices=["wav", "flac", "ogg", "mp3", "opus"])
    cp.add_argument("--bitrate", default="192k")
    cp.add_argument("--bits", type=int, default=16, choices=[16, 24, 32])

    # render recipe
    rp = sub.add_parser("render", parents=[common], help="render any JSON recipe")
    rp.add_argument("recipe", nargs="?", help="recipe JSON file, or '-' for stdin")
    rp.add_argument("--out", help="output file")
    rp.add_argument("--stems", help="directory for music stems")
    rp.add_argument("--format", default="wav", choices=["wav", "flac", "ogg", "mp3", "opus"])
    rp.add_argument("--bitrate", default="192k")
    rp.add_argument("--bits", type=int, default=16, choices=[16, 24, 32])

    # analyze
    ap = sub.add_parser("analyze", parents=[common], help="measure an audio file")
    ap.add_argument("file", help="WAV file to analyze")

    # capabilities / catalog
    cap = sub.add_parser("capabilities", parents=[common], help="print the capability catalog")
    cap.add_argument("--out", help="write JSON to this file instead of stdout")
    cat = sub.add_parser("catalog", parents=[common], help="list SFX names/tags")
    cat.add_argument("--tag", help="only SFX with this tag")
    cat.add_argument("--out", help="write JSON to this file instead of stdout")

    # pack
    pk = sub.add_parser("pack", parents=[common], help="render a curated creator SFX bundle pack")
    pk.add_argument("name", nargs="?", help="pack name (omit with --list to see all packs)")
    pk.add_argument("--list", action="store_true", help="list available SFX bundle packs")
    pk.add_argument("--out", default="sonicforge_pack", help="output directory")
    pk.add_argument("--format", default="wav", choices=["wav", "flac", "ogg", "mp3", "opus"])
    pk.add_argument("--bitrate", default="192k")

    # server / mcp
    srv = sub.add_parser("serve", parents=[common], help="run the HTTP API")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8080)
    mcp = sub.add_parser("mcp", parents=[common], help="run the MCP stdio server")

    # version
    sub.add_parser("version", parents=[common], help="print version")
    return p


def _cmd_sfx(args) -> int:
    if not args.name and not args.desc:
        print("error: provide a named SFX or --desc", file=sys.stderr)
        return 2
    params = _json_loads(args.params, "--params") if args.params else {}
    try:
        audio, sr, meta = render_sfx(name=args.name, description=args.desc,
                                      duration=args.duration, intensity=args.intensity,
                                      seed=args.seed, sr=args.sr, **params)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    name = args.name or _sanitize(args.desc)[:24]
    return _export(audio, sr, args.out, f"sfx_{name}", args.format, args.bitrate,
                   args.bits, "sfx", meta, args.json, args.quiet)


def _cmd_bgm(args) -> int:
    kwargs = {}
    if args.tempo is not None:
        kwargs["tempo"] = args.tempo
    if args.key:
        kwargs["key"] = args.key
    if args.scale:
        kwargs["scale"] = args.scale
    if args.energy is not None:
        kwargs["energy"] = args.energy
    if args.density is not None:
        kwargs["density"] = args.density
    if args.brightness is not None:
        kwargs["brightness"] = args.brightness
    structure = _parse_structure(args.structure)
    if structure:
        kwargs["structure"] = structure
    try:
        if args.stems:
            audio, sr, meta = render_music(genre=args.genre, mood=args.mood,
                                            duration=args.duration, seed=args.seed,
                                            sr=args.sr, stems=True, **kwargs)
            stems = meta.pop("_stems", {})
            if stems:
                paths = export_stems(args.stems, stems, sr, fmt="wav")
                meta["stems"] = [str(p) for p in paths]
        else:
            audio, sr, meta = render_music(genre=args.genre, mood=args.mood,
                                           duration=args.duration, seed=args.seed,
                                           sr=args.sr, **kwargs)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.lufs is not None:
        audio = normalize_lufs(audio, sr, args.lufs, 0.95)
        tp = true_peak_db(audio, sr)
        if tp > -1.0:
            audio = audio * (10.0 ** ((-1.0 - tp) / 20.0))
    if args.markers:
        from .music.composer import compose as _compose_markers
        sc = _compose_markers(genre=args.genre, mood=args.mood,
                              duration=args.duration, seed=args.seed, **kwargs)
        mpath = sc.export_markers(args.markers)
        meta["markers"] = str(mpath)
    meta.setdefault("seed", args.seed)
    return _export(audio, sr, args.out, f"bgm_{args.genre}", args.format,
                   args.bitrate, args.bits, "bgm", meta, args.json, args.quiet)


def _cmd_scene(args) -> int:
    if args.recipe:
        recipe = _json_loads(Path(args.recipe).read_text(), "recipe")
        try:
            audio, sr, meta = render_recipe(recipe)
        except (KeyError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        meta.setdefault("seed", args.seed)
        return _export(audio, sr, args.out, "scene", args.format, args.bitrate,
                       args.bits, "scene", meta, args.json, args.quiet)
    if not args.events:
        print("error: provide --events JSON or --recipe", file=sys.stderr)
        return 2
    events = _json_loads(args.events, "--events")
    if not isinstance(events, list):
        print("error: --events must be a JSON array", file=sys.stderr)
        return 2
    if args.music == "none":
        music = None
    elif args.music:
        music = _json_loads(args.music, "--music")
    elif args.music_genre or args.music_mood:
        music = {"genre": args.music_genre or "cinematic_score",
                 "mood": args.music_mood or "epic"}
    else:
        music = None
    try:
        audio, sr, meta = render_scene(args.duration, events, music=music,
                                        seed=args.seed, sr=args.sr,
                                        duck_amount=args.duck, lufs=args.lufs)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    meta.setdefault("seed", args.seed)
    return _export(audio, sr, args.out, "scene", args.format, args.bitrate,
                   args.bits, "scene", meta, args.json, args.quiet)


def _cmd_render(args) -> int:
    if not args.recipe or args.recipe == "-":
        recipe = _json_loads(sys.stdin.read(), "stdin")
    else:
        recipe = _json_loads(Path(args.recipe).read_text(), "recipe")
    try:
        audio, sr, meta = render_recipe(recipe, stems=bool(args.stems))
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.stems:
        stems = meta.pop("_stems", {})
        if stems:
            paths = export_stems(args.stems, stems, sr, fmt="wav")
            meta["stems"] = [str(p) for p in paths]
    return _export(audio, sr, args.out, str(recipe.get("kind", "render")), args.format,
                   args.bitrate, args.bits, str(recipe.get("kind", "render")), meta,
                   args.json, args.quiet)


def _cmd_analyze(args) -> int:
    try:
        try:
            import soundfile as _sf
            data, sr = _sf.read(args.file, always_2d=False)
        except Exception:
            data, sr = read_wav(args.file)
    except Exception as exc:
        print(f"error: could not read {args.file}: {exc}", file=sys.stderr)
        return 2
    result = analyze(data, sr)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for k, v in result.items():
            print(f"{k:>22}: {v}")
    return 0


def _cmd_pack(args) -> int:
    from .sfx.packs import SFX_PACKS, list_packs, render_pack
    if args.list or not args.name:
        if args.json:
            print(json.dumps(SFX_PACKS, indent=2))
        else:
            for name in list_packs():
                print(f"{name:<18} ({len(SFX_PACKS[name])} SFX): {', '.join(SFX_PACKS[name])}")
        return 0
    try:
        paths = render_pack(args.name, args.out, sr=args.sr, fmt=args.format,
                            bitrate=args.bitrate, seed=args.seed)
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"pack": args.name, "out": args.out, "files": paths}, indent=2))
    elif not args.quiet:
        print(f"rendered pack '{args.name}' ({len(paths)} files) -> {args.out}")
    return 0


def _cmd_capabilities(args) -> int:
    data = capabilities()
    text = json.dumps(data, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(text + "\n")
        if not args.quiet:
            print(f"wrote {args.out}")
    else:
        print(text)
    return 0


def _cmd_catalog(args) -> int:
    if args.tag:
        data = {args.tag: list_tags().get(args.tag, [])}
    else:
        data = sfx_catalog()
    text = json.dumps(data, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(text + "\n")
        if not args.quiet:
            print(f"wrote {args.out}")
    else:
        if args.json:
            print(text)
        else:
            if args.tag:
                for name in data[args.tag]:
                    print(name)
            else:
                for name, info in data.items():
                    print(f"{name:<28} {info['generator']:<12} {','.join(info['tags'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command
    if cmd == "sfx":
        return _cmd_sfx(args)
    if cmd == "bgm":
        return _cmd_bgm(args)
    if cmd == "scene":
        return _cmd_scene(args)
    if cmd == "render":
        return _cmd_render(args)
    if cmd == "analyze":
        return _cmd_analyze(args)
    if cmd == "capabilities":
        return _cmd_capabilities(args)
    if cmd == "catalog":
        return _cmd_catalog(args)
    if cmd == "pack":
        return _cmd_pack(args)
    if cmd == "serve":
        from .agents.http_server import serve
        try:
            serve(args.host, args.port)
        except KeyboardInterrupt:
            return 0
        return 0
    if cmd == "mcp":
        from .agents.mcp_server import serve_stdio
        return serve_stdio()
    if cmd == "version":
        print(f"sonicforge {__version__}")
        return 0
    parser.error(f"unknown command {cmd!r}")
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
