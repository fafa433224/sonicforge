"""Recipe rendering engine: JSON in, audio out.

This is the universal agent surface. A recipe is a small JSON object with a
``kind`` of ``sfx``, ``music`` or ``scene``. The engine validates it, renders
the audio deterministically and returns metadata including measurements.
"""
from __future__ import annotations

import difflib
from typing import Any

import numpy as np

from .._version import __version__
from ..core.fx import duck, limit
from ..core.util import (
    SR_DEFAULT,
    as_stereo,
    db_to_lin,
    fade_edges,
    normalize,
    place,
    samples,
)
from ..music import compose, render_score
from ..sfx import generate_sfx, list_sfx, sfx_from_description
from .export import analyze, measure_lufs, normalize_lufs, true_peak_db
from .schema import SCHEMA, validate_recipe


def _close_name(name: str) -> str:
    matches = difflib.get_close_matches(name, list_sfx(), n=1, cutoff=0.55)
    return f" Did you mean {matches[0]!r}?" if matches else ""


def _render_sfx(recipe: dict, sr: int) -> tuple[np.ndarray, int, dict]:
    s = recipe.get("sfx") or {}
    name = s.get("name")
    desc = s.get("description") or s.get("desc")
    duration = s.get("duration", recipe.get("duration"))
    intensity = float(s.get("intensity", recipe.get("intensity", 1.0)))
    params = dict(s.get("params", {}))
    seed = int(recipe.get("seed", 0))
    warnings: list[str] = []
    used = None
    audio = None
    if name:
        try:
            audio = generate_sfx(name, seed=seed, duration=duration,
                                  intensity=intensity, sr=sr, **params)
            used = name
        except KeyError as exc:
            if not desc:
                raise ValueError(f"unknown SFX {name!r}.{_close_name(str(name))}") from exc
            warnings.append(f"unknown SFX {name!r}; using description instead")
    if audio is None:
        if not desc:
            raise ValueError("sfx recipe needs a name or a description")
        audio = sfx_from_description(desc, seed=seed, duration=duration, sr=sr,
                                     intensity=intensity, **params)
        used = desc
    audio = as_stereo(audio)
    audio = fade_edges(audio, sr, 0.002, 0.03)
    meta = {
        "kind": "sfx", "seed": seed, "sr": sr,
        "duration": round(len(audio) / sr, 4),
        "name": used, "analysis": analyze(audio, sr), "warnings": warnings,
    }
    return audio, sr, meta


def _music_kwargs(m: dict, seed: int, duration: float) -> dict:
    return {
        "genre": m.get("genre", "cinematic_score"),
        "mood": m.get("mood", "epic"),
        "duration": float(m.get("duration", duration)),
        "seed": seed,
        "tempo": m.get("tempo"),
        "key": m.get("key"),
        "scale": m.get("scale"),
        "energy": m.get("energy"),
        "density": m.get("density"),
        "brightness": m.get("brightness"),
        "structure": m.get("structure"),
        "instruments": m.get("instruments"),
    }


def _render_music(recipe: dict, sr: int, stems: bool = False) -> tuple[np.ndarray, int, dict]:
    m = recipe.get("music") or {}
    score = compose(**_music_kwargs(m, int(recipe.get("seed", 0)), float(recipe.get("duration", 30.0))))
    if stems:
        audio, stem_buffers = render_score(score, sr=sr, stems=True)
    else:
        audio = render_score(score, sr=sr)
        stem_buffers = None
    target = m.get("lufs")
    if target is not None:
        audio = normalize_lufs(audio, sr, float(target), 0.95)
        tp = true_peak_db(audio, sr)
        if tp > -1.0:
            audio = audio * db_to_lin(-1.0 - tp)
    meta = {
        "kind": "music", "seed": int(recipe.get("seed", 0)), "sr": sr,
        "duration": round(len(audio) / sr, 4),
        "score": score.to_dict(), "analysis": analyze(audio, sr),
        "lufs": float(target) if target is not None else None,
    }
    if stem_buffers is not None:
        meta["_stems"] = stem_buffers
    return audio, sr, meta


def _render_scene(recipe: dict, sr: int) -> tuple[np.ndarray, int, dict]:
    sc = recipe.get("scene") or {}
    seed = int(recipe.get("seed", 0))
    duration = float(sc.get("duration", recipe.get("duration", 30.0)))
    n = samples(duration, sr)
    music_cfg = sc.get("music")
    music_buf = np.zeros((n, 2), dtype=np.float64)
    score = None
    if music_cfg:
        mc = dict(music_cfg) if isinstance(music_cfg, dict) else {}
        mc.setdefault("duration", duration)
        score = compose(**_music_kwargs(mc, seed + 101, duration))
        music_buf = render_score(score, sr=sr)
        if len(music_buf) < n:
            music_buf = np.pad(music_buf, ((0, n - len(music_buf)), (0, 0)))
        music_buf = music_buf[:n]
    sfx_buf = np.zeros((n, 2), dtype=np.float64)
    warnings: list[str] = []
    for i, ev in enumerate(sc.get("events", [])):
        at = float(ev["at"])
        name = ev.get("sfx")
        desc = ev.get("desc") or ev.get("description")
        dur = ev.get("duration", ev.get("dur"))
        gain = float(ev.get("gain", 1.0))
        params = dict(ev.get("params", {}))
        try:
            if name:
                s = generate_sfx(name, seed=seed + int(at * 1000) + i * 7,
                                 duration=dur, sr=sr, **params)
            else:
                s = sfx_from_description(desc, seed=seed + int(at * 1000) + i * 7,
                                          duration=dur, sr=sr, **params)
        except KeyError as exc:
            warnings.append(f"event {i} ({name or desc!r}) skipped: {exc}")
            continue
        place(sfx_buf, as_stereo(s), samples(at, sr), gain)
    duck_amount = float(sc.get("duck", 0.0))
    if duck_amount > 0 and np.max(np.abs(sfx_buf)) > 1e-6:
        music_buf = duck(music_buf, sfx_buf, sr, depth=min(0.95, duck_amount),
                         attack=0.005, release=0.15)
    mix = music_buf + sfx_buf
    mix = fade_edges(mix, sr, 0.005, min(0.5, max(0.05, duration * 0.08)))
    mix = limit(mix, sr, 0.95)
    target = sc.get("lufs")
    if target:
        mix = normalize_lufs(mix, sr, float(target), 0.95)
    meta = {
        "kind": "scene", "seed": seed, "sr": sr,
        "duration": round(len(mix) / sr, 4),
        "events": len(sc.get("events", [])),
        "music_title": score.title if score else None,
        "analysis": analyze(mix, sr), "warnings": warnings,
    }
    return mix, sr, meta


def render_recipe(recipe: dict[str, Any], stems: bool = False) -> tuple[np.ndarray, int, dict]:
    """Render a validated recipe. Returns ``(audio, sample_rate, metadata)``.

    Audio is a float32 stereo numpy array. Metadata includes an analysis
    block (LUFS, true peak, spectrum, width) and, for music, the full score.
    With ``stems=True`` for music, metadata contains ``_stems`` (name -> array).
    """
    r = validate_recipe(recipe)
    sr = int(r["sr"])
    kind = r["kind"]
    if kind == "sfx":
        return _render_sfx(r, sr)
    if kind == "music":
        return _render_music(r, sr, stems=stems)
    return _render_scene(r, sr)


def render_sfx(name: str | None = None, description: str | None = None,
               duration: float | None = None, intensity: float = 1.0,
               seed: int = 0, sr: int = SR_DEFAULT, **params) -> tuple[np.ndarray, int, dict]:
    return _render_sfx({"sfx": {"name": name, "description": description,
                                "duration": duration, "intensity": intensity,
                                "params": params}, "seed": seed, "sr": sr}, sr)


def render_music(genre: str = "cinematic_score", mood: str = "epic",
                 duration: float = 30.0, seed: int = 0, sr: int = SR_DEFAULT,
                 stems: bool = False, **kwargs) -> tuple[np.ndarray, int, dict]:
    recipe = {"kind": "music", "seed": seed, "sr": sr,
              "music": dict(kwargs, genre=genre, mood=mood, duration=duration)}
    return render_recipe(recipe, stems=stems)


def render_scene(duration: float, events: list[dict], music: dict | bool | None = None,
                 seed: int = 0, sr: int = SR_DEFAULT, duck_amount: float = 0.0,
                 lufs: float | None = None) -> tuple[np.ndarray, int, dict]:
    recipe = {"kind": "scene", "seed": seed, "sr": sr,
              "scene": {"duration": duration, "events": events, "music": music,
                        "duck": duck_amount, "lufs": lufs}}
    return render_recipe(recipe)


def capabilities() -> dict:
    """Machine-readable capability catalog for agents and documentation."""
    from ..core.pro_dsp import pro_capabilities
    from ..music import get_genres, get_moods, list_capabilities as music_caps
    from ..music.instruments import list_instruments
    from ..sfx import list_tags
    return {
        "name": "sonicforge",
        "version": __version__,
        "description": "Procedural, sample-free SFX and BGM engine for agents and humans",
        "kinds": ["sfx", "music", "scene"],
        "sfx_count": len(list_sfx()),
        "sfx_tags": list_tags(),
        "instruments": list_instruments(),
        "genres": get_genres(),
        "moods": get_moods(),
        "music": music_caps(),
        "pro_libraries": pro_capabilities(),
        "formats": ["wav", "flac", "ogg", "mp3", "opus"],
        "sample_rates": [22050, 24000, 32000, 44100, 48000, 88200, 96000],
        "max_duration_seconds": 3600,
        "schema": SCHEMA,
        "interfaces": ["cli", "python", "http", "mcp", "json-recipe"],
    }
