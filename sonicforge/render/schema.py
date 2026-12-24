"""Machine-readable recipe schema and validation.

The recipe is the universal agent interface: plain JSON that describes a sound,
a piece of music, or a timed scene. It is deliberately permissive — unknown
fields are preserved so agents can attach their own metadata — but the fields
that matter are validated with actionable error messages.
"""
from __future__ import annotations

import copy
from typing import Any

SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "SonicForgeRecipe",
    "description": "Procedural audio recipe for SFX, music or a timed scene.",
    "type": "object",
    "required": ["kind"],
    "properties": {
        "kind": {
            "type": "string",
            "enum": ["sfx", "music", "scene"],
            "description": "sfx = one sound; music = a cue; scene = music + timed SFX.",
        },
        "sr": {"type": "integer", "minimum": 8000, "maximum": 192000, "default": 48000},
        "seed": {"type": "integer", "default": 0,
                 "description": "Deterministic seed. Same seed + recipe = bit-identical audio."},
        "duration": {"type": "number", "exclusiveMinimum": 0, "maximum": 3600,
                     "description": "Target seconds (SFX default duration, music/scene length)."},
        "sfx": {
            "type": "object",
            "properties": {
                "name": {"type": "string",
                         "description": "Named SFX from the catalog, e.g. impact, whoosh, ui_beep."},
                "description": {"type": "string",
                                 "description": "Free-language description; the grammar picks a generator and parameters."},
                "duration": {"type": "number", "exclusiveMinimum": 0},
                "intensity": {"type": "number", "minimum": 0.05, "maximum": 2.0, "default": 1.0},
                "params": {"type": "object",
                           "description": "Generator overrides (material, size, pitch, brightness, ...)."},
            },
        },
        "music": {
            "type": "object",
            "properties": {
                "genre": {"type": "string", "default": "cinematic_score"},
                "mood": {"type": "string", "default": "epic"},
                "duration": {"type": "number", "exclusiveMinimum": 0},
                "tempo": {"type": "number", "minimum": 40, "maximum": 220},
                "key": {"type": "string", "description": "e.g. D, F#, Bb"},
                "scale": {"type": "string", "description": "minor, dorian, lydian, phrygian, ..."},
                "energy": {"type": "number", "minimum": 0.05, "maximum": 1.2},
                "density": {"type": "number", "minimum": 0.05, "maximum": 1.1},
                "brightness": {"type": "number", "minimum": 0, "maximum": 1},
                "structure": {"type": "array", "items": {"type": "number"},
                              "minItems": 6, "maxItems": 6,
                              "description": "Energy multipliers for intro/build/main/break/main-2/outro."},
                "instruments": {"type": "array", "items": {"type": "object"},
                                "description": "Override the genre palette."},
                "lufs": {"type": "number", "minimum": -40, "maximum": -5,
                         "description": "Optional final loudness target override."},
            },
        },
        "scene": {
            "type": "object",
            "properties": {
                "duration": {"type": "number", "exclusiveMinimum": 0},
                "music": {"type": ["object", "boolean"],
                          "description": "Nested music recipe; true = default cue."},
                "events": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["at"],
                        "properties": {
                            "at": {"type": "number", "minimum": 0},
                            "sfx": {"type": "string"},
                            "desc": {"type": "string"},
                            "description": {"type": "string"},
                            "gain": {"type": "number", "minimum": 0, "maximum": 2, "default": 1.0},
                            "duration": {"type": "number", "exclusiveMinimum": 0},
                            "params": {"type": "object"},
                        },
                    },
                },
                "duck": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.0,
                         "description": "Duck the music under SFX (0-1)."},
                "lufs": {"type": "number", "minimum": -40, "maximum": -5,
                         "description": "Optional final loudness target."},
            },
        },
    },
    "examples": [
        {"kind": "sfx", "seed": 7, "sfx": {"description": "deep wet stone impact", "duration": 1.2}},
        {"kind": "music", "seed": 11, "music": {"genre": "epic_trailer", "mood": "heroic", "duration": 30}},
        {"kind": "scene", "seed": 3, "scene": {"duration": 12, "music": {"genre": "horror", "mood": "eerie"},
                                              "events": [{"at": 2.0, "sfx": "sting", "gain": 0.7},
                                                         {"at": 6.5, "desc": "distant door slam", "gain": 0.5}]}},
    ],
}


def _err(msg: str) -> ValueError:
    return ValueError(msg)


def validate_recipe(recipe: Any) -> dict:
    """Validate and normalise a recipe. Returns a deep copy with defaults filled."""
    if not isinstance(recipe, dict):
        raise _err("recipe must be a JSON object")
    r = copy.deepcopy(recipe)
    kind = r.get("kind")
    if kind not in ("sfx", "music", "scene"):
        raise _err(f"recipe.kind must be one of sfx, music, scene (got {kind!r})")
    sr = int(r.get("sr", 48000))
    if sr < 8000 or sr > 192000:
        raise _err("recipe.sr must be between 8000 and 192000")
    r["sr"] = sr
    seed = int(r.get("seed", 0))
    r["seed"] = seed
    if "duration" in r:
        d = float(r["duration"])
        if d <= 0 or d > 3600:
            raise _err("recipe.duration must be in (0, 3600] seconds")
        r["duration"] = d
    if kind == "sfx":
        s = r.get("sfx") or {}
        if not isinstance(s, dict):
            raise _err("recipe.sfx must be an object")
        if not s.get("name") and not (s.get("description") or s.get("desc")):
            raise _err("recipe.sfx needs a name or a description")
        r["sfx"] = s
    elif kind == "music":
        m = r.get("music") or {}
        if not isinstance(m, dict):
            raise _err("recipe.music must be an object")
        m.setdefault("duration", float(r.get("duration", 30.0)))
        r["music"] = m
    else:
        sc = r.get("scene") or {}
        if not isinstance(sc, dict):
            raise _err("recipe.scene must be an object")
        events = sc.get("events", [])
        if not isinstance(events, list):
            raise _err("recipe.scene.events must be an array")
        for i, ev in enumerate(events):
            if not isinstance(ev, dict) or "at" not in ev:
                raise _err(f"scene event {i} must be an object with an 'at' time")
            try:
                float(ev["at"])
            except (TypeError, ValueError):
                raise _err(f"scene event {i} has a non-numeric 'at'")
            if not (ev.get("sfx") or ev.get("desc") or ev.get("description")):
                raise _err(f"scene event {i} needs 'sfx' or 'desc'")
        sc.setdefault("duration", float(r.get("duration", 30.0)))
        r["scene"] = sc
    return r


def schema_help() -> dict:
    """Return the schema plus a short field guide for agents."""
    return {
        "schema": SCHEMA,
        "kinds": {
            "sfx": "one sound; use sfx.name (catalog) or sfx.description (free text)",
            "music": "a composed cue; genre + mood + duration are enough",
            "scene": "music bed + timed SFX events for video/podcast/game",
        },
        "tips": [
            "Same seed + same recipe produces bit-identical audio.",
            "Use sfx.description for novel sounds; the grammar ignores unknown words.",
            "Set sr=44100 for CD/YouTube delivery; 48000 for film/video.",
            "Use scene.duck (0.3-0.6) to keep narration/SFX audible over music.",
            "music.structure = 6 numbers controlling the energy arc.",
        ],
    }
