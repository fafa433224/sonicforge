"""Generative SFX grammar: turn plain-language descriptions into unique sounds.

This is the "no templates" layer. Instead of picking a fixed sample, an agent
can say ``"deep wet stone impact with glassy debris"`` and the grammar maps the
words to a generator family plus continuous parameter ranges. The result is
deterministic for a given seed but different for every seed.

The vocabulary is intentionally broad (hundreds of words). Unknown words are
ignored, so agents can pass free-form descriptions without validation errors.
"""
from __future__ import annotations

import math
import re
from typing import Iterable

import numpy as np

from ..core.util import (
    SR_DEFAULT,
    as_stereo,
    fade_edges,
    normalize,
    peak,
    place,
    samples,
)
from .library import SFX_LIBRARY, _default_duration, generate_sfx

_SURFACES = {
    "gravel", "concrete", "wood", "snow", "grass", "sand", "wet", "water",
    "metal", "leaves", "mud", "carpet", "tile",
}


# --------------------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------------------
# Category words -> canonical base SFX name. Multiple words may map to the same
# base; the first category word wins, later words add variety.
CATEGORY_MAP = {
    # impacts / hits
    "impact": "impact", "hit": "impact", "collision": "impact", "thud": "impact",
    "punch": "punch", "smash": "impact_hard", "crash": "impact_hard",
    "boom": "boom", "slam": "impact_hard", "bump": "impact_soft", "knock": "foley_knock",
    "boom_deep": "deep_boom", "sub_boom": "deep_boom",
    # whooshes
    "whoosh": "whoosh", "swoosh": "whoosh", "swish": "whoosh", "pass": "whoosh_vehicle",
    "gust": "ambience_wind", "swish_air": "whoosh_air",
    # risers
    "riser": "riser", "rise": "riser", "build": "riser", "buildup": "riser",
    "reverse": "reverse_riser", "sweep_up": "riser_tone", "sweep_down": "down_riser",
    # explosions
    "explosion": "explosion", "explode": "explosion", "blast": "blast",
    "dynamite": "dynamite", "detonate": "explosion_big",
    # footsteps
    "footstep": "footstep", "step": "footstep", "walk": "footstep", "run": "footstep",
    # UI
    "ui": "ui_beep", "click": "ui_click", "beep": "ui_beep", "notification": "ui_notification",
    "pop": "ui_popup", "popup": "ui_popup",
    "alert": "ui_alarm", "confirm": "ui_confirm", "error": "ui_error",
    "toggle": "ui_toggle", "button": "ui_click", "pop_up": "ui_popup",
    # chimes
    "chime": "chime", "bell": "bell", "ding": "ding", "notification_chime": "chime",
    "jingle": "chime", "ident": "logo_chime", "sonar": "sonar",
    # weapons
    "gun": "gunshot", "gunshot": "gunshot", "shot": "gunshot", "rifle": "gunshot_rifle",
    "pistol": "gunshot_pistol", "shotgun": "gunshot_shotgun",
    "sword": "sword_swing", "blade": "whoosh_blade", "slash": "sword_swing",
    "clash": "sword_clash", "arrow": "arrow_hit", "bow": "bow_release",
    "stab": "knife_stab", "shield": "shield_block", "reload": "reload",
    # energy / sci-fi
    "laser": "laser", "plasma": "plasma_bolt", "teleport": "teleport", "warp": "warp",
    "magic": "magic_cast", "spell": "spell", "forcefield": "force_field",
    "force_field": "force_field", "shield_up": "shield_up", "lightning": "lightning",
    "electric": "electric_bolt",
    # vehicles
    "car": "car_pass", "engine": "engine_loop", "jet": "jet_flyby",
    "spaceship": "spaceship_hum", "motorcycle": "motorcycle", "train": "train_pass",
    "helicopter": "helicopter", "screech": "tire_screech", "bicycle": "bicycle",
    "hover": "hover", "vehicle": "whoosh_vehicle",
    # creatures
    "roar": "roar", "monster": "monster", "dinosaur": "dinosaur", "growl": "growl",
    "bird": "bird_chirp", "chirp": "bird_chirp", "insect": "insect", "cricket": "insect",
    "dog": "dog_bark", "bark": "dog_bark", "cat": "cat_meow", "meow": "cat_meow",
    "wolf": "wolf_howl", "howl": "wolf_howl", "snake": "snake_hiss", "hiss": "snake_hiss",
    "screech_creature": "screech", "zombie": "zombie", "owl": "owl", "whale": "whale",
    "bee": "bee", "mosquito": "mosquito", "frog": "frog", "pig": "pig",
    "horse": "horse_neigh", "cow": "cow_moo", "sheep": "sheep_baa",
    "chicken": "chicken_cluck", "rooster": "rooster",
    # ambiences
    "wind": "ambience_wind", "rain": "ambience_rain", "fire": "ambience_fire",
    "forest": "ambience_forest", "jungle": "ambience_jungle", "crowd": "ambience_crowd",
    "ocean": "ambience_ocean", "waves": "ambience_waves", "beach": "ambience_beach",
    "cave": "ambience_cave", "city": "ambience_city", "traffic": "ambience_traffic",
    "space": "ambience_space", "machine": "ambience_machine_room",
    "factory": "ambience_factory", "waterfall": "ambience_waterfall",
    "river": "ambience_river", "stream": "ambience_stream", "swamp": "ambience_swamp",
    "haunted": "ambience_haunted", "battle": "ambience_battle",
    "roomtone": "ambience_room_tone", "office": "ambience_office",
    "storm": "ambience_storm", "desert": "ambience_desert_wind",
    # textures
    "gravel": "texture_gravel", "rocks": "texture_gravel", "snow": "texture_snow_crunch",
    "crunch": "texture_snow_crunch", "grass": "texture_grass", "leaves": "texture_grass",
    "splash": "texture_water_splash", "water": "texture_water_splash",
    "shatter": "texture_glass_shatter", "glass": "texture_glass_shatter",
    "paper": "texture_paper", "page": "texture_paper", "fabric": "texture_fabric",
    "cloth": "texture_fabric", "scrape": "texture_metal_scrape",
    "wood_break": "texture_wood_break", "landslide": "texture_rock_slide",
    "sand": "texture_sand", "mud": "texture_mud", "ice": "texture_ice_crack",
    "bone": "texture_bone_break", "sizzle": "texture_sizzle", "embers": "texture_sparks",
    "sparks": "texture_sparks", "steam": "texture_steam", "mist": "texture_steam",
    "shimmer": "texture_magic_shimmer", "sparkle": "texture_magic_shimmer",
    # stingers
    "braam": "braam", "sting": "sting", "logo": "logo_chime", "drop": "sub_drop",
    "trailer": "trailer_hit", "trailer_hit": "trailer_hit",
    "orchestral": "orchestral_hit", "tape_stop": "tape_stop", "glitch": "glitch",
    "tension": "tension_drone", "transition": "transition_hit",
    # foley
    "door": "foley_door_close", "lock": "foley_lock", "keys": "foley_keys",
    "coin": "foley_coin", "camera": "foley_camera", "pour": "foley_water_pour",
    "chain": "foley_chain", "switch": "foley_switch", "zipper": "foley_zipper",
    "balloon": "foley_balloon_pop", "whistle": "foley_whistle",
    "heartbeat": "foley_heartbeat", "breath": "foley_breath",
    "clock": "foley_clock_tick", "vibrate": "foley_phone_vibrate",
    "match": "foley_match_light", "candle": "foley_candle_blow",
    "hydraulic": "foley_hydraulic", "elevator": "foley_elevator",
    "gate": "foley_gate", "safe": "foley_safe", "confetti": "foley_confetti",
    "applause": "foley_applause", "laugh": "foley_laugh", "cough": "foley_cough",
}

# Material words influence impact/glass/wood timbres when the base supports it.
MATERIAL_MAP = {
    "metallic": "metal", "metal": "metal", "steel": "metal", "iron": "metal",
    "glassy": "glass", "glass": "glass", "crystal": "glass", "ice": "ice",
    "wooden": "wood", "wood": "wood", "stone": "stone", "rock": "stone",
    "concrete": "concrete", "dirt": "dirt", "earth": "dirt", "soil": "dirt",
    "flesh": "flesh", "rubber": "rubber", "ceramic": "ceramic", "paper": "paper",
    "bone": "bone", "water": "water", "snow": "snow", "sand": "sand",
}

# Modifiers -> continuous parameter overrides (applied on top of the base).
MODIFIER_MAP: dict[str, dict] = {
    "deep":        {"pitch": 0.7, "brightness": 0.7},
    "low":         {"pitch": 0.8, "brightness": 0.8},
    "high":        {"pitch": 1.35, "brightness": 1.1},
    "huge":        {"size": 1.6, "decay": 1.3},
    "big":         {"size": 1.3, "decay": 1.15},
    "large":       {"size": 1.25, "decay": 1.1},
    "massive":     {"size": 1.9, "decay": 1.5},
    "small":       {"size": 0.65},
    "tiny":        {"size": 0.45, "pitch": 1.25},
    "little":      {"size": 0.75},
    "bright":      {"brightness": 1.3},
    "brilliant":   {"brightness": 1.4},
    "dark":        {"brightness": 0.45, "pitch": 0.85},
    "muted":       {"brightness": 0.5, "intensity": 0.8},
    "soft":        {"intensity": 0.7, "decay": 0.85},
    "gentle":      {"intensity": 0.65, "decay": 0.9},
    "hard":        {"brightness": 0.95, "decay": 1.1, "intensity": 1.1},
    "heavy":       {"size": 1.2, "decay": 1.2},
    "powerful":    {"size": 1.2, "intensity": 1.2},
    "fast":        {"dur_scale": 0.55, "attack": 0.001},
    "quick":       {"dur_scale": 0.65},
    "slow":        {"dur_scale": 1.5},
    "long":        {"dur_scale": 1.6, "decay": 1.25},
    "short":       {"dur_scale": 0.5},
    "distant":     {"reverb_mix": 0.4, "intensity": 0.85, "distance": 0.5},
    "far":         {"reverb_mix": 0.45, "distance": 0.55, "intensity": 0.8},
    "close":       {"reverb_mix": 0.05, "distance": 0.0, "intensity": 1.1},
    "dry":         {"reverb_mix": 0.03},
    "wet":         {"reverb_mix": 0.5},
    "wetness":     {"reverb_mix": 0.45},
    "crunchy":     {"debris": 1.5, "brightness": 0.85},
    "dirty":       {"debris": 1.4, "brightness": 0.6},
    "clean":       {"debris": 0.4, "brightness": 0.7},
    "smooth":      {"debris": 0.2, "brightness": 0.6},
    "epic":        {"size": 1.35, "reverb_mix": 0.4, "decay": 1.35},
    "cinematic":   {"size": 1.2, "reverb_mix": 0.35, "decay": 1.25},
    "trailer":     {"size": 1.4, "reverb_mix": 0.45, "decay": 1.4},
    "scary":       {"pitch": 0.8, "brightness": 0.5, "reverb_mix": 0.35},
    "eerie":       {"pitch": 0.75, "brightness": 0.45, "reverb_mix": 0.4},
    "horror":      {"pitch": 0.7, "brightness": 0.4, "reverb_mix": 0.4},
    "funny":       {"pitch": 1.3, "brightness": 0.8},
    "playful":     {"pitch": 1.2, "brightness": 0.9},
    "cartoon":     {"pitch": 1.4, "brightness": 1.0},
    "robotic":     {"wave": "square", "brightness": 0.8},
    "digital":     {"wave": "square", "brightness": 1.0},
    "organic":     {"brightness": 0.6, "debris": 0.7},
    "natural":     {"brightness": 0.55},
    "mysterious":  {"reverb_mix": 0.35, "pitch": 0.85, "brightness": 0.5},
    "dramatic":    {"reverb_mix": 0.35, "size": 1.15},
    "aggressive":  {"size": 1.2, "brightness": 0.95, "intensity": 1.15},
    "gentle_":     {"intensity": 0.6},
    "bright_":     {"brightness": 1.25},
    "reversed":    {"reverse": True},
    "reverse":     {"reverse": True},
    "sustained":   {"dur_scale": 1.8},
    "loop":        {},
}

# Words that change the generator (e.g. "whoosh" + "metal" -> metallic ring).
MATERIAL_HINTS = {
    "metal": {"ring": 0.35, "material": "metal"},
    "glass": {"material": "glass"},
    "wood": {"material": "wood"},
    "stone": {"material": "stone"},
    "dirt": {"material": "dirt"},
    "water": {"material": "water"},
}

DURATION_SCALE = {
    "fast": 0.55, "quick": 0.65, "slow": 1.5, "long": 1.6, "short": 0.5,
    "sustained": 1.8,
}

_INTENSITY = {"intensity"}


def tokenize(desc: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", desc.lower().replace("-", "_"))


def parse_description(desc: str) -> dict:
    """Parse a description into ``{"name":..., "params":..., "duration_scale":...}``.

    Resolution rules:
    * If several UI categories appear, the most specific one wins
      (``ui click`` -> ``ui_click``, not ``ui_beep``).
    * If ``footstep`` and a surface word appear in either order, the result is
      a footstep with that surface (``gravel footstep`` -> ``footstep`` +
      ``surface=gravel``).
    * Otherwise the first recognised category wins; materials and modifiers
      apply on top.
    """
    tokens = tokenize(desc)
    categories = [CATEGORY_MAP[t] for t in tokens if t in CATEGORY_MAP]
    params: dict = {}
    base = categories[0] if categories else None

    ui_specific = [c for c in categories if c.startswith("ui_") and c != "ui_beep"]
    if ui_specific:
        base = ui_specific[0]

    if "footstep" in categories:
        surface = next((t for t in tokens if t in _SURFACES), None)
        base = "footstep"
        if surface:
            params["surface"] = surface

    duration_scale = 1.0
    for tok in tokens:
        if tok in MATERIAL_MAP:
            mat = MATERIAL_MAP[tok]
            params.setdefault("material", mat)
            if mat in MATERIAL_HINTS:
                for k, v in MATERIAL_HINTS[mat].items():
                    params.setdefault(k, v)
        if tok in MODIFIER_MAP:
            for k, v in MODIFIER_MAP[tok].items():
                if k in ("dur_scale", "attack"):
                    continue
                # Numeric multiplicatives: later words stack by multiplication.
                if k in ("size", "pitch", "brightness", "reverb_mix", "decay",
                         "intensity") and k in params:
                    params[k] = float(params[k]) * float(v)
                else:
                    params[k] = v
        if tok in DURATION_SCALE:
            duration_scale *= DURATION_SCALE[tok]
    if base is None:
        base = "impact" if any(t in ("deep", "huge", "big", "boom") for t in tokens) else "whoosh"
    return {"name": base, "params": params, "duration_scale": duration_scale}


def sfx_from_description(desc: str, seed: int = 0, duration: float | None = None,
                         sr: int = SR_DEFAULT, **overrides) -> np.ndarray:
    """Render a sound from a plain-language description.

    Examples: ``"deep wet stone impact with glassy debris"``,
    ``"fast air whoosh"``, ``"distant cinematic boom"``.
    Unknown words are ignored; the first recognised category wins.
    """
    plan = parse_description(desc)
    params = dict(plan["params"])
    params.update(overrides)
    intensity = float(params.pop("intensity", 1.0))
    dur = duration
    if dur is None and abs(plan["duration_scale"] - 1.0) > 1e-6:
        fn, reg_params = SFX_LIBRARY[plan["name"]]
        default = reg_params.get("dur", _default_duration(fn))
        dur = float(default) * plan["duration_scale"]
    return generate_sfx(plan["name"], seed=seed, duration=dur, intensity=intensity,
                        sr=sr, **params)


def random_description(seed: int = 0) -> str:
    """Generate a random, grammatical sound description for exploration."""
    rng = np.random.default_rng(seed)
    adjectives = ["deep", "bright", "dark", "soft", "hard", "huge", "tiny", "wet",
                  "crunchy", "epic", "eerie", "distant", "fast", "slow", "clean"]
    materials = ["stone", "metal", "glass", "wood", "dirt", "ice", "water", "ceramic"]
    categories = ["impact", "whoosh", "riser", "explosion", "footstep", "chime",
                  "gunshot", "sword", "laser", "magic", "fire", "rain", "wind"]
    adj = rng.choice(adjectives, size=2, replace=False)
    mat = rng.choice(materials)
    cat = rng.choice(categories)
    return f"{adj[0]} {adj[1]} {mat} {cat}"


def grammar_sfx(seed: int = 0, sr: int = SR_DEFAULT, duration: float | None = None) -> tuple[str, np.ndarray]:
    """Render a novel sound from a random generated description."""
    desc = random_description(seed)
    return desc, sfx_from_description(desc, seed=seed, duration=duration, sr=sr)


def layer_sfx(layers: Iterable[dict], seed: int = 0, sr: int = SR_DEFAULT,
              duration: float | None = None, normalize_output: bool = True) -> np.ndarray:
    """Combine several SFX on a timeline into one compound sound.

    ``layers`` is a list of dicts with keys ``name``, ``at`` (seconds),
    ``gain`` and optional ``params``. This is how compound stingers and
    impacts are built (e.g. whoosh -> impact -> debris).
    """
    rendered = []
    total = 0.0
    for spec in layers:
        name = spec["name"]
        at = float(spec.get("at", 0.0))
        gain = float(spec.get("gain", 1.0))
        params = dict(spec.get("params", {}))
        audio = generate_sfx(name, seed=seed + int(spec.get("seed_offset", 0)), sr=sr, **params)
        rendered.append((audio, at, gain))
        total = max(total, at + len(audio) / sr)
    if duration is not None:
        total = max(total, duration)
    if total <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    out = np.zeros((samples(total, sr), 2), dtype=np.float64)
    for audio, at, gain in rendered:
        place(out, as_stereo(audio), samples(at, sr), gain)
    if normalize_output:
        out = normalize(out, 0.95)
    return fade_edges(out, sr, 0.003, 0.03)


def compound_examples() -> dict[str, list[dict]]:
    """A few compound recipes showing how to build larger sounds from layers."""
    return {
        "trailer_impact": [
            {"name": "whoosh", "at": 0.0, "gain": 0.7, "params": {"f_end": 5000}},
            {"name": "impact_deep", "at": 0.35, "gain": 1.0},
            {"name": "texture_sparks", "at": 0.4, "gain": 0.25},
        ],
        "magic_reveal": [
            {"name": "riser", "at": 0.0, "gain": 0.5, "params": {"dur": 1.2, "f_end": 9000}},
            {"name": "chime_magic", "at": 0.9, "gain": 0.8},
            {"name": "whoosh_air", "at": 0.85, "gain": 0.4},
        ],
        "ui_success": [
            {"name": "ui_click", "at": 0.0, "gain": 0.5},
            {"name": "ui_confirm", "at": 0.06, "gain": 0.7},
        ],
        "horror_reveal": [
            {"name": "sting", "at": 0.0, "gain": 0.8},
            {"name": "sub_drop", "at": 0.05, "gain": 0.5},
            {"name": "ambience_haunted", "at": 0.0, "gain": 0.15, "params": {"dur": 3.0}},
        ],
    }
