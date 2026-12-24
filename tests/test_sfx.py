import numpy as np
import pytest

from sonicforge.sfx import (
    generate_sfx,
    grammar_sfx,
    layer_sfx,
    list_sfx,
    list_tags,
    parse_description,
    random_sfx,
    sfx_catalog,
    sfx_from_description,
)


@pytest.mark.parametrize("name", [
    "impact", "deep_boom", "whoosh", "whoosh_blade", "riser", "down_riser",
    "explosion", "footstep_gravel", "footstep_wood", "ui_click", "ui_confirm",
    "ui_error", "chime", "gunshot", "sword_swing", "sword_clash", "laser",
    "teleport", "magic_cast", "lightning", "car_pass", "engine_loop",
    "creature_roar", "creature_bird_chirp", "ambience_rain", "ambience_fire",
    "texture_glass_shatter", "texture_gravel", "braam", "sting", "logo_chime",
    "foley_door_close", "foley_keys", "foley_heartbeat", "kick_drum", "sub808",
])
def test_named_sfx_render(name):
    audio = generate_sfx(name, seed=3, duration=0.25, sr=22050)
    assert audio.ndim == 2 and audio.shape[1] == 2
    assert len(audio) > 100
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) <= 0.99
    assert float(np.max(np.abs(audio))) > 0.001


def test_catalog_is_large_and_tagged():
    names = list_sfx()
    assert len(names) >= 200
    assert "impact" in names and "whoosh" in names
    tags = list_tags()
    for tag in ("impact", "whoosh", "riser", "ambience", "ui"):
        assert tags.get(tag), f"missing tag {tag}"
    catalog = sfx_catalog()
    assert catalog["impact"]["generator"] == "impact"
    assert catalog["impact"]["tags"]


def test_unknown_sfx_raises():
    with pytest.raises(KeyError):
        generate_sfx("definitely_not_a_sound")


def test_description_grammar_maps_words():
    plan = parse_description("deep wet stone impact with glassy debris")
    assert plan["name"] == "impact"
    assert plan["params"]["material"] == "stone"
    assert plan["params"]["reverb_mix"] >= 0.4
    plan2 = parse_description("fast air whoosh")
    assert plan2["name"] == "whoosh"
    assert plan2["duration_scale"] < 1.0
    plan3 = parse_description("bright distant cinematic boom")
    assert plan3["name"] == "boom"


@pytest.mark.parametrize("desc", [
    "deep wet stone impact with glassy debris",
    "fast air whoosh",
    "bright distant cinematic boom",
    "crunchy gravel footstep",
    "eerie magic shimmer",
])
def test_sfx_from_description(desc):
    audio = sfx_from_description(desc, seed=5, duration=0.4, sr=22050)
    assert audio.ndim == 2
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) > 0.001


def test_random_sfx_and_grammar():
    name, audio = random_sfx(seed=11, sr=22050, duration=0.2)
    assert name in list_sfx()
    assert audio.ndim == 2
    desc, audio2 = grammar_sfx(seed=12, sr=22050, duration=0.2)
    assert isinstance(desc, str) and desc
    assert np.all(np.isfinite(audio2))


def test_layer_sfx_compounds():
    layers = [
        {"name": "whoosh", "at": 0.0, "gain": 0.6, "params": {"dur": 0.3}},
        {"name": "impact", "at": 0.25, "gain": 0.8, "params": {"dur": 0.5}},
    ]
    audio = layer_sfx(layers, seed=4, sr=22050)
    assert audio.ndim == 2
    assert len(audio) > 0
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) <= 0.99


def test_compound_examples_are_renderable():
    from sonicforge.sfx import compound_examples
    for name, layers in compound_examples().items():
        audio = layer_sfx(layers, seed=8, sr=22050, duration=1.0)
        assert np.all(np.isfinite(audio)), name
        assert float(np.max(np.abs(audio))) > 0.001, name
