"""SonicForge: procedural, sample-free SFX and film/game score engine.

Quick start
-----------
>>> from sonicforge import SonicForge
>>> SonicForge().sfx("impact", duration=1.2).save("impact.wav")
>>> SonicForge().bgm("epic_trailer", "heroic", 30).save("trailer.wav")
"""
from ._version import __version__
from .sfx import (
    generate_sfx,
    sfx_from_description,
    list_sfx,
    list_tags,
    sfx_catalog,
    grammar_sfx,
    layer_sfx,
    SFX_PACKS,
    list_packs,
    render_pack,
)
from .core.pro_dsp import pro_capabilities
from .music import (
    Score,
    compose,
    render_score,
    get_genres,
    get_moods,
)
from .render import (
    capabilities,
    render_recipe,
    render_sfx,
    render_music,
    render_scene,
    analyze,
    export_audio,
    measure_lufs,
)
from .agents import AudioBuffer, SonicForge
from .cli import main

__all__ = [
    "__version__", "SonicForge", "AudioBuffer", "Score", "compose", "render_score",
    "generate_sfx", "sfx_from_description", "list_sfx", "list_tags", "sfx_catalog",
    "grammar_sfx", "layer_sfx", "SFX_PACKS", "list_packs", "render_pack",
    "pro_capabilities", "capabilities", "render_recipe", "render_sfx",
    "render_music", "render_scene", "analyze", "export_audio", "measure_lufs",
    "get_genres", "get_moods", "main",
]
