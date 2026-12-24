"""Recipe engine, export, loudness and analysis."""
from .export import (
    analyze,
    export_audio,
    export_stems,
    measure_lra,
    measure_lufs,
    measure_short_term_loudness,
    normalize_lufs,
    true_peak_db,
)
from .schema import SCHEMA, schema_help, validate_recipe

_ENGINE_ATTRS = {"capabilities", "render_music", "render_recipe", "render_scene", "render_sfx"}


def __getattr__(name):
    # Lazy import: engine pulls in the music package, which would otherwise
    # create a circular import when music.mixdown imports this package's export.
    if name in _ENGINE_ATTRS:
        from . import engine
        return getattr(engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "capabilities", "render_music", "render_recipe", "render_scene", "render_sfx",
    "analyze", "export_audio", "export_stems", "measure_lra", "measure_lufs",
    "measure_short_term_loudness", "normalize_lufs", "true_peak_db", "SCHEMA",
    "schema_help", "validate_recipe",
]
