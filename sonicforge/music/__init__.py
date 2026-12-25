"""Generative music composition, instruments and mixdown."""
from .composer import Score, compose, list_capabilities
from .genres import GENRES, MOODS, get_genres, get_moods, genre_catalog
from .instruments import INSTRUMENTS, Track, render_track
from .mixdown import render_score, render_and_export
from .theory import (
    SCALES, DRUM_STYLES, Note, DrumEvent, generate_progression,
    generate_melody, generate_bass, generate_drums, generate_arp,
    generate_pads, humanize,
)
from .themes import compose_goldmine_theme

__all__ = [
    "Score", "compose", "list_capabilities", "GENRES", "MOODS", "get_genres",
    "get_moods", "genre_catalog", "INSTRUMENTS", "Track", "render_track",
    "render_score", "render_and_export", "SCALES", "DRUM_STYLES", "Note",
    "DrumEvent", "generate_progression", "generate_melody", "generate_bass",
    "generate_drums", "generate_arp", "generate_pads", "humanize",
    "compose_goldmine_theme",
]
