"""Genre and mood profiles.

A profile is a *palette*, not a template: tempo ranges, scale tendencies, drum
language, instrument roles, mix targets and an energy arc. The composer still
generates a fresh progression, melody, bass line and arrangement for every
seed. This is how SonicForge stays genre-aware without ever repeating itself.
"""
from __future__ import annotations


def _inst(name: str, instrument: str, role: str, gain_db: float = 0.0,
          pan: float = 0.0, reverb: float = 0.2, delay: float = 0.0,
          sidechain: bool = False, **kw) -> dict:
    d = {
        "name": name, "instrument": instrument, "role": role, "gain_db": gain_db,
        "pan": pan, "reverb": reverb, "delay": delay, "sidechain": sidechain,
    }
    d.update(kw)
    return d


def _master(lufs: float = -14.0, reverb: str = "hall", sidechain: float = 0.0,
            bus_threshold: float = -18.0, bus_ratio: float = 2.5,
            eq_high: float = 0.0, ceiling: float = 0.95) -> dict:
    return {
        "lufs": lufs, "reverb": reverb, "sidechain": sidechain,
        "bus_threshold": bus_threshold, "bus_ratio": bus_ratio,
        "eq_high": eq_high, "ceiling": ceiling,
    }


# 6-part energy arc: intro, build, main, break, main-2, outro.
_ARC = (0.3, 0.55, 1.0, 0.45, 1.0, 0.35)


GENRES: dict[str, dict] = {
    "cinematic_score": {
        "tempo": (80, 100), "scale": "minor", "swing": 0.0,
        "drums": "cinematic", "bass": "sub", "sevenths": True,
        "energy": 0.55, "density": 0.45, "brightness": 0.5,
        "reverb": "cathedral", "lufs": -16.0, "sidechain": 0.0,
        "melody_register": (60, 86),
        "instruments": [
            _inst("strings", "string_pad", "pad", -4, 0.0, 0.4),
            _inst("choir", "choir", "pad", -10, 0.1, 0.5),
            _inst("piano", "piano", "keys", -7, -0.15, 0.35),
            _inst("sub_bass", "sub_bass", "bass", -9, 0.0, 0.1),
            _inst("timpani", "timpani", "hit", -8, 0.0, 0.3),
            _inst("drums", "kick", "drums", -7, 0.0, 0.25),
            _inst("flute", "flute", "lead", -7, 0.2, 0.45),
        ],
        "master": _master(-16, "cathedral", 0.0, -20, 2.0, 1.5),
        "arc": (0.35, 0.5, 1.0, 0.5, 1.0, 0.4),
    },
    "epic_trailer": {
        "tempo": (95, 112), "scale": "minor", "swing": 0.0,
        "drums": "cinematic", "bass": "sub", "sevenths": True,
        "energy": 0.9, "density": 0.55, "brightness": 0.75,
        "reverb": "cathedral", "lufs": -14.0, "sidechain": 0.15,
        "melody_register": (60, 88),
        "instruments": [
            _inst("strings", "string_pad", "pad", -4, 0.0, 0.4),
            _inst("choir", "choir", "pad", -9, 0.0, 0.5),
            _inst("brass", "brass", "pad", -7, 0.0, 0.35),
            _inst("sub_bass", "sub_bass", "bass", -8, 0.0, 0.1),
            _inst("timpani", "timpani", "hit", -7, 0.0, 0.35),
            _inst("drums", "kick", "drums", -7, 0.0, 0.2),
            _inst("lead", "violin", "lead", -6, 0.15, 0.4),
        ],
        "master": _master(-13, "cathedral", 0.15, -16, 3.0, 2.0),
        "arc": (0.45, 0.65, 1.0, 0.35, 1.0, 0.4),
    },
    "hip_hop": {
        "tempo": (85, 96), "scale": "minor", "swing": 0.12,
        "drums": "boom_bap", "bass": "root_fifth", "sevenths": True,
        "energy": 0.55, "density": 0.55, "brightness": 0.5,
        "reverb": "room", "lufs": -14.0, "sidechain": 0.15,
        "melody_register": (60, 82),
        "instruments": [
            _inst("keys", "fm_ep", "keys", -6, -0.15, 0.3),
            _inst("sub_bass", "sub_bass", "bass", -9, 0.0, 0.08),
            _inst("drums", "kick", "drums", -5, 0.0, 0.1),
            _inst("guitar", "guitar", "pluck", -10, 0.25, 0.25),
        ],
        "master": _master(-14, "room", 0.15, -20, 2.5, 1.5),
        "arc": _ARC,
    },
    "trap": {
        "tempo": (135, 150), "scale": "minor", "swing": 0.0,
        "drums": "trap", "bass": "808", "sevenths": False,
        "energy": 0.8, "density": 0.6, "brightness": 0.55,
        "reverb": "room", "lufs": -14.0, "sidechain": 0.2,
        "melody_register": (65, 88),
        "instruments": [
            _inst("keys", "glass_keys", "keys", -10, 0.0, 0.3),
            _inst("808", "sub808", "bass", -2, 0.0, 0.05),
            _inst("drums", "kick", "drums", -3, 0.0, 0.08),
            _inst("pad", "saw_pad", "pad", -14, 0.0, 0.25),
            _inst("arp", "bell", "arp", -12, 0.2, 0.3, rate=0.25, pattern="up"),
        ],
        "master": _master(-12.5, "room", 0.2, -18, 3.0, 0.8),
        "arc": (0.4, 0.55, 1.0, 0.35, 1.0, 0.35),
    },
    "phonk": {
        "tempo": (140, 160), "scale": "minor", "swing": 0.05,
        "drums": "phonk", "bass": "808", "sevenths": False,
        "energy": 0.85, "density": 0.6, "brightness": 0.6,
        "reverb": "room", "lufs": -13.5, "sidechain": 0.2,
        "melody_register": (60, 84),
        "instruments": [
            _inst("lead", "bell", "lead", -9, 0.0, 0.35),
            _inst("808", "sub808", "bass", -2, 0.0, 0.05),
            _inst("drums", "kick", "drums", -3, 0.0, 0.08),
            _inst("pad", "saw_pad", "pad", -15, 0.0, 0.2),
        ],
        "master": _master(-12, "room", 0.2, -18, 3.0, 0.7),
        "arc": (0.4, 0.6, 1.0, 0.3, 1.0, 0.35),
    },
    "lofi_hiphop": {
        "tempo": (68, 80), "scale": "dorian", "swing": 0.15,
        "drums": "lofi", "bass": "sub", "sevenths": True,
        "energy": 0.45, "density": 0.5, "brightness": 0.35,
        "reverb": "room", "lufs": -16.0, "sidechain": 0.1,
        "melody_register": (60, 82),
        "instruments": [
            _inst("keys", "fm_ep", "keys", -6, -0.1, 0.3),
            _inst("sub_bass", "sub_bass", "bass", -8, 0.0, 0.08),
            _inst("drums", "kick", "drums", -5, 0.0, 0.1),
            _inst("guitar", "guitar", "pluck", -10, 0.25, 0.3),
            _inst("pad", "saw_pad", "pad", -15, 0.0, 0.3),
        ],
        "master": _master(-16, "room", 0.1, -22, 2.0, 0.8),
        "arc": (0.5, 0.6, 1.0, 0.55, 1.0, 0.4),
    },
    "synthwave": {
        "tempo": (98, 115), "scale": "minor", "swing": 0.0,
        "drums": "pop", "bass": "root_fifth", "sevenths": True,
        "energy": 0.75, "density": 0.65, "brightness": 0.75,
        "reverb": "plate", "lufs": -13.5, "sidechain": 0.35,
        "melody_register": (60, 86),
        "instruments": [
            _inst("pad", "saw_pad", "pad", -7, 0.0, 0.35),
            _inst("lead", "lead_saw", "lead", -7, 0.1, 0.3),
            _inst("bass", "saw_bass", "bass", -4, 0.0, 0.08),
            _inst("drums", "kick", "drums", -4, 0.0, 0.12),
            _inst("arp", "bell", "arp", -13, 0.25, 0.3, rate=0.25, pattern="updown"),
        ],
        "master": _master(-13.5, "plate", 0.35, -18, 3.0, 1.2),
        "arc": (0.45, 0.6, 1.0, 0.4, 1.0, 0.4),
    },
    "house": {
        "tempo": (120, 128), "scale": "minor", "swing": 0.0,
        "drums": "house", "bass": "root_fifth", "sevenths": True,
        "energy": 0.85, "density": 0.6, "brightness": 0.7,
        "reverb": "plate", "lufs": -14.0, "sidechain": 0.4,
        "melody_register": (62, 86),
        "instruments": [
            _inst("organ", "organ", "keys", -8, 0.0, 0.25),
            _inst("pluck", "pluck", "arp", -11, -0.2, 0.25, rate=0.25, pattern="up"),
            _inst("bass", "saw_bass", "bass", -4, 0.0, 0.05),
            _inst("drums", "kick", "drums", -4, 0.0, 0.1),
            _inst("pad", "saw_pad", "pad", -14, 0.0, 0.3),
        ],
        "master": _master(-13, "plate", 0.4, -18, 3.0, 1.0),
        "arc": (0.45, 0.65, 1.0, 0.45, 1.0, 0.4),
    },
    "techno": {
        "tempo": (128, 140), "scale": "minor", "swing": 0.0,
        "drums": "techno", "bass": "sub", "sevenths": False,
        "energy": 0.9, "density": 0.55, "brightness": 0.6,
        "reverb": "room", "lufs": -14.0, "sidechain": 0.45,
        "melody_register": (60, 84),
        "instruments": [
            _inst("pad", "saw_pad", "pad", -13, 0.0, 0.25),
            _inst("bass", "sub_bass", "bass", -3, 0.0, 0.05),
            _inst("arp", "pluck", "arp", -12, 0.25, 0.2, rate=0.125, pattern="up"),
            _inst("drums", "kick", "drums", -3, 0.0, 0.08),
        ],
        "master": _master(-12.5, "room", 0.45, -18, 3.5, 0.7),
        "arc": (0.5, 0.7, 1.0, 0.4, 1.0, 0.35),
    },
    "drum_and_bass": {
        "tempo": (170, 178), "scale": "minor", "swing": 0.0,
        "drums": "dnb", "bass": "sub", "sevenths": True,
        "energy": 0.95, "density": 0.7, "brightness": 0.7,
        "reverb": "hall", "lufs": -14.0, "sidechain": 0.25,
        "melody_register": (62, 88),
        "instruments": [
            _inst("reese", "reese_bass", "bass", -4, 0.0, 0.1),
            _inst("sub_bass", "sub_bass", "bass", -6, 0.0, 0.05),
            _inst("pad", "saw_pad", "pad", -12, 0.0, 0.3),
            _inst("drums", "kick", "drums", -3, 0.0, 0.1),
            _inst("arp", "bell", "arp", -14, 0.25, 0.3, rate=0.25, pattern="random"),
        ],
        "master": _master(-12.5, "hall", 0.25, -18, 3.0, 0.9),
        "arc": (0.5, 0.7, 1.0, 0.35, 1.0, 0.3),
    },
    "ambient": {
        "tempo": (58, 76), "scale": "lydian", "swing": 0.0,
        "drums": "none", "bass": "drone", "sevenths": True,
        "energy": 0.25, "density": 0.25, "brightness": 0.5,
        "reverb": "cathedral", "lufs": -18.0, "sidechain": 0.0,
        "melody_register": (65, 88),
        "instruments": [
            _inst("pad", "string_pad", "pad", -6, 0.0, 0.55),
            _inst("choir", "choir", "pad", -12, 0.1, 0.6),
            _inst("bass", "sub_bass", "bass", -10, 0.0, 0.3),
            _inst("bell", "bell", "texture", -16, 0.2, 0.6),
            _inst("flute", "flute", "lead", -14, 0.1, 0.6),
        ],
        "master": _master(-18, "cathedral", 0.0, -24, 1.5, 0.3, 0.9),
        "arc": (0.6, 0.7, 0.9, 0.55, 0.85, 0.4),
    },
    "horror": {
        "tempo": (58, 74), "scale": "phrygian", "swing": 0.0,
        "drums": "none", "bass": "drone", "sevenths": False,
        "energy": 0.3, "density": 0.3, "brightness": 0.35,
        "reverb": "cathedral", "lufs": -18.0, "sidechain": 0.0,
        "melody_register": (55, 80),
        "instruments": [
            _inst("strings", "string_pad", "pad", -7, 0.0, 0.5),
            _inst("choir", "choir", "pad", -13, 0.0, 0.55),
            _inst("sub_bass", "sub_bass", "bass", -9, 0.0, 0.4),
            _inst("timpani", "timpani", "hit", -11, 0.0, 0.5),
        ],
        "master": _master(-18, "cathedral", 0.0, -24, 1.5, 0.2, 0.9),
        "arc": (0.4, 0.55, 0.75, 0.35, 0.7, 0.3),
    },
    "jazz": {
        "tempo": (100, 140), "scale": "dorian", "swing": 0.22,
        "drums": "jazz", "bass": "walking", "sevenths": True,
        "energy": 0.55, "density": 0.6, "brightness": 0.5,
        "reverb": "chamber", "lufs": -17.0, "sidechain": 0.0,
        "melody_register": (60, 86),
        "instruments": [
            _inst("piano", "piano", "keys", -8, -0.1, 0.25),
            _inst("bass", "sub_bass", "bass", -5, 0.0, 0.1),
            _inst("drums", "kick", "drums", -5, 0.0, 0.2),
            _inst("flute", "flute", "lead", -9, 0.15, 0.35),
            _inst("guitar", "guitar", "pluck", -12, 0.2, 0.25),
        ],
        "master": _master(-17, "chamber", 0.0, -22, 2.0, 0.3),
        "arc": (0.55, 0.7, 1.0, 0.6, 1.0, 0.45),
    },
    "rnb": {
        "tempo": (68, 84), "scale": "dorian", "swing": 0.1,
        "drums": "pop", "bass": "syncopated", "sevenths": True,
        "energy": 0.5, "density": 0.45, "brightness": 0.45,
        "reverb": "room", "lufs": -15.0, "sidechain": 0.15,
        "melody_register": (60, 84),
        "instruments": [
            _inst("keys", "fm_ep", "keys", -7, -0.1, 0.3),
            _inst("bass", "sub_bass", "bass", -4, 0.0, 0.08),
            _inst("drums", "kick", "drums", -4, 0.0, 0.12),
            _inst("pluck", "pluck", "arp", -12, 0.2, 0.25, rate=0.5, pattern="up"),
            _inst("pad", "string_pad", "pad", -15, 0.0, 0.35),
        ],
        "master": _master(-15, "room", 0.15, -21, 2.0, 0.4),
        "arc": (0.5, 0.6, 1.0, 0.55, 1.0, 0.4),
    },
    "corporate_uplift": {
        "tempo": (100, 120), "scale": "major", "swing": 0.0,
        "drums": "pop", "bass": "root_fifth", "sevenths": False,
        "energy": 0.7, "density": 0.55, "brightness": 0.7,
        "reverb": "plate", "lufs": -14.0, "sidechain": 0.15,
        "melody_register": (62, 88),
        "instruments": [
            _inst("piano", "piano", "keys", -7, -0.1, 0.25),
            _inst("pad", "string_pad", "pad", -10, 0.0, 0.35),
            _inst("bass", "sub_bass", "bass", -5, 0.0, 0.08),
            _inst("drums", "kick", "drums", -5, 0.0, 0.1),
            _inst("pluck", "pluck", "arp", -11, 0.2, 0.25, rate=0.5, pattern="up"),
        ],
        "master": _master(-14, "plate", 0.15, -20, 2.0, 0.8),
        "arc": (0.45, 0.65, 1.0, 0.5, 1.0, 0.45),
    },
    "afrobeats": {
        "tempo": (98, 112), "scale": "major", "swing": 0.08,
        "drums": "afro", "bass": "syncopated", "sevenths": False,
        "energy": 0.8, "density": 0.65, "brightness": 0.65,
        "reverb": "room", "lufs": -14.0, "sidechain": 0.2,
        "melody_register": (62, 86),
        "instruments": [
            _inst("marimba", "marimba", "keys", -7, -0.15, 0.25),
            _inst("bass", "sub_bass", "bass", -4, 0.0, 0.08),
            _inst("drums", "kick", "drums", -3, 0.0, 0.08),
            _inst("pluck", "pluck", "arp", -11, 0.2, 0.25, rate=0.25, pattern="up"),
            _inst("pad", "saw_pad", "pad", -14, 0.0, 0.3),
        ],
        "master": _master(-13, "room", 0.2, -18, 2.5, 0.9),
        "arc": (0.5, 0.65, 1.0, 0.45, 1.0, 0.4),
    },
    "rock": {
        "tempo": (115, 140), "scale": "minor", "swing": 0.0,
        "drums": "rock", "bass": "root_fifth", "sevenths": False,
        "energy": 0.85, "density": 0.6, "brightness": 0.7,
        "reverb": "hall", "lufs": -14.0, "sidechain": 0.1,
        "melody_register": (60, 86),
        "instruments": [
            _inst("bass", "saw_bass", "bass", -4, 0.0, 0.1),
            _inst("lead", "lead_saw", "lead", -7, 0.0, 0.3),
            _inst("pad", "string_pad", "pad", -14, 0.0, 0.3),
            _inst("drums", "kick", "drums", -4, 0.0, 0.12),
            _inst("guitar", "guitar", "pluck", -10, -0.2, 0.25),
        ],
        "master": _master(-12.5, "hall", 0.1, -17, 3.0, 1.2),
        "arc": (0.45, 0.65, 1.0, 0.4, 1.0, 0.4),
    },
    "folk": {
        "tempo": (78, 100), "scale": "major", "swing": 0.05,
        "drums": "pop", "bass": "root_fifth", "sevenths": False,
        "energy": 0.45, "density": 0.5, "brightness": 0.5,
        "reverb": "chamber", "lufs": -17.0, "sidechain": 0.0,
        "melody_register": (60, 84),
        "instruments": [
            _inst("guitar", "guitar", "keys", -7, -0.1, 0.3),
            _inst("harp", "harp", "arp", -12, 0.2, 0.3, rate=0.25, pattern="up"),
            _inst("flute", "flute", "lead", -9, 0.15, 0.4),
            _inst("bass", "sub_bass", "bass", -6, 0.0, 0.1),
            _inst("drums", "kick", "drums", -6, 0.0, 0.15),
            _inst("pad", "string_pad", "pad", -14, 0.0, 0.35),
        ],
        "master": _master(-17, "chamber", 0.0, -22, 2.0, 0.4),
        "arc": (0.5, 0.6, 1.0, 0.55, 1.0, 0.4),
    },
    "drill": {
        "tempo": (138, 146), "scale": "minor", "swing": 0.0,
        "drums": "trap", "bass": "808", "sevenths": False,
        "energy": 0.85, "density": 0.65, "brightness": 0.5,
        "reverb": "room", "lufs": -14.0, "sidechain": 0.2,
        "melody_register": (60, 86),
        "instruments": [
            _inst("808", "sub808", "bass", -2, 0.0, 0.05),
            _inst("lead", "bell", "lead", -10, 0.0, 0.3),
            _inst("drums", "kick", "drums", -3, 0.0, 0.08),
            _inst("pad", "saw_pad", "pad", -15, 0.0, 0.2),
        ],
        "master": _master(-12.5, "room", 0.2, -18, 3.0, 0.6),
        "arc": (0.4, 0.55, 1.0, 0.3, 1.0, 0.3),
    },
    "classical": {
        "tempo": (70, 100), "scale": "major", "swing": 0.0,
        "drums": "none", "bass": "walking", "sevenths": True,
        "energy": 0.5, "density": 0.5, "brightness": 0.5,
        "reverb": "cathedral", "lufs": -18.0, "sidechain": 0.0,
        "melody_register": (60, 88),
        "instruments": [
            _inst("strings", "string_pad", "pad", -6, 0.0, 0.5),
            _inst("choir", "choir", "pad", -12, 0.0, 0.55),
            _inst("piano", "piano", "keys", -8, -0.1, 0.4),
            _inst("harp", "harp", "arp", -13, 0.2, 0.4, rate=0.25, pattern="up"),
            _inst("timpani", "timpani", "hit", -10, 0.0, 0.4),
            _inst("flute", "flute", "lead", -11, 0.15, 0.5),
        ],
        "master": _master(-18, "cathedral", 0.0, -24, 1.8, 0.3),
        "arc": (0.5, 0.65, 1.0, 0.55, 1.0, 0.4),
    },
    "meditation": {
        "tempo": (48, 68), "scale": "lydian", "swing": 0.0,
        "drums": "none", "bass": "drone", "sevenths": True,
        "energy": 0.2, "density": 0.2, "brightness": 0.5,
        "reverb": "cathedral", "lufs": -20.0, "sidechain": 0.0,
        "melody_register": (65, 90),
        "instruments": [
            _inst("pad", "string_pad", "pad", -5, 0.0, 0.6),
            _inst("choir", "choir", "pad", -13, 0.0, 0.65),
            _inst("flute", "flute", "lead", -13, 0.1, 0.7),
            _inst("bell", "bell", "texture", -17, 0.2, 0.7),
            _inst("bass", "sub_bass", "bass", -12, 0.0, 0.4),
        ],
        "master": _master(-20, "cathedral", 0.0, -26, 1.3, 0.3, 0.9),
        "arc": (0.6, 0.7, 0.9, 0.55, 0.85, 0.45),
    },
    "cyberpunk": {
        "tempo": (98, 122), "scale": "phrygian", "swing": 0.0,
        "drums": "techno", "bass": "root_fifth", "sevenths": False,
        "energy": 0.85, "density": 0.6, "brightness": 0.6,
        "reverb": "tunnel", "lufs": -14.0, "sidechain": 0.35,
        "melody_register": (58, 84),
        "instruments": [
            _inst("pad", "saw_pad", "pad", -9, 0.0, 0.3),
            _inst("lead", "lead_square", "lead", -8, 0.1, 0.3),
            _inst("bass", "saw_bass", "bass", -4, 0.0, 0.1),
            _inst("arp", "pluck", "arp", -12, 0.25, 0.25, rate=0.125, pattern="updown"),
            _inst("drums", "kick", "drums", -3, 0.0, 0.1),
        ],
        "master": _master(-13, "tunnel", 0.35, -18, 3.0, 0.8),
        "arc": (0.45, 0.65, 1.0, 0.4, 1.0, 0.35),
    },
    "western": {
        "tempo": (78, 100), "scale": "dorian", "swing": 0.05,
        "drums": "rock", "bass": "root_fifth", "sevenths": False,
        "energy": 0.55, "density": 0.45, "brightness": 0.5,
        "reverb": "room", "lufs": -16.0, "sidechain": 0.05,
        "melody_register": (60, 84),
        "instruments": [
            _inst("guitar", "guitar", "keys", -7, -0.1, 0.3),
            _inst("flute", "flute", "lead", -10, 0.15, 0.4),
            _inst("pad", "string_pad", "pad", -12, 0.0, 0.35),
            _inst("bass", "sub_bass", "bass", -5, 0.0, 0.1),
            _inst("drums", "kick", "drums", -6, 0.0, 0.15),
        ],
        "master": _master(-16, "room", 0.05, -22, 2.0, 0.4),
        "arc": (0.5, 0.6, 1.0, 0.55, 1.0, 0.4),
    },
    "fantasy": {
        "tempo": (78, 100), "scale": "lydian", "swing": 0.0,
        "drums": "cinematic", "bass": "root_fifth", "sevenths": True,
        "energy": 0.6, "density": 0.5, "brightness": 0.6,
        "reverb": "cathedral", "lufs": -17.0, "sidechain": 0.0,
        "melody_register": (62, 88),
        "instruments": [
            _inst("harp", "harp", "arp", -11, 0.2, 0.4, rate=0.25, pattern="up"),
            _inst("flute", "flute", "lead", -8, 0.15, 0.5),
            _inst("pad", "string_pad", "pad", -8, 0.0, 0.5),
            _inst("choir", "choir", "pad", -13, 0.0, 0.55),
            _inst("bass", "sub_bass", "bass", -7, 0.0, 0.3),
            _inst("bell", "bell", "texture", -16, 0.2, 0.6),
            _inst("drums", "kick", "drums", -11, 0.0, 0.25),
        ],
        "master": _master(-17, "cathedral", 0.0, -23, 1.8, 0.4),
        "arc": (0.5, 0.6, 1.0, 0.5, 1.0, 0.4),
    },
    "vlog": {
        "tempo": (100, 120), "scale": "major", "swing": 0.0,
        "drums": "pop", "bass": "root_fifth", "sevenths": False,
        "energy": 0.7, "density": 0.55, "brightness": 0.75,
        "reverb": "plate", "lufs": -14.0, "sidechain": 0.15,
        "melody_register": (62, 88),
        "instruments": [
            _inst("piano", "piano", "keys", -7, -0.1, 0.25),
            _inst("pluck", "pluck", "arp", -10, 0.2, 0.25, rate=0.25, pattern="up"),
            _inst("pad", "string_pad", "pad", -11, 0.0, 0.35),
            _inst("bass", "sub_bass", "bass", -5, 0.0, 0.08),
            _inst("drums", "kick", "drums", -5, 0.0, 0.1),
        ],
        "master": _master(-14, "plate", 0.15, -20, 2.0, 0.9),
        "arc": (0.45, 0.65, 1.0, 0.5, 1.0, 0.4),
    },
}


# Moods: continuous overrides blended into the genre profile by the composer.
MOODS: dict[str, dict] = {
    "epic": {"energy": 0.9, "brightness": 0.7, "density": 0.55, "tempo_mult": 1.05, "scale": "minor", "reverb": "cathedral"},
    "heroic": {"energy": 0.85, "brightness": 0.75, "density": 0.55, "scale": "major", "reverb": "cathedral"},
    "dark": {"energy": 0.55, "brightness": 0.4, "density": 0.45, "scale": "minor", "reverb": "tunnel"},
    "tense": {"energy": 0.7, "brightness": 0.45, "density": 0.55, "scale": "phrygian", "reverb": "room"},
    "suspense": {"energy": 0.6, "brightness": 0.4, "density": 0.5, "scale": "harmonic_minor", "reverb": "tunnel"},
    "sad": {"energy": 0.35, "brightness": 0.45, "density": 0.35, "tempo_mult": 0.92, "scale": "minor", "reverb": "hall"},
    "melancholic": {"energy": 0.4, "brightness": 0.45, "density": 0.4, "tempo_mult": 0.94, "scale": "dorian", "reverb": "chamber"},
    "hopeful": {"energy": 0.6, "brightness": 0.65, "density": 0.5, "scale": "lydian", "reverb": "plate"},
    "uplifting": {"energy": 0.75, "brightness": 0.75, "density": 0.55, "scale": "major", "reverb": "plate"},
    "inspirational": {"energy": 0.75, "brightness": 0.7, "density": 0.55, "scale": "major", "reverb": "cathedral"},
    "chill": {"energy": 0.35, "brightness": 0.5, "density": 0.35, "tempo_mult": 0.95, "scale": "dorian", "reverb": "room"},
    "relaxed": {"energy": 0.3, "brightness": 0.5, "density": 0.3, "tempo_mult": 0.92, "scale": "major", "reverb": "room"},
    "happy": {"energy": 0.7, "brightness": 0.75, "density": 0.55, "scale": "major", "reverb": "plate"},
    "joyful": {"energy": 0.75, "brightness": 0.8, "density": 0.6, "scale": "major", "reverb": "plate"},
    "aggressive": {"energy": 0.9, "brightness": 0.6, "density": 0.65, "tempo_mult": 1.05, "scale": "phrygian", "reverb": "room"},
    "angry": {"energy": 0.9, "brightness": 0.55, "density": 0.65, "scale": "phrygian", "reverb": "room"},
    "mysterious": {"energy": 0.45, "brightness": 0.45, "density": 0.4, "scale": "phrygian", "reverb": "tunnel"},
    "romantic": {"energy": 0.4, "brightness": 0.55, "density": 0.4, "tempo_mult": 0.95, "scale": "major", "reverb": "chamber"},
    "dreamy": {"energy": 0.35, "brightness": 0.6, "density": 0.35, "scale": "lydian", "reverb": "cathedral"},
    "futuristic": {"energy": 0.7, "brightness": 0.65, "density": 0.5, "scale": "phrygian", "reverb": "tunnel"},
    "retro": {"energy": 0.6, "brightness": 0.6, "density": 0.5, "scale": "dorian", "reverb": "plate"},
    "horror": {"energy": 0.35, "brightness": 0.3, "density": 0.3, "scale": "phrygian", "reverb": "cathedral"},
    "scary": {"energy": 0.35, "brightness": 0.3, "density": 0.3, "scale": "phrygian", "reverb": "tunnel"},
    "eerie": {"energy": 0.3, "brightness": 0.35, "density": 0.3, "scale": "locrian", "reverb": "tunnel"},
    "haunting": {"energy": 0.35, "brightness": 0.35, "density": 0.35, "scale": "harmonic_minor", "reverb": "cathedral"},
    "action": {"energy": 0.9, "brightness": 0.65, "density": 0.65, "tempo_mult": 1.1, "scale": "minor", "reverb": "hall"},
    "emotional": {"energy": 0.5, "brightness": 0.5, "density": 0.45, "scale": "minor", "reverb": "hall"},
    "dramatic": {"energy": 0.75, "brightness": 0.55, "density": 0.5, "scale": "minor", "reverb": "cathedral"},
    "somber": {"energy": 0.3, "brightness": 0.35, "density": 0.35, "tempo_mult": 0.9, "scale": "minor", "reverb": "cathedral"},
    "triumphant": {"energy": 0.8, "brightness": 0.75, "density": 0.55, "scale": "major", "reverb": "cathedral"},
    "peaceful": {"energy": 0.25, "brightness": 0.55, "density": 0.25, "tempo_mult": 0.9, "scale": "lydian", "reverb": "cathedral"},
    "calm": {"energy": 0.25, "brightness": 0.5, "density": 0.25, "tempo_mult": 0.9, "scale": "major", "reverb": "room"},
    "nostalgic": {"energy": 0.4, "brightness": 0.45, "density": 0.4, "tempo_mult": 0.92, "scale": "dorian", "reverb": "chamber"},
    "powerful": {"energy": 0.9, "brightness": 0.65, "density": 0.6, "scale": "minor", "reverb": "cathedral"},
    "majestic": {"energy": 0.8, "brightness": 0.7, "density": 0.55, "scale": "major", "reverb": "cathedral"},
    "wonder": {"energy": 0.5, "brightness": 0.7, "density": 0.45, "scale": "lydian", "reverb": "cathedral"},
    "playful": {"energy": 0.65, "brightness": 0.8, "density": 0.55, "scale": "major", "reverb": "plate"},
    "funny": {"energy": 0.7, "brightness": 0.8, "density": 0.6, "scale": "mixolydian", "reverb": "room"},
    "corporate": {"energy": 0.65, "brightness": 0.7, "density": 0.5, "scale": "major", "reverb": "plate"},
    "optimistic": {"energy": 0.7, "brightness": 0.75, "density": 0.55, "scale": "major", "reverb": "plate"},
    "cinematic": {"energy": 0.7, "brightness": 0.55, "density": 0.5, "scale": "minor", "reverb": "cathedral"},
    "lonely": {"energy": 0.3, "brightness": 0.4, "density": 0.3, "tempo_mult": 0.9, "scale": "minor", "reverb": "cathedral"},
    "bittersweet": {"energy": 0.45, "brightness": 0.45, "density": 0.4, "scale": "dorian", "reverb": "chamber"},
    "ethereal": {"energy": 0.35, "brightness": 0.65, "density": 0.3, "scale": "lydian", "reverb": "cathedral"},
    "groovy": {"energy": 0.65, "brightness": 0.6, "density": 0.55, "scale": "dorian", "reverb": "room"},
    "smooth": {"energy": 0.45, "brightness": 0.5, "density": 0.4, "scale": "dorian", "reverb": "chamber"},
    "soulful": {"energy": 0.5, "brightness": 0.5, "density": 0.45, "scale": "dorian", "reverb": "chamber"},
    "funky": {"energy": 0.7, "brightness": 0.65, "density": 0.6, "scale": "dorian", "reverb": "room"},
    "energetic": {"energy": 0.85, "brightness": 0.7, "density": 0.65, "tempo_mult": 1.05, "scale": "minor", "reverb": "plate"},
    "hypnotic": {"energy": 0.55, "brightness": 0.45, "density": 0.5, "scale": "phrygian", "reverb": "tunnel"},
    "driving": {"energy": 0.85, "brightness": 0.6, "density": 0.65, "tempo_mult": 1.08, "scale": "minor", "reverb": "hall"},
    "anthemic": {"energy": 0.8, "brightness": 0.75, "density": 0.55, "scale": "major", "reverb": "cathedral"},
    "intimate": {"energy": 0.3, "brightness": 0.45, "density": 0.3, "tempo_mult": 0.9, "scale": "major", "reverb": "chamber"},
    "warm": {"energy": 0.45, "brightness": 0.55, "density": 0.4, "scale": "major", "reverb": "chamber"},
    "cold": {"energy": 0.5, "brightness": 0.5, "density": 0.4, "scale": "lydian", "reverb": "tunnel"},
    "determined": {"energy": 0.8, "brightness": 0.6, "density": 0.6, "scale": "minor", "reverb": "hall"},
}


def get_genres() -> list[str]:
    return sorted(GENRES)


def get_moods() -> list[str]:
    return sorted(MOODS)


def resolve_genre(name: str) -> tuple[str, dict]:
    key = (name or "cinematic_score").strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "cinematic": "cinematic_score", "film": "cinematic_score",
        "trailer": "epic_trailer", "epic": "epic_trailer",
        "hiphop": "hip_hop", "hip hop": "hip_hop", "lofi": "lofi_hiphop",
        "lo-fi": "lofi_hiphop", "dn b": "drum_and_bass", "drum n bass": "drum_and_bass",
        "d n b": "drum_and_bass", "dnb": "drum_and_bass",
        "corporate": "corporate_uplift", "uplift": "corporate_uplift",
        "afro": "afrobeats", "afrobeat": "afrobeats",
        "r&b": "rnb", "rnb": "rnb",
        "meditate": "meditation", "yoga": "meditation",
    }
    key = aliases.get(key, key)
    if key in GENRES:
        return key, GENRES[key]
    # Fuzzy match on prefix.
    for g in GENRES:
        if key and (g.startswith(key) or key in g):
            return g, GENRES[g]
    return "cinematic_score", GENRES["cinematic_score"]


def resolve_mood(name: str) -> dict:
    key = (name or "").strip().lower().replace(" ", "_").replace("-", "_")
    return MOODS.get(key, MOODS.get(key, {}))


def genre_catalog() -> dict:
    """JSON-serialisable genre/mood catalog for agents and documentation."""
    return {
        "genres": {k: {kk: vv for kk, vv in v.items() if kk != "instruments"}
                   | {"instruments": v.get("instruments", [])}
                   for k, v in GENRES.items()},
        "moods": MOODS,
    }
