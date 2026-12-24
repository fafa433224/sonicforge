"""Curated creator SFX bundle packs for TikTok, Reels, YouTube & podcasts."""
from __future__ import annotations

from pathlib import Path

from ..core.util import SR_DEFAULT
from ..render.export import export_audio
from .library import generate_sfx

SFX_PACKS: dict[str, list[str]] = {
    "viral_hooks": [
        "vine_boom", "bass_boost_hit", "whoosh_hit", "riser_tension",
        "sub_drop", "braam", "shimmer_swell", "power_chord_hit",
    ],
    "transitions": [
        "whip_pan", "swoosh_soft", "whoosh_swirl", "reverse_riser",
        "tape_stop", "vhs_rewind", "glitch_transition", "radio_tune",
    ],
    "ui_clean": [
        "bubble_pop", "pop_crisp", "mouse_click", "keyboard_typing",
        "notification_modern", "discord_ping", "sms_sent", "phone_vibrate",
        "subscribe_bell", "correct_chime", "wrong_buzzer", "countdown_beep",
    ],
    "comedy_memes": [
        "bruh_horn", "sad_trombone", "airhorn", "record_scratch",
        "censor_bleep", "boing_cartoon", "bonk_hit", "slap_punch",
        "drum_roll", "applause_burst",
    ],
    "cinematic_hits": [
        "impact_deep", "braam", "sting", "sub_drop", "thunder_crack",
        "glass_shatter_hit", "heartbeat_fast", "riser_tension",
    ],
    "rewards_money": [
        "cash_register", "money_rain", "slot_jackpot", "tada_fanfare",
        "level_up", "achievement", "sparkle_magic", "camera_flash",
    ],
    "lofi_beds": [
        "ambience_vinyl", "ambience_lofi_room", "ambience_cyberpunk_rain",
        "ambience_coffee_shop", "ambience_night_crickets",
    ],
}


def list_packs() -> list[str]:
    return sorted(SFX_PACKS)


def render_pack(pack_name: str, out_dir: str | Path, sr: int = SR_DEFAULT,
                fmt: str = "wav", bitrate: str = "192k", seed: int = 0) -> list[str]:
    """Render every SFX in ``pack_name`` into ``out_dir`` and return written paths."""
    if pack_name not in SFX_PACKS:
        raise KeyError(f"unknown pack {pack_name!r}; available: {list_packs()}")
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for idx, name in enumerate(SFX_PACKS[pack_name]):
        audio = generate_sfx(name, seed=seed + idx * 17, sr=sr)
        out_path = export_audio(target / f"{name}.{fmt}", audio, sr, fmt=fmt, bitrate=bitrate)
        written.append(str(out_path))
    return written
