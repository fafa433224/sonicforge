#!/usr/bin/env python3
"""Render the sample pack shipped in samples/.

The script is deterministic: the same seeds produce the same audio. It writes
16-bit WAV masters and 192 kbps MP3 previews, then writes samples/manifest.json
and samples/README.md with measured loudness and spectral data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sonicforge.render.engine import render_music
from sonicforge.render.export import analyze, export_audio
from sonicforge.sfx import generate_sfx

SR = 44_100

SFX_SAMPLES = [
    ("impact_deep", 201, 1.2, "Deep cinematic impact: sub thump, stone body, debris."),
    ("whoosh_blade", 202, 0.7, "Blade/air whoosh with a metallic tail."),
    ("explosion_big", 203, 2.2, "Large explosion with sub, blast, debris and tail."),
    ("footstep_gravel", 204, 0.5, "Footstep on gravel: heel, toe, grains."),
    ("ui_confirm", 205, 0.4, "Two-note UI confirmation chime."),
    ("chime_magic", 206, 1.4, "Magical bell chime with shimmer."),
    ("gunshot_shotgun", 207, 1.2, "Shotgun: muzzle crack, blast, sub, tail."),
    ("laser_plasma", 208, 0.6, "Plasma bolt with FM sweep and noise."),
    ("texture_glass_shatter", 209, 1.0, "Glass shatter: modal shards and grains."),
    ("foley_door_close", 210, 0.8, "Door close: wood thud and latch click."),
    ("braam", 211, 2.2, "Cinematic low brass braam with cathedral tail."),
    ("sub_drop", 212, 1.4, "Sub drop with saturation."),
    ("creature_roar", 213, 1.2, "Formant creature roar with growl and tail."),
    ("ambience_rain", 214, 5.0, "Stereo rain bed (loopable)."),
    ("ambience_fire", 215, 5.0, "Fireplace: noise bed and crackle."),
    ("ambience_forest", 216, 5.0, "Forest: wind, birds and leaves."),
]

BGM_SAMPLES = [
    ("cinematic_score", "epic", 18.0, 92, 301, "Heroic cinematic cue with strings, choir, piano and taiko."),
    ("epic_trailer", "heroic", 18.0, 100, 302, "Epic trailer cue: strings, choir, brass, big drums."),
    ("hip_hop", "chill", 18.0, 88, 303, "Boom-bap hip-hop with Rhodes keys and sub bass."),
    ("trap", "aggressive", 18.0, 140, 304, "Dark trap: 808 slides, hat rolls, glass keys."),
    ("lofi_hiphop", "nostalgic", 18.0, 74, 305, "Lo-fi hip-hop: dusty keys, soft drums, guitar."),
    ("synthwave", "futuristic", 18.0, 105, 306, "Synthwave: saw pads, lead, arp and gated drums."),
    ("ambient", "dreamy", 18.0, 62, 307, "Ambient drone: strings, choir, bells, slow swells."),
    ("horror", "eerie", 18.0, 66, 308, "Eerie horror cue: clusters, sub, whisper tail."),
]


def main() -> int:
    sfx_dir = ROOT / "samples" / "sfx"
    bgm_dir = ROOT / "samples" / "bgm"
    sfx_dir.mkdir(parents=True, exist_ok=True)
    bgm_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"sample_rate": SR, "bitrate": "192k", "sfx": [], "bgm": []}

    for name, seed, dur, desc in SFX_SAMPLES:
        audio = generate_sfx(name, seed=seed, duration=dur, sr=SR)
        wav = export_audio(sfx_dir / f"{name}.wav", audio, SR, "wav", bits=16, seed=seed)
        mp3 = export_audio(sfx_dir / f"{name}.mp3", audio, SR, "mp3", "192k", seed=seed)
        a = analyze(audio, SR)
        manifest["sfx"].append({
            "name": name, "seed": seed, "duration": dur,
            "wav": f"sfx/{wav.name}", "mp3": f"sfx/{mp3.name}",
            "description": desc, "analysis": a,
        })
        print(f"  sfx {name:<22} {dur:>4.1f}s  {a['lufs']:>6.1f} LUFS  {a['true_peak_dbtp']:>5.1f} dBTP")

    for genre, mood, dur, tempo, seed, desc in BGM_SAMPLES:
        audio, sr, meta = render_music(genre=genre, mood=mood, duration=dur,
                                      seed=seed, sr=SR, tempo=tempo)
        wav = export_audio(bgm_dir / f"{genre}_{mood}.wav", audio, SR, "wav", bits=16, seed=seed)
        mp3 = export_audio(bgm_dir / f"{genre}_{mood}.mp3", audio, SR, "mp3", "192k", seed=seed)
        a = analyze(audio, SR)
        manifest["bgm"].append({
            "genre": genre, "mood": mood, "seed": seed, "duration": dur,
            "tempo": tempo, "wav": f"bgm/{wav.name}", "mp3": f"bgm/{mp3.name}",
            "description": desc, "analysis": a,
            "score": {
                "bpm": meta["score"]["bpm"], "key": meta["score"]["key"],
                "scale": meta["score"]["scale"], "bars": meta["score"]["bars"],
                "tracks": [t["name"] for t in meta["score"]["tracks"]],
            },
        })
        print(f"  bgm {genre}_{mood:<12} {dur:>4.1f}s  {a['lufs']:>6.1f} LUFS  {a['true_peak_dbtp']:>5.1f} dBTP")

    (ROOT / "samples" / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# SonicForge sample pack", "",
        "All audio below was generated **procedurally** with SonicForge 1.0.0.",
        "No samples, loops, AI models or external recordings were used. WAV files",
        "are 16-bit / 44.1 kHz stereo; MP3 previews are 192 kbps. The same seed",
        "reproduces the same file.", "",
        "## Sound effects", "",
        "| File | Seed | Duration | LUFS | True peak | Description |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in manifest["sfx"]:
        a = item["analysis"]
        lines.append(f"| [`{item['wav']}`](./{item['wav']}) | {item['seed']} | "
                     f"{item['duration']:.1f}s | {a['lufs']} | {a['true_peak_dbtp']} dBTP | "
                     f"{item['description']} |")
    lines += ["", "## Music cues", "",
              "| File | Seed | Duration | LUFS | True peak | Description |",
              "| --- | ---: | ---: | ---: | ---: | --- |"]
    for item in manifest["bgm"]:
        a = item["analysis"]
        lines.append(f"| [`{item['wav']}`](./{item['wav']}) | {item['seed']} | "
                     f"{item['duration']:.1f}s | {a['lufs']} | {a['true_peak_dbtp']} dBTP | "
                     f"{item['description']} |")
    lines += ["", "MP3 previews sit next to every WAV with the same basename.",
              "Re-render any sample with, for example:", "",
              "```bash",
              "sonicforge bgm --genre cinematic_score --mood epic --duration 18 --tempo 92 --seed 301 --out cue.wav",
              "sonicforge sfx impact_deep --duration 1.2 --seed 201 --out hit.wav",
              "```", "",
              "Full metadata and measurements: [`manifest.json`](./manifest.json).", ""]
    (ROOT / "samples" / "README.md").write_text("\n".join(lines))
    print(f"\nWrote {len(manifest['sfx'])} SFX and {len(manifest['bgm'])} music cues to samples/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
