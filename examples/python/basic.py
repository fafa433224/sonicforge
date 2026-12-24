"""Minimal SDK example: SFX, music, scene, analysis and export."""
from pathlib import Path

from sonicforge import SonicForge

OUT = Path("renders")
OUT.mkdir(exist_ok=True)

sf = SonicForge(sr=44_100, default_seed=0)

# 1. One-shot SFX
hit = sf.sfx(name="impact", duration=1.2, seed=42)
hit.save(OUT / "hit.wav")
print("sfx", hit.duration, hit.analyze()["lufs"], "LUFS")

# 2. Music cue with stems
cue = sf.bgm("epic_trailer", "heroic", 20.0, seed=7, stems_dir=str(OUT / "stems"))
cue.save(OUT / "cue.wav")
print("bgm", cue.meta["score"]["title"], len(cue.meta["score"]["tracks"]), "tracks")

# 3. Scene: music + timed SFX + ducking
scene = sf.scene(
    15.0,
    [
        {"at": 0.5, "sfx": "whoosh", "gain": 0.8},
        {"at": 4.0, "desc": "deep stone impact", "gain": 0.7},
        {"at": 9.0, "sfx": "ui_notification", "gain": 0.5},
    ],
    music={"genre": "horror", "mood": "eerie", "duration": 15.0},
    duck_amount=0.4,
)
scene.save(OUT / "scene.wav")
print("scene", scene.analyze()["lufs"], "LUFS")

# 4. Full recipe (agent interface)
buf = sf.recipe({
    "kind": "sfx",
    "seed": 1,
    "sfx": {"description": "bright glassy impact with metallic debris", "duration": 1.0},
})
buf.save(OUT / "glass_hit.wav")
print("recipe", buf.analyze()["true_peak_dbtp"], "dBTP")
