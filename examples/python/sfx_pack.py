"""Render a small deterministic SFX pack (game-ready)."""
from pathlib import Path

from sonicforge import SonicForge

OUT = Path("renders/sfx_pack")
OUT.mkdir(parents=True, exist_ok=True)

sf = SonicForge(sr=48_000)
pack = {
    "ui_click": (0.12, 101),
    "ui_confirm": (0.4, 102),
    "ui_error": (0.5, 103),
    "ui_notification": (1.0, 104),
    "impact_deep": (1.2, 201),
    "whoosh_blade": (0.7, 202),
    "footstep_gravel": (0.5, 203),
    "footstep_concrete": (0.5, 204),
    "gunshot_pistol": (1.0, 301),
    "sword_clash": (0.6, 302),
}
for name, (dur, seed) in pack.items():
    buf = sf.sfx(name=name, duration=dur, seed=seed)
    path = buf.save(OUT / f"{name}.wav")
    a = buf.analyze()
    print(f"{path.name:<24} {dur:>4.1f}s  {a['lufs']:>6.1f} LUFS  {a['true_peak_dbtp']:>5.1f} dBTP")
