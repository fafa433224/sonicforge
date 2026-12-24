"""Build a scene from a timeline and export it."""
from sonicforge import SonicForge

sf = SonicForge(sr=48_000)

timeline = [
    {"at": 0.0, "sfx": "whoosh_air", "gain": 0.6},
    {"at": 2.0, "sfx": "impact_deep", "gain": 0.8},
    {"at": 5.5, "desc": "bright glass shimmer", "gain": 0.5},
    {"at": 9.0, "sfx": "chime_soft", "gain": 0.4},
    {"at": 12.0, "sfx": "sub_drop", "gain": 0.5},
]
buf = sf.scene(
    duration=15.0,
    events=timeline,
    music={"genre": "cinematic_score", "mood": "epic", "duration": 15.0},
    duck_amount=0.35,
    seed=77,
)
buf.save("renders/scene_15s.wav")
print(buf.meta["music_title"])
print(buf.analyze())
