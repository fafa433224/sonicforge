# Cookbook

Copy-paste recipes for common production needs. Every command is deterministic:
change the seed to audition variations without changing the brief.

---

## 1. Cinematic trailer hit

```bash
sonicforge sfx --desc "epic deep metallic impact with debris" \
  --duration 2.0 --seed 101 --out trailer_hit.wav
```

Layer a braam and sub drop for a bigger hit:

```python
from sonicforge.sfx import layer_sfx
layer_sfx([
    {"name": "whoosh", "at": 0.0, "gain": 0.7, "params": {"dur": 0.5}},
    {"name": "braam", "at": 0.05, "gain": 0.8},
    {"name": "impact_deep", "at": 0.1, "gain": 1.0},
    {"name": "sub_drop", "at": 0.1, "gain": 0.6},
    {"name": "texture_sparks", "at": 0.15, "gain": 0.25},
], seed=9).save("trailer_hit_layered.wav")
```

## 2. Magic reveal

```bash
sonicforge sfx --desc "bright magic shimmer riser" --duration 1.6 --seed 102 --out magic.wav
```

## 3. Horror sting

```bash
sonicforge sfx sting --duration 1.4 --seed 103 --out sting.wav
sonicforge sfx --desc "eerie distant whisper riser" --duration 2.0 --seed 104 --out whisper.wav
```

## 4. Lo-fi study beat (2 min)

```bash
sonicforge bgm --genre lofi_hiphop --mood nostalgic --duration 120 \
  --tempo 74 --seed 104 --lufs -16 --out study_beat.wav
```

For a 2-minute video, render 2:10 and trim the tail.

## 5. Trap 808 with stems

```bash
sonicforge bgm --genre trap --mood aggressive --duration 30 --tempo 140 \
  --seed 105 --stems stems/ --lufs -14 --out trap.wav
```

Stems: `stems/808.wav`, `stems/drums.wav`, `stems/keys.wav`, `stems/pad.wav`,
`stems/arp.wav`.

## 6. Heroic trailer (60 s)

```bash
sonicforge bgm --genre epic_trailer --mood heroic --duration 60 --tempo 100 \
  --key D --scale minor --seed 106 --lufs -14 --out trailer.wav
```

## 7. Documentary bed

```bash
sonicforge bgm --genre cinematic_score --mood hopeful --duration 60 \
  --tempo 80 --lufs -18 --seed 107 --out doc_bed.wav
```

## 8. Podcast scene with music and stings

```bash
sonicforge scene --duration 30 \
  --music '{"genre":"jazz","mood":"smooth","duration":30,"tempo":100}' \
  --events '[{"at":0,"sfx":"ui_confirm","gain":0.4},{"at":15,"sfx":"chime_soft","gain":0.4}]' \
  --duck 0.5 --out podcast_scene.wav
```

## 9. Game footstep pack

```bash
for s in gravel concrete wood snow metal wet; do
  case $s in
    gravel) n=401;; concrete) n=402;; wood) n=403;;
    snow) n=404;; metal) n=405;; wet) n=406;;
  esac
  sonicforge sfx footstep_$s --duration 0.5 --seed $n --out "step_$s.wav"
done
```

Render 4 variations per surface by changing the seed.

## 10. UI sound pack

```bash
sonicforge sfx ui_click --duration 0.12 --seed 201 --out ui_click.wav
sonicforge sfx ui_confirm --duration 0.4 --seed 202 --out ui_confirm.wav
sonicforge sfx ui_error --duration 0.5 --seed 203 --out ui_error.wav
sonicforge sfx ui_notification --duration 1.0 --seed 204 --out ui_notification.wav
sonicforge sfx ui_power_up --duration 0.8 --seed 205 --out ui_power_up.wav
sonicforge sfx ui_power_down --duration 0.8 --seed 206 --out ui_power_down.wav
```

## 11. Reel / Short (30 s)

```bash
sonicforge bgm --genre synthwave --mood energetic --duration 30 --tempo 110 \
  --seed 301 --lufs -14 --out reel.wav
```

Add a hook:

```bash
sonicforge sfx braam --duration 1.6 --seed 302 --out hook.wav
```

## 12. Horror scene

```bash
sonicforge scene --duration 30 \
  --events '[{"at":2,"sfx":"sting","gain":0.6},{"at":8,"desc":"distant door slam","gain":0.5},{"at":15,"sfx":"creature_roar","gain":0.7}]' \
  --music '{"genre":"horror","mood":"haunting","duration":30}' \
  --duck 0.4 --lufs -18 --out horror_scene.wav
```

## 13. Rain + fire ambience

```bash
sonicforge sfx ambience_rain --duration 20 --seed 401 --out rain.wav
sonicforge sfx ambience_fire --duration 20 --seed 402 --out fire.wav
```

Or layer:

```python
from sonicforge.sfx import layer_sfx
layer_sfx([
    {"name": "ambience_rain", "at": 0.0, "gain": 0.6, "params": {"dur": 20}},
    {"name": "ambience_fire", "at": 0.0, "gain": 0.35, "params": {"dur": 20}},
], seed=7).save("rain_fire.wav")
```

## 14. Meditation / yoga (10 min)

```bash
sonicforge bgm --genre meditation --mood peaceful --duration 600 \
  --tempo 60 --lufs -20 --seed 501 --out meditation.wav
```

## 15. Corporate / product reveal

```bash
sonicforge bgm --genre corporate_uplift --mood optimistic --duration 30 \
  --tempo 115 --seed 601 --lufs -14 --out product.wav
sonicforge sfx chime_magic --duration 1.6 --seed 602 --out reveal.wav
```

## 16. Retro game music

```bash
sonicforge bgm --genre synthwave --mood retro --duration 45 --tempo 120 \
  --key C --scale major --seed 701 --out retro_game.wav
```

## 17. Cyberpunk chase

```bash
sonicforge bgm --genre cyberpunk --mood driving --duration 30 --tempo 115 \
  --lufs -14 --seed 801 --out chase.wav
```

## 18. Western scene

```bash
sonicforge scene --duration 20 \
  --music '{"genre":"western","mood":"lonely","duration":20}' \
  --events '[{"at":2,"sfx":"gunshot_pistol","gain":0.6},{"at":6,"desc":"distant horse neigh","gain":0.4}]' \
  --duck 0.3 --out western_scene.wav
```

## 19. Fantasy / RPG

```bash
sonicforge bgm --genre fantasy --mood wonder --duration 60 --tempo 85 \
  --seed 901 --out fantasy.wav
sonicforge sfx --desc "magic shimmer riser" --duration 1.5 --seed 902 --out spell.wav
```

## 20. True crime / documentary tension

```bash
sonicforge bgm --genre horror --mood suspense --duration 90 --tempo 65 \
  --lufs -18 --seed 1001 --out true_crime.wav
```

## 21. Kids / playful

```bash
sonicforge bgm --genre corporate_uplift --mood playful --duration 30 \
  --tempo 120 --key C --scale major --seed 1101 --out kids.wav
```

## 22. ASMR / rain on tent

```bash
sonicforge sfx ambience_rain_tent --duration 60 --seed 1201 --out rain_tent.wav
```

## 23. Product UI / app demo

```bash
sonicforge scene --duration 20 \
  --music '{"genre":"corporate_uplift","mood":"optimistic","duration":20}' \
  --events '[{"at":0,"sfx":"ui_popup","gain":0.4},{"at":3,"sfx":"whoosh_fast","gain":0.4},{"at":8,"sfx":"chime_soft","gain":0.4},{"at":14,"sfx":"ui_confirm","gain":0.5}]' \
  --duck 0.3 --out app_demo.wav
```

## 24. 8-bit / chiptune-ish

SonicForge has no dedicated chip engine, but you can approximate it:

```bash
sonicforge bgm --genre synthwave --mood retro --duration 30 --tempo 140 \
  --key C --scale major --brightness 0.9 --seed 1301 --out chiptune.wav
```

For a true chip sound, layer square leads at 25% pulse and bit-crush in your
DAW; the recipe engine supports `lead_square` via an instrument override.

## 25. Render a full recipe file

`recipe.json`:

```json
{
  "kind": "music",
  "seed": 42,
  "sr": 48000,
  "music": {
    "genre": "epic_trailer",
    "mood": "heroic",
    "duration": 30,
    "tempo": 100,
    "key": "D",
    "scale": "minor",
    "structure": [0.4, 0.6, 1.0, 0.35, 1.0, 0.4]
  }
}
```

```bash
sonicforge render recipe.json --out cue.wav --stems stems/
```

## 26. Batch a scene from a timeline

```python
import json
from sonicforge import SonicForge

sf = SonicForge(sr=48000)
timeline = [
    {"at": 0.0, "sfx": "whoosh_air", "gain": 0.6},
    {"at": 2.0, "sfx": "impact_deep", "gain": 0.8},
    {"at": 5.5, "desc": "glassy shimmer", "gain": 0.5},
]
buf = sf.scene(12.0, timeline, music={"genre": "cinematic_score", "mood": "epic"},
               duck_amount=0.35, seed=77)
buf.save("scene.wav")
print(buf.analyze())
```

## 27. Loudness delivery helper

```bash
sonicforge bgm --genre hip_hop --duration 60 --tempo 90 --seed 1401 \
  --lufs -14 --out hip_hop.wav
sonicforge analyze hip_hop.wav
```

Target: `true_peak_dbtp <= -1.0`, `lufs` within ±1 of −14.

## 28. Export stems and a master

```bash
sonicforge bgm --genre cinematic_score --mood emotional --duration 60 \
  --tempo 90 --stems stems/ --lufs -16 --seed 1501 --out master.wav
```

Stems are pre-master; use them for dialogue ducking and remixes.

## 29. Variation auditioning

```bash
for seed in 1 2 3 4 5; do
  sonicforge bgm --genre trap --mood aggressive --duration 15 \
    --tempo 140 --seed $seed --out "trap_$seed.wav"
done
```

Same brief, five arrangements. Pick the best seed; keep it in your project
metadata.

## 30. SFX pack naming convention

```
sfx_<family>_<descriptor>_s<seed>.wav
bgm_<genre>_<mood>_s<seed>.wav
scene_<project>_<length>_s<seed>.wav
```

Keep a `manifest.json` with recipe, seed, analysis and license. This makes
renders reproducible and auditable.
