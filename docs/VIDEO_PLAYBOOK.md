# Video Playbook

How to use SonicForge for faceless YouTube, Shorts/Reels, trailers,
documentaries, podcasts, games and films. The engine is offline and
deterministic; the workflow below keeps renders reproducible and editable.

---

## 1. The pipeline

```
brief ──► script/visuals ──► timestamps (EDL/SRT) ──► recipe
   │                                                    │
   │                                          sonicforge render/scene
   ▼                                                    ▼
storyboard                                   WAV master + stems + manifest
   │                                                    │
   └──────────────► NLE / game engine / player ◄────────┘
```

Rules:

1. **Render once, reuse.** Keep the seed and recipe in a manifest.
2. **Render at the delivery rate.** 44.1 kHz for web, 48 kHz/24-bit for film.
3. **Use scenes for timed hits.** Do not place SFX by hand in the NLE if you can
   render them into the scene.
4. **Keep stems.** Dialogue ducking and remixes are easier with stems.
5. **Do not over-master.** −14 to −18 LUFS, true peak ≤ −1 dBTP.
6. **Leave tails.** 0.5–1 s after the last hit for reverb.

---

## 2. Faceless YouTube (8–30 min)

### 2.1 Choose the bed

| Tone | Genre | Mood | Tempo | LUFS |
| --- | --- | --- | ---: | ---: |
| Top 10s / listicle | corporate_uplift | optimistic/uplifting | 105–120 | −18 |
| Documentary / explainer | cinematic_score | hopeful/neutral | 75–95 | −18 |
| True crime | horror | suspense/eerie | 60–75 | −18 |
| Tech / AI | synthwave/cyberpunk | futuristic | 100–120 | −18 |
| Finance / business | corporate_uplift | corporate | 100–115 | −18 |
| Meditation / sleep | meditation/ambient | peaceful/dreamy | 50–65 | −20 |
| Gaming | synthwave/trap | energetic/retro | 100–140 | −16 |
| Kids / education | corporate_uplift | playful | 110–125 | −16 |

### 2.2 Render

```bash
# 3-minute bed, 90 BPM, hopeful, 44.1 kHz
sonicforge bgm --genre cinematic_score --mood hopeful --duration 180 \
  --tempo 90 --lufs -18 --seed 2001 --out bed_3min.wav

# Stems for ducking
sonicforge bgm --genre cinematic_score --mood hopeful --duration 180 \
  --tempo 90 --stems stems/ --lufs -18 --seed 2001 --out bed_3min_stems.wav
```

For a 20-minute video, render 3–5 beds and alternate; do not loop one 30 s
cue for 20 minutes.

### 2.3 Edit

- Duck music 6–10 dB under narration; keep 200 ms pre-roll and 300 ms tail.
- Change music at chapter boundaries; use `whoosh_air` or `chime_soft` at the
  cut, not a huge impact every 30 s.
- Use `-18 LUFS` for narration-led videos; `-16` for vlogs without voice.
- Check mono compatibility on phone speakers.

### 2.4 Scene alternative

If the video has fixed beats, render a scene:

```json
{
  "kind": "scene",
  "seed": 2002,
  "scene": {
    "duration": 180,
    "music": {"genre": "cinematic_score", "mood": "hopeful", "duration": 180},
    "events": [
      {"at": 0.0, "sfx": "whoosh_air", "gain": 0.5},
      {"at": 45.0, "sfx": "chime_soft", "gain": 0.4},
      {"at": 90.0, "sfx": "impact_soft", "gain": 0.5},
      {"at": 135.0, "sfx": "whoosh_air", "gain": 0.5}
    ],
    "duck": 0.5
  }
}
```

---

## 3. Shorts / Reels (15–60 s)

### 3.1 Formula

- 0–1 s: hook (`braam`, `impact`, `sub_drop`, `riser`).
- 1–4 s: build (`riser`, `whoosh_fast`).
- 4–20 s: main groove (`trap`, `phonk`, `synthwave`, `house`, `afrobeats`).
- 20–30 s: break/drop.
- 30–60 s: outro/hit.

### 3.2 Recipe

```bash
# 30 s reel
sonicforge bgm --genre synthwave --mood energetic --duration 30 \
  --tempo 110 --lufs -14 --seed 3001 --out reel.wav
```

```bash
# Hook + transition
sonicforge sfx braam --duration 1.2 --seed 3002 --out hook.wav
sonicforge sfx whoosh_fast --duration 0.4 --seed 3003 --out swish.wav
```

### 3.3 Tips

- Music at −14 LUFS, true peak ≤ −1 dBTP; platform normalization will turn it
  down, not up.
- Do not add SFX to every cut; 6–10 hits in 30 s is plenty.
- Keep the first 1 s strong; mobile viewers decide instantly.
- Render 60 s and trim in the editor; do not render 15 s cues with a long arc.

---

## 4. Trailers / teasers

### 4.1 Structure

| Time | Event | Sound |
| --- | --- | --- |
| 0:00 | logo/production | `braam`, `logo_chime` |
| 0:05 | first shot | `whoosh_air`, `impact_soft` |
| 0:20 | build | `riser`, `riser_tone` |
| 0:30 | main drop | `impact_deep`, `sub_drop`, `trailer_hit` |
| 1:00 | break | `reverse_cymbal`, `tension_drone` |
| 1:15 | final hit | `braam` + `impact_deep` |
| end | logo | `logo_chime` |

### 4.2 Render

```bash
sonicforge bgm --genre epic_trailer --mood heroic --duration 90 \
  --tempo 100 --key D --scale minor --lufs -14 --seed 4001 --out trailer.wav

sonicforge bgm --genre epic_trailer --mood heroic --duration 90 \
  --tempo 100 --key D --scale minor --stems stems/ --lufs -14 --seed 4001 --out trailer_stems.wav
```

### 4.3 Tips

- Use the same key/tempo for the music and hits; the engine keeps the key.
- Keep the sub mono; check on a phone and a club system.
- Leave 0.5–1 s of silence before the logo sting.
- For a 30 s teaser, render 40 s and trim.

---

## 5. Documentaries

- Bed: `cinematic_score`, `ambient`, `horror` (true crime), `folk` (human
  stories), `western` (history).
- Tempo 70–95; LUFS −18 to −20 under narration.
- Use `scene` with `duck` 0.5–0.7 and sparse events:
  `impact_soft`, `whoosh_air`, `chime_soft`, `foley_door_close`.
- Avoid big drums in serious docs; use `cinematic` style sparingly.
- For archival/old-time scenes, use `western`/`folk` or add tape saturation in
  your editor.

---

## 6. Podcasts

- Bed: `jazz` (smooth/soulful), `lofi_hiphop` (nostalgic), `ambient` (dreamy),
  `cinematic_score` (dramatic).
- LUFS −18 to −20 under voice; true peak −1 dBTP.
- Use `scene` with `duck` 0.5–0.7:
  - intro: `ui_confirm`, `chime_soft`
  - chapter: `whoosh_air`, `impact_soft`
  - ad break: `chime_magic`, `sub_drop`
- Do not put music under every word; leave room for breaths.
- Render 30–60 s beds and loop/crossfade in the editor.

---

## 7. Games

### 7.1 SFX packs

- Footsteps per surface: `footstep_gravel`, `footstep_concrete`, `footstep_wood`,
  `footstep_snow`, `footstep_metal`, `footstep_wet`, `footstep_leaves`.
  Render 4–8 variants per surface with different seeds.
- Weapons: `gunshot_*`, `sword_*`, `arrow_hit`, `knife_stab`, `shield_block`.
- UI: `ui_*`, `chime*`, `foley_*`.
- Ambiences: `ambience_*`, render 10–30 s and crossfade.
- Impacts: `impact_*`, `explosion_*`, `sub_drop`.
- Creatures: `creature_*` for monsters/animals.

### 7.2 Music

- `cyberpunk`, `fantasy`, `horror`, `synthwave`, `rock`, `ambient`, `jazz`.
- Keep stems for interactive layers: drums, bass, pads, lead.
- Duck music under gameplay SFX; use `render_score` stems in your engine.
- For a 10-minute loop, render 2–3 variations and crossfade in the engine.

### 7.3 Determinism

- Bake variations offline; do not call the renderer at runtime.
- Name files with seed; keep a manifest.
- Use 48 kHz/24-bit for game engines.

---

## 8. Films / short films

- Score: `cinematic_score`, `classical`, `fantasy`, `horror`, `ambient`.
- Render 2–5 min cues at 48 kHz/24-bit; keep stems.
- Use `scene` to spot hits to picture; export WAV and import to the NLE.
- LUFS −18 to −20 under dialogue; −14 for montage/trailer.
- Leave 1 s tails for dialogue scenes.
- For a featured solo instrument, layer a real recording; the engine is a
  score-bed tool.

---

## 9. ASMR / meditation / sleep

- Genres: `meditation`, `ambient`, `cinematic_score` (soft), `horror` (dark
  ambient only if intentional).
- LUFS −20 to −22; true peak −2 dBTP.
- No drums; slow swells; long reverb tails.
- Use `ambience_rain_tent`, `ambience_fire`, `ambience_forest`, `ambience_ocean`.
- Render 10–30 min; 44.1 kHz/16-bit is enough.
- Avoid sudden transients; if using SFX, keep them 20+ dB below the bed.

---

## 10. Kids / education

- Genres: `corporate_uplift`, `vlog`, `folk`, `fantasy`.
- Moods: `playful`, `happy`, `joyful`, `wonder`.
- Tempo 100–125; major/lydian; LUFS −16.
- Use `chime_magic`, `ui_confirm`, `whoosh_air`, `impact_soft`; avoid gunshot/
  horror sounds.
- Keep arrangements simple; 30–60 s loops with clear sections.

---

## 11. True crime / suspense

- Genres: `horror`, `cinematic_score`, `ambient`.
- Moods: `suspense`, `eerie`, `haunting`, `dark`, `tense`.
- Tempo 60–75; LUFS −18.
- Use `tension_drone`, `sting`, `sub_drop`, `foley_heartbeat`, `whoosh_air`.
- Do not use music with a strong beat under narration; it competes with speech.
- Leave silence; tension comes from dynamics, not density.

---

## 12. Product / corporate / ads

- Genres: `corporate_uplift`, `vlog`, `afrobeats`, `synthwave`.
- Moods: `optimistic`, `uplifting`, `energetic`, `playful`.
- Tempo 100–125; LUFS −14 to −16.
- Use `chime_magic`, `ui_confirm`, `whoosh_fast`, `impact_soft`.
- Structure: hook (0–2 s), build (2–6), benefit (6–20), CTA (20–30).
- Keep stems for the voice mix.

---

## 13. Sync workflow (frame-accurate)

1. Lock picture.
2. Export a timestamp list (SRT/EDL/CSV) of cuts, hits, UI reveals, chapter
   changes.
3. Convert to scene events:
   - cut → `whoosh_air` (soft) or `whoosh_fast` (hard)
   - impact/hit → `impact_deep`, `impact_soft`, `sub_drop`
   - UI/reveal → `ui_popup`, `chime_magic`, `riser`
   - chapter → `chime_soft`, `whoosh_air`
4. Render the scene with the same seed.
5. Import WAV; if a hit is off by a frame, adjust `at` and re-render only that
   event or use the SFX file directly.
6. Keep the recipe in the project; re-render if the picture changes.

### 13.1 SRT → events helper

```python
import re, json
from pathlib import Path

def srt_to_events(path: str, default_gain=0.5):
    text = Path(path).read_text(encoding="utf-8")
    events = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.splitlines()
        if len(lines) < 2:
            continue
        m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->", lines[1])
        if not m:
            continue
        h, mnt, s, ms = map(int, m.groups())
        at = h*3600 + mnt*60 + s + ms/1000
        events.append({"at": at, "sfx": "whoosh_air", "gain": default_gain})
    return events
```

This is a starting point; map SRT lines to SFX by content, not blindly.

---

## 14. Loudness and delivery

| Use | LUFS | True peak | Format |
| --- | ---: | ---: | --- |
| YouTube long-form | −14 (music-only) / −18 under voice | −1 dBTP | 44.1k/16-bit |
| Shorts/Reels | −14 | −1 dBTP | 44.1k/16-bit |
| Trailer | −14 | −1 dBTP | 48k/24-bit |
| Documentary | −18 to −20 | −1 dBTP | 48k/24-bit |
| Podcast | −16 to −19 | −1 dBTP | 44.1k/16-bit |
| Game | −16 to −20 | −1 dBTP | 48k/24-bit |
| Meditation | −18 to −22 | −2 dBTP | 44.1k/16-bit |

Check every file:

```bash
sonicforge analyze final.wav
```

- `lufs` within ±1 of target.
- `true_peak_dbtp` ≤ −1.
- `dc_offset` < 0.001.
- `stereo_correlation` not negative (mono compatibility).

---

## 15. Storage and GitHub

- Keep WAV masters in `samples/` or a separate `audio-assets` repo.
- Keep MP3 previews for review; they are small.
- Keep `manifest.json` with recipe, seed, analysis, license.
- For large WAV sets, use Git LFS or GitHub Releases; do not commit multi-GB
  files to a normal repo.
- `scripts/release.sh` creates a GitHub release with assets; `scripts/publish.sh`
  creates the repo and pushes using `gh` (reads `GITHUB_TOKEN` from the shell,
  never stores it).
- Version every render (`1.0.0`) and pin numpy/scipy for bit-exact CI.

### 15.1 Manifest schema

```json
{
  "version": "1.0.0",
  "sample_rate": 44100,
  "items": [
    {
      "file": "bgm/trailer.wav",
      "seed": 4001,
      "recipe": {"kind": "music", "music": {"genre": "epic_trailer"}},
      "analysis": {"lufs": -14.0, "true_peak_dbtp": -1.0},
      "license": "MIT",
      "notes": "Trailer cue, 90 s, D minor"
    }
  ]
}
```

---

## 16. Batch rendering

```bash
# 10 variations of a 15 s trap cue
for seed in 1 2 3 4 5 6 7 8 9 10; do
  sonicforge bgm --genre trap --mood aggressive --duration 15 \
    --tempo 140 --seed $seed --lufs -14 --out "trap_15_$seed.wav"
done
```

Python:

```python
from sonicforge import SonicForge
from pathlib import Path

sf = SonicForge(sr=44100)
out = Path("renders"); out.mkdir(exist_ok=True)
for seed in range(10):
    buf = sf.bgm("trap", "aggressive", 15, seed=seed, tempo=140)
    buf.save(out / f"trap_15_{seed}.wav")
```

Parallelism: use 1–2 workers on a 2-core machine; each render is CPU-bound.

---

## 17. Quality checklist

- [ ] No clipping; true peak ≤ −1 dBTP.
- [ ] LUFS within ±1 of target.
- [ ] DC offset < 0.001.
- [ ] Stereo correlation not negative.
- [ ] No clicks at start/end (fade edges).
- [ ] Music leaves room for voice (duck 6–10 dB).
- [ ] No repeated footstep/UI file; use variants.
- [ ] Ambience loops crossfade; no seam.
- [ ] Tail after last hit (0.5–1 s).
- [ ] Recipe + seed + manifest saved.
- [ ] Listen on phone, laptop, headphones, and a mono speaker.
- [ ] Check 30 s before upload; do not trust the waveform alone.

---

## 18. Common video-audio mistakes

- **Music too loud under voice.** Duck 6–10 dB; target −18 LUFS under voice.
- **Same 30 s loop for 20 min.** Render multiple beds; alternate.
- **SFX on every cut.** 6–10 hits per 30 s is enough.
- **No tail.** Reverb gets cut at the edit; leave 0.5–1 s.
- **Over-mastered.** Do not push to −8 LUFS; platforms turn it down and it
  distorts.
- **No mono check.** Phone speakers are mono; check correlation.
- **Wrong sample rate.** Render at the delivery rate; do not resample later.
- **No manifest.** Re-rendering becomes guesswork; keep seed/recipe.

---

## 19. Project template

```
video-project/
├── brief.md
├── timeline.srt
├── recipes/
│   ├── bed.json
│   ├── scene_ch1.json
│   └── hooks.json
├── renders/
│   ├── bed_3min.wav
│   ├── scene_ch1.wav
│   └── manifest.json
├── stems/
└── final/
    └── final_mix.wav
```

`recipes/bed.json`:

```json
{
  "kind": "music",
  "seed": 2001,
  "sr": 44100,
  "music": {
    "genre": "cinematic_score",
    "mood": "hopeful",
    "duration": 180,
    "tempo": 90,
    "lufs": -18
  }
}
```

Render:

```bash
sonicforge render recipes/bed.json --out renders/bed_3min.wav --json > renders/bed_meta.json
```

---

## 20. Summary

- Pick a genre/mood that matches tone, not trend.
- Render 30–60 s beds; loop/crossfade in the editor.
- Use `scene` for timed hits; keep seeds/recipes.
- Target −14 (music-only) or −18 (narration) LUFS, true peak ≤ −1 dBTP.
- Keep stems, leave tails, check mono.
- Save a manifest; re-render instead of guessing.
