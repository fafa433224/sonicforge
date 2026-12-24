---
name: sonicforge
description: Procedural, sample-free SFX and BGM engine for AI agents. Generates any sound effect, film/game score, music bed or timed scene from JSON recipes, CLI, HTTP or MCP. Deterministic, headless, CPU/RAM friendly. Use for faceless YouTube, reels, trailers, podcasts, games, films, UI sound packs and creative audio.
version: 1.0.0
license: MIT
---

# SonicForge — Agent Skill

You are working with **SonicForge**, a procedural audio engine that synthesizes
sound effects and music from scratch. It never loads a sample, never calls an AI
model and never needs the network. Every sound is math at render time.

This skill is the complete operating manual. Read the sections you need; the
quickstart below is enough to render audio in one call.

---

## 0. What you can do

- Generate **249 named sound effects** and unlimited novel sounds from text.
- Compose **25 genre engines** across **56 moods**, **22 scales**, **14 drum styles**.
- Play **40 synthesized instruments** (strings, choir, brass, piano, Rhodes,
  organs, bells, marimba, guitars, flutes, timpani, 808s, full drum kit).
- Render a **timed scene**: music bed + SFX + ducking for video, podcasts, games.
- Export **WAV 16/24/32-bit, FLAC, OGG, MP3, Opus**.
- Measure **LUFS, true peak, spectral centroid, stereo width** on every render.
- Use it from **CLI, Python, Node, Go, Rust, Bash, HTTP or MCP**.

Everything is **seeded**: the same seed + same recipe produces bit-identical
audio. This is what makes agent workflows reproducible.

---

## 1. Install and verify

```bash
pip install -e ".[dev]"        # from the repo root
sonicforge version
sonicforge capabilities | head
```

Requirements: Python 3.10+, numpy, scipy. Optional `ffmpeg` for MP3/FLAC/OGG.
CPU: 2 cores and 4 GB RAM are enough. 30 s of stereo 44.1 kHz renders in ~9 s.

---

## 2. 60-second quickstart

### CLI

```bash
# Named SFX
sonicforge sfx impact --duration 1.2 --seed 42 --out hit.wav

# Free-text SFX
sonicforge sfx --desc "deep wet stone impact with glassy debris" --out hit2.wav

# Music
sonicforge bgm --genre epic_trailer --mood heroic --duration 30 --out trailer.wav

# Stems + loudness target
sonicforge bgm --genre trap --duration 20 --stems stems/ --lufs -14 --out trap.wav

# Scene
sonicforge scene --duration 20 \
  --events '[{"at":2,"sfx":"whoosh","gain":0.8},{"at":5,"desc":"deep boom"}]' \
  --music '{"genre":"horror","mood":"eerie"}' --duck 0.4 --out scene.wav

# Measure
sonicforge analyze trailer.wav
```

### Python

```python
from sonicforge import SonicForge

sf = SonicForge()
sf.sfx("impact", duration=1.2, seed=42).save("hit.wav")
sf.bgm("epic_trailer", "heroic", 30, seed=7).save("trailer.wav")
sf.scene(20.0, [{"at": 2.0, "sfx": "whoosh", "gain": 0.8},
                {"at": 5.0, "desc": "deep boom"}],
         music={"genre": "horror", "mood": "eerie"}, duck_amount=0.4).save("scene.wav")
```

### HTTP

```bash
sonicforge serve --port 8080
curl -s -X POST 'http://127.0.0.1:8080/v1/sfx?meta=1' \
  -H 'Content-Type: application/json' \
  -d '{"name":"impact","duration":1.0,"seed":42}'
```

### MCP

```bash
sonicforge mcp
```

Tools: `sonicforge_sfx`, `sonicforge_bgm`, `sonicforge_scene`,
`sonicforge_render`, `sonicforge_analyze`, `sonicforge_capabilities`.

---

## 3. Mental model

### 3.1 Recipes are the universal interface

```json
{
  "kind": "music",
  "seed": 11,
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

Three kinds:

| kind | Purpose | Key fields |
| --- | --- | --- |
| `sfx` | one sound | `sfx.name` or `sfx.description`, `duration`, `intensity`, `params` |
| `music` | a cue | `genre`, `mood`, `duration`, `tempo`, `key`, `scale`, `structure`, `instruments` |
| `scene` | video/podcast/game | `duration`, `events[]`, `music`, `duck`, `lufs` |

The same recipe works in CLI, SDK, HTTP, MCP and `render_recipe()`.

### 3.2 No templates — a vocabulary + generative grammar

There are **no fixed song templates**. A genre is a palette: tempo range, scale
tendency, drum language, instrument roles, mix targets and an energy arc. The
composer generates a new progression, melody, bass line, drum performance and
arrangement for every seed. Change the seed and you get a different cue in the
same genre.

SFX work the same way: 249 named parameter sets + a free-text grammar. The
grammar maps words like *deep*, *wet*, *metallic*, *distant*, *glassy* to
continuous parameters and generator families. Unknown words are ignored.

### 3.3 Determinism

- `seed` controls every random draw.
- Same seed + same recipe = **bit-identical** output.
- Use `seed=0,1,2...` to generate variations of the same brief.
- For A/B tests, change one field at a time; keep the seed fixed.

### 3.4 Scenes are timelines

A scene renders a music bed and places SFX at absolute times:

```json
{
  "kind": "scene",
  "seed": 3,
  "scene": {
    "duration": 20,
    "music": {"genre": "horror", "mood": "eerie", "duration": 20},
    "events": [
      {"at": 2.0, "sfx": "whoosh", "gain": 0.8},
      {"at": 5.0, "desc": "deep boom", "gain": 0.6},
      {"at": 12.0, "sfx": "ui_notification", "gain": 0.5}
    ],
    "duck": 0.4
  }
}
```

`duck` (0–1) ducks the music under the SFX; 0.3–0.6 is typical for narration.

---

## 4. SFX capability map

### 4.1 Full named catalog (249)

**Impacts & booms (29):** `impact`, `impact_deep`, `impact_soft`, `impact_hard`,
`boom`, `deep_boom`, `body_hit`, `punch`, `punch_hit`, `kick_body`, `kick_hit`,
`metal_impact`, `metal_hit`, `metal_clang`, `wood_impact`, `wood_hit`,
`glass_impact`, `glass_hit`, `stone_impact`, `stone_hit`, `concrete_impact`,
`dirt_impact`, `flesh_impact`, `water_impact`, `ice_impact`, `ceramic_impact`,
`rubber_impact`, `bone_impact`, `paper_impact`.

**Whooshes (11):** `whoosh`, `whoosh_air`, `whoosh_blade`, `whoosh_fabric`,
`whoosh_fast`, `whoosh_reverse`, `whoosh_slow`, `whoosh_vehicle`, `swish`,
`sword_swing`, `bow_release`.

**Risers & transitions (8):** `riser`, `riser_air`, `riser_tone`, `riser_impact`,
`down_riser`, `reverse_riser`, `reverse_cymbal`, `transition_hit`.

**Explosions (6):** `explosion`, `explosion_big`, `explosion_small`,
`explosion_distant`, `blast`, `dynamite`.

**Footsteps (15):** `footstep`, `footsteps`, `footstep_carpet`, `footstep_concrete`,
`footstep_grass`, `footstep_gravel`, `footstep_leaves`, `footstep_metal`,
`footstep_mud`, `footstep_sand`, `footstep_snow`, `footstep_tile`,
`footstep_water`, `footstep_wet`, `footstep_wood`.

**UI & chimes (20):** `ui_click`, `ui_tap`, `ui_beep`, `ui_confirm`, `ui_error`,
`ui_notification`, `ui_popup`, `ui_toggle`, `ui_keyboard`, `ui_power_up`,
`ui_power_down`, `ui_heartbeat`, `ui_alarm`, `ui_coin`, `chime`, `chime_soft`,
`chime_magic`, `bell`, `ding`, `sonar`.

**Weapons (12):** `gunshot`, `gunshot_pistol`, `gunshot_rifle`, `gunshot_shotgun`,
`gunshot_distant`, `gunshot_suppressed`, `sword_swing`, `sword_clash`,
`sword_draw`, `arrow_hit`, `knife_stab`, `reload`, `shield_block`.

**Energy & sci-fi (12):** `laser`, `laser_small`, `laser_plasma`, `plasma_bolt`,
`teleport`, `warp`, `magic_cast`, `spell`, `force_field`, `shield_up`,
`lightning`, `electric_bolt`.

**Vehicles (10):** `car_pass`, `engine_loop`, `jet_flyby`, `spaceship_hum`,
`motorcycle`, `train_pass`, `helicopter`, `tire_screech`, `bicycle`, `hover`.

**Creatures (24):** `creature_roar`, `creature_monster`, `creature_dinosaur`,
`creature_growl`, `creature_bird_chirp`, `creature_insect`, `creature_dog_bark`,
`creature_cat_meow`, `creature_wolf_howl`, `creature_snake_hiss`,
`creature_screech`, `creature_zombie`, `creature_bubble`, `creature_owl`,
`creature_whale`, `creature_bee`, `creature_mosquito`, `creature_frog`,
`creature_pig`, `creature_horse_neigh`, `creature_cow_moo`, `creature_sheep_baa`,
`creature_chicken_cluck`, `creature_rooster`.

**Ambiences (30):** `ambience_wind`, `ambience_rain`, `ambience_rain_light`,
`ambience_rain_tent`, `ambience_fire`, `ambience_fireplace`, `ambience_campfire`,
`ambience_forest`, `ambience_jungle`, `ambience_crowd`, `ambience_party`,
`ambience_ocean`, `ambience_waves`, `ambience_beach`, `ambience_cave`,
`ambience_city`, `ambience_traffic`, `ambience_space`, `ambience_machine_room`,
`ambience_factory`, `ambience_waterfall`, `ambience_river`, `ambience_stream`,
`ambience_swamp`, `ambience_haunted`, `ambience_battle`, `ambience_room_tone`,
`ambience_office`, `ambience_storm`, `ambience_desert_wind`.

**Textures (18):** `texture_gravel`, `texture_snow_crunch`, `texture_grass`,
`texture_water_splash`, `texture_glass_shatter`, `texture_paper`,
`texture_fabric`, `texture_metal_scrape`, `texture_wood_break`,
`texture_rock_slide`, `texture_sand`, `texture_mud`, `texture_ice_crack`,
`texture_bone_break`, `texture_sizzle`, `texture_sparks`, `texture_steam`,
`texture_magic_shimmer`.

**Stingers (9):** `braam`, `sting`, `logo_chime`, `sub_drop`, `orchestral_hit`,
`trailer_hit`, `tape_stop`, `glitch`, `tension_drone`.

**Foley (33):** `foley_door_open`, `foley_door_close`, `foley_lock`, `foley_knock`,
`foley_drawer`, `foley_window_break`, `foley_paper`, `foley_keys`, `foley_coin`,
`foley_glass_clink`, `foley_camera`, `foley_water_pour`, `foley_chain`,
`foley_switch`, `foley_zipper`, `foley_balloon_pop`, `foley_whistle`,
`foley_heartbeat`, `foley_breath`, `foley_clock_tick`, `foley_phone_vibrate`,
`foley_match_light`, `foley_candle_blow`, `foley_steam_hiss`, `foley_hydraulic`,
`foley_elevator`, `foley_gate`, `foley_safe`, `foley_confetti`,
`foley_applause`, `foley_laugh`, `foley_cough`, `foley_hiccup`.

**Drums & 808 (12):** `kick_drum`, `snare_drum`, `hat_closed`, `hat_open`,
`clap_drum`, `tom_drum`, `cymbal_drum`, `shaker_drum`, `sub808`, `808`,
`808_long`, `808_slide`.

### 4.2 Free-text grammar

Use `--desc` or `sfx.description`. The grammar recognises **209 category words**,
**24 material words** and **56 modifiers**. Unknown words are ignored, so you can
write naturally.

Category words (aliases included): `impact`, `hit`, `collision`, `thud`, `punch`,
`smash`, `crash`, `boom`, `slam`, `bump`, `knock`, `whoosh`, `swoosh`, `swish`,
`pass`, `gust`, `riser`, `rise`, `build`, `buildup`, `reverse`, `sweep_up`,
`sweep_down`, `explosion`, `explode`, `blast`, `dynamite`, `detonate`, `footstep`,
`step`, `walk`, `run`, `ui`, `click`, `beep`, `notification`, `alert`, `confirm`,
`error`, `toggle`, `button`, `pop_up`, `chime`, `bell`, `ding`, `jingle`, `ident`,
`sonar`, `gun`, `gunshot`, `shot`, `rifle`, `pistol`, `shotgun`, `sword`, `blade`,
`slash`, `clash`, `arrow`, `bow`, `stab`, `shield`, `reload`, `laser`, `plasma`,
`teleport`, `warp`, `magic`, `spell`, `forcefield`, `force_field`, `shield_up`,
`lightning`, `electric`, `car`, `engine`, `jet`, `spaceship`, `motorcycle`,
`train`, `helicopter`, `screech`, `bicycle`, `hover`, `vehicle`, `roar`,
`monster`, `dinosaur`, `growl`, `bird`, `chirp`, `insect`, `cricket`, `dog`,
`bark`, `cat`, `meow`, `wolf`, `howl`, `snake`, `hiss`, `screech_creature`,
`zombie`, `owl`, `whale`, `bee`, `mosquito`, `frog`, `pig`, `horse`, `cow`,
`sheep`, `chicken`, `rooster`, `wind`, `rain`, `fire`, `forest`, `jungle`,
`crowd`, `ocean`, `waves`, `beach`, `cave`, `city`, `traffic`, `space`,
`machine`, `factory`, `waterfall`, `river`, `stream`, `swamp`, `haunted`,
`battle`, `roomtone`, `office`, `storm`, `desert`, `gravel`, `rocks`, `snow`,
`crunch`, `grass`, `leaves`, `splash`, `water`, `shatter`, `glass`, `paper`,
`page`, `fabric`, `cloth`, `scrape`, `wood_break`, `landslide`, `sand`, `mud`,
`ice`, `bone`, `sizzle`, `embers`, `sparks`, `steam`, `mist`, `shimmer`,
`sparkle`, `braam`, `sting`, `logo`, `drop`, `trailer`, `trailer_hit`,
`orchestral`, `tape_stop`, `glitch`, `tension`, `transition`, `door`, `lock`,
`keys`, `coin`, `camera`, `pour`, `chain`, `switch`, `zipper`, `balloon`,
`whistle`, `heartbeat`, `breath`, `clock`, `vibrate`, `match`, `candle`,
`hydraulic`, `elevator`, `gate`, `safe`, `confetti`, `applause`, `laugh`,
`cough`, `hiccup`.

Materials: `metal`, `metallic`, `steel`, `iron`, `glass`, `glassy`, `crystal`,
`wood`, `wooden`, `stone`, `rock`, `concrete`, `dirt`, `earth`, `soil`, `flesh`,
`rubber`, `ceramic`, `paper`, `bone`, `water`, `snow`, `sand`, `ice`.

Modifiers: `deep`, `low`, `high`, `huge`, `big`, `large`, `massive`, `small`,
`tiny`, `little`, `bright`, `brilliant`, `dark`, `muted`, `soft`, `gentle`,
`hard`, `heavy`, `powerful`, `fast`, `quick`, `slow`, `long`, `short`,
`sustained`, `distant`, `far`, `close`, `dry`, `wet`, `wetness`, `crunchy`,
`dirty`, `clean`, `smooth`, `epic`, `cinematic`, `trailer`, `scary`, `eerie`,
`horror`, `funny`, `playful`, `cartoon`, `robotic`, `digital`, `organic`,
`natural`, `mysterious`, `dramatic`, `aggressive`, `reversed`, `reverse`,
`loop`.

Examples:

```bash
sonicforge sfx --desc "deep wet stone impact with glassy debris" --out a.wav
sonicforge sfx --desc "fast air whoosh" --out b.wav
sonicforge sfx --desc "distant cinematic boom" --out c.wav
sonicforge sfx --desc "crunchy gravel footstep" --out d.wav
sonicforge sfx --desc "eerie magic shimmer" --out e.wav
```

### 4.3 SFX parameters you can pass

Every generator accepts `**overrides`, so you can pass extra parameters. The
most useful:

| Parameter | Applies to | Effect |
| --- | --- | --- |
| `material` | impacts | stone, metal, glass, wood, dirt, flesh, water, ice, ceramic, rubber, bone, paper |
| `size` | impacts/explosions | 0.2–4; bigger = lower/longer |
| `pitch` | impacts | multiply fundamental |
| `brightness` | impacts/whooshes | 0–1 spectral tilt |
| `decay` | impacts/whooshes | decay multiplier |
| `debris` | impacts | 0–2 particle density |
| `reverb_mix` | impacts/explosions | 0–1 wet send |
| `f_start`, `f_end` | whooshes/risers | sweep endpoints in Hz |
| `q` | whooshes | band-pass resonance |
| `ring` | whooshes | metallic tail amount |
| `pan_from`, `pan_to` | whooshes | stereo sweep |
| `reverse` | whooshes/risers | reverse the energy arc |
| `impact_at_end` | risers | append an impact at the end |
| `surface` | footsteps | gravel, concrete, wood, snow, grass, sand, wet, water, metal, leaves, mud, carpet, tile |
| `weight` | footsteps | 0.5–2 |
| `heel` | footsteps | include the second transient |
| `notes` | ui_tone | list of Hz |
| `spacing` | ui_tone/chime | seconds between notes |
| `decay` | ui_tone/chime | note decay |
| `size`, `distance` | gunshots/explosions | 0.5–2.5 and 0–0.9 |
| `tail` | gunshots/explosions | reverb tail amount |
| `mechanical` | gunshots | action clicks |
| `kind` | vehicles/creatures/energy | selects the variant |
| `intensity` | all | 0.05–2.0 overall level |

You can also compose compounds:

```python
from sonicforge.sfx import layer_sfx
layer_sfx([
    {"name": "whoosh", "at": 0.0, "gain": 0.7, "params": {"dur": 0.4}},
    {"name": "impact_deep", "at": 0.35, "gain": 1.0},
    {"name": "texture_sparks", "at": 0.4, "gain": 0.25},
], seed=9)
```

### 4.4 SFX output quality rules

- One-shots peak around −0.5 to −2 dBTP by default; do not normalize per-file to
  the same loudness if you want natural transients.
- Ambiences are normalized to 0.75 peak and fade in/out; for a seamless loop,
  crossfade 50–150 ms at export time or render with a longer bed and trim.
- For UI packs, keep relative loudness: clicks quieter than confirmations;
  errors lower and shorter.
- For game footsteps, render 4–8 variations per surface and randomize playback
  in the engine; do not repeat one file.
- For impacts, layer a sub thump, a mid modal body and a debris layer rather
  than using one sine sweep.

---

## 5. BGM capability map

### 5.1 Genres (25)

| Genre | Tempo range | Default scale | Drums | Character |
| --- | --- | --- | --- | --- |
| `cinematic_score` | 80–100 | minor | cinematic | strings, choir, piano, taiko, flute |
| `epic_trailer` | 95–112 | minor | cinematic | braams, choir, brass, big drums |
| `hip_hop` | 85–96 | minor | boom_bap | Rhodes keys, sub, guitar, swing |
| `trap` | 135–150 | minor | trap | 808 slides, hat rolls, glass keys |
| `phonk` | 140–160 | minor | phonk | cowbell, distorted 808, haze |
| `lofi_hiphop` | 68–80 | dorian | lofi | dusty keys, soft drums, guitar |
| `synthwave` | 98–115 | minor | pop | saw pads, lead, arp, gated drums |
| `house` | 120–128 | minor | house | organ, pluck, four-on-floor |
| `techno` | 128–140 | minor | techno | rumble, hats, minimal arp |
| `drum_and_bass` | 170–178 | minor | dnb | reese bass, breaks, sub |
| `ambient` | 58–76 | lydian | none | drones, choir, bells, swells |
| `horror` | 58–74 | phrygian | none | clusters, sub, whispers |
| `jazz` | 100–140 | dorian | jazz | swing, walking bass, keys, flute |
| `rnb` | 68–84 | dorian | pop | smooth keys, syncopated bass |
| `corporate_uplift` | 100–120 | major | pop | piano, strings, plucks |
| `afrobeats` | 98–112 | major | afro | marimba, syncopated log drum |
| `rock` | 115–140 | minor | rock | saw bass, lead, guitars |
| `folk` | 78–100 | major | pop | guitar, harp, flute |
| `drill` | 138–146 | minor | trap | sliding 808, dark bell |
| `classical` | 70–100 | major | none | strings, choir, piano, harp |
| `meditation` | 48–68 | lydian | none | slow pads, flute, bells |
| `cyberpunk` | 98–122 | phrygian | techno | square lead, arp, tunnel verb |
| `western` | 78–100 | dorian | rock | guitar, flute, room verb |
| `fantasy` | 78–100 | lydian | cinematic | harp, flute, choir, bells |
| `vlog` | 100–120 | major | pop | piano, plucks, upbeat |

### 5.2 Moods (56)

`epic`, `heroic`, `dark`, `tense`, `suspense`, `sad`, `melancholic`, `hopeful`,
`uplifting`, `inspirational`, `chill`, `relaxed`, `happy`, `joyful`,
`aggressive`, `angry`, `mysterious`, `romantic`, `dreamy`, `futuristic`,
`retro`, `horror`, `scary`, `eerie`, `haunting`, `action`, `emotional`,
`dramatic`, `somber`, `triumphant`, `peaceful`, `calm`, `nostalgic`,
`powerful`, `majestic`, `wonder`, `playful`, `funny`, `corporate`,
`optimistic`, `cinematic`, `lonely`, `bittersweet`, `ethereal`, `groovy`,
`smooth`, `soulful`, `funky`, `energetic`, `hypnotic`, `driving`, `anthemic`,
`intimate`, `warm`, `cold`, `determined`.

Moods blend **energy**, **brightness**, **density**, **tempo**, **scale** and
**reverb** into the genre. A mood never overrides a field you pass explicitly.

### 5.3 Scales (22)

`major`, `minor`, `harmonic_minor`, `melodic_minor`, `dorian`, `phrygian`,
`lydian`, `mixolydian`, `aeolian`, `locrian`, `pentatonic_major`,
`pentatonic_minor`, `blues`, `whole_tone`, `diminished`, `phrygian_dominant`,
`hungarian_minor`, `hirajoshi`, `in_scale`, `yo`, `major_pentatonic`,
`minor_pentatonic`.

### 5.4 Drum styles (14)

`boom_bap`, `trap`, `phonk`, `lofi`, `house`, `techno`, `dnb`, `cinematic`,
`pop`, `rock`, `afro`, `jazz`, `reggae`, `half_time`.

### 5.5 Instruments (40)

Pitched: `sub_bass`, `saw_bass`, `reese_bass`, `pluck_bass`, `fm_bass`,
`saw_pad`, `string_pad`, `choir`, `brass`, `lead_saw`, `lead_square`,
`pluck`, `marimba`, `piano`, `fm_ep`, `rhodes`, `glass_keys`, `organ`,
`flute`, `violin`, `guitar`, `harp`, `timpani`, `bell`.

Drums: `kick`, `snare`, `rim`, `hat`, `openhat`, `clap`, `tom_low`, `tom_high`,
`cymbal`, `crash`, `ride`, `shaker`, `cowbell`, `ghost`, `808`, `sub808`.

### 5.6 Music controls

```json
{
  "kind": "music",
  "seed": 11,
  "sr": 48000,
  "music": {
    "genre": "epic_trailer",
    "mood": "heroic",
    "duration": 30,
    "tempo": 100,
    "key": "D",
    "scale": "minor",
    "energy": 0.9,
    "density": 0.6,
    "brightness": 0.75,
    "structure": [0.4, 0.6, 1.0, 0.35, 1.0, 0.4],
    "instruments": [
      {"name": "strings", "instrument": "string_pad", "role": "pad",
       "gain_db": -5, "pan": 0.0, "reverb": 0.4}
    ]
  }
}
```

| Field | Meaning |
| --- | --- |
| `duration` | seconds; renderer trims/pads exactly |
| `tempo` | BPM; omit to sample the genre range |
| `key` | `D`, `F#`, `Bb`, `Dm` (minor suffix accepted) |
| `scale` | one of the 22 scales |
| `energy` | 0.05–1.2; affects drum density and arrangement |
| `density` | 0.05–1.1; note density |
| `brightness` | 0–1; spectral tilt |
| `structure` | 6 numbers: intro/build/main/break/main-2/outro energy |
| `instruments` | override the genre palette (role: pad/bass/drums/arp/lead/keys/texture/hit) |
| `stems` | CLI `--stems DIR` / SDK `stems_dir` |

### 5.7 Music output rules

- Default targets: cinematic −16 LUFS, hip-hop/trap/synthwave −14 LUFS,
  ambient/horror −18 LUFS. Override with `--lufs` or `music.lufs` in a recipe
  (CLI `--lufs` post-normalizes).
- True peak is limited to −1 dBTP by default. For podcast/YouTube, −16 LUFS and
  −1 dBTP is a safe delivery pair; for trailers, −14 LUFS is common.
- Stems are post-gain/pan/sends, pre-master. They are useful for dialogue
  ducking, licensing and remixes.
- The score is arranged to fill the requested duration; short cues (<8 s) will
  have a compressed arc. For 6–15 s spots, use `vlog`, `corporate_uplift`,
  `cinematic_score` or `trap` rather than long-form genres.

---

## 6. Video and scene playbook

### 6.1 Faceless YouTube (top-10s, docs, explainers)

Target: 8–25 min, narration-led, music under voice.

1. Pick `corporate_uplift`, `vlog`, `cinematic_score` or `ambient` depending on
   tone; 70–110 BPM; major/lydian for hopeful, dorian for reflective.
2. Render a 60–90 s bed at 44.1 kHz with `--lufs -18` (narration will dominate).
3. Loop/crossfade in the editor; do not normalize music to −14 if voice is
   present. Duck 4–8 dB under narration.
4. Add section transitions: `whoosh_air` (soft), `riser` (build), `sub_drop`
   (reveal), `impact_soft` (chapter).
5. Use `scene` if you want the engine to place hits: render a 2–5 min scene with
   events at chapter boundaries, then trim to picture.

### 6.2 Reels / Shorts (15–60 s)

- Use `trap`, `phonk`, `synthwave`, `house`, `afrobeats` or `hip_hop`.
- 20–45 s is ideal; render 60 s and trim.
- Start with a hook: `braam`/`impact` at 0, `riser` into the first drop at 2–4 s.
- Keep music at −14 to −16 LUFS; true peak ≤ −1 dBTP.
- Add 3–6 SFX hits on cuts; do not fill every second.

### 6.3 Trailers / teasers

- `epic_trailer` at 95–112 BPM, `heroic`/`dark`/`dramatic`.
- Structure: braam at 0, build 6–8 s, main drop, break, final hit.
- Layer `impact_deep`, `braam`, `sub_drop`, `whoosh_blade`, `riser_impact`.
- Master at −14 LUFS, −1 dBTP; leave 0.5 s tail.

### 6.4 Podcasts / narration

- `ambient`, `lofi_hiphop`, `jazz`, `cinematic_score`; −18 to −20 LUFS.
- Use `scene` with `duck` 0.5–0.7; music bed 20–30 s looped.
- Add UI/stinger hits sparingly: `ui_confirm`, `chime_soft`, `whoosh_air`.

### 6.5 Games

- Render SFX packs by family: footsteps per surface (4–8 variants), weapons,
  UI, impacts, ambiences.
- Use `--seed 0..N` for variations; do not randomize at runtime unless needed.
- Ambience beds should be loopable; render 10–30 s and crossfade 100 ms.
- Music: `cyberpunk`, `horror`, `fantasy`, `synthwave`, `rock`, `ambient`.
- Keep stems for interactive layers (drums, pads, lead) and duck by gameplay.

### 6.6 Films / documentaries

- `cinematic_score`, `classical`, `ambient`, `horror`, `fantasy`.
- Render 2–5 min cues; use `--stems` for the mix.
- Use `scene` to spot hits to picture; export 48 kHz/24-bit WAV.
- Keep music −18 to −20 LUFS under dialogue; −14 for montage/trailer.

### 6.7 Scene recipe patterns

```json
{"kind":"scene","scene":{"duration":30,"music":{"genre":"horror","mood":"eerie"},
 "events":[
  {"at":0.0,"sfx":"sting","gain":0.5},
  {"at":4.5,"sfx":"whoosh_air","gain":0.5},
  {"at":9.0,"desc":"distant door slam","gain":0.6},
  {"at":15.0,"sfx":"sub_drop","gain":0.5},
  {"at":22.0,"sfx":"creature_roar","gain":0.7}
 ],"duck":0.4}}
```

```json
{"kind":"scene","scene":{"duration":20,"music":{"genre":"vlog","mood":"happy"},
 "events":[
  {"at":0.0,"sfx":"ui_popup","gain":0.5},
  {"at":3.0,"sfx":"whoosh_fast","gain":0.5},
  {"at":7.0,"sfx":"chime_magic","gain":0.5},
  {"at":12.0,"sfx":"impact_soft","gain":0.5}
 ],"duck":0.3}}
```

---

## 7. Agent integration

### 7.1 CLI reference

```text
sonicforge sfx [NAME] [--desc TEXT] [--duration S] [--intensity 0.05-2]
                [--seed N] [--params JSON] [--out FILE] [--format wav|flac|ogg|mp3|opus]
                [--bitrate 192k] [--bits 16|24|32] [--sr 48000] [--json] [--quiet]

sonicforge bgm --genre G --mood M --duration S [--tempo BPM] [--key K] [--scale S]
              [--energy 0-1.2] [--density 0-1.1] [--brightness 0-1]
              [--structure 6 numbers] [--lufs X] [--stems DIR] [--out FILE]
              [--format ...] [--bitrate ...] [--bits ...] [--sr ...] [--json] [--quiet]

sonicforge scene --duration S [--events JSON] [--recipe FILE] [--music JSON|none]
                [--music-genre G] [--music-mood M] [--duck 0-1] [--lufs X]
                [--out FILE] [--format ...] [--sr ...] [--json] [--quiet]

sonicforge render RECIPE [--out FILE] [--stems DIR] [--format ...] [--json]
sonicforge analyze FILE [--json]
sonicforge capabilities [--out FILE]
sonicforge catalog [--tag TAG] [--json]
sonicforge serve [--host H] [--port P]
sonicforge mcp
sonicforge version
```

### 7.2 Python SDK

```python
from sonicforge import SonicForge, AudioBuffer, compose, render_score, analyze

sf = SonicForge(sr=48000, default_seed=0)

buf = sf.sfx(name="impact", duration=1.2, seed=42)        # AudioBuffer
buf.save("hit.wav", fmt="mp3", bitrate="192k")
print(buf.duration, buf.analyze())

cue = sf.bgm("epic_trailer", "heroic", 30, seed=7, stems_dir="stems/")
print(cue.meta["score"]["title"], cue.meta["score"]["tracks"])

scene = sf.scene(20.0, [{"at":2,"sfx":"whoosh"}], music={"genre":"horror","mood":"eerie"})
print(scene.analyze())

recipe = {"kind":"sfx","seed":1,"sfx":{"description":"deep stone impact"}}
buf = sf.recipe(recipe)
buf.save("hit.wav")
```

`AudioBuffer` exposes `.data` (numpy stereo), `.sr`, `.duration`, `.meta`,
`.save()`, `.analyze()`, `.wav_bytes()`, `len()`, `np.array(buf)`.

### 7.3 HTTP API

```text
GET  /health
GET  /v1/capabilities
GET  /v1/catalog
GET  /v1/genres
POST /v1/sfx       {"name":..., "description":..., "duration":..., "seed":..., "params":...}
POST /v1/bgm       {"genre":..., "mood":..., "duration":..., "tempo":..., ...}
POST /v1/scene     {"duration":..., "events":[...], "music":..., "duck":...}
POST /v1/render    any full recipe
```

- Default response: WAV audio (`audio/wav`).
- Add `?meta=1` for JSON metadata (analysis, score, warnings).
- Add `?format=mp3|flac|ogg` for compressed audio.
- CORS is enabled; body limit 8 MB; max duration 3600 s.
- Errors are JSON `{"error": "..."}` with HTTP 400.

### 7.4 MCP server

Run `sonicforge mcp`. Tools:

| Tool | Arguments | Returns |
| --- | --- | --- |
| `sonicforge_sfx` | `name`, `description`, `duration`, `intensity`, `seed`, `params`, `save_path` | path + analysis |
| `sonicforge_bgm` | `genre`, `mood`, `duration`, `seed`, `tempo`, `key`, `scale`, `energy`, `density`, `brightness`, `structure`, `stems`, `stem_dir`, `save_path` | path + score summary |
| `sonicforge_scene` | `duration`, `events`, `music`, `duck`, `seed`, `save_path` | path + analysis |
| `sonicforge_render` | `recipe`, `save_path` | path + analysis |
| `sonicforge_analyze` | `path` | analysis |
| `sonicforge_capabilities` | — | genres, moods, SFX, schema |

Audio is written to `save_path` or the current working directory. The tool
returns JSON; it does not return base64 audio (keeps tool messages small).

### 7.5 Determinism and caching

- Keep `seed` stable per asset in your project.
- Cache by `(recipe, seed, sr, version)`; same inputs are safe to cache.
- If you change one parameter, keep the seed to isolate the change.
- Do not use wall-clock randomness; the engine has none.

### 7.6 Error handling

| Error | Cause | Fix |
| --- | --- | --- |
| `unknown SFX 'x'` | misspelled name | `sonicforge catalog`; use `--desc` |
| `recipe.kind must be...` | bad recipe | use `sfx`, `music`, or `scene` |
| `scene event needs 'sfx' or 'desc'` | missing field | add one |
| `unknown instrument` | bad palette | `capabilities.instruments` |
| ffmpeg missing | compressed export | install ffmpeg or use WAV |
| `ValueError: operands...` | internal bug | update; report with recipe + seed |

### 7.7 Quality checklist before delivery

1. `sonicforge analyze file.wav` → LUFS and true peak.
2. Music: target −14 to −18 LUFS depending on use; true peak ≤ −1 dBTP.
3. SFX: peak −0.5 to −6 dBTP; do not clip.
4. Check stereo correlation (mono compatibility) and DC offset (<0.001).
5. Listen at low volume for mud, harshness, clicks.
6. For dialogue, duck 4–8 dB and leave 200 ms pre-roll.
7. Export 48 kHz/24-bit for film, 44.1 kHz/16-bit for web, MP3 192k for review.

### 7.8 Performance tips

- 44.1 kHz is enough for web/YouTube; 48 kHz for film.
- 16-bit WAV is enough for review; 24-bit for masters.
- Render long cues once, then trim; do not render per scene.
- For batches, keep the same process and reuse imports; the IR cache is warm.
- 30 s stereo 44.1 kHz ≈ 9 s on 2 CPU; 18 s ≈ 5 s.
- Avoid rendering 1-hour cues in a single request; split by chapters.

---

## 8. Quality playbook (non-robotic)

### 8.1 Humanization is built in

- Timing jitter: 3–10 ms depending on role; less on pads, more on leads.
- Swing: genre-defined (jazz 0.22, boom-bap 0.10–0.12, lo-fi 0.14–0.15).
- Velocity jitter: 4–8%; accents on strong beats; ghost notes.
- Micro-tuning: detuned unison (±3–11 cents), slow vibrato, per-note phase.
- Humanized drums: fills every 4 bars, rolls, varying velocities.
- No quantized repeated MIDI: every note is rendered with a different seed.

### 8.2 Mixing

- High-pass every track except sub/bass at 22–28 Hz.
- Keep bass mono; check stereo correlation > 0 on low end.
- Use sends, not inserts, for reverb/delay so dry transients survive.
- Sidechain pads/bass to the kick in electronic genres (0.2–0.5).
- Bus compression: −18 dB threshold, 2.5:1, 6 dB knee, 10 ms attack, 180 ms release.
- Air shelf: +0.5 to +2 dB at 8–12 kHz, only if the mix is dull.
- Master: normalize to target LUFS, limit to −1 dBTP, then true-peak safety.

### 8.3 Common mistakes

- **Over-normalizing one-shots.** Keep transients; do not make every SFX −14 LUFS.
- **Too much sub.** High-pass non-bass tracks; reduce sub bass gain in cinematic mixes.
- **Dense high end.** De-ess/limit 2–5 kHz on hats; do not stack many bright arps.
- **No arrangement.** A static loop for 3 minutes is boring; use the 6-part arc.
- **Wrong loudness.** Do not master music to −8 LUFS; it will distort on YouTube.
- **No tail.** Leave 0.5–1 s after the last hit for reverb.
- **Repeating one footstep file.** Render variants and randomize in-engine.

### 8.4 Mastering targets

| Use | LUFS | True peak | Format |
| --- | ---: | ---: | --- |
| YouTube / web | −14 | −1 dBTP | 44.1k/16-bit |
| Podcast / narration | −16 to −19 | −1 dBTP | 44.1k/16-bit |
| Film / trailer | −14 to −18 | −1 dBTP | 48k/24-bit |
| Game | −16 to −20 | −1 dBTP | 48k/24-bit |
| Meditation / ambient | −18 to −20 | −2 dBTP | 44.1k/16-bit |

---

## 9. Extending

### Add a named SFX

```python
# sonicforge/sfx/library.py
def my_impact(sr=SR_DEFAULT, seed=0, dur=0.8, *, size=1.0, **_):
    y = impact(sr, seed, dur, material="stone", size=size)
    return y

_sfx("my_impact", my_impact, ["impact", "custom"], size=1.2)
```

### Add an instrument

```python
# sonicforge/music/instruments.py
def my_lead(freq, dur, sr=SR_DEFAULT, vel=0.7, seed=0, **_):
    y = saw(freq, samples(dur, sr), sr, 0.1)
    y = lowpass(y, sr, 3000, 1.0)
    return normalize(y * adsr(samples(dur, sr), sr, 0.01, 0.1, 0.7, 0.2), 0.7) * vel

INSTRUMENTS["my_lead"] = my_lead
```

### Add a genre

```python
# sonicforge/music/genres.py
GENRES["my_genre"] = {
    "tempo": (90, 110), "scale": "dorian", "swing": 0.08,
    "drums": "boom_bap", "bass": "root_fifth", "sevenths": True,
    "energy": 0.6, "density": 0.5, "brightness": 0.6,
    "reverb": "room", "lufs": -14.0, "sidechain": 0.1,
    "melody_register": (60, 86),
    "instruments": [
        _inst("keys", "fm_ep", "keys", -7, 0, 0.3),
        _inst("bass", "sub_bass", "bass", -6, 0, 0.1),
        _inst("drums", "kick", "drums", -5, 0, 0.15),
    ],
    "master": _master(-14, "room", 0.1, -20, 2.0, 0.5),
    "arc": (0.4, 0.6, 1.0, 0.45, 1.0, 0.35),
}
```

### Add a recipe field

1. Extend `SCHEMA` in `sonicforge/render/schema.py`.
2. Validate it in `validate_recipe`.
3. Use it in `render_recipe` / `render_score`.
4. Add a test in `tests/`.

---

## 10. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: sonicforge` | not installed / wrong cwd | `pip install -e .`, run from repo root |
| `unknown SFX` | misspelling | `sonicforge catalog`, use `--desc` |
| `ffmpeg not found` | no compressed export | `apt install ffmpeg` or use WAV |
| `operands could not be broadcast` | internal shape bug | update to 1.0.0; report recipe + seed |
| `ValueError: operands...` in a custom generator | mono/stereo mix | use `as_stereo`/`place` |
| Music too quiet | low LUFS target | `--lufs -14`, check `analyze` |
| Music clips | true peak > 0 | master chain should cap; update; report |
| Ambience not looping | no crossfade | render longer, crossfade 50–150 ms |
| MCP no output | wrong framing | use newline-delimited JSON-RPC; see `docs/AGENT_GUIDE.md` |
| HTTP 400 | bad JSON | check `Content-Type: application/json` |
| CPU slow | long cue / high sr | 44.1k, split chapters, reduce stems |

---

## 11. Cookbook

```bash
# 1. Cinematic trailer hit
sonicforge sfx --desc "epic deep metallic impact with debris" --duration 2.0 --seed 101 --out hit.wav

# 2. Magic reveal
sonicforge sfx --desc "bright magic shimmer riser" --duration 1.6 --seed 102 --out magic.wav

# 3. Horror sting
sonicforge sfx sting --duration 1.4 --seed 103 --out sting.wav

# 4. Lofi beat
sonicforge bgm --genre lofi_hiphop --mood nostalgic --duration 30 --tempo 74 --seed 104 --out lofi.wav

# 5. Trap 808
sonicforge bgm --genre trap --mood aggressive --duration 30 --tempo 140 --seed 105 --stems stems/ --out trap.wav

# 6. Heroic trailer
sonicforge bgm --genre epic_trailer --mood heroic --duration 60 --tempo 100 --seed 106 --out trailer.wav

# 7. Documentary bed
sonicforge bgm --genre cinematic_score --mood hopeful --duration 60 --tempo 80 --lufs -18 --seed 107 --out doc.wav

# 8. Podcast scene
sonicforge scene --duration 30 --music '{"genre":"jazz","mood":"smooth","duration":30}' \
  --events '[{"at":0,"sfx":"ui_confirm","gain":0.4},{"at":15,"sfx":"chime_soft","gain":0.4}]' \
  --duck 0.5 --out podcast.wav

# 9. Game footstep pack
for s in gravel concrete wood snow metal; do
  case $s in gravel) n=401;; concrete) n=402;; wood) n=403;; snow) n=404;; metal) n=405;; esac
  sonicforge sfx footstep_$s --duration 0.5 --seed $n --out "step_$s.wav"
done

# 10. UI pack
sonicforge sfx ui_click --duration 0.12 --seed 201 --out ui_click.wav
sonicforge sfx ui_confirm --duration 0.4 --seed 202 --out ui_confirm.wav
sonicforge sfx ui_error --duration 0.5 --seed 203 --out ui_error.wav
sonicforge sfx ui_notification --duration 1.0 --seed 204 --out ui_notif.wav

# 11. Reel
sonicforge bgm --genre synthwave --mood energetic --duration 30 --tempo 110 --seed 301 --out reel.wav

# 12. Horror scene
sonicforge scene --duration 30 \
  --events '[{"at":2,"sfx":"sting","gain":0.6},{"at":8,"desc":"distant door slam","gain":0.5},{"at":15,"sfx":"creature_roar","gain":0.7}]' \
  --music '{"genre":"horror","mood":"haunting","duration":30}' --duck 0.4 --out horror.wav
```

---

## 12. Full command reference

```text
sonicforge --version
sonicforge sfx [NAME] [--desc TEXT] [--duration S] [--intensity X] [--seed N]
                [--params JSON] [--out FILE] [--format FMT] [--bitrate BR]
                [--bits 16|24|32] [--sr SR] [--json] [--quiet]
sonicforge bgm --genre G --mood M --duration S [--tempo BPM] [--key K] [--scale S]
              [--energy X] [--density X] [--brightness X] [--structure 6 numbers]
              [--lufs X] [--stems DIR] [--out FILE] [--format FMT] [--bitrate BR]
              [--bits 16|24|32] [--sr SR] [--json] [--quiet]
sonicforge scene --duration S [--events JSON] [--recipe FILE] [--music JSON|none]
                [--music-genre G] [--music-mood M] [--duck X] [--lufs X]
                [--out FILE] [--format FMT] [--bitrate BR] [--bits 16|24|32]
                [--sr SR] [--json] [--quiet]
sonicforge render RECIPE [--out FILE] [--stems DIR] [--format FMT] [--bitrate BR]
                [--bits 16|24|32] [--json] [--quiet]
sonicforge analyze FILE [--json]
sonicforge capabilities [--out FILE]
sonicforge catalog [--tag TAG] [--json]
sonicforge serve [--host H] [--port P]
sonicforge mcp
sonicforge version
```

---

## 13. Limits and honest notes

- No samples means no photorealistic solo instruments. The engine is designed
  for SFX and score beds, not a featured solo cello or a lead vocal.
- Choir is formant synthesis, a texture, not a singer.
- Extreme acoustic guitar/piano nuance is approximated.
- No real-time interactive audio yet; offline render only.
- No GUI; headless by design.
- "Hollywood" is a craft. SonicForge gives you cinematic-grade tools and
  measured output; arrangement and taste remain yours.

If you need a specific real recording, use a licensed library or record it. If
you need unlimited, license-free, deterministic, CPU-light procedural audio,
SonicForge is built for that.

---

## 14. Version

SonicForge 1.0.0 · MIT · Python 3.10+ · numpy/scipy · optional ffmpeg.
