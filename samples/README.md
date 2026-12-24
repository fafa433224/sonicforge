# SonicForge sample pack

All audio below was generated **procedurally** with SonicForge 1.0.0.
No samples, loops, AI models or external recordings were used. WAV files
are 16-bit / 44.1 kHz stereo; MP3 previews are 192 kbps. The same seed
reproduces the same file.

## Sound effects

| File | Seed | Duration | LUFS | True peak | Description |
| --- | ---: | ---: | ---: | ---: | --- |
| [`sfx/impact_deep.wav`](./sfx/impact_deep.wav) | 201 | 1.2s | -17.76 | -0.45 dBTP | Deep cinematic impact: sub thump, stone body, debris. |
| [`sfx/whoosh_blade.wav`](./sfx/whoosh_blade.wav) | 202 | 0.7s | -11.71 | -0.85 dBTP | Blade/air whoosh with a metallic tail. |
| [`sfx/explosion_big.wav`](./sfx/explosion_big.wav) | 203 | 2.2s | -19.48 | -0.4 dBTP | Large explosion with sub, blast, debris and tail. |
| [`sfx/footstep_gravel.wav`](./sfx/footstep_gravel.wav) | 204 | 0.5s | -17.5 | -1.34 dBTP | Footstep on gravel: heel, toe, grains. |
| [`sfx/ui_confirm.wav`](./sfx/ui_confirm.wav) | 205 | 0.4s | -14.69 | -4.44 dBTP | Two-note UI confirmation chime. |
| [`sfx/chime_magic.wav`](./sfx/chime_magic.wav) | 206 | 1.4s | -14.16 | -1.92 dBTP | Magical bell chime with shimmer. |
| [`sfx/gunshot_shotgun.wav`](./sfx/gunshot_shotgun.wav) | 207 | 1.2s | -20.94 | -1.88 dBTP | Shotgun: muzzle crack, blast, sub, tail. |
| [`sfx/laser_plasma.wav`](./sfx/laser_plasma.wav) | 208 | 0.6s | -12.44 | -1.66 dBTP | Plasma bolt with FM sweep and noise. |
| [`sfx/texture_glass_shatter.wav`](./sfx/texture_glass_shatter.wav) | 209 | 1.0s | -14.02 | -1.71 dBTP | Glass shatter: modal shards and grains. |
| [`sfx/foley_door_close.wav`](./sfx/foley_door_close.wav) | 210 | 0.8s | -20.74 | -2.49 dBTP | Door close: wood thud and latch click. |
| [`sfx/braam.wav`](./sfx/braam.wav) | 211 | 2.2s | -14.18 | -0.44 dBTP | Cinematic low brass braam with cathedral tail. |
| [`sfx/sub_drop.wav`](./sfx/sub_drop.wav) | 212 | 1.4s | -7.48 | -0.45 dBTP | Sub drop with saturation. |
| [`sfx/creature_roar.wav`](./sfx/creature_roar.wav) | 213 | 1.2s | -12.66 | -0.91 dBTP | Formant creature roar with growl and tail. |
| [`sfx/ambience_rain.wav`](./sfx/ambience_rain.wav) | 214 | 5.0s | -13.37 | -2.16 dBTP | Stereo rain bed (loopable). |
| [`sfx/ambience_fire.wav`](./sfx/ambience_fire.wav) | 215 | 5.0s | -18.24 | -2.27 dBTP | Fireplace: noise bed and crackle. |
| [`sfx/ambience_forest.wav`](./sfx/ambience_forest.wav) | 216 | 5.0s | -15.58 | -2.42 dBTP | Forest: wind, birds and leaves. |

## Music cues

| File | Seed | Duration | LUFS | True peak | Description |
| --- | ---: | ---: | ---: | ---: | --- |
| [`bgm/cinematic_score_epic.wav`](./bgm/cinematic_score_epic.wav) | 301 | 18.0s | -16.0 | -3.7 dBTP | Heroic cinematic cue with strings, choir, piano and taiko. |
| [`bgm/epic_trailer_heroic.wav`](./bgm/epic_trailer_heroic.wav) | 302 | 18.0s | -13.62 | -1.0 dBTP | Epic trailer cue: strings, choir, brass, big drums. |
| [`bgm/hip_hop_chill.wav`](./bgm/hip_hop_chill.wav) | 303 | 18.0s | -14.77 | -1.0 dBTP | Boom-bap hip-hop with Rhodes keys and sub bass. |
| [`bgm/trap_aggressive.wav`](./bgm/trap_aggressive.wav) | 304 | 18.0s | -14.86 | -1.0 dBTP | Dark trap: 808 slides, hat rolls, glass keys. |
| [`bgm/lofi_hiphop_nostalgic.wav`](./bgm/lofi_hiphop_nostalgic.wav) | 305 | 18.0s | -16.91 | -1.0 dBTP | Lo-fi hip-hop: dusty keys, soft drums, guitar. |
| [`bgm/synthwave_futuristic.wav`](./bgm/synthwave_futuristic.wav) | 306 | 18.0s | -14.92 | -1.0 dBTP | Synthwave: saw pads, lead, arp and gated drums. |
| [`bgm/ambient_dreamy.wav`](./bgm/ambient_dreamy.wav) | 307 | 18.0s | -18.0 | -5.66 dBTP | Ambient drone: strings, choir, bells, slow swells. |
| [`bgm/horror_eerie.wav`](./bgm/horror_eerie.wav) | 308 | 18.0s | -18.0 | -4.99 dBTP | Eerie horror cue: clusters, sub, whisper tail. |

MP3 previews sit next to every WAV with the same basename.
Re-render any sample with, for example:

```bash
sonicforge bgm --genre cinematic_score --mood epic --duration 18 --tempo 92 --seed 301 --out cue.wav
sonicforge sfx impact_deep --duration 1.2 --seed 201 --out hit.wav
```

Full metadata and measurements: [`manifest.json`](./manifest.json).
