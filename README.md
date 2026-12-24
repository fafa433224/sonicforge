<div align="center">

# SonicForge

**Procedural sound effects and film/game score engine for AI agents, games, films and faceless video.**

No samples. No AI model. No network. Pure DSP.

[![Version](https://img.shields.io/badge/version-1.0.0-blue)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-96%20passing-brightgreen)](tests/)

</div>

---

## What it is

SonicForge is a **sample-free procedural audio engine**. Every sound is synthesized
from oscillators, noise, filters, modal sums, granular clouds and convolution
reverb at render time. It ships **249 named sound effects**, **25 genre engines**,
**56 moods**, **22 scales**, **14 drum styles** and **40 synthesized instruments**,
plus a full mixdown and mastering chain.

It is built for two users at once:

1. **AI agents** — a tiny JSON recipe in, a WAV/FLAC/OGG/MP3 file out, through the
   CLI, Python SDK, HTTP API or MCP server. Deterministic, headless, no browser,
   no GPU, no API key.
2. **Humans** — a normal Python library and CLI for game audio, film temp scores,
   podcasts, YouTube faceless channels, reels, trailers, installations and prototyping.

The same seed always produces **bit-identical audio**, so a render is reproducible
across machines, CI runs and agent retries.

> **Honesty note:** SonicForge is not a magic "beats Hollywood" button. It is a
> serious procedural synthesis and mastering engine with measured output. It is
> designed to compete with library and AI-generated SFX/score beds for production
> use; extreme acoustic realism (a convincing solo violinist, a specific actor's
> voice) is outside the scope of a sample-free DSP engine. See
> [Quality & limits](#quality--limits).

---

## Why procedural?

| Concern | Sample library | AI audio model | SonicForge |
| --- | --- | --- | --- |
| Licensing / clearance | per-sample rights | model ToS | **MIT code, audio is yours** |
| Variation | finite | stochastic | **unlimited, seeded** |
| Disk size | GBs | GBs | **~40 MB repo incl. samples** |
| Determinism | yes | often no | **bit-identical per seed** |
| Offline | yes | maybe | **always** |
| Fine control | limited | prompt-only | **full DSP parameters** |
| CPU/RAM | low | high | **low; 2 CPU / 4 GB works** |

No sample is ever loaded. No model weights are downloaded. The engine can run
in an air-gapped CI job.

---

## Feature matrix

| Area | What you get |
| --- | --- |
| **SFX** | 249 named sounds across impacts, whooshes, risers, explosions, footsteps, UI, weapons, energy, vehicles, creatures, ambiences, textures, stingers, foley and drums |
| **Generative grammar** | Free-text descriptions → unique sounds; 80+ material/modifier words; unlimited new sounds |
| **Music** | 25 genre engines, 56 moods, functional chord progressions, voice leading, motif melodies, bass lines, 14 drum languages, humanized timing/velocity |
| **Instruments** | 40 synthesized instruments: strings, choir, brass, piano, Rhodes, organs, bells, marimba, guitars, flutes, timpani, 808s, drums |
| **Composition** | 6-part energy arc (intro/build/main/break/main-2/outro), FX plan, section automation, stems |
| **Mixing** | Per-track gain/pan/EQ, convolution reverb sends, delay sends, sidechain, bus compression, air EQ, loudness normalization |
| **Mastering** | BS.1770-style LUFS metering, true-peak-safe limiting (default −1 dBTP), 16/24/32-bit WAV, FLAC/OGG/MP3/Opus |
| **Interfaces** | CLI, Python SDK, HTTP API, MCP server, JSON recipe, Node/Go/Rust/Bash examples |
| **Scene engine** | Music bed + timed SFX + ducking for video, podcasts, games and films |
| **Determinism** | Every parameter and every random draw is seeded; same seed = same audio |
| **Performance** | 30 s stereo cue at 44.1 kHz in ~9 s on 2 CPU / 4 GB RAM |

---

## Install

```bash
git clone <your-repository-url>
cd sonicforge
pip install -e .

# development install (tests + soundfile + matplotlib)
pip install -e ".[dev]"
```

Requirements: **Python 3.10+**, `numpy>=1.24`, `scipy>=1.10`.
`ffmpeg` is optional and only needed for MP3/FLAC/OGG/Opus export; WAV export
works without it.

Verify:

```bash
sonicforge version
sonicforge capabilities | head
```

---

## 60-second quickstart

### CLI

```bash
# One-shot SFX
sonicforge sfx impact --duration 1.2 --seed 42 --out hit.wav

# Free-text SFX (generative grammar)
sonicforge sfx --desc "deep wet stone impact with glassy debris" --out hit2.wav

# Music cue
sonicforge bgm --genre epic_trailer --mood heroic --duration 30 --out trailer.wav

# Stems + loudness target
sonicforge bgm --genre trap --duration 20 --stems stems/ --lufs -14 --out trap.wav

# Scene: music + timed SFX
sonicforge scene --duration 20 \
  --events '[{"at":2,"sfx":"whoosh","gain":0.8},{"at":5,"desc":"deep boom"}]' \
  --music '{"genre":"horror","mood":"eerie"}' --duck 0.4 --out scene.wav

# Measure a file
sonicforge analyze trailer.wav
```

### Python

```python
from sonicforge import SonicForge

sf = SonicForge()

# SFX
sf.sfx(name="impact", duration=1.2, seed=42).save("hit.wav")

# Music cue
sf.bgm(genre="epic_trailer", mood="heroic", duration=30).save("trailer.wav")

# Scene for a video
sf.scene(
    duration=20.0,
    events=[
        {"at": 2.0, "sfx": "whoosh", "gain": 0.8},
        {"at": 5.0, "desc": "deep boom", "gain": 0.6},
    ],
    music={"genre": "horror", "mood": "eerie"},
    duck_amount=0.4,
).save("scene.wav")

# Full recipe (agent interface)
sf.recipe({
    "kind": "sfx",
    "seed": 7,
    "sfx": {"description": "bright glassy impact with metallic debris", "duration": 1.0},
}).save("glass_hit.wav")
```

### HTTP API

```bash
sonicforge serve --host 127.0.0.1 --port 8080

curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/capabilities | head

curl -s -X POST 'http://127.0.0.1:8080/v1/sfx?meta=1' \
  -H 'Content-Type: application/json' \
  -d '{"name":"impact","duration":1.0,"seed":42}'

curl -s -X POST 'http://127.0.0.1:8080/v1/bgm' \
  -H 'Content-Type: application/json' \
  -d '{"genre":"epic_trailer","mood":"heroic","duration":20}' --output trailer.wav
```

### MCP (AI agents)

```bash
sonicforge mcp
```

The server exposes `sonicforge_sfx`, `sonicforge_bgm`, `sonicforge_scene`,
`sonicforge_render`, `sonicforge_analyze` and `sonicforge_capabilities` over
stdio JSON-RPC. See [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md).

### JSON recipe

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

```bash
sonicforge render recipe.json --out cue.wav --stems stems/
```

---

## Samples

All files below were generated with the engine. WAV: 16-bit / 44.1 kHz stereo.
MP3 previews: 192 kbps. Same seed reproduces the same file. Full table with
measurements: [samples/README.md](samples/README.md), raw data:
[samples/manifest.json](samples/manifest.json).

![Waveform and spectrogram preview](samples/preview.png)

### Music cues

| File | Length | LUFS | True peak | Description |
| --- | ---: | ---: | ---: | --- |
| [cinematic_score_epic.wav](samples/bgm/cinematic_score_epic.wav) | 18 s | -16.0 | -3.7 dBTP | Heroic cinematic cue with strings, choir, piano and taiko. |
| [epic_trailer_heroic.wav](samples/bgm/epic_trailer_heroic.wav) | 18 s | -13.6 | -1.0 dBTP | Epic trailer cue: strings, choir, brass, big drums. |
| [hip_hop_chill.wav](samples/bgm/hip_hop_chill.wav) | 18 s | -14.8 | -1.0 dBTP | Boom-bap hip-hop with Rhodes keys and sub bass. |
| [trap_aggressive.wav](samples/bgm/trap_aggressive.wav) | 18 s | -14.9 | -1.0 dBTP | Dark trap: 808 slides, hat rolls, glass keys. |
| [lofi_hiphop_nostalgic.wav](samples/bgm/lofi_hiphop_nostalgic.wav) | 18 s | -16.9 | -1.0 dBTP | Lo-fi hip-hop: dusty keys, soft drums, guitar. |
| [synthwave_futuristic.wav](samples/bgm/synthwave_futuristic.wav) | 18 s | -14.9 | -1.0 dBTP | Synthwave: saw pads, lead, arp and gated drums. |
| [ambient_dreamy.wav](samples/bgm/ambient_dreamy.wav) | 18 s | -18.0 | -5.7 dBTP | Ambient drone: strings, choir, bells, slow swells. |
| [horror_eerie.wav](samples/bgm/horror_eerie.wav) | 18 s | -18.0 | -5.0 dBTP | Eerie horror cue: clusters, sub, whisper tail. |

### Sound effects

| File | Length | LUFS | True peak | Description |
| --- | ---: | ---: | ---: | --- |
| [impact_deep.wav](samples/sfx/impact_deep.wav) | 1.2 s | -17.8 | -0.5 dBTP | Deep cinematic impact: sub thump, stone body, debris. |
| [whoosh_blade.wav](samples/sfx/whoosh_blade.wav) | 0.7 s | -11.7 | -0.9 dBTP | Blade/air whoosh with a metallic tail. |
| [explosion_big.wav](samples/sfx/explosion_big.wav) | 2.2 s | -19.5 | -0.4 dBTP | Large explosion with sub, blast, debris and tail. |
| [footstep_gravel.wav](samples/sfx/footstep_gravel.wav) | 0.5 s | -17.5 | -1.3 dBTP | Footstep on gravel: heel, toe, grains. |
| [ui_confirm.wav](samples/sfx/ui_confirm.wav) | 0.4 s | -14.7 | -4.4 dBTP | Two-note UI confirmation chime. |
| [chime_magic.wav](samples/sfx/chime_magic.wav) | 1.4 s | -14.2 | -1.9 dBTP | Magical bell chime with shimmer. |
| [gunshot_shotgun.wav](samples/sfx/gunshot_shotgun.wav) | 1.2 s | -20.9 | -1.9 dBTP | Shotgun: muzzle crack, blast, sub, tail. |
| [laser_plasma.wav](samples/sfx/laser_plasma.wav) | 0.6 s | -12.4 | -1.7 dBTP | Plasma bolt with FM sweep and noise. |
| [texture_glass_shatter.wav](samples/sfx/texture_glass_shatter.wav) | 1.0 s | -14.0 | -1.7 dBTP | Glass shatter: modal shards and grains. |
| [foley_door_close.wav](samples/sfx/foley_door_close.wav) | 0.8 s | -20.7 | -2.5 dBTP | Door close: wood thud and latch click. |
| [braam.wav](samples/sfx/braam.wav) | 2.2 s | -14.2 | -0.4 dBTP | Cinematic low brass braam with cathedral tail. |
| [sub_drop.wav](samples/sfx/sub_drop.wav) | 1.4 s | -7.5 | -0.5 dBTP | Sub drop with saturation. |
| [creature_roar.wav](samples/sfx/creature_roar.wav) | 1.2 s | -12.7 | -0.9 dBTP | Formant creature roar with growl and tail. |
| [ambience_rain.wav](samples/sfx/ambience_rain.wav) | 5.0 s | -13.4 | -2.2 dBTP | Stereo rain bed (loopable). |
| [ambience_fire.wav](samples/sfx/ambience_fire.wav) | 5.0 s | -18.2 | -2.3 dBTP | Fireplace: noise bed and crackle. |
| [ambience_forest.wav](samples/sfx/ambience_forest.wav) | 5.0 s | -15.6 | -2.4 dBTP | Forest: wind, birds and leaves. |

---

## Architecture

```
recipe (JSON) ──► validate ──► compose / generate ──► render tracks ──► mix ──► master ──► WAV/FLAC/OGG/MP3
                   │                │                     │            │
                   │                │                     │            └─ sends, sidechain, bus EQ
                   │                │                     └─ instruments: additive/FM/modal/KS/granular
                   │                └─ theory: scales, chords, voice leading, drums, humanization
                   └─ sfx library: 249 names + generative grammar
```

```
sonicforge/
├── core/        DSP, filters, envelopes, FX, synthesis voices, WAV I/O
├── sfx/         249-name library + generative grammar + layering
├── music/       theory, instruments, genres, composer, mixdown
├── render/      recipe engine, schema, loudness, analysis, export
├── agents/      Python SDK, HTTP API, MCP server
├── cli.py       command-line interface
└── tests/       96 tests
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Quality & limits

### What is actually measured

Every render reports:

- **Integrated LUFS** (BS.1770-style K-weighting, 400 ms blocks, 75% overlap,
  absolute and relative gating)
- **True peak** (4× Fourier oversampling)
- **Peak/RMS dBFS**, **LRA**, **crest factor**
- **Spectral centroid**, 99% spectral edge, **stereo correlation**, **DC offset**

The shipped samples sit at −16 LUFS (cinematic), −14 LUFS (hip-hop, trap,
synthwave), −18 LUFS (ambient/horror), with true peaks at or below −1 dBTP.
The master chain uses lookahead limiting and a final true-peak safety pass, so
delivery files do not clip on intersample peaks.

### Why it does not sound "robotic"

- **Micro-timing humanization** — per-note timing jitter, swing, velocity jitter.
- **Micro-tuning** — detuned unison voices, slow vibrato, per-note random detune.
- **Modal and additive layers** — inharmonic partials and noise transients.
- **Synthetic convolution reverbs** — early reflections, damping, stereo decorrelation.
- **Saturation and tape-ish nonlinearities** — no sterile digital summing.
- **Per-note variation** — repeated notes never use identical phases/attacks.
- **Dynamic arrangement** — 6-part energy arc, fills, drops, breaks.
- **Gain staging** — 32-bit float internally, bus compression, true-peak-safe master.

### Honest limitations

- **No samples means no photorealistic instruments.** A solo cello will sound
  like a very good synthesized cello, not a recorded one. For a featured solo,
  layer with a real instrument or a dedicated physical model.
- **Vocals are out of scope.** Choir is formant synthesis; it is a texture,
  not a substitute for a singer.
- **Extreme acoustic guitar/piano nuance is approximated.** The instruments are
  designed to sit in a mix, not to be featured in a solo recital.
- **No real-time interactive audio yet.** It renders offline; a game runtime
  bridge is on the roadmap.
- **No GUI.** Headless by design.
- **"Hollywood" is a craft, not a button.** SonicForge gives you cinematic-grade
  tools and measured output; the taste, editing and arrangement are still yours.

If you need a specific real-world recording, use a licensed sample library or
record it. If you need unlimited, license-free, deterministic, CPU-light
procedural audio, SonicForge is built for that.

---

## Documentation

| Document | Contents |
| --- | --- |
| [SKILL.md](SKILL.md) | **Agent skill file**: full capability map, SFX vocabulary, BGM map, quality playbook, agent integration, parameter reference |
| [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) | Recipe schema, HTTP/MCP/SDK usage, prompt-to-recipe mapping, error handling |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Module map, data flow, synthesis methods, mix chain, extension points |
| [docs/DSP_NOTES.md](docs/DSP_NOTES.md) | Oscillators, filters, reverb, loudness, humanization, references |
| [docs/QUALITY.md](docs/QUALITY.md) | Measured sample report, methodology, reproduction |
| [docs/COOKBOOK.md](docs/COOKBOOK.md) | 20+ copy-paste recipes for video, games, podcasts, trailers |
| [docs/VIDEO_PLAYBOOK.md](docs/VIDEO_PLAYBOOK.md) | Faceless YouTube, reels, documentaries, films: pipeline and sync |
| [docs/API.md](docs/API.md) | HTTP endpoints and Python API reference |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Add instruments, genres, SFX, tests |
| [CHANGELOG.md](CHANGELOG.md) | Release history |

---

## Performance

Measured on the sandbox (2 CPU, 4 GB RAM, Python 3.12, numpy 2.1, scipy 1.14):

| Task | Time | Output |
| --- | ---: | --- |
| One-shot SFX (1 s, 48 kHz) | ~0.05 s | 0.5 MB WAV |
| 18 s stereo cue, 44.1 kHz | ~5 s | 3.2 MB WAV |
| 30 s stereo cue, 44.1 kHz | ~9 s | 5.3 MB WAV |
| 18 s cue with stems | ~7 s | 3.2 MB + 7 stems |
| Full 96-test suite | ~29 s | — |

CPU and RAM stay low because synthesis is vectorised numpy/SciPy; there is no
model inference, no sample streaming and no GPU requirement. For long cues,
render at 44.1 kHz and export 16-bit WAV; use 48 kHz/24-bit for film delivery.

---

## Extending

- **Add an instrument:** implement `(freq, dur, sr, vel, seed, **_) -> np.ndarray`
  in `sonicforge/music/instruments.py`, register it in `INSTRUMENTS`.
- **Add a genre:** add a profile dict to `sonicforge/music/genres.py` with tempo,
  scale, drums, palette, mix and arc.
- **Add an SFX:** add a generator to `sonicforge/sfx/library.py` and a
  `_sfx("name", fn, [tags], **params)` registry entry.
- **Add a recipe field:** extend `sonicforge/render/schema.py` and the engine.
- **Add a language binding:** the CLI and HTTP API are stable; wrap them (see
  `examples/`).

Tests live in `tests/`; run `pytest` before sending a PR.

---

## Roadmap

- Real-time C/DAW bridge (offline render is stable)
- Physical-modeling instruments (bowed strings, reeds, membranes)
- GUI / waveform editor (optional)
- More genre engines and hybrid orchestral palette
- Loudness-range-aware mastering profiles
- Video timeline import (EDL/SRT) for automatic scene recipes

---

## Security & credentials

SonicForge never needs a network connection and never reads credentials. Do not
commit API keys or GitHub tokens. The publish helper reads `GITHUB_TOKEN` from
your shell at runtime and does not store it in the repository.

---

## License

MIT © 2026 SonicForge contributors. Generated audio is yours to use in
commercial projects. See [LICENSE](LICENSE).

## References

- RBJ Audio EQ Cookbook (biquad filter formulas used throughout)
- Välimäki & Huovilainen, *Antialiasing Oscillators in Subtractive Synthesis* (PolyBLEP)
- Karplus & Strong (1983), *Synthesis of Plucked String and Membrane Vibrations*
- Chowning (1973), FM synthesis
- Schroeder reverb family / Freeverb
- ITU-R BS.1770, loudness and true-peak measurement

Built with [NumPy](https://numpy.org) and [SciPy](https://scipy.org); optional
[FFmpeg](https://ffmpeg.org) for compressed export.
