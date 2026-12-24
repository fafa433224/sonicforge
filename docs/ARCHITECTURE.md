# Architecture

SonicForge is a layered offline audio compiler. A recipe (JSON) goes in, audio
comes out. There are no samples, no model weights and no runtime network calls.

```
┌──────────────────────────────────────────────────────────────────────┐
│ Interfaces                                                          │
│  CLI (argparse) · Python SDK · HTTP (stdlib) · MCP (stdio JSON-RPC) │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ recipe dict
┌───────────────────────────────▼──────────────────────────────────────┐
│ Recipe engine (render/engine.py)                                     │
│  validate → SFX / music / scene → analysis metadata                 │
└──────────┬───────────────────────────────┬──────────────────────────┘
           │                               │
┌──────────▼──────────────┐   ┌───────────▼────────────────────────────┐
│ SFX layer               │   │ Music layer                            │
│  library.py (249 names) │   │  theory.py (scales, chords, melody...)  │
│  grammar.py (text→sound) │   │  genres.py (25 palettes)              │
│  layer_sfx (compounds)  │   │  composer.py (score, arc, FX plan)    │
└──────────┬──────────────┘   │  instruments.py (40 voices, drums)    │
           │                  │  mixdown.py (tracks, sends, master)     │
           │                  └───────────┬────────────────────────────┘
┌──────────▼───────────────────────────────▼──────────────────────────┐
│ Core DSP (core/)                                                     │
│  dsp.py (oscillators, noise, envelopes, filters)                     │
│  fx.py (reverb, delay, chorus, dynamics, stereo)                     │
│  synths.py (subtractive, FM, additive, KS, modal, granular, drums)  │
│  util.py (seeded RNG, buffers, resampling, WAV I/O)                 │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ float32/float64 stereo
┌───────────────────────────────▼──────────────────────────────────────┐
│ Export & measurement (render/export.py)                              │
│  WAV 16/24/32 · FLAC/OGG/MP3/Opus via ffmpeg · LUFS · true peak     │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 1. Module map

| Path | Responsibility | Key exports |
| --- | --- | --- |
| `sonicforge/core/util.py` | seeded RNG, buffers, fades, pan, resampling, WAV I/O, note names | `make_rng`, `fade_edges`, `normalize`, `place`, `resample_fft`, `write_wav` |
| `sonicforge/core/dsp.py` | band-limited oscillators, noise, envelopes, LFOs, RBJ filters, sweeps, waveshaping | `sine`, `saw`, `square`, `triangle`, `pulse`, `noise`, `adsr`, `lowpass`, `sweep_filter`, `drive` |
| `sonicforge/core/fx.py` | synthetic convolution reverb, delay, chorus/flanger, compressor, limiter, ducking, stereo | `reverb`, `make_ir`, `delay`, `chorus`, `compress`, `limit`, `duck`, `stereo_width` |
| `sonicforge/core/synths.py` | subtractive, FM, additive, wavetable, formant, Karplus-Strong, modal, granular, drums | `subtractive`, `fm`, `additive`, `karplus`, `modal`, `granular`, `kick`, `snare`, `hat`, `kick808` |
| `sonicforge/sfx/library.py` | 249 named SFX generators and registry | `generate_sfx`, `list_sfx`, `sfx_catalog`, `random_sfx` |
| `sonicforge/sfx/grammar.py` | free-text parsing, modifier vocabulary, layering | `sfx_from_description`, `parse_description`, `layer_sfx`, `grammar_sfx` |
| `sonicforge/music/theory.py` | scales, chords, progressions, voice leading, melody, bass, drums, humanize | `SCALES`, `CHORD_TYPES`, `generate_progression`, `generate_melody`, `generate_bass`, `generate_drums`, `generate_arp`, `generate_pads`, `humanize` |
| `sonicforge/music/instruments.py` | 40 instrument voices, track rendering | `INSTRUMENTS`, `Track`, `render_track`, `render_notes`, `render_drums` |
| `sonicforge/music/genres.py` | 25 genre profiles, 56 moods | `GENRES`, `MOODS`, `resolve_genre`, `resolve_mood` |
| `sonicforge/music/composer.py` | score construction, sections, automation, FX plan | `Score`, `compose` |
| `sonicforge/music/mixdown.py` | track gain/pan/sends, sidechain, bus, master, stems | `render_score`, `render_and_export` |
| `sonicforge/render/schema.py` | recipe JSON schema, validation, field guide | `SCHEMA`, `validate_recipe`, `schema_help` |
| `sonicforge/render/engine.py` | recipe → audio, metadata, capabilities | `render_recipe`, `render_sfx`, `render_music`, `render_scene`, `capabilities` |
| `sonicforge/render/export.py` | loudness, true peak, analysis, file export | `analyze`, `measure_lufs`, `normalize_lufs`, `export_audio`, `export_stems` |
| `sonicforge/agents/sdk.py` | Python façade | `SonicForge`, `AudioBuffer` |
| `sonicforge/agents/http_server.py` | zero-dependency HTTP API | `make_server`, `serve` |
| `sonicforge/agents/mcp_server.py` | MCP stdio server | `serve_stdio` |
| `sonicforge/cli.py` | command-line interface | `main` |

---

## 2. Data flow

### SFX

```
name/description
   │
   ├─ registry lookup ──► generator(sr, seed, dur, **params)
   │                          │
   │                          ├─ noise/oscillators ──► filters ──► envelopes
   │                          ├─ modal/granular layers
   │                          └─ convolution reverb
   │                          ▼
   │                      stereo float32 ──► fade/normalize ──► export
   │
   └─ description grammar: tokenize → category/material/modifier → parameters
```

### Music

```
genre + mood + duration
   │
   ├─ tempo/scale/key resolution
   ├─ chord progression (functional transitions, cadence)
   ├─ 6-part section arc
   ├─ per-instrument events:
   │    pad (voice-led chords) · bass · drums (style + humanize)
   │    arp · lead melody (motif) · keys · texture · hits
   ├─ per-track automation (intro/build/main/break/main-2/outro)
   ├─ FX plan (risers, impacts, braams, sub drops)
   ▼
Score {bpm, bars, tracks, sections, fx, master}
   │
   ▼
render tracks ──► gain/pan/EQ ──► reverb/delay sends
                 ─► sidechain ──► sum ──► bus compression
                 ─► air EQ ──► fade ──► LUFS normalize ──► limiter
                 ─► true-peak safety ──► stereo float32
```

### Scene

```
music recipe ──► compose + render ──┐
events[] ──► SFX render each ──► timeline buffer ──┤
                                     ├─ duck music under SFX
                                     ├─ sum
                                     └─ fade/limit/normalize
```

---

## 3. Synthesis methods

| Method | Used for | Why |
| --- | --- | --- |
| **PolyBLEP saw/square** | pads, bass, leads, brass | band-limited, cheap, analog character |
| **Additive** | piano, organ, strings, formant voice, bells | explicit harmonic control, inharmonicity |
| **FM** | Rhodes, bells, lasers, plasma, marimba-ish | bright inharmonic timbres with few oscillators |
| **Modal** | impacts, glass, metal, timpani, marimba | physically plausible decaying partials |
| **Karplus-Strong** | plucks, guitar, harp, bass | cheap plucked-string approximation |
| **Granular** | debris, shimmer, rain drops, sparkles | texture and particle density |
| **Noise + filters** | whooshes, wind, fire, footsteps, explosions | broadband transients and textures |
| **Synthetic convolution reverb** | rooms, halls, plates, cathedrals | no IR samples, deterministic, stereo decorrelation |

### 3.1 Humanization

- `humanize(events, bpm, rng, swing, timing_ms, vel_jitter)` shifts starts and
  velocities.
- Pads get 3 ms jitter and 4% velocity jitter; leads 10 ms and 8%.
- Drums use genre swing (jazz 0.22, lo-fi 0.14–0.15) and 6 ms jitter.
- Per-note seeds differ, so repeated notes have different phases/attacks.
- Detuned unison and slow vibrato add chorusing without a chorus insert.

### 3.2 Reverb

Impulse responses are synthesized:

- exponentially decaying noise (energy envelope)
- progressive spectral damping (lowpass tail)
- sparse early reflections with alternating polarity
- independent L/R noise beds (decorrelation)
- pre-delay, high-pass and low-pass cleanup
- unit-energy normalisation

`make_ir` caches by `(sr, size, decay, damping, predelay, seed, width)`.
Convolution uses `scipy.signal.fftconvolve`.

### 3.3 Loudness

- K-weighting: +4 dB high shelf at 1681.97 Hz, then 38.13 Hz high-pass (RBJ
  approximation of BS.1770).
- 400 ms blocks, 75% overlap, absolute −70 LUFS and relative −10 LU gating.
- True peak: 4× Fourier oversampling.
- Master: normalize to target LUFS, limit to sample ceiling, then scale to
  −1 dBTP true peak.

---

## 4. Determinism

- `make_rng(seed, salt)` uses `numpy.random.SeedSequence` with a stable entropy
  list. String salts are hashed by byte position (not Python `hash`, which is
  randomized per process).
- All randomness is injected from seeded RNGs; there is no `random` module use.
- The same recipe + seed + sample rate + version produces bit-identical float
  arrays and WAV files (dither is seeded too).
- Ambience/reverb IR caches key on rounded parameters, so cache hits are
  deterministic.

---

## 5. Performance

- Vectorised numpy/SciPy; no per-sample Python loops except fallbacks.
- Biquads are applied as second-order sections; filter sweeps process 256-sample
  blocks with carried state.
- Convolution reverb uses FFT; IRs are cached.
- Rendering is O(samples × voices); pads are the most expensive because each
  note is rendered separately.
- 30 s stereo 44.1 kHz ≈ 9 s on 2 CPU / 4 GB RAM. 18 s ≈ 5 s.
- Memory is dominated by float64 track buffers (≈ 30 MB per 30 s track at
  44.1 kHz); stems add one buffer per track.

---

## 6. Extending

### Add a sound effect

1. Write a generator with signature `(sr=48000, seed=0, dur=..., **_)`.
2. Register: `_sfx("name", fn, ["tag"], **params)`.
3. Add an alias if useful: `_alias("short", "name")`.
4. Add a test in `tests/test_sfx.py` to ensure it renders finite, non-silent
   audio.

### Add an instrument

1. Implement `(freq, dur, sr, vel, seed, **_) -> np.ndarray`.
2. Add to `INSTRUMENTS`.
3. Use it in a genre palette (`"instrument": "my_voice"`).
4. Add a short render test.

### Add a genre

1. Add a profile to `GENRES` with tempo range, scale, drums, bass, sevenths,
   energy/density/brightness, reverb, LUFS, sidechain, melody register,
   instruments, master and arc.
2. Add a mood mapping if needed.
3. Add a 3–5 s render test.

### Add a recipe field

1. Extend `SCHEMA`.
2. Validate in `validate_recipe`.
3. Consume in `render_recipe` / `render_score` / `compose`.
4. Update docs and add a test.

### Add a language binding

The HTTP API and CLI are stable; wrap them. The JSON recipe is the contract.
See `examples/` for Node, Go, Rust, Bash, Java, C#, Ruby and PHP.

---

## 7. Testing

- `tests/test_dsp.py` — oscillators, noise, envelopes, filters, resampling,
  limiter, compressor, reverb, delay.
- `tests/test_sfx.py` — 36 named SFX, catalog, grammar, layering, compounds.
- `tests/test_music.py` — composition/render for 5 genres, stems, progressions,
  voice leading, melody/bass/drums/arp, humanization, catalogs.
- `tests/test_render.py` — recipes, scenes, schema, analysis, WAV/FLAC/MP3
  export, SDK.
- `tests/test_cli.py` — subprocess CLI for SFX/BGM/scene/render/analyze/
  catalog/capabilities/version.
- `tests/test_agents.py` — HTTP endpoints and MCP handshake/tools.
- `pytest` runs 96 tests in ~29 s.

CI runs the suite on Python 3.10–3.13.

---

## 8. Design decisions and trade-offs

| Decision | Rationale | Trade-off |
| --- | --- | --- |
| Offline render, not real-time | simpler, higher quality, deterministic | no interactive audio yet |
| No samples | zero licensing, tiny repo, infinite variation | no photorealistic solos |
| Float64 internally | headroom, no clipping during summing | more RAM |
| Per-note synthesis | micro-variation, no repeat | CPU cost on pads |
| Synthetic IRs | no sample dependencies, deterministic | less exotic than real IRs |
| JSON recipe | language-agnostic, agent-friendly | not a DAW project format |
| MCP over stdio | works with Claude/agents without network | tool messages carry paths, not audio |
| WAV-first export | universal, no dependencies | compressed formats need ffmpeg |

---

## 9. File formats

- **WAV**: PCM 16/24/32-bit, stereo or mono, TPDF dither for ≤24-bit.
- **FLAC/OGG/MP3/Opus**: via `ffmpeg` subprocess, temporary 24-bit WAV master.
- **Recipe**: JSON, UTF-8, schema in `render/schema.py`.
- **Stems**: one WAV per track, post-gain/pan/sends, pre-master.

---

## 10. Known limitations

- No sample playback, no SoundFonts, no external IR loading.
- No real-time/interactive audio; no DAW plugin.
- Choir and solo instruments are synthesis approximations.
- Very long cues (1 h) are possible but should be split for memory.
- HTTP/MCP write audio to disk; they do not stream audio back inline.
- No GUI; the CLI/SDK are the interface.
