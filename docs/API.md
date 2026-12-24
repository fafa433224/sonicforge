# API Reference

SonicForge exposes the same engine through four interfaces. The JSON recipe is
the contract; all interfaces accept it.

---

## 1. CLI

### 1.1 `sfx`

```bash
sonicforge sfx [NAME] [--desc TEXT] [--duration S] [--intensity 0.05-2]
                [--seed N] [--params JSON] [--out FILE] [--format FMT]
                [--bitrate BR] [--bits 16|24|32] [--sr SR] [--json] [--quiet]
```

Examples:

```bash
sonicforge sfx impact --duration 1.2 --seed 42 --out hit.wav
sonicforge sfx --desc "deep wet stone impact" --duration 1.2 --out hit.wav
sonicforge sfx ui_confirm --duration 0.4 --format mp3 --out ui.mp3
```

`--params` accepts a JSON object of generator overrides:

```bash
sonicforge sfx impact --params '{"material":"metal","size":1.4}' --out metal.wav
```

### 1.2 `bgm`

```bash
sonicforge bgm --genre G --mood M --duration S [--tempo BPM] [--key K] [--scale S]
              [--energy X] [--density X] [--brightness X]
              [--structure "0.4,0.6,1.0,0.35,1.0,0.4"] [--lufs X]
              [--stems DIR] [--out FILE] [--format FMT] [--bitrate BR]
              [--bits 16|24|32] [--sr SR] [--json] [--quiet]
```

Examples:

```bash
sonicforge bgm --genre epic_trailer --mood heroic --duration 30 --out trailer.wav
sonicforge bgm --genre trap --duration 20 --stems stems/ --lufs -14 --out trap.wav
sonicforge bgm --genre jazz --mood smooth --duration 60 --tempo 110 --lufs -17 --out jazz.wav
```

### 1.3 `scene`

```bash
sonicforge scene --duration S [--events JSON] [--recipe FILE]
                [--music JSON|none] [--music-genre G] [--music-mood M]
                [--duck X] [--lufs X] [--out FILE] [--format FMT]
                [--bitrate BR] [--bits 16|24|32] [--sr SR] [--json] [--quiet]
```

Examples:

```bash
sonicforge scene --duration 20 \
  --events '[{"at":2,"sfx":"whoosh","gain":0.8},{"at":5,"desc":"deep boom"}]' \
  --music '{"genre":"horror","mood":"eerie"}' --duck 0.4 --out scene.wav
```

### 1.4 `render`

```bash
sonicforge render RECIPE [--out FILE] [--stems DIR] [--format FMT]
                [--bitrate BR] [--bits 16|24|32] [--json] [--quiet]
```

`RECIPE` is a JSON file or `-` for stdin.

### 1.5 `analyze`

```bash
sonicforge analyze FILE [--json]
```

Prints duration, sample rate, channels, peak, true peak, RMS, LUFS, LRA,
spectral centroid, 99% edge, stereo correlation, DC offset and crest factor.

### 1.6 `capabilities`

```bash
sonicforge capabilities [--out FILE]
```

Returns JSON with version, SFX count/tags, instruments, genres, moods, scales,
drum styles, formats, schema and interfaces.

### 1.7 `catalog`

```bash
sonicforge catalog [--tag TAG] [--json] [--out FILE]
```

Lists all 249 SFX with generator, params and tags.

### 1.8 `serve` / `mcp`

```bash
sonicforge serve [--host H] [--port P]
sonicforge mcp
```

### 1.9 `version`

```bash
sonicforge version
```

---

## 2. HTTP API

### 2.1 Start

```bash
sonicforge serve --host 127.0.0.1 --port 8080
```

Default host `127.0.0.1`; bind `0.0.0.0` only behind a firewall. CORS `*`.
Body limit 8 MB; max duration 3600 s.

### 2.2 Endpoints

| Method | Path | Body | Response |
| --- | --- | --- | --- |
| GET | `/health` | — | `{"status":"ok","version":"1.0.0","engine":"procedural","sample_free":true}` |
| GET | `/v1/capabilities` | — | capability catalog |
| GET | `/v1/catalog` | — | SFX catalog |
| GET | `/v1/genres` | — | `{"genres":[...],"moods":[...]}` |
| POST | `/v1/sfx` | SFX fields | WAV/MP3/FLAC/OGG or JSON |
| POST | `/v1/bgm` | music fields | WAV/MP3/FLAC/OGG or JSON |
| POST | `/v1/scene` | scene fields | WAV/MP3/FLAC/OGG or JSON |
| POST | `/v1/render` | full recipe | WAV/MP3/FLAC/OGG or JSON |

Query parameters:

- `?meta=1` → JSON metadata only (no audio).
- `?format=mp3|flac|ogg` → compressed audio (default WAV).

### 2.3 `/v1/sfx`

Request:

```json
{
  "name": "impact",
  "description": "optional free text",
  "duration": 1.2,
  "intensity": 1.0,
  "seed": 42,
  "sr": 48000,
  "params": {"material": "stone", "size": 1.2}
}
```

Response headers (audio):

```
Content-Type: audio/wav
Content-Length: 123456
X-SonicForge-Version: 1.0.0
X-SonicForge-Duration: 1.200
X-SonicForge-LUFS: -17.76
X-SonicForge-TruePeak: -0.45
Content-Disposition: attachment; filename="sonicforge.wav"
```

`?meta=1` response:

```json
{
  "kind": "sfx",
  "seed": 42,
  "sr": 48000,
  "duration": 1.2,
  "name": "impact",
  "analysis": {
    "duration": 1.2,
    "sample_rate": 48000,
    "channels": 2,
    "peak_dbfs": -0.45,
    "true_peak_dbtp": -0.45,
    "rms_dbfs": -16.2,
    "lufs": -17.8,
    "lra_lu": 0.0,
    "spectral_centroid_hz": 606.3,
    "spectral_edge_99_hz": 12800.8,
    "stereo_correlation": 0.986,
    "dc_offset": 0.0005,
    "crest_factor_db": 15.8
  },
  "warnings": []
}
```

### 2.4 `/v1/bgm`

Request:

```json
{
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
  "seed": 11,
  "sr": 48000
}
```

Response (meta):

```json
{
  "kind": "music",
  "seed": 11,
  "sr": 48000,
  "duration": 30.0,
  "score": {
    "bpm": 100.0,
    "bars": 12,
    "key": "D",
    "scale": "minor",
    "title": "Heroic Epic Trailer Cue in D Minor",
    "tracks": ["strings", "choir", "brass", "sub_bass", "timpani", "drums", "lead"]
  },
  "analysis": {"lufs": -13.9, "true_peak_dbtp": -1.0, "...": "..."}
}
```

### 2.5 `/v1/scene`

Request:

```json
{
  "duration": 20,
  "sr": 48000,
  "seed": 3,
  "music": {"genre": "horror", "mood": "eerie", "duration": 20},
  "events": [
    {"at": 2.0, "sfx": "whoosh", "gain": 0.8},
    {"at": 5.0, "desc": "deep boom", "gain": 0.6}
  ],
  "duck": 0.4,
  "lufs": -18
}
```

Response (meta):

```json
{
  "kind": "scene",
  "seed": 3,
  "sr": 48000,
  "duration": 20.0,
  "events": 2,
  "music_title": "Eerie Horror Cue in C Locrian",
  "analysis": {"lufs": -17.8, "true_peak_dbtp": -1.0, "...": "..."},
  "warnings": []
}
```

### 2.6 `/v1/render`

Body: any full recipe. Response: WAV or `?meta=1` JSON. For music, `stems`
can be requested in the CLI/SDK/MCP but not via HTTP (the HTTP response is one
file).

### 2.7 Errors

| Status | Meaning | Body |
| --- | --- | --- |
| 400 | bad JSON/validation | `{"error":"recipe.kind must be..."}` |
| 404 | unknown path | `{"error":"unknown path ..."}` |
| 500 | internal | `{"error":"internal error: ..."}` |

### 2.8 Limits

- `sr`: 8000–192000.
- `duration`: ≤ 3600 s.
- Body: ≤ 8 MB.
- Audio: WAV 16-bit; `?format=` compressed via ffmpeg.
- No auth; bind to localhost or put behind a proxy.

---

## 3. MCP

Start `sonicforge mcp`. The server uses newline-delimited JSON-RPC 2.0 over
stdio and also accepts `Content-Length` framing.

### 3.1 `initialize`

Request:

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}
```

Response:

```json
{"jsonrpc":"2.0","id":1,"result":{
  "protocolVersion":"2024-11-05",
  "capabilities":{"tools":{}},
  "serverInfo":{"name":"sonicforge","version":"1.0.0"}
}}
```

### 3.2 `tools/list`

Returns six tools with JSON schemas: `sonicforge_sfx`, `sonicforge_bgm`,
`sonicforge_scene`, `sonicforge_render`, `sonicforge_analyze`,
`sonicforge_capabilities`.

### 3.3 `tools/call`

Request:

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{
  "name":"sonicforge_sfx",
  "arguments":{"name":"impact","duration":0.8,"seed":42,
               "save_path":"/tmp/hit.wav"}}}
```

Response:

```json
{"jsonrpc":"2.0","id":3,"result":{
  "content":[{"type":"text","text":"{\n  \"kind\": \"sfx\",\n  ...}"}],
  "isError": false
}}
```

Tool result JSON includes `path`, `analysis`, `duration`, `seed`, `warnings`.

### 3.4 Error

```json
{"jsonrpc":"2.0","id":4,"result":{
  "content":[{"type":"text","text":"{\"error\":\"unknown SFX 'x'\"}"}],
  "isError": true
}}
```

Unknown method → JSON-RPC error `-32601`. Unknown tool → tool error.

---

## 4. Python API

### 4.1 High-level

```python
from sonicforge import SonicForge, AudioBuffer

sf = SonicForge(sr=48000, default_seed=0)

buf = sf.sfx(name="impact", duration=1.2, seed=42)   # AudioBuffer
buf.save("hit.wav", fmt="mp3", bitrate="192k")

cue = sf.bgm("epic_trailer", "heroic", 30, seed=7)   # AudioBuffer
cue.save("cue.wav")

scene = sf.scene(20.0, [{"at": 2, "sfx": "whoosh"}],
                 music={"genre": "horror", "mood": "eerie"},
                 duck_amount=0.4)
scene.save("scene.wav")

buf = sf.recipe({"kind": "sfx", "seed": 1,
                 "sfx": {"description": "deep stone impact"}})
```

`AudioBuffer`:

| Member | Description |
| --- | --- |
| `.data` | float32 stereo numpy array |
| `.sr` | sample rate |
| `.duration` | seconds |
| `.channels` | 1 or 2 |
| `.meta` | analysis, score, warnings |
| `.save(path, fmt=None, bitrate="192k", bits=16)` | export |
| `.analyze()` | measurement dict |
| `.wav_bytes(bits=16)` | PCM WAV bytes |
| `len(buf)` | samples |
| `np.array(buf)` | numpy interop |

### 4.2 Low-level

```python
from sonicforge.render import render_recipe, render_sfx, render_music, render_scene
from sonicforge.render.export import analyze, export_audio, measure_lufs
from sonicforge.core.util import read_wav

audio, sr, meta = render_recipe({"kind": "music", "seed": 1,
                                 "music": {"genre": "trap", "duration": 10}})
export_audio("out.wav", audio, sr, "wav", bits=24)
print(meta["analysis"])

data, sr = read_wav("out.wav")
print(measure_lufs(data, sr))
```

### 4.3 Music objects

```python
from sonicforge.music import compose, render_score

score = compose("epic_trailer", "heroic", 30, seed=7, tempo=100)
audio = render_score(score, 48000)
audio, stems = render_score(score, 48000, stems=True)
```

`Score.to_dict()` returns BPM, bars, key, scale, sections, tracks/events,
automation, FX, master.

### 4.4 SFX low-level

```python
from sonicforge.sfx import generate_sfx, sfx_from_description, layer_sfx, list_sfx

a = generate_sfx("impact", seed=3, duration=1.0, sr=48000)
b = sfx_from_description("deep wet stone impact", seed=3, duration=1.0)
c = layer_sfx([
    {"name": "whoosh", "at": 0.0, "gain": 0.7},
    {"name": "impact_deep", "at": 0.3, "gain": 1.0},
], seed=4)
```

### 4.5 Error types

- `KeyError` for unknown SFX/instrument.
- `ValueError` for invalid recipes, NaN shapes, unsupported formats.
- `OSError` for unwritable paths.
- `RuntimeError`/subprocess errors for ffmpeg failures (fallback to WAV).

---

## 5. Recipe field reference

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `kind` | `"sfx"\|"music"\|"scene"` | required | render type |
| `sr` | int | 48000 | sample rate |
| `seed` | int | 0 | deterministic seed |
| `duration` | number | — | seconds |
| `sfx.name` | string | — | catalog SFX |
| `sfx.description` | string | — | free-text grammar |
| `sfx.intensity` | number | 1.0 | 0.05–2.0 |
| `sfx.params` | object | {} | generator overrides |
| `music.genre` | string | `cinematic_score` | 25 genres |
| `music.mood` | string | `epic` | 56 moods |
| `music.tempo` | number | genre range | BPM |
| `music.key` | string | random | `D`, `F#`, `Bb` |
| `music.scale` | string | genre/mood | 22 scales |
| `music.energy` | number | genre/mood | 0.05–1.2 |
| `music.density` | number | genre/mood | 0.05–1.1 |
| `music.brightness` | number | genre/mood | 0–1 |
| `music.structure` | number[6] | genre arc | section energies |
| `music.instruments` | object[] | genre palette | override palette |
| `music.lufs` | number | genre | final loudness override |
| `scene.duration` | number | 30 | seconds |
| `scene.music` | object/bool | none | nested music |
| `scene.events` | object[] | [] | timed SFX |
| `scene.duck` | number | 0 | 0–1 |
| `scene.lufs` | number | none | final loudness |

Event fields: `at` (required), `sfx` or `desc`/`description` (one required),
`gain` (0–2), `duration`, `params`.

---

## 6. Determinism and caching

- Cache key: `(recipe, seed, sr, version)`.
- Same key → bit-identical audio (pin numpy/scipy for last-bit exactness).
- Do not cache failed renders; they are deterministic failures.
- IR caches are in-process and keyed by rounded parameters.

---

## 7. Security

- No network at render time; no telemetry.
- Do not expose the HTTP server publicly without auth and path restrictions.
- `save_path`/`--out` should be constrained to a workspace in multi-tenant use.
- Never put credentials in recipes, filenames or manifests.
- MIT code; generated audio is yours.

---

## 8. Backward compatibility

- 1.0.0 is the first public API.
- Recipe fields are additive; unknown fields are preserved.
- CLI flags may gain aliases; existing flags are stable.
- Genre/mood names are stable; new ones may be added.
- SFX names are stable; aliases may be added.
- Breaking changes will increment the major version and be documented in
  `CHANGELOG.md`.
