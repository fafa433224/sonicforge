# Agent Guide

This document is for AI agents and automation engineers. It explains the
recipe schema, every interface, determinism, error handling and a practical
prompt-to-recipe mapping. Human-oriented docs live in `README.md` and
`SKILL.md`.

---

## 1. The contract

A **recipe** is a JSON object with a `kind` of `sfx`, `music` or `scene`.
The engine validates it, renders audio deterministically and returns:

- `audio`: float32 stereo numpy array (`samples × 2`)
- `sr`: sample rate
- `meta`: kind, seed, duration, analysis, score/music title, warnings

Interfaces:

| Interface | Call | Output |
| --- | --- | --- |
| CLI | `sonicforge render recipe.json --out out.wav` | file |
| Python | `render_recipe(recipe)` → `(audio, sr, meta)` | array |
| SDK | `SonicForge().recipe(recipe)` → `AudioBuffer` | buffer |
| HTTP | `POST /v1/render` | WAV/JSON |
| MCP | `sonicforge_render` tool | path + JSON |

The same recipe works everywhere. Do not build different payloads per
interface; build the recipe once and serialize it.

---

## 2. Recipe schema

### 2.1 `kind: "sfx"`

```json
{
  "kind": "sfx",
  "seed": 7,
  "sr": 48000,
  "duration": 1.2,
  "sfx": {
    "name": "impact_deep",
    "description": "deep wet stone impact with glassy debris",
    "duration": 1.2,
    "intensity": 1.0,
    "params": {"material": "stone", "size": 1.4, "brightness": 0.9}
  }
}
```

Rules:

- Provide `sfx.name` **or** `sfx.description`.
- If both, `name` wins; unknown name + description falls back to description.
- `sfx.duration` overrides the generator default; `duration` at top level is
  also accepted.
- `intensity` 0.05–2.0 scales the output before safety normalization.
- `params` are generator overrides. Unknown keys are ignored by generators
  (they accept `**_`), so agents can pass extra tuning without validation
  errors.

### 2.2 `kind: "music"`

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
       "gain_db": -5, "pan": 0.0, "reverb": 0.4, "delay": 0.0}
    ]
  }
}
```

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `genre` | string | `cinematic_score` | 25 genres; fuzzy matching |
| `mood` | string | `epic` | 56 moods |
| `duration` | number | 30 | seconds; exact render length |
| `tempo` | number | genre range | BPM |
| `key` | string | weighted random | `D`, `F#`, `Bb`, `Dm` |
| `scale` | string | genre/mood | 22 scales |
| `energy` | number | genre/mood | 0.05–1.2 |
| `density` | number | genre/mood | 0.05–1.1 |
| `brightness` | number | genre/mood | 0–1 |
| `structure` | number[6] | genre arc | intro/build/main/break/main-2/outro |
| `instruments` | object[] | genre palette | override roles/gains/pan |
| `lufs` | number | genre | final loudness target (engine support) |
| `stems` | bool | false | CLI/SDK/MCP flag; not in schema |

`instruments` entries:

```json
{
  "name": "strings",
  "instrument": "string_pad",
  "role": "pad",
  "gain_db": -5,
  "pan": 0.0,
  "reverb": 0.4,
  "delay": 0.0,
  "sidechain": false,
  "low": 48,
  "high": 76,
  "register": [60, 86],
  "rate": 0.25,
  "pattern": "up",
  "params": {}
}
```

Roles: `pad`, `bass`, `drums`, `arp`, `lead`, `keys`, `texture`, `hit`.
Unknown roles fall back to melody.

### 2.3 `kind: "scene"`

```json
{
  "kind": "scene",
  "seed": 3,
  "sr": 48000,
  "scene": {
    "duration": 20,
    "music": {"genre": "horror", "mood": "eerie", "duration": 20},
    "events": [
      {"at": 2.0, "sfx": "whoosh", "gain": 0.8, "duration": 0.6},
      {"at": 5.0, "desc": "deep boom", "gain": 0.6},
      {"at": 12.0, "sfx": "ui_notification", "gain": 0.5, "params": {}}
    ],
    "duck": 0.4,
    "lufs": -18
  }
}
```

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `duration` | number | 30 | seconds |
| `music` | object/bool | none | `true` = default cue; object = nested music recipe |
| `events` | object[] | [] | timed SFX |
| `duck` | number | 0 | 0–1, ducks music under SFX |
| `lufs` | number | none | optional final loudness target |

Event fields:

| Field | Required | Notes |
| --- | --- | --- |
| `at` | yes | seconds, >= 0 |
| `sfx` | one of sfx/desc | named SFX |
| `desc` / `description` | one of sfx/desc | free-text grammar |
| `gain` | no | 0–2, default 1 |
| `duration` | no | seconds |
| `params` | no | generator overrides |

### 2.4 Validation rules

- `kind` must be `sfx`, `music` or `scene`.
- `sr` 8000–192000; default 48000.
- `duration` > 0 and ≤ 3600.
- SFX needs a name or description.
- Scene events need `at` and `sfx` or `desc`.
- Unknown extra fields are preserved; they do not fail validation.

Errors are `ValueError` with actionable messages. CLI prints `error: ...` and
exits 2. HTTP returns 400 with `{"error": "..."}`. MCP returns `isError: true`
with the message.

---

## 3. Determinism

- Every random draw is seeded from `seed` + a stable salt.
- Same recipe + seed + sample rate + version = bit-identical audio and WAV
  bytes (dither is seeded).
- `seed=0,1,2...` generates variations of the same brief.
- Keep `seed` stable in production assets; do not use time-based randomness.
- IR caches key on rounded params, so cache hits are deterministic.
- Float32/float64 differences across numpy versions can theoretically alter
  the last bits; pin numpy/scipy versions for bit-exact CI.

---

## 4. Interfaces

### 4.1 CLI

```bash
sonicforge sfx impact --duration 1.2 --seed 42 --out hit.wav
sonicforge sfx --desc "deep wet stone impact" --out hit.wav
sonicforge bgm --genre epic_trailer --mood heroic --duration 30 --out cue.wav
sonicforge bgm --genre trap --duration 20 --stems stems/ --lufs -14 --out trap.wav
sonicforge scene --duration 20 --events '[...]' --music '{"genre":"horror"}' --duck 0.4 --out scene.wav
sonicforge render recipe.json --out out.wav --stems stems/
sonicforge analyze out.wav
sonicforge capabilities --out caps.json
sonicforge catalog --tag impact
sonicforge serve --host 127.0.0.1 --port 8080
sonicforge mcp
```

`--json` prints machine-readable metadata; `--quiet` suppresses the summary.
`--format wav|flac|ogg|mp3|opus`, `--bitrate 192k`, `--bits 16|24|32`.

### 4.2 Python

```python
from sonicforge import SonicForge, render_recipe, analyze, export_audio

sf = SonicForge(sr=48000, default_seed=0)

buf = sf.sfx("impact", duration=1.2, seed=42)      # AudioBuffer
buf.save("hit.wav", fmt="mp3", bitrate="192k")
print(buf.analyze())

audio, sr, meta = render_recipe(recipe)
export_audio("out.wav", audio, sr, "wav", bits=24)
print(meta["analysis"])
```

`AudioBuffer` exposes `.data`, `.sr`, `.duration`, `.meta`, `.save()`,
`.analyze()`, `.wav_bytes()`, `len()`, `np.array(buf)`.

### 4.3 HTTP

Start:

```bash
sonicforge serve --host 127.0.0.1 --port 8080
```

Health:

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/capabilities
curl -s http://127.0.0.1:8080/v1/catalog
```

SFX (WAV):

```bash
curl -s -X POST 'http://127.0.0.1:8080/v1/sfx' \
  -H 'Content-Type: application/json' \
  -d '{"name":"impact","duration":1.0,"seed":42}' --output hit.wav
```

SFX metadata:

```bash
curl -s -X POST 'http://127.0.0.1:8080/v1/sfx?meta=1' \
  -H 'Content-Type: application/json' \
  -d '{"name":"impact","duration":1.0,"seed":42}'
```

Music (MP3):

```bash
curl -s -X POST 'http://127.0.0.1:8080/v1/bgm?format=mp3' \
  -H 'Content-Type: application/json' \
  -d '{"genre":"epic_trailer","mood":"heroic","duration":30,"seed":7}' \
  --output cue.mp3
```

Scene:

```bash
curl -s -X POST 'http://127.0.0.1:8080/v1/scene' \
  -H 'Content-Type: application/json' \
  -d '{"duration":20,"events":[{"at":2,"sfx":"whoosh"}],"duck":0.4}' \
  --output scene.wav
```

Full recipe:

```bash
curl -s -X POST 'http://127.0.0.1:8080/v1/render' \
  -H 'Content-Type: application/json' \
  -d @recipe.json --output out.wav
```

Headers on audio responses:

- `X-SonicForge-Version`
- `X-SonicForge-Duration`
- `X-SonicForge-LUFS`
- `X-SonicForge-TruePeak`
- `Content-Disposition`

Limits: body ≤ 8 MB; duration ≤ 3600 s; CORS `*`.

### 4.4 MCP

Run `sonicforge mcp` and point the agent at it. The server speaks JSON-RPC 2.0
over stdio (newline-delimited; Content-Length framing is also accepted).

`initialize` response:

```json
{"protocolVersion":"2024-11-05","capabilities":{"tools":{}},
 "serverInfo":{"name":"sonicforge","version":"1.0.0"}}
```

`tools/list` returns:

| Tool | Arguments |
| --- | --- |
| `sonicforge_sfx` | `name`, `description`, `duration`, `intensity`, `seed`, `params`, `save_path` |
| `sonicforge_bgm` | `genre`, `mood`, `duration`, `seed`, `tempo`, `key`, `scale`, `energy`, `density`, `brightness`, `structure`, `stems`, `stem_dir`, `save_path` |
| `sonicforge_scene` | `duration`, `events`, `music`, `duck`, `seed`, `save_path` |
| `sonicforge_render` | `recipe`, `save_path` |
| `sonicforge_analyze` | `path` |
| `sonicforge_capabilities` | — |

Tool results are JSON text with `path`, `analysis`, `warnings`, and for music
`title`/`score_summary`. Audio is written to `save_path` or the cwd; it is not
returned as base64, to keep tool messages small.

Example tool call:

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{
  "name":"sonicforge_sfx",
  "arguments":{"name":"impact","duration":0.8,"seed":42,
               "save_path":"/tmp/hit.wav"}}}
```

### 4.5 Other languages

Node/JavaScript:

```javascript
import { execFileSync } from "node:child_process";
const meta = JSON.parse(execFileSync("sonicforge", [
  "sfx", "impact", "--duration", "0.8", "--seed", "42",
  "--out", "hit.wav", "--json"
], { encoding: "utf8" }));
console.log(meta.analysis.lufs);
```

Go:

```go
package main
import ("bytes"; "fmt"; "net/http")
func main() {
  body := bytes.NewBufferString(`{"name":"impact","duration":1,"seed":42}`)
  resp, _ := http.Post("http://127.0.0.1:8080/v1/sfx?meta=1", "application/json", body)
  fmt.Println(resp.Status)
}
```

Rust:

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = reqwest::blocking::Client::new();
    let v: serde_json::Value = client
        .post("http://127.0.0.1:8080/v1/sfx?meta=1")
        .json(&serde_json::json!({"name":"impact","duration":1.0,"seed":42}))
        .send()?.json()?;
    println!("{}", v);
    Ok(())
}
```

Bash:

```bash
curl -s -X POST 'http://127.0.0.1:8080/v1/bgm?meta=1' \
  -H 'Content-Type: application/json' \
  -d '{"genre":"lofi_hiphop","mood":"chill","duration":20}' | jq '.analysis.lufs'
```

Java, C#, Ruby, PHP examples are in `examples/`.

---

## 5. Prompt-to-recipe mapping

When an agent receives a creative brief, map it like this:

| Brief | Recipe |
| --- | --- |
| "epic trailer music, 30 seconds, heroic" | `music` + `epic_trailer` + `heroic` + 30 |
| "lofi beat for a study video, 2 minutes" | `music` + `lofi_hiphop` + `chill/nostalgic` + 120 |
| "horror ambience with a door slam at 5s" | `scene` + `horror/eerie` + event at 5s |
| "deep cinematic impact with debris" | `sfx.description` = exact text |
| "magic reveal, bright, 1 second" | `sfx.description` = "bright magic shimmer riser" |
| "UI confirm sound" | `sfx.name` = `ui_confirm` |
| "footsteps on snow, 6 variations" | loop `footstep_snow`, seeds 0–5 |
| "trap 808 with stems" | `bgm --genre trap --stems ...` |
| "rain + fire + forest" | `scene` with three ambience events, or layer_sfx |
| "sub boom" | `sub_drop` / `deep_boom` |

Rules of thumb:

- **Use named SFX** when the name matches; it is faster and more predictable.
- **Use descriptions** when the brief is novel; the grammar handles adjectives.
- **Use music** for beds/cues; use **scene** when SFX must land at times.
- **Use `structure`** to control the energy arc; 6 numbers.
- **Use `duck` 0.3–0.6** when narration/SFX must sit on top.
- **Use `--lufs`** for delivery targets; otherwise genre defaults are used.

### 5.1 Prompt → fields cheat sheet

| Words in prompt | Field |
| --- | --- |
| epic, heroic, dark, tense, sad, happy, chill, aggressive... | `mood` |
| cinematic, trailer, hip-hop, trap, lofi, synthwave, house, techno, dnb, jazz, rnb, afrobeats, rock, folk, drill, classical, ambient, horror, meditation, cyberpunk, western, fantasy, vlog | `genre` |
| 30s, 1min, 2min | `duration` |
| fast/slow | `tempo` or mood |
| bright/dark | `brightness` |
| sparse/dense | `density` |
| drop/breakdown/build | `structure` |
| in D minor, F# major | `key` + `scale` |
| stems | `--stems` |
| under narration | `duck` 0.4–0.6, lower LUFS |

---

## 6. Scene design

### 6.1 Timing

- `at` is absolute seconds from the start of the scene.
- SFX can overlap; the engine sums them.
- Music is rendered for the scene duration; if a nested music recipe has a
  different duration, it is trimmed/padded to the scene duration.
- `duck` ducks the music under the SFX envelope; 0.4 is a good default for
  narration, 0.6–0.8 for strong hits.
- Leave 0.3–0.8 s after the last event for reverb tails.

### 6.2 Patterns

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

### 6.3 Video sync workflow

1. Export a rough cut or a list of timestamps (SRT/EDL).
2. Map each visual event to an SFX: cut → whoosh, hit → impact, UI → click,
   reveal → riser/chime.
3. Render a scene with music + events.
4. Import the WAV into the NLE; nudge events by frames if needed.
5. If the picture changes, re-render the same recipe with the new `at` values;
   the music seed stays stable.

---

## 7. Quality checks for agents

After every render, inspect `meta["analysis"]`:

| Field | Check |
| --- | --- |
| `lufs` | music: target ±2; SFX: no fixed target |
| `true_peak_dbtp` | ≤ −1.0 for delivery |
| `peak_dbfs` | ≤ 0; ideally ≤ −1 |
| `spectral_centroid_hz` | > 200 for most music; 1000+ for bright SFX |
| `spectral_edge_99_hz` | > 2k for full-range music; < 1k indicates mud |
| `stereo_correlation` | 0.2–0.9 for music; near 1 for mono SFX |
| `dc_offset` | < 0.001 |
| `crest_factor_db` | 8–20 dB; very low means over-compressed |

If a render fails a check:

- Mud → high-pass tracks, reduce sub bass gain, increase `brightness`.
- Harsh → lower `brightness`, reduce 2–5 kHz, add gentle limiter.
- Too quiet → raise `--lufs` or reduce dynamic range.
- Clipping → true peak safety should cap; if not, update/report.
- Robotic → increase humanization (swing/jitter) or change seed.

### 7.1 Loudness targets

| Use | LUFS | True peak |
| --- | ---: | ---: |
| YouTube/web | −14 | −1 dBTP |
| Podcast | −16 to −19 | −1 dBTP |
| Film/trailer | −14 to −18 | −1 dBTP |
| Game | −16 to −20 | −1 dBTP |
| Meditation | −18 to −20 | −2 dBTP |

---

## 8. Error handling and retries

- Render failures are deterministic for a given recipe; retrying the same
  input will fail the same way. Fix the recipe instead of retrying blindly.
- HTTP 400 → bad JSON/validation; 500 → internal. Report recipe + seed + version.
- MCP tool errors return `isError: true`; do not retry without changing input.
- Disk full / permission errors on `save_path` → choose a writable path.
- ffmpeg missing → use WAV or install ffmpeg.
- Timeout on long cues → split into chapters, render at 44.1 kHz, use 16-bit.

### 8.1 Batch strategy

- Keep one process warm; import costs are amortized.
- Use a thread/process pool of 1–2 on 2 CPU; each render is CPU-bound.
- Cache by `(recipe, seed, sr, version)`; WAV files are deterministic.
- For 100+ SFX, render at 44.1 kHz and export 16-bit; skip MP3 previews unless
  needed.
- For long BGM, render 30–60 s and loop in the editor, or split chapters.

---

## 9. Security and privacy

- No network calls at render time; no telemetry.
- No credentials are read. Do not put API keys in recipes or paths.
- HTTP server binds `127.0.0.1` by default; bind `0.0.0.0` only behind a
  firewall/proxy you control.
- Validate `save_path` if you expose the HTTP/MCP server to untrusted users;
  restrict writes to a workspace directory.
- Generated audio is yours; code is MIT.

---

## 10. Minimal agent loop

```python
import json, subprocess
from pathlib import Path

def render(recipe: dict, out: Path) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(
        ["sonicforge", "render", "-", "--out", str(out), "--json"],
        input=json.dumps(recipe), text=True, capture_output=True, check=True)
    return json.loads(p.stdout)

recipe = {
    "kind": "scene",
    "seed": 3,
    "scene": {
        "duration": 20,
        "music": {"genre": "horror", "mood": "eerie"},
        "events": [{"at": 2.0, "sfx": "whoosh", "gain": 0.7}],
        "duck": 0.4,
    },
}
meta = render(recipe, Path("out/scene.wav"))
assert meta["analysis"]["true_peak_dbtp"] <= -1.0
```

For higher throughput, use the Python SDK in-process and `render_recipe`.

---

## 11. Reference

- Full capability catalog: `sonicforge capabilities`
- SFX catalog: `sonicforge catalog`
- Genre/mood catalog: `GET /v1/genres` or `sonicforge capabilities`
- Schema: `render/schema.py`, `schema_help()`
- Tests: `tests/`
- Docs: `README.md`, `SKILL.md`, `docs/`
