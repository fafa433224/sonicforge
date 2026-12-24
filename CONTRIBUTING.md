# Contributing

Thanks for helping improve SonicForge. The project is intentionally
dependency-light, sample-free and deterministic; please keep those properties.

## Development setup

```bash
git clone <your-repository-url>
cd sonicforge
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Requirements: Python 3.10+, numpy, scipy. `ffmpeg` optional for compressed
export; `soundfile`/`matplotlib` are dev extras.

## Ground rules

- **No samples.** Do not add audio files to the synthesis path. New sounds
  must be generated from oscillators, noise, math or algorithms.
- **No network at render time.** No downloads, no API calls, no telemetry.
- **Determinism.** Every random draw must use a seeded RNG. No `random` module,
  no time-based seeds, no global state.
- **CPU/RAM friendly.** Default renders should work on 2 CPU / 4 GB RAM.
  Avoid per-sample Python loops; vectorise with numpy/scipy.
- **Backward-compatible recipes.** Add fields; do not rename or remove without
  a major version and a changelog entry.

## Adding a sound effect

1. Write a generator in `sonicforge/sfx/library.py` with the signature
   `(sr=SR_DEFAULT, seed=0, dur=<default>, *, ..., **_)`.
2. Register it: `_sfx("name", fn, ["tag"], **params)`.
3. Add an alias if useful: `_alias("short", "name")`.
4. Add a test in `tests/test_sfx.py` that checks shape, finiteness,
   non-silence and peak.

## Adding an instrument

1. Implement `(freq, dur, sr, vel, seed, **_) -> np.ndarray` in
   `sonicforge/music/instruments.py`.
2. Add it to `INSTRUMENTS` (or `DRUM_INSTRUMENTS`).
3. Use it in a genre palette and add a short render test.

## Adding a genre

1. Add a profile to `sonicforge/music/genres.py` with tempo range, scale,
   drums, bass, sevenths, energy/density/brightness, reverb, LUFS, sidechain,
   melody register, instruments, master and arc.
2. Add moods if needed in `MOODS`.
3. Add a 3–5 s render test in `tests/test_music.py`.

## Adding a recipe field

1. Extend `SCHEMA` in `sonicforge/render/schema.py`.
2. Validate it in `validate_recipe`.
3. Consume it in `render_recipe` / `render_score` / `compose`.
4. Update `docs/API.md`, `SKILL.md`, and add a test.

## Code style

- Python 3.10+; type hints where they clarify.
- Keep functions short and documented; docstrings explain parameters.
- Use `black`-compatible formatting (line length 100) and `ruff` if available.
- No emojis in code or docs.
- English in code and docs; audio content is language-free.

## Tests

```bash
pytest                 # full suite (~29 s)
pytest tests/test_sfx.py
pytest tests/test_music.py
```

Every PR should keep the suite green. Add a test for any new behavior. For
DSP changes, add a measurable assertion (shape, peak, finiteness, spectral
tilt, loudness).

## Documentation

Update the relevant doc when behavior changes:

- `README.md` — overview, quickstart, samples.
- `SKILL.md` — agent capability map.
- `docs/API.md` — interfaces and fields.
- `docs/AGENT_GUIDE.md` — recipe usage and agent patterns.
- `docs/ARCHITECTURE.md` — module/data-flow changes.
- `docs/DSP_NOTES.md` — synthesis/mastering changes.
- `docs/QUALITY.md` — measured claims.
- `docs/COOKBOOK.md`, `docs/VIDEO_PLAYBOOK.md` — recipes.

Do not make quality claims you have not measured. Use `sonicforge analyze` and
record the numbers.

## Pull request checklist

- [ ] Tests pass (`pytest`).
- [ ] New behavior has a test.
- [ ] No samples, no network calls, no credentials.
- [ ] Deterministic; seeded RNG only.
- [ ] Docs updated.
- [ ] `CHANGELOG.md` entry for user-facing changes.
- [ ] No unrelated formatting churn.
- [ ] License/attribution unchanged.

## Reporting bugs

Include:

- SonicForge version (`sonicforge version`)
- Python/numpy/scipy versions
- Command or recipe + seed
- Expected vs actual
- Whether it is reproducible

## License

By contributing, you agree that your contributions are licensed under the MIT
License. Generated audio is yours; the project claims no ownership of it.
