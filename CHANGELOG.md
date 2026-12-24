# Changelog

All notable changes to SonicForge are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-25

First public release.

### Added

- 249 named procedural sound effects across impacts, whooshes, risers,
  explosions, footsteps, UI, weapons, energy, vehicles, creatures, ambiences,
  textures, stingers, foley and drums.
- Free-text generative SFX grammar with 207 category words, 24 materials and
  56 modifiers; unlimited unique sounds per seed.
- 25 genre engines, 56 moods, 22 scales, 14 drum styles and 40 synthesized
  instruments.
- Functional chord progressions, voice leading, motif melodies, walking/sync
  bass, 14 drum languages, humanized timing and velocity.
- Six-part arrangement arc, per-track automation, FX plan, stems.
- Recipe schema for `sfx`, `music` and `scene`; validation and actionable errors.
- CLI, Python SDK, HTTP API, MCP server, JSON recipe interface.
- WAV 16/24/32-bit, FLAC, OGG, MP3 and Opus export (ffmpeg for compressed).
- BS.1770-style LUFS metering, LRA, true-peak measurement, true-peak-safe
  mastering, spectral analysis, stereo correlation and DC checks.
- Synthetic convolution reverbs (room, chamber, hall, plate, spring, tunnel,
  cathedral), delay, chorus/flanger, compressor, limiter and sidechain.
- 96-test suite, CI workflow, Dockerfile, Makefile, publish/release scripts.
- Sample pack: 16 SFX and 8 music cues, WAV + MP3, manifest with measurements.
- Comprehensive docs: README, SKILL.md, architecture, agent guide, DSP notes,
  quality report, cookbook, video playbook and API reference.
- Examples in Python, Node, Go, Rust, Bash, Java, C#, Ruby and PHP.

### Notes

- First public API; recipe fields are additive. Breaking changes will increment
  the major version.
- Generated audio is covered by the MIT license; no samples or third-party
  audio are included.
