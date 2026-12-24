# SonicForge Viral Showcase Samples

Ready-to-listen MP3 previews rendered directly by SonicForge (48 kHz, 192 kbps) with zero external audio samples. Every BGM track includes a matching `markers/*.json` file containing beat, bar, drop, section, and FX timestamps for video-editor sync.

- **SFX (`sfx/`)**: 18 creator & meme staples (`vine_boom`, `bass_boost_hit`, `whoosh_hit`, `whip_pan`, `glitch_transition`, `tape_stop`, `cash_register`, `subscribe_bell`, `bruh_horn`, `sad_trombone`, `sparkle_magic`, `tada_fanfare`, `thunder_crack`, `power_chord_hit`, `slot_jackpot`, `drum_roll`, `riser_tension`, `bonk_hit`).
- **BGM (`bgm/`)**: 12 social-media genres (`phonk`, `brazilian_phonk`, `future_bass`, `meme_phonk`, `fitness_hype`, `sad_lofi`, `luxury_fashion`, `horror_trailer`, `cooking_jazz`, `study_piano`, `synthwave_drive`, `indie_travel`), mastered to streaming LUFS targets with true-peak ISP limiting (`≤ -1.0 dBTP`).
- **Sync Markers (`markers/`)**: JSON timestamps aligned to each cue's BPM, drops, risers, and hits.
- **Metrics (`manifest.json`)**: Measured LUFS, true peak (dBTP), DC offset, spectral centroid, and stereo correlation for every preview.
