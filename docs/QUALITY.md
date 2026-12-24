# Quality Report — SonicForge 1.0.0

This report is **objective measurement**, not a listening test. It documents
the shipped sample pack so you can verify claims, reproduce the numbers and set
your own acceptance criteria.

All files were rendered with `scripts/generate_samples.py` at 44.1 kHz, stereo,
16-bit WAV; MP3 previews at 192 kbps. Raw data: [`samples/manifest.json`](../samples/manifest.json).

---

## 1. Measurement method

- **LUFS**: BS.1770-style K-weighting (+4 dB shelf at 1681.97 Hz, then 38.13 Hz
  high-pass), 400 ms blocks with 75% overlap, absolute −70 LUFS and relative
  −10 LU gating. The RBJ biquad approximation of the K-weighting filters is
  used; this is within a fraction of a dB of reference implementations for
  broadband material.
- **True peak**: 4× Fourier oversampling, maximum absolute sample, reported in
  dBTP.
- **Peak/RMS**: sample peak and RMS in dBFS.
- **LRA**: 95th minus 10th percentile of 3 s short-term loudness.
- **Spectral centroid**: power-weighted mean frequency of the mono spectrum.
- **Spectral edge 99**: frequency below which 99% of spectral energy lies.
- **Stereo correlation**: Pearson correlation of L/R.
- **DC offset**: maximum absolute mean per channel.

Measurements are computed by `sonicforge.render.export.analyze`.

---

## 2. Sound effects

| File | Seed | s | LUFS | dBTP | Peak | Centroid | Edge99 | Corr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| impact_deep | 201 | 1.2 | -17.76 | -0.45 | -0.45 | 606.3 | 12800.8 | 0.986 |
| whoosh_blade | 202 | 0.7 | -11.71 | -0.85 | -1.41 | 3345.1 | 19672.9 | 0.809 |
| explosion_big | 203 | 2.2 | -19.48 | -0.40 | -0.45 | 209.5 | 2976.8 | 0.927 |
| footstep_gravel | 204 | 0.5 | -17.50 | -1.34 | -1.41 | 3385.5 | 12696.0 | 0.996 |
| ui_confirm | 205 | 0.4 | -14.69 | -4.44 | -4.44 | 1142.6 | 2350.0 | 0.973 |
| chime_magic | 206 | 1.4 | -14.16 | -1.92 | -1.94 | 1368.6 | 4193.6 | 0.779 |
| gunshot_shotgun | 207 | 1.2 | -20.94 | -1.88 | -2.79 | 686.8 | 20509.2 | 0.877 |
| laser_plasma | 208 | 0.6 | -12.44 | -1.66 | -1.66 | 2449.7 | 8985.0 | 0.847 |
| texture_glass_shatter | 209 | 1.0 | -14.02 | -1.71 | -1.94 | 3758.7 | 12494.0 | 0.848 |
| foley_door_close | 210 | 0.8 | -20.74 | -2.49 | -2.50 | 204.0 | 603.8 | 0.935 |
| braam | 211 | 2.2 | -14.18 | -0.44 | -0.45 | 168.7 | 1539.5 | 0.776 |
| sub_drop | 212 | 1.4 | -7.48 | -0.45 | -0.45 | 71.8 | 111.4 | 1.000 |
| creature_roar | 213 | 1.2 | -12.66 | -0.91 | -0.92 | 368.5 | 1906.7 | 0.659 |
| ambience_rain | 214 | 5.0 | -13.37 | -2.16 | -2.50 | 4570.3 | 12632.4 | 0.007 |
| ambience_fire | 215 | 5.0 | -18.24 | -2.27 | -2.50 | 773.2 | 16571.6 | 0.002 |
| ambience_forest | 216 | 5.0 | -15.58 | -2.42 | -2.50 | 709.6 | 3833.0 | 0.146 |

### Interpretation

- **No clipping.** All SFX true peaks are ≤ −0.40 dBTP, sample peaks ≤ −0.45 dBFS.
- **Natural dynamics.** One-shots range from −7.5 LUFS (sub drop) to −20.9 LUFS
  (shotgun). This is intentional: short transient sounds have high crest
  factors; forcing them all to −14 LUFS would flatten them.
- **Broadband where expected.** Whooshes, footsteps, glass, rain and fire have
  centroids 700–4600 Hz and 99% edges 3.8–19.7 kHz. Deep impacts, braams and
  sub drops are intentionally low-centroid (60–210 Hz) with enough edge energy
  to avoid a dull sine-only boom.
- **Stereo.** Ambiences are decorrelated (correlation ~0–0.15); impacts are
  near-mono (0.93–1.0) for translation; whooshes/chimes are moderately wide.

---

## 3. Music cues

| File | Seed | s | LUFS | dBTP | Peak | Centroid | Edge99 | Corr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cinematic_score_epic | 301 | 18.0 | -16.00 | -3.70 | -3.71 | 341.8 | 2413.8 | 0.530 |
| epic_trailer_heroic | 302 | 18.0 | -13.62 | -1.00 | -1.05 | 439.2 | 7161.7 | 0.474 |
| hip_hop_chill | 303 | 18.0 | -14.77 | -1.00 | -1.15 | 280.5 | 4142.7 | 0.867 |
| trap_aggressive | 304 | 18.0 | -14.86 | -1.00 | -2.00 | 473.9 | 12041.8 | 0.850 |
| lofi_hiphop_nostalgic | 305 | 18.0 | -16.91 | -1.00 | -1.13 | 315.0 | 3512.7 | 0.855 |
| synthwave_futuristic | 306 | 18.0 | -14.92 | -1.00 | -1.19 | 396.4 | 5008.4 | 0.643 |
| ambient_dreamy | 307 | 18.0 | -18.00 | -5.66 | -5.66 | 405.9 | 3990.4 | 0.315 |
| horror_eerie | 308 | 18.0 | -18.00 | -4.99 | -4.99 | 195.2 | 1754.7 | 0.452 |

### Interpretation

- **Delivery-safe.** Every music cue has true peak ≤ −1.00 dBTP. Trap has a
  sample peak of −2.0 dBFS and an intersample peak of −1.0 dBTP; the true-peak
  safety pass is doing its job.
- **Loudness targets.** Cinematic −16.0, trailer −13.6, hip-hop −14.8,
  trap −14.9, lo-fi −16.9, synthwave −14.9, ambient −18.0, horror −18.0.
  These match the genre profiles within ±1 LU.
- **Spectral balance.** Cinematic and horror are intentionally dark (centroid
  195–342 Hz, edge 1.8–2.4 kHz); trap/synthwave are bright (edge 12.0/5.0 kHz);
  ambient sits in between. The centroid is not a quality score; it is a mix
  descriptor.
- **Width.** Cinematic/trailer are wide (correlation 0.47–0.53); hip-hop/lo-fi
  are tighter (0.85–0.87), as expected for sample-free boom-bap and lo-fi.
- **Dynamic range.** LRA 2.4–4.1 LU depending on genre; ambient/horror have
  the most movement, trailer/synthwave the least.

---

## 4. What the numbers do not prove

- They do not prove "better than a studio" or "better than an AI model."
  Perceived quality, arrangement, taste and fit-for-purpose require listening.
- They do not measure harmonic distortion, transient fidelity or intermodulation
  in the way a lab analyser would.
- They do not catch every click, phase issue or mono-compatibility problem.
  The test suite covers shape, finiteness, peak, stereo and reproducibility;
  human listening is still required.
- LUFS values are approximate (RBJ K-weighting approximation), not a certified
  meter.

Use them as guardrails: no clipping, target loudness, expected spectral tilt,
and reproducibility.

---

## 5. Reproduce

```bash
python scripts/generate_samples.py
sonicforge analyze samples/bgm/cinematic_score_epic.wav
sonicforge analyze samples/sfx/impact_deep.wav
```

Or in Python:

```python
import json
from sonicforge.render.export import analyze
from sonicforge.core.util import read_wav

x, sr = read_wav("samples/bgm/epic_trailer_heroic.wav")
print(analyze(x, sr))
```

---

## 6. Acceptance criteria used for this release

| Check | Criterion | Result |
| --- | --- | --- |
| Finite audio | no NaN/Inf | pass (all samples + tests) |
| No clipping | sample peak ≤ 0 dBFS | pass |
| True peak | music ≤ −1 dBTP | pass |
| DC offset | < 0.001 | pass |
| Stereo | 2 channels, no channel swap | pass |
| Duration | within 1 sample of requested | pass |
| Loudness | within ±2 LU of genre target | pass (music) |
| Reproducibility | same seed = same audio | pass (deterministic) |
| Tests | 96/96 | pass |

---

## 7. Known quality limits

- **Sub-heavy one-shots.** `sub_drop` and `braam` are intentionally low; do not
  judge them by spectral centroid.
- **Synthetic reverb.** IRs are algorithmic, not measured from real spaces.
  They sound plausible, but a real plate/hall IR will have different
  early-reflection detail.
- **Instruments are approximations.** Piano/guitar/choir are designed for a mix,
  not a solo recital. Layer with real instruments for featured solos.
- **No listening test in CI.** CI checks measurable properties; taste is yours.
- **Sample rates.** 44.1 kHz is fine for web; 48 kHz/24-bit for film. Avoid
  resampling a 44.1 kHz master to 48 kHz for delivery; render at the target rate.
