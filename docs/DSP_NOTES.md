# DSP Notes

This is the technical companion to the code. It explains the synthesis and
mastering choices well enough to debug, extend or audit them. No fake
references: the named papers/standards below are real; URLs are omitted unless
they are stable official pages.

---

## 1. Signal representation

- Internal buffers: float64 during summing, float32 at track boundaries.
- Stereo arrays: `(samples, 2)`; mono: `(samples,)`.
- Default sample rate: 48 kHz; CD/web export 44.1 kHz; film 48 kHz/24-bit.
- Peak safety: final limiter ceiling 0.95, then true-peak safety at −1 dBTP.
- Dither: TPDF (two uniform ±0.5 LSB draws) for 16/24-bit WAV.
- DC: every SFX passes an 18 Hz high-pass; mix buses high-pass at 22–28 Hz.

---

## 2. Oscillators

### 2.1 PolyBLEP saw/square

A naive sawtooth `2·phase − 1` has a discontinuity at the phase wrap, which
aliases badly at high notes. PolyBLEP corrects the discontinuity with a
second-order polynomial:

```
blep(t) = 2t − t² − 1          for t ∈ [0, 1)
blep(t) = t² + 2t + 1          near t = 1
```

The saw is `2p − 1 − blep(p, dt)` with `dt = f/fs`. A square is the difference
of two saws offset by half a period. Triangle and pulse are synthesized
additively (odd harmonics, 1/k²; rectangular Fourier series) to stay band-limited
at low frequencies.

Reference: Välimäki & Huovilainen, *Antialiasing Oscillators in Subtractive
Synthesis* (IEEE Signal Processing Magazine, 2007).

### 2.2 Additive

For a harmonic series:

```
x(t) = Σ_k a_k · sin(2π k f t (1 + B(k²−1)) + φ_k)
```

- `a_k = 1/k^rolloff` times formant weights.
- `B` is inharmonicity (piano ≈ 0.00035, bells ≈ 0.001–0.01).
- `φ_k` is a seeded random phase per harmonic; this prevents all partials from
  lining up and sounding static.
- Formant weighting is a Gaussian in frequency around each formant
  `(f, bandwidth, gain)`.

### 2.3 FM

Two/three-operator phase modulation:

```
y(t) = sin(2π f t + Σ_i I_i(t) · sin(2π r_i f t + ψ_i))
```

`I_i(t) = I_i · exp(−t/τ_i)` gives a bright attack that mellows. Ratios near
integers produce bell/EP tones; inharmonic ratios produce metallic/plasma
timbres. Feedback adds grit.

Reference: Chowning, *The Synthesis of Complex Audio Spectra by Means of
Frequency Modulation* (JAES, 1973).

### 2.4 Karplus-Strong

A plucked string is a delay line with a lowpass in the feedback loop. The
implementation uses a sparse feedback comb:

```
y[n] = x[n] + g·y[n−N]
```

with `N = fs/f`, `g = 10^(−3/(2·T·f))` for a 60 dB decay over `T` seconds.
A static lowpass and a body resonance approximate the loop damping. This is
cheap and plucky, not a physical model.

Reference: Karplus & Strong, *Synthesis of Plucked String and Membrane
Vibrations* (CMJ, 1983).

### 2.5 Modal synthesis

A struck object is a sum of decaying sinusoids:

```
y(t) = Σ_m A_m · sin(2π f_m t + φ_m) · exp(−t/τ_m)
```

Material presets define `(ratio, amplitude, decay)` triples:

- stone: (1, 1.58, 2.32, 3.1)
- metal: (1, 2.76, 5.4, 8.9, 13.3)
- glass: (1, 2.3, 4.1, 6.8)
- wood: (1, 2.0, 3.4)
- ice: (1, 2.7, 5.1, 9.3)
- flesh: (1, 1.6, 2.4)

A short noise burst provides the excitation. This is the core of impacts,
glass, metal and timpani.

### 2.6 Granular

Grains are short sinusoidal/noisy windows placed at random times:

```
grain(t) = env(t) · [(1−m)·sin(2π f_g t + φ) + m·noise(t)]
```

`env` is Hann or exponential. Density, grain size, pitch spread, brightness and
pan spread control the texture. Used for debris, rain, shimmer, sparks.

### 2.7 Formant voice

Additive harmonics weighted by 2–3 formant resonances, plus breath noise.
Vowel presets: a, e, i, o, u, ah, oo. Used for choir and creature roars; it is
a texture, not a vocal model.

---

## 3. Noise

White noise is standard normal. Colours are shaped in the frequency domain:

```
X(f) = FFT(white) · shape(f)
shape: pink → 1/√f, brown → 1/f, blue → √f, violet → f
```

This is faster and more statistically stable than time-domain filtering. The
result is normalised to peak 1.0. Ambience beds use independent L/R noises for
true stereo decorrelation.

---

## 4. Envelopes

### 4.1 ADSR

Segments are generated as arrays:

- attack: `linspace(0,1)^curve`
- decay: `1 − (1−s)·smoothstep`
- sustain: constant `s`
- release: `s·linspace(1,0)^curve`

Segment lengths are clamped to the buffer, and the final sample is forced to 0
to avoid clicks.

### 4.2 Percussive

`perc_env` is an exponential decay with a short raised-cosine attack. Used for
drums, impacts and plucks.

### 4.3 LFO

Sine, triangle, saw, square, and sample-and-hold random. LFOs are array-valued,
so stereo modulation requires `[:, None]` to avoid broadcasting both channels
identically.

---

## 5. Filters

All static filters are RBJ biquads (Audio EQ Cookbook):

```
lowpass:  b = ((1−cosω)/2, 1−cosω, (1−cosω)/2), a = (1+α, −2cosω, 1−α)
highpass: b = ((1+cosω)/2, −(1+cosω), (1+cosω)/2)
bandpass: b = (α, 0, −α)
notch:    b = (1, −2cosω, 1)
peaking:  A = 10^(gain/40), b = (1+αA, −2cosω, 1−αA), a = (1+α/A, ...)
shelves:  standard RBJ low/high shelf formulas
```

where `ω = 2π fc/fs`, `α = sinω/(2Q)`. Coefficients are applied as
second-order sections via `scipy.signal.sosfilt` for numerical stability.

### 5.1 Sweeps

`noise`/`whoosh`/`riser` need time-varying cutoffs. The filter is recomputed
per 256-sample block and processed with carried state (`sosfilt(..., zi=zi)`).
This avoids per-sample coefficient updates and is click-free for the sweeps used.

### 5.2 Resonance

`Q` is clamped to a safe range (1e-4 to 20) and cutoff to 5 Hz–0.49·fs. High
`Q` is used for metallic/drum resonances, not for broad tonal shaping.

---

## 6. Waveshaping

- `tanh`: symmetric soft saturation, normalized by `tanh(drive)`.
- `tube`: asymmetric `tanh(drive·(x + asym·x²))` for even harmonics.
- `hard`: clip at 1/drive.
- `fold`: sine folding for aggressive digital grit.

Drive is used on drums, bass, braams and the master bus. Keep it subtle unless
the genre calls for distortion.

---

## 7. Reverb

### 7.1 Synthetic impulse response

For a space of duration `D`:

```
env(t) = exp(−t · 6.9/D)          # −60 dB at D
noiseL/R = independent normal noise
tailL/R = (1−damping)·LP(noise, bright) + damping·LP(noise, dark)
IR = pre_delay · env · tail + early_reflections
IR ← HP(IR, 120 Hz); LP(IR, ~9 kHz); normalise energy to 1
```

Early reflections are sparse taps in the first 70 ms with alternating polarity
and independent L/R positions. Pre-delay separates the dry transient from the
tail. Unit-energy normalisation keeps the wet RMS comparable to dry.

Presets:

| Space | Duration | Damping | Early |
| --- | ---: | ---: | ---: |
| room | 0.8 s | 0.25 | 0.35 |
| chamber | 1.8 s | 0.35 | 0.28 |
| hall | 2.4 s | 0.40 | 0.22 |
| plate | 1.6 s | 0.30 | 0.10 |
| spring | 0.9 s | 0.55 | 0.45 |
| tunnel | 3.0 s | 0.55 | 0.30 |
| cathedral | 4.5 s | 0.60 | 0.18 |

Convolution uses `scipy.signal.fftconvolve`. IRs are cached by rounded params.

### 7.2 Schroeder/Freeverb

Not used in the main path; convolution is simpler, more deterministic and
better sounding for the spaces we need. A cheap Schroeder network would be
preferable for real-time use later.

---

## 8. Dynamics

### 8.1 Compressor

- Detector: maximum-filtered peak envelope over a lookahead window, then
  uniform-filter RMS smoothing.
- Soft knee:

```
gain = 0,                                      L < T − K/2
gain = −(L − T)(1 − 1/R),                      L > T + K/2
gain = −(1/R − 1)(L − T + K/2)²/(2K),          around the knee
```

- Gain smoothing: one-pole release (150–180 ms); attack is handled by lookahead.
- Makeup gain is applied before smoothing.

### 8.2 Limiter

- Peak envelope: maximum filter over `2·lookahead+1` samples.
- Target gain: `min(1, ceiling/peak)`.
- Lookahead hold: minimum filter over the window.
- Release: one-pole smoothing, then `gain = min(smoothed, target)` so release
  never rises above the instantaneous lookahead gain.
- True-peak safety: after sample limiting, measure 4× oversampled peak and scale
  down to −1 dBTP.

This is a feed-forward brickwall limiter, not a clipper.

### 8.3 Sidechain

`duck(x, key, depth, attack, release)` follows the key envelope and applies
`1 − depth·env` to the music. In the mix, the key is a 140 Hz low-pass of the
drum bus, so the kick, not every hat, drives the duck.

---

## 9. Loudness

### 9.1 BS.1770-style meter

K-weighting:

1. High shelf +4 dB at 1681.97 Hz, Q 0.7071.
2. High-pass 38.13 Hz, Q 0.5003.

Block loudness:

```
L = −0.691 + 10 log10(G_L·z_L + G_R·z_R)
```

400 ms blocks, 75% overlap. Gating:

- absolute: blocks below −70 LUFS are discarded;
- relative: blocks below the gated maximum −10 LU are discarded.

Integrated loudness is the energy average of the gated blocks.

### 9.2 True peak

4× Fourier oversampling, then maximum absolute sample. This catches
inter-sample peaks that a sample-peak limiter misses.

### 9.3 Normalization

`normalize_lufs(x, sr, target)` measures, applies `10^((target−L)/20)`, limits,
and returns. The mixdown applies target LUFS, then a true-peak safety pass.

---

## 10. Mixing and mastering chain

```
tracks (float64)
  → high-pass 22–28 Hz
  → gain/pan (constant power)
  → reverb send (convolution, wet only)
  → delay send (feedback, damped, wet only)
  → optional kick-keyed sidechain on bass/pads/keys/arp
  → sum
  → high-pass 24 Hz
  → bus compression (−18 dB, 2.5:1, 6 dB knee, 10 ms/180 ms)
  → high shelf 8 kHz (genre-dependent)
  → fade in 20 ms / out 0.5 s
  → LUFS normalize
  → limiter 0.95
  → true-peak safety −1 dBTP
  → float32 stereo
```

Stems are post-gain/pan/sends, pre-master, so they can be remixed.

---

## 11. Humanization

- Timing jitter: normal distribution, 3–10 ms; reduced on bar downbeats.
- Swing: delay off-grid 16ths by `swing × 0.25` beats.
- Velocity jitter: normal, 4–8%, clamped 0.05–1.0.
- Per-note seed: attack, phase, detune and noise are different every note.
- Detuned unison: ±3–11 cents; slow vibrato 4–7 Hz.
- Fills/rolls: toms, snare rolls, hat rolls every 4 bars.
- Arrangement: 6-part energy arc with per-track automation.

This is the main defense against the "MIDI file" / "robotic" sound.

---

## 12. Determinism

- `make_rng(seed, salt)` uses `SeedSequence([seed, salt_hash])`.
- String salt hash is a stable byte-position sum, not Python `hash`.
- No `random` module, no time-based seeds.
- Dither uses its own seeded RNG.
- IR cache keys are rounded parameters, so cache hits are deterministic.
- Floating-point differences across numpy/scipy versions can alter the last
  bits; pin versions for bit-exact CI.

---

## 13. References

- RBJ Audio EQ Cookbook — biquad formulas.
- Välimäki & Huovilainen (2007) — PolyBLEP/antialiasing oscillators.
- Karplus & Strong (1983) — plucked-string synthesis.
- Chowning (1973) — FM synthesis.
- Schroeder (1962) and Freeverb (Jezar) — artificial reverb.
- ITU-R BS.1770 — loudness and true-peak measurement.
- Moore, *Sound Design* / Roads, *Computer Music Tutorial* — general DSP context.

---

## 14. Audit checklist

- [ ] No sample loading or network calls in the render path.
- [ ] Every generator accepts a seeded RNG; no global random state.
- [ ] Every stereo modulation uses `[:, None]` where needed.
- [ ] Every one-shot fades in/out to avoid clicks.
- [ ] DC offset < 0.001 on all outputs.
- [ ] True peak ≤ −1 dBTP on music.
- [ ] LUFS within ±2 of target.
- [ ] Repeated notes differ (phase/attack/detune).
- [ ] No NaN/Inf; `np.isfinite` checks in tests.
- [ ] Export 16/24/32-bit WAV round-trips.
