"""Low-level utilities: deterministic randomness, buffers, resampling, WAV I/O.

Everything here is dependency-light (numpy + the standard library) and safe to
import from any synthesis module. Audio buffers are numpy arrays shaped
``(samples,)`` for mono or ``(samples, 2)`` for stereo, dtype float32/float64,
normalised to roughly [-1, 1].
"""
from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

SR_DEFAULT = 48_000
SR_CD = 44_100
TWO_PI = 2.0 * math.pi

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


# --------------------------------------------------------------------------------------
# Deterministic randomness
# --------------------------------------------------------------------------------------
def make_rng(seed=None, salt=None) -> np.random.Generator:
    """Return a seeded :class:`numpy.random.Generator`.

    ``seed`` may be an int, a string, ``None`` (random), or any hashable.
    ``salt`` decorrelates independent generators derived from the same seed,
    e.g. one per instrument or layer. Rendering the same seed twice always
    produces bit-identical audio, which is what makes SonicForge reproducible
    and safe for agent workflows.
    """
    if seed is None:
        return np.random.default_rng()
    if isinstance(seed, str):
        seed = sum((i + 1) * ord(c) for i, c in enumerate(seed.encode("utf-8")))
    entropy = [int(seed) & 0xFFFFFFFF]
    if salt is not None:
        if isinstance(salt, str):
            entropy.append(sum((i + 1) * b for i, b in enumerate(salt.encode("utf-8"))) & 0xFFFFFFFF)
        else:
            entropy.append(int(salt) & 0xFFFFFFFF)
    return np.random.default_rng(np.random.SeedSequence(entropy))


def seed_from(*parts) -> int:
    """Mix several scalar/string parts into a stable 64-bit integer seed."""
    h = 0xcbf29ce484222325
    for part in parts:
        data = str(part).encode("utf-8")
        for byte in data:
            h ^= byte
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h & 0x7FFFFFFFFFFFFFFF


# --------------------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------------------
def samples(seconds: float, sr: int) -> int:
    return max(0, int(round(seconds * sr)))


def seconds(n: int, sr: int) -> float:
    return n / float(sr)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def db_to_lin(db: float) -> float:
    return 10.0 ** (db / 20.0)


def lin_to_db(x: float, floor: float = 1e-12) -> float:
    return 20.0 * math.log10(max(abs(float(x)), floor))


def midi_to_freq(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def freq_to_midi(freq: float) -> float:
    return 69.0 + 12.0 * math.log2(max(freq, 1e-9) / 440.0)


def note_to_midi(note: str) -> int:
    """Parse ``"C#"``/``"Eb4"``/``"F#-1"`` to a MIDI note number."""
    note = note.strip()
    if not note:
        raise ValueError("empty note name")
    name = note[0].upper()
    i = 1
    if i < len(note) and note[i] in "#b":
        name += note[i]
        i += 1
    name = name.replace("Db", "C#").replace("Eb", "D#").replace("Gb", "F#").replace(
        "Ab", "G#").replace("Bb", "A#")
    try:
        pc = NOTE_NAMES.index(name)
    except ValueError as exc:
        raise ValueError(f"unknown note {note!r}") from exc
    rest = note[i:]
    if rest and (rest[0] in "+-" or rest[0].isdigit()):
        octave = int(rest)
    else:
        octave = 4
    return 12 * (octave + 1) + pc


def midi_to_note(midi: int) -> str:
    midi = int(round(midi))
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def note_freq(note: str) -> float:
    return midi_to_freq(note_to_midi(note))


# --------------------------------------------------------------------------------------
# Buffer operations
# --------------------------------------------------------------------------------------
def as_stereo(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        return np.stack([x, x], axis=1)
    if x.ndim == 2 and x.shape[1] == 1:
        return np.repeat(x, 2, axis=1)
    if x.ndim == 2:
        return x
    raise ValueError(f"expected 1-D mono or 2-D stereo, got shape {x.shape}")


def to_mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        return x
    return x.mean(axis=1)


def silence(n: int, channels: int = 2) -> np.ndarray:
    return np.zeros((int(n), channels), dtype=np.float32)


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if np.size(x) else 0.0


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if np.size(x) else 0.0


def dbfs(x: np.ndarray) -> float:
    return lin_to_db(rms(x))


def normalize(x: np.ndarray, peak_target: float = 0.98) -> np.ndarray:
    """Scale a buffer so its absolute peak equals ``peak_target``.

    Scaling is global (not per channel) so stereo imaging is preserved.
    """
    x = np.asarray(x)
    p = peak(x)
    if p <= 1e-12:
        return x.astype(np.float32) if x.dtype != np.float32 else x
    return (x * (peak_target / p)).astype(np.float32)


def fade_edges(x: np.ndarray, sr: int, fade_in: float = 0.002, fade_out: float = 0.02) -> np.ndarray:
    """Apply short raised-cosine fades at both ends to guarantee click-free edges."""
    x = np.asarray(x).copy()
    n = len(x)
    if n == 0:
        return x
    fi = min(int(fade_in * sr), n)
    fo = min(int(fade_out * sr), n)
    if fi > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fi, dtype=np.float32))
        x[:fi] *= ramp[:, None] if x.ndim == 2 else ramp
    if fo > 0:
        ramp = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fo, dtype=np.float32))
        x[-fo:] *= ramp[:, None] if x.ndim == 2 else ramp
    return x


def place(dst: np.ndarray, src: np.ndarray, start: int, gain: float = 1.0) -> np.ndarray:
    """Add ``src`` into ``dst`` starting at sample ``start``, clipped to bounds."""
    start = int(start)
    if start >= len(dst) or start + len(src) <= 0:
        return dst
    s0 = max(0, -start)
    d0 = max(0, start)
    n = min(len(src) - s0, len(dst) - d0)
    if n <= 0:
        return dst
    chunk = np.asarray(src[s0:s0 + n])
    if np.asarray(dst).ndim == 2 and chunk.ndim == 1:
        chunk = np.stack([chunk, chunk], axis=1)
    elif np.asarray(dst).ndim == 1 and chunk.ndim == 2:
        chunk = chunk.mean(axis=1)
    dst[d0:d0 + n] += chunk * gain
    return dst


def pan(mono: np.ndarray, pan: float) -> np.ndarray:
    """Constant-power pan of a mono buffer. ``pan`` in [-1, 1]."""
    mono = np.asarray(mono)
    if mono.ndim == 2:
        return mono
    p = clamp(pan, -1.0, 1.0)
    left = math.cos((p + 1.0) * math.pi / 4.0)
    right = math.sin((p + 1.0) * math.pi / 4.0)
    return np.stack([mono * left, mono * right], axis=1).astype(np.float32)


def stereoize(mono: np.ndarray, sr: int, width: float = 1.0, seed=0) -> np.ndarray:
    """Widen a mono buffer into a decorrelated stereo image.

    Uses two first-order allpass filters with different phase responses on the
    two channels, then a mid/side width stage. Unlike a simple delay, this does
    not create strong comb filtering and remains mono-compatible at width <= 1.
    """
    mono = np.asarray(mono)
    if mono.ndim == 2:
        return mono
    width = clamp(width, 0.0, 1.5)
    if width <= 1e-6:
        return np.stack([mono, mono], axis=1)
    try:
        from scipy.signal import lfilter
        g_l, g_r = 0.35, 0.65
        left = lfilter([-g_l, 1.0], [1.0, g_l], mono)
        right = lfilter([-g_r, 1.0], [1.0, g_r], mono)
    except Exception:
        d = max(1, int(sr * 0.003))
        right = np.concatenate([np.zeros(d, dtype=mono.dtype), mono[:-d]])
        left = mono
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right) * width
    out = np.stack([mid + side, mid - side], axis=1)
    return normalize(out, peak(mono) if peak(mono) > 0 else 0.98)


def trim_silence(x: np.ndarray, sr: int, threshold_db: float = -60.0, pad: float = 0.005) -> np.ndarray:
    """Trim leading/trailing near-silence, leaving ``pad`` seconds on both ends."""
    x = np.asarray(x)
    if len(x) == 0:
        return x
    env = np.max(np.abs(x), axis=1) if x.ndim == 2 else np.abs(x)
    threshold = db_to_lin(threshold_db)
    idx = np.where(env > threshold)[0]
    if len(idx) == 0:
        return x
    p = samples(pad, sr)
    a = max(0, idx[0] - p)
    b = min(len(x), idx[-1] + 1 + p)
    return x[a:b]


def mix(*buffers: np.ndarray) -> np.ndarray:
    """Sum buffers of different lengths (shorter buffers zero-padded at the end)."""
    buffers = [np.asarray(b) for b in buffers if b is not None and len(b)]
    if not buffers:
        return silence(0)
    n = max(len(b) for b in buffers)
    channels = 2 if any(b.ndim == 2 for b in buffers) else 1
    out = np.zeros((n, channels) if channels == 2 else n, dtype=np.float64)
    for b in buffers:
        if channels == 2 and b.ndim == 1:
            b = np.stack([b, b], axis=1)
        place(out, b, 0)
    return out


def concat(*buffers: np.ndarray) -> np.ndarray:
    """Concatenate buffers end to end."""
    buffers = [np.asarray(b) for b in buffers if b is not None and len(b)]
    if not buffers:
        return silence(0)
    stereo = any(b.ndim == 2 for b in buffers)
    buffers = [as_stereo(b) if stereo else to_mono(b) for b in buffers]
    return np.concatenate(buffers, axis=0)


def resample_fft(x: np.ndarray, up: int, down: int) -> np.ndarray:
    """High-quality Fourier resampling for integer ratios (no scipy dependency).

    Zero-padding/truncating the spectrum is an ideal low-pass; a scale factor
    restores absolute amplitude. Sufficient for 44.1k <-> 48k conversions and
    offline export.
    """
    x = np.asarray(x, dtype=np.float64)
    if up <= 0 or down <= 0:
        raise ValueError("up and down must be positive")
    if up == down:
        return x.copy()
    n_in = len(x)
    n_out = int(math.ceil(n_in * up / down))
    if n_in == 0 or n_out == 0:
        return np.zeros((n_out,) + x.shape[1:], dtype=np.float64)
    X = np.fft.rfft(x, axis=0)
    n_in_bins = X.shape[0]
    n_out_bins = n_out // 2 + 1
    Y = np.zeros((n_out_bins,) + X.shape[1:], dtype=np.complex128)
    m = min(n_in_bins, n_out_bins)
    Y[:m] = X[:m]
    y = np.fft.irfft(Y, n=n_out, axis=0) * (n_out / n_in)
    return y


def resample_to(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(x).copy()
    g = math.gcd(int(sr_in), int(sr_out))
    return resample_fft(x, int(sr_out // g), int(sr_in // g))


# --------------------------------------------------------------------------------------
# WAV I/O (bit-exact, no external dependency)
# --------------------------------------------------------------------------------------
def write_wav(path: str | Path, x: np.ndarray, sr: int, bits: int = 16,
              dither: bool = True, seed=0) -> Path:
    """Write a PCM WAV file (16/24/32-bit integer) with optional TPDF dither."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[1] > 2:
        x = x[:, :2]
    channels = x.shape[1]
    bits = int(bits)
    if bits not in (16, 24, 32):
        raise ValueError("bits must be 16, 24 or 32")
    full = 2 ** bits
    scale = full / 2.0 - 1.0
    y = np.clip(x, -1.0, 1.0) * scale
    if dither and bits <= 24:
        rng = make_rng(seed, "dither")
        tpdf = rng.uniform(-0.5, 0.5, size=y.shape) + rng.uniform(-0.5, 0.5, size=y.shape)
        y = y + tpdf
    ints = np.clip(np.round(y).astype(np.int64), -(full // 2), full // 2 - 1)
    if bits == 16:
        data = ints.astype("<i2").tobytes()
    elif bits == 24:
        b = ints.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
        data = b.tobytes()
    else:
        data = ints.astype("<i4").tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(bits // 8)
        wf.setframerate(int(sr))
        wf.writeframes(data)
    return path


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file into float64 in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if width == 2:
        ints = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        as32 = (raw[:, 0].astype(np.uint32) | (raw[:, 1].astype(np.uint32) << 8)
                | (raw[:, 2].astype(np.uint32) << 16))
        signed = as32.astype(np.int32)
        signed = np.where(signed >= 1 << 23, signed - (1 << 24), signed)
        ints = signed.astype(np.float64) / float(1 << 23)
    elif width == 4:
        ints = np.frombuffer(frames, dtype="<i4").astype(np.float64) / float(1 << 31)
    else:
        raise ValueError(f"unsupported sample width {width}")
    x = ints.reshape(-1, channels)
    return (x if channels > 1 else x[:, 0]), sr


# --------------------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------------------
def linspace_env(n: int, start: float, end: float, curve: float = 1.0) -> np.ndarray:
    """Length-``n`` ramp with an exponential/power curve."""
    if n <= 1:
        return np.full(max(n, 0), end, dtype=np.float32)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32) ** max(curve, 1e-6)
    return (start + (end - start) * t).astype(np.float32)


def smoothstep(n: int) -> np.ndarray:
    if n <= 1:
        return np.ones(max(n, 0), dtype=np.float32)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def format_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} GB"
