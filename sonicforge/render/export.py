"""Audio export and measurement: WAV/FLAC/OGG/MP3, LUFS, true peak, analysis.

The loudness meter follows the structure of ITU-R BS.1770 (K-weighting,
400 ms blocks with 75% overlap, absolute and relative gating). The filter
coefficients are derived from the standard's analogue prototype via the RBJ
biquad formulas, which is accurate enough for mastering decisions and
comparable across sample rates. True peak is measured at 4x oversampling.
"""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..core.dsp import high_shelf, highpass
from ..core.util import (
    SR_DEFAULT,
    as_stereo,
    db_to_lin,
    lin_to_db,
    normalize,
    peak,
    resample_fft,
    rms,
    write_wav,
)


# --------------------------------------------------------------------------------------
# Loudness
# --------------------------------------------------------------------------------------
def _k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """K-weighting: +4 dB high shelf at 1681.97 Hz, then 38.13 Hz high-pass."""
    y = high_shelf(x, sr, 1681.97, 4.0, 0.7071752)
    y = highpass(y, sr, 38.13, 0.5003271)
    return y


def measure_lufs(x: np.ndarray, sr: int = SR_DEFAULT) -> float:
    """Integrated loudness in LUFS (BS.1770-4 via ``pyloudnorm`` when installed, else K-weighted fallback)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    if len(x) == 0:
        return float("-inf")
    from ..core.pro_dsp import measure_lufs_bs1770
    pyln_val = measure_lufs_bs1770(x, sr)
    if pyln_val is not None:
        return pyln_val
    y = _k_weight(x, sr)
    block = max(1, int(0.4 * sr))
    step = max(1, block // 4)
    if len(y) < block:
        z = np.mean(y.astype(np.float64) ** 2, axis=0)
        return float(-0.691 + 10.0 * math.log10(max(float(z[0] + z[1]), 1e-15)))
    values = []
    for start in range(0, len(y) - block + 1, step):
        blk = y[start:start + block]
        z = np.mean(blk.astype(np.float64) ** 2, axis=0)
        values.append(-0.691 + 10.0 * math.log10(max(float(z[0] + z[1]), 1e-15)))
    if not values:
        return float("-inf")
    values = np.asarray(values, dtype=np.float64)
    gated = values[values > -70.0]
    if len(gated) == 0:
        return float("-inf")
    rel = float(np.max(gated)) - 10.0
    gated = gated[gated > rel]
    if len(gated) == 0:
        return float("-inf")
    energy = np.mean(10.0 ** ((gated + 0.691) / 10.0))
    return float(-0.691 + 10.0 * math.log10(max(energy, 1e-15)))


def measure_short_term_loudness(x: np.ndarray, sr: int = SR_DEFAULT) -> np.ndarray:
    """3-second short-term loudness series, 1-second steps (for LRA)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    y = _k_weight(x, sr)
    block = max(1, int(3.0 * sr))
    step = max(1, int(1.0 * sr))
    if len(y) < block:
        return np.array([measure_lufs(x, sr)])
    out = []
    for start in range(0, len(y) - block + 1, step):
        blk = y[start:start + block]
        z = np.mean(blk.astype(np.float64) ** 2, axis=0)
        out.append(-0.691 + 10.0 * math.log10(max(float(z[0] + z[1]), 1e-15)))
    return np.asarray(out)


def measure_lra(x: np.ndarray, sr: int = SR_DEFAULT) -> float:
    """Loudness range: 95th minus 10th percentile of short-term loudness."""
    st = measure_short_term_loudness(x, sr)
    if len(st) == 0:
        return 0.0
    return float(np.percentile(st, 95) - np.percentile(st, 10))


def true_peak_db(x: np.ndarray, sr: int = SR_DEFAULT, oversample: int = 4) -> float:
    """True-peak estimate via 4x Fourier oversampling."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        up = resample_fft(x, oversample, 1)
        p = float(np.max(np.abs(up))) if len(up) else 0.0
    else:
        p = 0.0
        for ch in range(x.shape[1]):
            up = resample_fft(x[:, ch], oversample, 1)
            if len(up):
                p = max(p, float(np.max(np.abs(up))))
    return lin_to_db(p)


def normalize_lufs(x: np.ndarray, sr: int = SR_DEFAULT, target: float = -14.0,
                   ceiling: float = 0.95) -> np.ndarray:
    """Gain to the target integrated loudness, then limit to the ceiling."""
    lufs = measure_lufs(x, sr)
    if not math.isfinite(lufs):
        return np.asarray(x, dtype=np.float32)
    y = np.asarray(x, dtype=np.float64) * db_to_lin(target - lufs)
    from ..core.fx import limit
    return limit(y, sr, ceiling)


# --------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------
def analyze(x: np.ndarray, sr: int = SR_DEFAULT) -> dict:
    """Measure peak, LUFS, true peak, spectrum, width and crest factor."""
    x = np.asarray(x, dtype=np.float64)
    mono = x.mean(axis=1) if x.ndim == 2 else x
    p = peak(x)
    r = rms(x)
    # Spectrum (mono) for centroid and bandwidth.
    n = len(mono)
    if n > 1:
        win = np.hanning(n)
        spec = np.abs(np.fft.rfft(mono * win))
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        power = spec * spec
        total = float(np.sum(power)) + 1e-15
        centroid = float(np.sum(freqs * power) / total)
        cumulative = np.cumsum(power) / total
        edge = float(freqs[int(np.searchsorted(cumulative, 0.99))]) if np.any(cumulative < 0.99) else float(freqs[-1])
    else:
        centroid = 0.0
        edge = 0.0
    correlation = None
    if x.ndim == 2 and x.shape[1] == 2:
        l, r_ = x[:, 0], x[:, 1]
        if np.std(l) > 1e-9 and np.std(r_) > 1e-9:
            correlation = float(np.corrcoef(l, r_)[0, 1])
    if x.ndim == 2:
        dc_val = float(np.max(np.abs(np.mean(x, axis=0))))
    else:
        dc_val = float(abs(np.mean(x)))
    return {
        "duration": round(len(x) / sr, 4),
        "sample_rate": sr,
        "channels": 1 if x.ndim == 1 else int(x.shape[1]),
        "peak_dbfs": round(lin_to_db(p), 2),
        "true_peak_dbtp": round(true_peak_db(x, sr), 2),
        "rms_dbfs": round(lin_to_db(r), 2),
        "lufs": round(measure_lufs(x, sr), 2),
        "lra_lu": round(measure_lra(x, sr), 2),
        "spectral_centroid_hz": round(centroid, 1),
        "spectral_edge_99_hz": round(edge, 1),
        "stereo_correlation": None if correlation is None else round(correlation, 3),
        "dc_offset": round(dc_val, 5),
        "crest_factor_db": round(lin_to_db(p / max(r, 1e-12)), 2),
    }


# --------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------
def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def export_audio(path: str | Path, x: np.ndarray, sr: int = SR_DEFAULT,
                 fmt: str = "wav", bitrate: str = "192k", bits: int = 16,
                 seed: int = 0, verbose: bool = False) -> Path:
    """Export WAV (PCM 16/24/32) or FLAC/OGG/MP3 via the system ffmpeg.

    If ffmpeg is unavailable for a compressed format, falls back to WAV and
    returns the actual written path.
    """
    path = Path(path)
    fmt = fmt.lower().lstrip(".")
    if fmt == "wav":
        return write_wav(path, x, sr, bits=bits, dither=True, seed=seed)
    if fmt in ("flac", "ogg"):
        from ..core.pro_dsp import write_audio_soundfile
        path.parent.mkdir(parents=True, exist_ok=True)
        if write_audio_soundfile(str(path), x, sr, fmt=fmt):
            return path
    if not _ffmpeg_available():
        fallback = path.with_suffix(".wav")
        if verbose:
            print(f"ffmpeg not found; writing WAV fallback {fallback}")
        return write_wav(fallback, x, sr, bits=bits, dither=True, seed=seed)
    tmp = path.parent / (path.name + ".tmp.wav")
    write_wav(tmp, x, sr, bits=24, dither=True, seed=seed)
    if fmt == "mp3":
        args = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp),
                "-c:a", "libmp3lame", "-b:a", bitrate, str(path)]
    elif fmt == "flac":
        args = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp),
                "-c:a", "flac", str(path)]
    elif fmt == "ogg":
        args = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp),
                "-c:a", "libvorbis", "-q:a", "5", str(path)]
    elif fmt == "opus":
        args = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp),
                "-c:a", "libopus", "-b:a", bitrate, str(path)]
    else:
        raise ValueError(f"unsupported format {fmt!r}")
    try:
        subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        fallback = path.with_suffix(".wav")
        if verbose:
            print(f"ffmpeg failed ({exc}); writing WAV fallback {fallback}")
        return write_wav(fallback, x, sr, bits=bits, dither=True, seed=seed)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    return path


def export_stems(directory: str | Path, stems: dict[str, np.ndarray], sr: int = SR_DEFAULT,
                 fmt: str = "wav", bitrate: str = "192k") -> list[Path]:
    """Write each stem to ``directory/<name>.<fmt>``. Returns the paths."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out = []
    for name, audio in stems.items():
        safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in name).strip()
        out.append(export_audio(directory / f"{safe}.{fmt}", audio, sr, fmt, bitrate))
    return out
