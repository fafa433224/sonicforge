"""Optional studio DSP bridge (soxr, pyloudnorm, pedalboard, soundfile).

Every helper in this module works seamlessly whether the optional ``pro``
libraries are installed or not — automatically unlocking C++/Rust studio DSP
when available and falling back to clean NumPy/SciPy implementations otherwise.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

try:
    import soxr as _soxr  # type: ignore[import-not-found]
    HAVE_SOXR = True
except Exception:  # pragma: no cover
    _soxr = None
    HAVE_SOXR = False

try:
    import pyloudnorm as _pyln  # type: ignore[import-not-found]
    HAVE_PYLOUDNORM = True
except Exception:  # pragma: no cover
    _pyln = None
    HAVE_PYLOUDNORM = False

try:
    import pedalboard as _pb  # type: ignore[import-not-found]
    HAVE_PEDALBOARD = True
except Exception:  # pragma: no cover
    _pb = None
    HAVE_PEDALBOARD = False

try:
    import soundfile as _sf  # type: ignore[import-not-found]
    HAVE_SOUNDFILE = True
except Exception:  # pragma: no cover
    _sf = None
    HAVE_SOUNDFILE = False

try:
    from scipy.signal import resample_poly as _resample_poly
    HAVE_SCIPY_POLY = True
except Exception:  # pragma: no cover
    _resample_poly = None
    HAVE_SCIPY_POLY = False


def pro_capabilities() -> dict[str, bool]:
    """Return which optional studio DSP libraries are currently active."""
    return {
        "soxr": HAVE_SOXR,
        "pyloudnorm": HAVE_PYLOUDNORM,
        "pedalboard": HAVE_PEDALBOARD,
        "soundfile": HAVE_SOUNDFILE,
    }


def _resample_axis0(x: np.ndarray, up: int, down: int, sr: int) -> np.ndarray:
    """High-quality polyphase resampling along axis 0 (1D or 2D)."""
    arr = np.asarray(x, dtype=np.float32)
    if up == down or len(arr) == 0:
        return arr
    if HAVE_SOXR:
        target_sr = max(1, int(round(sr * up / down)))
        # soxr expects (frames,) or (frames, channels) float32/float64.
        return np.asarray(_soxr.resample(arr, sr, target_sr, quality="HQ"), dtype=np.float32)
    if HAVE_SCIPY_POLY:
        return np.asarray(_resample_poly(arr, up, down, axis=0), dtype=np.float32)
    # Minimal linear fallback
    n_out = max(1, int(round(len(arr) * up / down)))
    idx = np.linspace(0.0, max(0, len(arr) - 1), n_out)
    grid = np.arange(len(arr), dtype=np.float64)
    if arr.ndim == 1:
        return np.interp(idx, grid, arr).astype(np.float32)
    return np.stack([np.interp(idx, grid, arr[:, c]) for c in range(arr.shape[1])], axis=1).astype(np.float32)


def oversample_process(x: np.ndarray, sr: int, fn: Callable[[np.ndarray], np.ndarray],
                       factor: int = 4) -> np.ndarray:
    """Run a nonlinear function ``fn`` at ``factor``x oversampling to kill aliasing.

    Preserves the exact input length and channel layout (1D mono or 2D stereo).
    """
    arr = np.asarray(x, dtype=np.float32)
    orig_n = len(arr)
    f = max(1, int(factor))
    if orig_n < 8 or f <= 1:
        return np.asarray(fn(arr), dtype=np.float32)
    up = _resample_axis0(arr, f, 1, sr)
    proc = np.asarray(fn(up), dtype=np.float32)
    down = _resample_axis0(proc, 1, f, sr * f)
    # Trim/pad to match original sample count exactly.
    if len(down) > orig_n:
        down = down[:orig_n]
    elif len(down) < orig_n:
        pad = ((0, orig_n - len(down)),) if down.ndim == 1 else ((0, orig_n - len(down)), (0, 0))
        down = np.pad(down, pad)
    return down.astype(np.float32)


def resample_hq(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality sample-rate conversion using ``soxr`` when installed."""
    arr = np.asarray(x, dtype=np.float32)
    if orig_sr == target_sr or len(arr) == 0:
        return arr
    if HAVE_SOXR:
        return np.asarray(_soxr.resample(arr, orig_sr, target_sr, quality="VHQ"), dtype=np.float32)
    g = math.gcd(int(orig_sr), int(target_sr))
    return _resample_axis0(arr, int(target_sr) // g, int(orig_sr) // g, orig_sr)


def measure_lufs_bs1770(x: np.ndarray, sr: int) -> float | None:
    """Measure integrated LUFS via ITU-R BS.1770-4 reference ``pyloudnorm`` if available."""
    if not HAVE_PYLOUDNORM:
        return None
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return float("-inf")
    # pyloudnorm requires at least block_size (0.4s) samples.
    if len(arr) < int(0.42 * sr):
        return None
    try:
        meter = _pyln.Meter(sr)
        val = float(meter.integrated_loudness(arr))
        if math.isnan(val):
            return float("-inf")
        return val
    except Exception:
        return None


def _to_pb(x: np.ndarray) -> np.ndarray:
    """Convert (samples,) or (samples, ch) -> pedalboard (ch, samples) float32."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr[None, :])
    return np.ascontiguousarray(arr.T)


def _from_pb(y: np.ndarray, was_mono: bool) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float32)
    if was_mono:
        return np.ascontiguousarray(arr[0])
    return np.ascontiguousarray(arr.T)


def pedalboard_studio_polish(x: np.ndarray, sr: int, *,
                             reverb_wet: float = 0.0,
                             room_size: float = 0.45,
                             chorus_mix: float = 0.0,
                             comp_threshold_db: float = -16.0,
                             comp_ratio: float = 2.0,
                             limiter_db: float | None = None,
                             air_db: float = 0.0,
                             warm_db: float = 0.0) -> np.ndarray:
    """Apply subtle studio polish using Spotify's JUCE ``pedalboard`` when installed.

    Returns the input unchanged (float32) if ``pedalboard`` is not installed.
    """
    arr = np.asarray(x, dtype=np.float32)
    if not HAVE_PEDALBOARD or arr.size == 0:
        return arr
    plugins = []
    if abs(warm_db) > 0.05:
        plugins.append(_pb.LowShelfFilter(cutoff_frequency_hz=120.0, gain_db=float(warm_db), q=0.707))
    if abs(air_db) > 0.05:
        plugins.append(_pb.HighShelfFilter(cutoff_frequency_hz=min(9500.0, sr * 0.42), gain_db=float(air_db), q=0.707))
    if chorus_mix > 0.01:
        plugins.append(_pb.Chorus(rate_hz=0.8, depth=0.18, centre_delay_ms=7.0,
                                  feedback=0.1, mix=float(min(0.6, chorus_mix))))
    if reverb_wet > 0.01:
        plugins.append(_pb.Reverb(room_size=float(np.clip(room_size, 0.05, 0.98)),
                                  damping=0.48, wet_level=float(min(0.7, reverb_wet)),
                                  dry_level=1.0, width=1.0))
    if comp_ratio > 1.05:
        plugins.append(_pb.Compressor(threshold_db=float(comp_threshold_db),
                                      ratio=float(comp_ratio),
                                      attack_ms=10.0, release_ms=120.0))
    if limiter_db is not None:
        plugins.append(_pb.Limiter(threshold_db=float(limiter_db), release_ms=80.0))
    if not plugins:
        return arr
    was_mono = arr.ndim == 1
    board = _pb.Pedalboard(plugins)
    try:
        out = board(_to_pb(arr), float(sr))
        return _from_pb(out, was_mono)
    except Exception:
        return arr


def pedalboard_reverb(x: np.ndarray, sr: int, room_size: float = 0.55,
                      damping: float = 0.45, wet: float = 0.25,
                      width: float = 1.0) -> np.ndarray | None:
    """High-density algorithmic JUCE reverb via ``pedalboard`` (None if unavailable)."""
    if not HAVE_PEDALBOARD or len(x) == 0:
        return None
    arr = np.asarray(x, dtype=np.float32)
    was_mono = arr.ndim == 1
    if was_mono:
        arr = np.stack([arr, arr], axis=1)
    try:
        rev = _pb.Reverb(
            room_size=float(np.clip(room_size, 0.05, 0.99)),
            damping=float(np.clip(damping, 0.05, 0.98)),
            wet_level=float(np.clip(wet, 0.0, 1.0)),
            dry_level=float(np.clip(1.0 - wet * 0.35, 0.0, 1.0)),
            width=float(np.clip(width, 0.0, 1.0)),
        )
        out = rev(_to_pb(arr), float(sr))
        return _from_pb(out, False)
    except Exception:
        return None


def write_audio_soundfile(path: str, x: np.ndarray, sr: int, fmt: str = "flac",
                          subtype: str | None = None) -> bool:
    """Write lossless/compressed audio directly via ``soundfile`` (no ffmpeg needed)."""
    if not HAVE_SOUNDFILE:
        return False
    arr = np.asarray(x, dtype=np.float32)
    f = fmt.upper().lstrip(".")
    if f not in ("WAV", "FLAC", "OGG"):
        return False
    try:
        if subtype is None:
            subtype = "VORBIS" if f == "OGG" else ("PCM_24" if f == "FLAC" else "PCM_16")
        _sf.write(path, arr, sr, format=f, subtype=subtype)
        return True
    except Exception:
        return False
