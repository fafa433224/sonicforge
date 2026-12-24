"""High-level Python SDK for agents and application code.

Example
-------
>>> from sonicforge import SonicForge
>>> sf = SonicForge()
>>> sf.sfx(name="impact", duration=1.0, seed=42).save("hit.wav")
>>> sf.bgm(genre="epic_trailer", mood="heroic", duration=30).save("trailer.wav")
>>> sf.scene(20.0, [{"at": 2.0, "sfx": "whoosh"}, {"at": 5.0, "desc": "deep boom"}],
...          music={"genre": "cinematic_score", "mood": "tense"}).save("scene.wav")
"""
from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .._version import __version__
from ..core.util import SR_DEFAULT, as_stereo, write_wav
from ..render.engine import (
    capabilities,
    render_music,
    render_recipe,
    render_scene,
    render_sfx,
)
from ..render.export import analyze, export_audio, export_stems


class AudioBuffer:
    """A rendered stereo audio buffer with convenient export/analysis."""

    def __init__(self, data: np.ndarray, sr: int, meta: dict | None = None):
        self.data = as_stereo(np.asarray(data, dtype=np.float32))
        self.sr = int(sr)
        self.meta = dict(meta or {})

    @property
    def duration(self) -> float:
        return len(self.data) / float(self.sr)

    @property
    def channels(self) -> int:
        return 1 if self.data.ndim == 1 else int(self.data.shape[1])

    def __len__(self) -> int:
        return len(self.data)

    def __array__(self, dtype=None):
        return self.data if dtype is None else self.data.astype(dtype)

    def __repr__(self) -> str:
        a = self.meta.get("analysis") or {}
        return (f"AudioBuffer(duration={self.duration:.2f}s, sr={self.sr}, "
                f"lufs={a.get('lufs', 'n/a')}, peak={a.get('peak_dbfs', 'n/a')} dBFS)")

    def save(self, path: str | Path, fmt: str | None = None,
             bitrate: str = "192k", bits: int = 16) -> Path:
        """Export to WAV/FLAC/OGG/MP3. Format inferred from the suffix by default."""
        path = Path(path)
        if fmt is None:
            fmt = path.suffix.lstrip(".").lower() or "wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        return export_audio(path, self.data, self.sr, fmt=fmt, bitrate=bitrate, bits=bits)

    def analyze(self) -> dict:
        return analyze(self.data, self.sr)

    def wav_bytes(self, bits: int = 16) -> bytes:
        """Return the buffer as a PCM WAV byte string (for HTTP/MCP transports)."""
        if bits not in (16, 24, 32):
            raise ValueError("bits must be 16, 24 or 32")
        buf = io.BytesIO()
        x = np.clip(self.data, -1.0, 1.0)
        ints = np.round(x * (2 ** (bits - 1) - 1)).astype(np.int64)
        if bits == 16:
            data = ints.astype("<i2").tobytes()
        elif bits == 24:
            raw = ints.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
            data = raw.tobytes()
        else:
            data = ints.astype("<i4").tobytes()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(bits // 8)
            wf.setframerate(self.sr)
            wf.writeframes(data)
        return buf.getvalue()

    def _repr_html_(self) -> str:  # pragma: no cover
        a = self.meta.get("analysis") or {}
        return (f"<b>SonicForge AudioBuffer</b> {self.duration:.2f}s @ {self.sr} Hz, "
                f"{a.get('lufs', 'n/a')} LUFS")


class SonicForge:
    """Tiny façade over the engine, tuned for interactive agent use."""

    def __init__(self, sr: int = SR_DEFAULT, default_seed: int = 0):
        self.sr = int(sr)
        self.default_seed = int(default_seed)

    def sfx(self, name: str | None = None, desc: str | None = None,
            duration: float | None = None, intensity: float = 1.0,
            seed: int | None = None, **params) -> AudioBuffer:
        data, sr, meta = render_sfx(name=name, description=desc, duration=duration,
                                    intensity=intensity,
                                    seed=self.default_seed if seed is None else seed,
                                    sr=self.sr, **params)
        return AudioBuffer(data, sr, meta)

    def bgm(self, genre: str = "cinematic_score", mood: str = "epic",
            duration: float = 30.0, seed: int | None = None,
            stems_dir: str | None = None, **kwargs) -> AudioBuffer:
        seed = self.default_seed if seed is None else seed
        if stems_dir:
            data, sr, meta = render_music(genre=genre, mood=mood, duration=duration,
                                          seed=seed, sr=self.sr, stems=True, **kwargs)
            stems = meta.pop("_stems", {})
            if stems:
                export_stems(stems_dir, stems, sr, fmt="wav")
                meta["stems_dir"] = str(stems_dir)
        else:
            data, sr, meta = render_music(genre=genre, mood=mood, duration=duration,
                                          seed=seed, sr=self.sr, **kwargs)
        return AudioBuffer(data, sr, meta)

    def scene(self, duration: float, events: list[dict], music: dict | bool | None = None,
              seed: int | None = None, duck_amount: float = 0.0,
              lufs: float | None = None) -> AudioBuffer:
        data, sr, meta = render_scene(duration, events, music=music,
                                      seed=self.default_seed if seed is None else seed,
                                      sr=self.sr, duck_amount=duck_amount, lufs=lufs)
        return AudioBuffer(data, sr, meta)

    def recipe(self, recipe: dict) -> AudioBuffer:
        data, sr, meta = render_recipe(recipe)
        return AudioBuffer(data, sr, meta)

    def analyze(self, x: np.ndarray | str | Path) -> dict:
        if isinstance(x, (str, Path)):
            from ..core.util import read_wav
            data, sr = read_wav(x)
            return analyze(data, sr)
        return analyze(x, self.sr)

    def capabilities(self) -> dict:
        return capabilities()

    def __repr__(self) -> str:
        return f"SonicForge(v{__version__}, sr={self.sr})"
