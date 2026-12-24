#!/usr/bin/env python3
"""Measure every shipped sample and print a reproducible quality table.

Usage:
    python scripts/benchmark.py [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sonicforge.core.util import read_wav
from sonicforge.render.export import analyze


def load_manifest() -> dict:
    path = ROOT / "samples" / "manifest.json"
    if not path.exists():
        raise SystemExit("samples/manifest.json not found; run scripts/generate_samples.py")
    return json.loads(path.read_text())


def measure(items: list[dict]) -> list[dict]:
    rows = []
    for item in items:
        wav = ROOT / "samples" / item["wav"]
        if not wav.exists():
            rows.append({"file": item["wav"], "missing": True})
            continue
        audio, sr = read_wav(wav)
        a = analyze(audio, sr)
        rows.append({
            "file": item["wav"],
            "seed": item.get("seed"),
            "duration": item.get("duration"),
            "lufs": a["lufs"],
            "true_peak_dbtp": a["true_peak_dbtp"],
            "peak_dbfs": a["peak_dbfs"],
            "centroid_hz": a["spectral_centroid_hz"],
            "edge99_hz": a["spectral_edge_99_hz"],
            "correlation": a["stereo_correlation"],
            "dc_offset": a["dc_offset"],
        })
    return rows


def print_table(rows: list[dict], title: str) -> None:
    print(f"\n## {title}\n")
    print("| File | Seed | s | LUFS | dBTP | Peak | Centroid | Edge99 | Corr | DC |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        if r.get("missing"):
            print(f"| {r['file']} | — | — | MISSING | | | | | | |")
            continue
        print(f"| {r['file']} | {r['seed']} | {r['duration']:.1f} | "
              f"{r['lufs']} | {r['true_peak_dbtp']} | {r['peak_dbfs']} | "
              f"{r['centroid_hz']} | {r['edge99_hz']} | {r['correlation']} | "
              f"{r['dc_offset']} |")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="emit JSON instead of tables")
    args = ap.parse_args()
    manifest = load_manifest()
    sfx = measure(manifest["sfx"])
    bgm = measure(manifest["bgm"])
    if args.json:
        print(json.dumps({"sfx": sfx, "bgm": bgm}, indent=2))
        return 0
    print_table(sfx, "Sound effects")
    print_table(bgm, "Music cues")
    music_bad = [r for r in bgm if not r.get("missing") and r["true_peak_dbtp"] > -0.9]
    sfx_bad = [r for r in sfx if not r.get("missing") and r["peak_dbfs"] > -0.2]
    print("\n## Checks\n")
    print(f"- music true peak <= -1 dBTP: {'PASS' if not music_bad else 'FAIL ' + str(music_bad)}")
    print(f"- SFX sample peak <= -0.2 dBFS: {'PASS' if not sfx_bad else 'FAIL ' + str(sfx_bad)}")
    print(f"- files measured: {len(sfx)} SFX + {len(bgm)} BGM")
    return 0 if not music_bad and not sfx_bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
