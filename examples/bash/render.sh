#!/usr/bin/env bash
# Render a few assets with the CLI.
set -euo pipefail
outdir="${1:-renders}"
mkdir -p "$outdir"

sonicforge sfx impact --duration 1.2 --seed 42 --out "$outdir/impact.wav"
sonicforge sfx --desc "deep wet stone impact" --duration 1.2 --seed 43 --out "$outdir/impact_desc.wav"
sonicforge bgm --genre epic_trailer --mood heroic --duration 20 --tempo 100 \
  --seed 7 --lufs -14 --out "$outdir/trailer.wav"
sonicforge scene --duration 12 \
  --events '[{"at":1,"sfx":"whoosh","gain":0.7},{"at":4,"sfx":"impact_deep","gain":0.8}]' \
  --music '{"genre":"horror","mood":"eerie"}' --duck 0.4 --out "$outdir/scene.wav"
sonicforge analyze "$outdir/trailer.wav"
