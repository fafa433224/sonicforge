#!/usr/bin/env bash
# Batch variations: same brief, different seeds.
set -euo pipefail
outdir="${1:-renders/batch}"
mkdir -p "$outdir"
for seed in 1 2 3 4 5; do
  sonicforge bgm --genre trap --mood aggressive --duration 15 --tempo 140 \
    --seed "$seed" --lufs -14 --out "$outdir/trap_$seed.wav" --quiet
done
echo "wrote $outdir/trap_1..5.wav"
