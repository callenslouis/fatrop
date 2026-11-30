#!/bin/bash
# Interleaved wall-clock comparison: R rounds of (base, cur) over all scenario files.
# usage (inside the container, from implicit_profiling/): ./final_timing.sh <outdir> <rounds> <reps>
set -e
OUT=$1; R=$2; REPS=$3
test ! -e "$OUT" || { echo "refusing: $OUT exists"; exit 2; }
mkdir -p "$OUT"
for r in $(seq 1 "$R"); do
  for V in fatrop_base fatrop_cur; do
    for S in scenarios.txt scenarios_medium.txt scenarios_xl.txt; do
      ./run_scenarios.sh "$V" "$OUT/${V}_r${r}_${S%.txt}" "$REPS" "$S" >/dev/null
    done
  done
done
