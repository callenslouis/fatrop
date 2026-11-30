#!/bin/bash
# usage (inside the container, from implicit_profiling/): ./run_scenarios.sh <variant> <outdir> <reps> [scenario file]
# runs every scenario with build/implicit_profile_<variant>; outdir must not exist yet
set -e
V=$1; OUT=$2; R=$3; SC=${4:-scenarios.txt}
test ! -e "$OUT" || { echo "refusing: $OUT exists"; exit 2; }
mkdir -p "$OUT"
grep -v '^#' "$SC" | while read -r n K nx nu nz nv ng ngi rk; do
  [ -z "$n" ] && continue
  timeout 600 build/implicit_profile_$V "$OUT/$n" "$R" "$n" "$K" "$nx" "$nu" "$nz" "$nv" "$ng" "$ngi" "$rk"
done
