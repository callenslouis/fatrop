#!/bin/bash
# Instructions (Ir) per solve inside AugSystemSolver<ImplicitOcpType>::solve, per scenario, for several variants.
# usage (inside the container, from implicit_profiling/): ./cg_compare.sh <outdir> <variant> [<variant> ...]
set -e
OUT=$1; shift
test ! -e "$OUT" || { echo "refusing: $OUT exists"; exit 2; }
mkdir -p "$OUT"
printf "%-4s" "scen"; for V in "$@"; do printf " %16s" "$V"; done; echo
grep -v '^#' scenarios.txt | while read -r n K nx nu nz nv ng ngi rk; do
  [ -z "$n" ] && continue
  printf "%-4s" "$n"
  for V in "$@"; do
    valgrind --tool=callgrind --toggle-collect="fatrop::AugSystemSolver<fatrop::ImplicitOcpType>::solve*" \
      --callgrind-out-file="$OUT/${V}_$n.out" build/implicit_profile_$V "$OUT/${V}_$n" 2 "$n" "$K" "$nx" "$nu" "$nz" "$nv" "$ng" "$ngi" "$rk" 1 >/dev/null 2>"$OUT/${V}_$n.log"
    ir=$(callgrind_annotate "$OUT/${V}_$n.out" 2>/dev/null | grep "PROGRAM TOTALS" | awk '{gsub(",","",$1); print $1}')
    printf " %16s" "$((ir / 3))"
  done
  echo
done
