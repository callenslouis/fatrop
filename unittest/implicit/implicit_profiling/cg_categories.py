"""Group callgrind self costs (Ir) of a run collected only inside the solve into categories.
usage: python3 cg_categories.py <callgrind.out> [top_n_other=12]"""
import re
import subprocess
import sys

out = subprocess.run(["callgrind_annotate", "--threshold=100", sys.argv[1]], capture_output=True, text=True).stdout
rows = []
for line in out.splitlines():
    m = re.match(r"\s*([\d,]+)\s+\(\s*[\d.]+%\)\s+(.*)", line)
    if m and "PROGRAM TOTALS" not in line:
        rows.append((int(m.group(1).replace(",", "")), m.group(2)))
cats = [
    ("LU kernel (fatrop_lu_fact_transposed, cp_core, dgead)", r"fatrop_lu_fact_transposed|dgead|cp_core|lu_cp_kernel"),
    ("dtrsm_rlnn (vectorized replacement)", r"fatrop_dtrsm_rlnn"),
    ("state row/col gathers (PermuteUpdateState*)", r"PermuteUpdateState"),
    ("BLASFEO reference fallbacks", r"blasfeo_ref_"),
    ("BLAS-3 HP (gemm/syrk/trsm/potrf kernels)", r"dgemm|dsyrk|dtrsm|dpotrf|dtrmm|blasfeo_hp_d"),
    ("copies / transposes (gecp, getr, trtr)", r"dgecp|dgetr|dtrtr|gecp|getr"),
    ("permutations (row/col swaps)", r"dcolsw|drowsw|dcolpe|drowpe|dvecpe|PermutationMatrix::"),
    ("matrix-vector / vector (gemv, trsv, rowex/in, veccp)", r"dgemv|dtrsv|trsv|drowex|drowin|dvec|veccp|rowex|rowin|dcolsc|ddia|vecsc"),
    ("pack / unpack (column-major buffers of the kernels)", r"blasfeo_pack_dmat|blasfeo_unpack_dmat"),
    ("allocation (new/malloc/free, vector)", r"malloc|_int_free|operator new|operator delete|_M_|memset|memcpy|allocate"),
]
tot = sum(c for c, _ in rows)
acc = {n: 0 for n, _ in cats}
other = []
for c, f in rows:
    for n, pat in cats:
        if re.search(pat, f):
            acc[n] += c
            break
    else:
        other.append((c, f))
print(f"total Ir inside solve: {tot:,}")
for n, _ in cats:
    print(f"  {100 * acc[n] / tot:5.1f} %  {n}")
o = sum(c for c, _ in other)
print(f"  {100 * o / tot:5.1f} %  other (fatrop code itself etc.):")
for c, f in sorted(other, reverse=True)[: int(sys.argv[2]) if len(sys.argv) > 2 else 12]:
    f = re.sub(r"\[/[^]]*\]", "", f)
    f = re.sub(r"\(fatrop::ProblemInfo.*", "", f)
    print(f"        {100 * c / tot:5.1f} %  {f[:110]}")
