"""Summarize blocked_lu_bench output. usage: python3 analyze_blocked.py <bench.csv> (prints to stdout)."""
import csv
import sys

import numpy as np

R = list(csv.DictReader(open(sys.argv[1])))
f = lambda k: np.array([float(r[k]) for r in R])
print(f"{len(R)} configs; bit-identical: member_cpopt {sum(r['same_member_cpopt']=='1' for r in R)}, "
      f"replica {sum(r['same_replica']=='1' for r in R)}, opt {sum(r['same_opt']=='1' for r in R)}")
base = f("t_member_orig")
for k in ("t_member_orig", "t_member_cpopt", "t_replica", "t_opt"):
    t = f(k)
    print(f"{k:15s} median {np.median(t)/1e3:6.2f} us  sum {t.sum()/1e3:8.1f} us  ratio vs member_orig: median {np.median(t/base):.3f}, total {t.sum()/base.sum():.3f}")
for w in ("rep", "opt"):
    secs = ["lu1", "plrank", "schur", "lu2", "gather", "trsm", "pack", "gemm"]
    tot = sum(f(f"{w}_{s}").sum() for s in secs)
    print(f"{w} sections (share of summed time): " + ", ".join(f"{s} {100*f(f'{w}_{s}').sum()/tot:.0f}% ({np.median(f(f'{w}_{s}'))/1e3:.2f} us med)" for s in secs))
