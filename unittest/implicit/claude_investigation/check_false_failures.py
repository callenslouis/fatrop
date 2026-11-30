"""Diagnostic: KKT condition number of well-posed problems on which the solvers succeed vs. fail (bench_svd v2 output).
usage: python3 check_false_failures.py <prefix> [<prefix> ...]   (prints to stdout only)"""
import csv
import sys

import numpy as np


def q(v, p):
    return float(np.quantile(v, p)) if v else float("nan")


for prefix in sys.argv[1:]:
    R = list(csv.DictReader(open(prefix + "_runs.csv")))
    print(prefix)
    for s in ["uniform", "svd:1e1", "svd:1e2", "svd:1e3", "svd:1e4", "svd:1e6", "svd:1e10"]:
        W = [r for r in R if r["sampler"] == s and int(r["kkt_npos"]) == int(r["kkt_n"])
             and int(r["kkt_nneg"]) == int(r["kkt_m"]) and int(r["kkt_nzero"]) == 0]
        for sv in ("reform", "impl"):
            ok = [float(r["kkt_cond"]) for r in W if r["ret_" + sv] == "0"]
            ff = [float(r["kkt_cond"]) for r in W if r["ret_" + sv] not in ("0", "-999")]
            fl = sorted({r["ret_" + sv] for r in W if r["ret_" + sv] not in ("0", "-999")})
            print(f"  {s:9s} {sv:6s} ok n={len(ok):3d} cond(KKT) med {q(ok, .5):.1e} q90 {q(ok, .9):.1e}"
                  f" | false-fail n={len(ff):2d} cond(KKT) med {q(ff, .5):.1e} min {min(ff) if ff else float('nan'):.1e} flags {fl}")
