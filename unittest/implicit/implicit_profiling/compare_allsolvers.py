"""Compare bench_svd outputs of the base and cur builds (all four solvers): return flags and dumped solutions.
usage: python3 compare_allsolvers.py <dir> <mode> [<mode> ...]  (files <mode>_{base,cur}_{runs.csv,solutions.txt})"""
import csv
import os
import sys

d = sys.argv[1]
for m in sys.argv[2:]:
    a = list(csv.DictReader(open(os.path.join(d, f"{m}_base_runs.csv"))))
    b = list(csv.DictReader(open(os.path.join(d, f"{m}_cur_runs.csv"))))
    flags = all(all(x[k] == y[k] for k in ("status", "ret_expl", "ret_reform", "ret_accel", "ret_impl")) for x, y in zip(a, b))
    sa = open(os.path.join(d, f"{m}_base_solutions.txt")).read().splitlines()
    sb = open(os.path.join(d, f"{m}_cur_solutions.txt")).read().splitlines()
    solvers = ("expl", "reform", "accel", "impl")
    same = {s: sum(1 for x, y in zip(sa, sb) if x.split(",")[2] == s and x == y) for s in solvers}
    tot = {s: sum(1 for x in sa if x.split(",")[2] == s) for s in solvers}
    ok = sum(r["status"] == "ok" for r in a)
    wide = sum(1 for r in a if int(r["nv"]) < int(r["nz"]))
    print(f"{m}: {len(a)} problems ({ok} solved by all, {wide} with wide D), return flags identical: {flags}; "
          f"bit-identical solutions: " + ", ".join(f"{s} {same[s]}/{tot[s]}" for s in solvers))
