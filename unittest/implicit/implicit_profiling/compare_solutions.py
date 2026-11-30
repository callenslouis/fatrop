"""Compare the solutions (and return flags) of two runs of run_scenarios.sh.
usage: python3 compare_solutions.py <dirA> <dirB>"""
import csv
import glob
import os
import sys

import numpy as np

a, b = sys.argv[1], sys.argv[2]
for fa in sorted(glob.glob(os.path.join(a, "*_solution.txt"))):
    n = os.path.basename(fa).replace("_solution.txt", "")
    fb = os.path.join(b, n + "_solution.txt")
    if not os.path.exists(fb):
        continue
    ta, tb = open(fa).read(), open(fb).read()
    ra = list(csv.DictReader(open(os.path.join(a, n + "_times.csv"))))
    rb = list(csv.DictReader(open(os.path.join(b, n + "_times.csv"))))
    flags = ({r["ret"] for r in ra}, {r["ret"] for r in rb})
    if ta == tb:
        print(f"{n}: bit-identical (x and multipliers), ret {flags[0]} / {flags[1]}")
        continue
    va = np.array([float(v) for v in ta.split()])
    vb = np.array([float(v) for v in tb.split()])
    d = np.abs(va - vb)
    print(f"{n}: DIFFERENT, max |diff| {d.max():.3e}, max rel {d.max() / max(np.abs(va).max(), 1e-300):.3e}, "
          f"{int((d > 0).sum())} of {len(d)} entries differ, ret {flags[0]} / {flags[1]}")
