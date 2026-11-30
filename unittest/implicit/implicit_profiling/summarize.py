"""Summarize implicit_profile *_times.csv files: median per column (microseconds) per scenario.
usage: python3 summarize.py <dir> [<dir2>]  (with two dirs: ratio dir2 / dir for t_total and the main sections)"""
import csv
import glob
import os
import sys

import numpy as np


def load(d):
    out = {}
    for fn in sorted(glob.glob(os.path.join(d, "*_times.csv"))):
        R = list(csv.DictReader(open(fn)))
        if R:
            out[R[0]["name"]] = R
    return out


def med(R, k):
    return float(np.median([float(r[k]) for r in R])) / 1e3


A = load(sys.argv[1])
cols = list(next(iter(A.values()))[0].keys())[11:]
if len(sys.argv) == 2:
    print("median us per solve; ret = return flag of the first repetition")
    for n, R in A.items():
        tot = med(R, "t_total")
        print(f"\n== {n}: K={R[0]['K']} nx={R[0]['nx']} nu={R[0]['nu']} nz={R[0]['nz']} nv={R[0]['nv']} ng={R[0]['ng']} "
              f"ng_ineq={R[0]['ng_ineq']} rankD={R[0]['rankD']} ret={R[0]['ret']} reps={len(R)}")
        for c in cols:
            v = med(R, c)
            if v > 0.005 * tot:
                print(f"   {c:16s} {v:9.1f}  ({100 * v / tot:4.1f} %)")
else:
    B = load(sys.argv[2])
    print("median us: first dir -> second dir (ratio)")
    for n in A:
        if n not in B:
            continue
        s = []
        for c in ["t_total", "pre", "solve", "post"]:
            a, b = med(A[n], c), med(B[n], c)
            s.append(f"{c} {a:8.1f} -> {b:8.1f} ({b / a:.3f})")
        print(f"{n}: " + " | ".join(s))
