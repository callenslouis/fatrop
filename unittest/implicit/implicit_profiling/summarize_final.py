"""Summarize final_timing.sh output: per scenario, median solve time of base and cur (median over rounds of the per-round
medians), the ratio cur / base per round, and the base drift between rounds (max / min of the per-round base medians).
usage: python3 summarize_final.py <outdir> [<out.md>]"""
import csv
import glob
import os
import re
import sys

import numpy as np

d = sys.argv[1]
data = {}
for f in glob.glob(os.path.join(d, "*", "*_times.csv")):
    m = re.match(r"(fatrop_\w+?)_r(\d+)_", os.path.basename(os.path.dirname(f)))
    v, r = m.group(1), int(m.group(2))
    R = list(csv.DictReader(open(f)))
    n = R[0]["name"]
    data.setdefault(n, {}).setdefault(v, {})[r] = (float(np.median([float(x["t_total"]) for x in R])) / 1e3, R[0])
order = ["A", "B", "C", "D", "E", "F", "Am", "Bm", "Cm", "Dm", "Em", "Fm", "AX", "BX", "EX"]
lines = ["| scenario | K, nx, nu, nz, nv, ng, ng_ineq, rank D | baseline [us] | new [us] | new / baseline (per round) | baseline drift |",
         "|---|---|---|---|---|---|"]
for n in order:
    if n not in data:
        continue
    b, c = data[n]["fatrop_base"], data[n]["fatrop_cur"]
    rounds = sorted(set(b) & set(c))
    rb = [b[r][0] for r in rounds]
    rc = [c[r][0] for r in rounds]
    ratios = [rc[i] / rb[i] for i in range(len(rounds))]
    x = b[rounds[0]][1]
    dims = f"{x['K']}, {x['nx']}, {x['nu']}, {x['nz']}, {x['nv']}, {x['ng']}, {x['ng_ineq']}, {'full' if x['rankD'] == '-1' else x['rankD']}"
    lines.append(f"| {n} | {dims} | {np.median(rb):.0f} | {np.median(rc):.0f} | {np.median(ratios):.2f} ({', '.join(f'{q:.2f}' for q in ratios)}) | {max(rb) / min(rb):.2f} |")
txt = "\n".join(lines)
print(txt)
if len(sys.argv) > 2:
    if os.path.exists(sys.argv[2]):
        sys.exit("refusing to overwrite " + sys.argv[2])
    open(sys.argv[2], "w").write(txt + "\n")
