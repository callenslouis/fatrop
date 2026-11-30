"""Per-solver timing comparison of bench_svd runs (base vs cur, interleaved rounds).
usage: python3 allsolvers_timing.py <dir> <rounds> [<out.md>]  (files <mode>_<variant>_r<round>_runs.csv)
Per problem solved by all four solvers in every run: ratio = mean over rounds of cur time / mean of base time."""
import csv
import os
import sys

import numpy as np

d, R = sys.argv[1], int(sys.argv[2])
solvers = ("expl", "reform", "accel", "impl")
lines = ["| mode | n | " + " | ".join(f"{s}: base [us] / new [us] (ratio)" for s in solvers) + " | base drift (impl) |",
         "|---|---|" + "---|" * len(solvers) + "---|"]
for m in ("generalized", "varying_implicit", "fully_implicit"):
    runs = {(v, r): list(csv.DictReader(open(os.path.join(d, f"{m}_{v}_r{r}_runs.csv")))) for v in ("base", "cur") for r in range(1, R + 1)}
    n = len(runs[("base", 1)])
    ok = [i for i in range(n) if all(runs[k][i]["status"] == "ok" for k in runs)]
    cells = []
    for s in solvers:
        tb = np.array([np.mean([float(runs[("base", r)][i]["t_" + s]) for r in range(1, R + 1)]) for i in ok])
        tc = np.array([np.mean([float(runs[("cur", r)][i]["t_" + s]) for r in range(1, R + 1)]) for i in ok])
        cells.append(f"{np.median(tb) / 1e3:.1f} / {np.median(tc) / 1e3:.1f} ({np.median(tc / tb):.2f})")
    drift = np.median([float(runs[("base", R)][i]["t_impl"]) / float(runs[("base", 1)][i]["t_impl"]) for i in ok])
    lines.append(f"| {m} | {len(ok)} | " + " | ".join(cells) + f" | {drift:.2f} |")
txt = "\n".join(lines)
print(txt)
if len(sys.argv) > 3:
    if os.path.exists(sys.argv[3]):
        sys.exit("refusing to overwrite " + sys.argv[3])
    open(sys.argv[3], "w").write(txt + "\n")
