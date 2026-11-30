"""Summarize the paired Q1 runs (bench_svd output). usage: python3 analyze_q1.py <out.md> <prefix1> [<prefix2> ...]
Writes markdown tables; refuses to overwrite <out.md>."""
import csv
import math
import os
import sys

import numpy as np

SOLVERS = ["expl", "reform", "accel", "impl"]


def load(prefix):
    with open(prefix + "_runs.csv") as f:
        return list(csv.DictReader(f))


def q(v, p):
    return float(np.quantile(np.asarray(v, float), p)) if len(v) else float("nan")


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, float) and (abs(x) >= 1e4 or (0 < abs(x) < 1e-2)):
        return f"{x:.1e}"
    return f"{x:.{d}g}" if isinstance(x, float) else str(x)


def summarize(prefix, out):
    rows = load(prefix)
    samplers = []
    for r in rows:
        if r["sampler"] not in samplers:
            samplers.append(r["sampler"])
    samplers.sort(key=lambda s: (s != "uniform", float(s.split(":")[1]) if ":" in s else 0))
    by = {(int(r["problem"]), r["sampler"]): r for r in rows}
    problems = sorted({int(r["problem"]) for r in rows})
    N = len(problems)
    out.append(f"\n### Mode `{prefix.split('q1_')[-1].rsplit('_', 1)[0]}` ({N} paired problems, file `{os.path.basename(prefix)}_runs.csv`)\n")

    # conditioning of D under the uniform sampler
    cu = [float(by[(p, "uniform")]["condD_max"]) for p in problems
          if int(by[(p, "uniform")]["nz"]) > 0 and int(by[(p, "uniform")]["nv"]) > 0]
    sq = [p for p in problems if int(by[(p, "uniform")]["nz"]) == int(by[(p, "uniform")]["nv"]) > 0]
    out.append(f"Uniform sampler, κ(D) = max over stages of σmax/σmin of D (problems with nz, nv > 0, n = {len(cu)}): "
               f"median {fmt(q(cu, .5))}, 90 % {fmt(q(cu, .9))}, 99 % {fmt(q(cu, .99))}, max {fmt(max(cu) if cu else float('nan'))}; "
               f"square D (nv = nz) in {len(sq)} problems.\n")

    # robustness
    out.append("| sampler | ok | failed: explicit problem too (D-independent) | failed: only implicit-derived solvers | of which exception | D declared rank deficient by impl LU | ok in uniform but failed here |")
    out.append("|---|---|---|---|---|---|---|")
    for s in samplers:
        ok = sum(by[(p, s)]["status"] == "ok" for p in problems)
        fs = sum(by[(p, s)]["status"] != "ok" and by[(p, s)]["ret_expl"] not in ("0",) for p in problems)
        fi = sum(by[(p, s)]["status"] != "ok" and by[(p, s)]["ret_expl"] == "0" for p in problems)
        ex = sum(by[(p, s)]["status"].startswith("exception") for p in problems)
        haveD = [p for p in problems if int(by[(p, s)]["nz"]) > 0 and int(by[(p, s)]["nv"]) > 0 and int(by[(p, s)]["K"]) > 1]
        rd = sum(by[(p, s)]["rankD_full"] == "0" for p in haveD)
        lost = sum(by[(p, "uniform")]["status"] == "ok" and by[(p, s)]["status"] != "ok" for p in problems)
        out.append(f"| {s} | {ok} | {fs} | {fi} | {ex} | {rd} / {len(haveD)} | {lost} |")
    out.append("")
    # exception messages
    msgs = {}
    for r in rows:
        if r["status"].startswith("exception"):
            msgs[r["status"][:90]] = msgs.get(r["status"][:90], 0) + 1
    if msgs:
        out.append("Exceptions: " + "; ".join(f"`{m}` ×{c}" for m, c in msgs.items()) + "\n")
    flags = {}
    for r in rows:
        if r["status"] == "flag" and r["ret_expl"] == "0":
            key = (r["sampler"], r["ret_reform"], r["ret_accel"], r["ret_impl"])
            flags[key] = flags.get(key, 0) + 1
    if flags:
        out.append("Return flags (reform, accel, impl) of the D-induced failures (0 ok, 1 INDEFINITE, 2 NOFULL_RANK): " +
                   "; ".join(f"{k[0]}: ({k[1]},{k[2]},{k[3]}) ×{c}" for k, c in sorted(flags.items())) + "\n")

    # timing ratios (paired, problems ok in both)
    for col, label in (("t", "mean of 10 repetitions"), ("tmin", "min of 10 repetitions")):
        out.append(f"Paired timing ratio t(sampler) / t(uniform), {label}: median [IQR] over problems ok under both samplers")
        out.append("")
        out.append("| sampler | n pairs | expl (control) | reform | accel | impl | LU reform | LU accel |")
        out.append("|---|---|---|---|---|---|---|---|")
        for s in samplers:
            if s == "uniform":
                continue
            pairs = [p for p in problems if by[(p, s)]["status"] == "ok" and by[(p, "uniform")]["status"] == "ok"]
            cells = []
            keys = [f"{col}_{x}" for x in SOLVERS] + (["lu_reform", "lu_accel"] if col == "t" else [])
            for k in keys:
                rr = [float(by[(p, s)][k]) / float(by[(p, "uniform")][k]) for p in pairs if float(by[(p, "uniform")][k]) > 0]
                cells.append(f"{q(rr, .5):.3f} [{q(rr, .25):.2f}, {q(rr, .75):.2f}]" if rr else "–")
            if col != "t":
                cells += ["", ""]
            out.append(f"| {s} | {len(pairs)} | " + " | ".join(cells) + " |")
        out.append("")
    # timing ratio restricted to problems where rank of D was full under both
    out.append("Same ratio (mean timing), restricted to pairs where the implicit LU found D full rank under both samplers (no structural change):")
    out.append("")
    out.append("| sampler | n pairs | expl | reform | accel | impl |")
    out.append("|---|---|---|---|---|---|")
    for s in samplers:
        if s == "uniform":
            continue
        pairs = [p for p in problems if by[(p, s)]["status"] == "ok" and by[(p, "uniform")]["status"] == "ok"
                 and by[(p, s)]["rankD_full"] == "1" and by[(p, "uniform")]["rankD_full"] == "1"]
        cells = []
        for x in SOLVERS:
            rr = [float(by[(p, s)]["t_" + x]) / float(by[(p, "uniform")]["t_" + x]) for p in pairs]
            cells.append(f"{q(rr, .5):.3f} [{q(rr, .25):.2f}, {q(rr, .75):.2f}]" if rr else "–")
        out.append(f"| {s} | {len(pairs)} | " + " | ".join(cells) + " |")
    out.append("")

    if "kkt_npos" in rows[0]:
        inertia_tables(by, problems, samplers, out)

    # accuracy
    out.append("Accuracy over successful problems: median / 90 % / max of the relative error; '>1e-6' = number of problems above the benchmark's mismatch threshold")
    out.append("")
    out.append("| sampler | n ok | diff_impl | diff_accel | err_reform (vs ref) | err_accel (vs ref) | err_impl (vs ref) | diff >1e-6 | err_impl >1e-6 | max ref resid |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for s in samplers:
        okp = [p for p in problems if by[(p, s)]["status"] == "ok"]
        cells = []
        for k in ("diff_impl", "diff_accel", "err_reform", "err_accel", "err_impl"):
            v = [float(by[(p, s)][k]) for p in okp]
            cells.append(f"{fmt(q(v, .5))} / {fmt(q(v, .9))} / {fmt(max(v) if v else float('nan'))}")
        mm = sum(float(by[(p, s)]["diff_impl"]) > 1e-6 or float(by[(p, s)]["diff_accel"]) > 1e-6 for p in okp)
        me = sum(float(by[(p, s)]["err_impl"]) > 1e-6 for p in okp)
        rr = max(float(by[(p, s)]["ref_resid"]) for p in problems)
        out.append(f"| {s} | {len(okp)} | " + " | ".join(cells) + f" | {mm} | {me} | {fmt(rr)} |")
    out.append("")


def well_posed(r):
    return int(r["kkt_npos"]) == int(r["kkt_n"]) and int(r["kkt_nneg"]) == int(r["kkt_m"]) and int(r["kkt_nzero"]) == 0


def solver_outcome(r, s):
    """'ok', 'flag' (returned a failure flag), 'exc' (exception, always from the implicit solver), 'na' (not run)."""
    v = r["ret_" + s]
    if v == "0":
        return "ok"
    if v == "-999":
        return "exc" if (s == "impl" and r["status"].startswith("exception")) else "na"
    return "flag"


def inertia_tables(by, problems, samplers, out):
    out.append("Well-posedness of the implicit problem from the exact KKT inertia (unique minimizer iff inertia = (n, m, 0)), "
               "and per-solver outcome. 'false fail' = solver reported a failure (flag or exception) on a well-posed problem; "
               "'missed' = solver returned SUCCESS on an ill-posed problem.")
    out.append("")
    out.append("| sampler | well-posed | median κ(KKT) (well-posed) | reform ok / false fail | accel ok / false fail | impl ok / false fail | ill-posed | reform flagged / missed | accel flagged / missed | impl flagged / missed |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for s in samplers:
        R = [by[(p, s)] for p in problems]
        W = [r for r in R if well_posed(r)]
        I = [r for r in R if not well_posed(r)]
        kc = [float(r["kkt_cond"]) for r in W]
        cells = []
        for sv in ("reform", "accel", "impl"):
            o = [solver_outcome(r, sv) for r in W]
            cells.append(f"{o.count('ok')} / {o.count('flag') + o.count('exc')}")
        cells2 = []
        for sv in ("reform", "accel", "impl"):
            o = [solver_outcome(r, sv) for r in I]
            cells2.append(f"{o.count('flag') + o.count('exc')} / {o.count('ok')}")
        out.append(f"| {s} | {len(W)} | {fmt(q(kc, .5))} | " + " | ".join(cells) + f" | {len(I)} | " + " | ".join(cells2) + " |")
    out.append("")
    out.append("Accuracy on well-posed problems where reform, accel and impl all returned SUCCESS (explicit solver ignored): "
               "median / 90 % / max of the error w.r.t. the dense reference, and number of problems with error > 1e-6")
    out.append("")
    out.append("| sampler | n | err_reform | err_accel | err_impl | reform >1e-6 | accel >1e-6 | impl >1e-6 | median κ(KKT) |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for s in samplers:
        R = [by[(p, s)] for p in problems if well_posed(by[(p, s)]) and all(by[(p, s)]["ret_" + x] == "0" for x in ("reform", "accel", "impl"))
             and float(by[(p, s)]["err_impl"]) >= 0]
        cells, cnt = [], []
        for k in ("err_reform", "err_accel", "err_impl"):
            v = [float(r[k]) for r in R]
            cells.append(f"{fmt(q(v, .5))} / {fmt(q(v, .9))} / {fmt(max(v) if v else float('nan'))}")
            cnt.append(str(sum(x > 1e-6 for x in v)))
        kc = [float(r["kkt_cond"]) for r in R]
        out.append(f"| {s} | {len(R)} | " + " | ".join(cells) + " | " + " | ".join(cnt) + f" | {fmt(q(kc, .5))} |")
    out.append("")
    out.append("(err_* is only available for problems where all four solvers succeeded, since the benchmark loop stops at the first failure; "
               "the table above therefore also requires the explicit solver to succeed.)")
    out.append("")


def main():
    outfile = sys.argv[1]
    if os.path.exists(outfile):
        sys.exit(f"refusing to overwrite {outfile}")
    out = ["# Q1 summary (generated by analyze_q1.py)"]
    for prefix in sys.argv[2:]:
        summarize(prefix, out)
    with open(outfile, "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
