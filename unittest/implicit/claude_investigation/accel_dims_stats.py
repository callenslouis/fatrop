"""Statistics of the matrix factorized by the accelerated (block-wise) LU, from bench_svd's *_accel_dims.csv
(uniform sampler, successful problems, non-terminal stages). Prints to stdout.
The factorized matrix is A_k (gamma x nu_accel): rows = [ng_true path | nv implicit dyn | nc carried], cols = [nu_true u | nz z];
the path-constraint rows have a structural zero block of size ng_true x nz.
usage: python3 accel_dims_stats.py <prefix> [<prefix> ...]"""
import csv
import sys

import numpy as np


def qs(v):
    v = np.asarray(v, float)
    return f"min {v.min():.0f}, median {np.median(v):.0f}, 90% {np.quantile(v, .9):.0f}, max {v.max():.0f}"


for prefix in sys.argv[1:]:
    R = [r for r in csv.DictReader(open(prefix + "_accel_dims.csv")) if int(r["k"]) < int(r["K"]) - 1]
    # one row per problem is enough (constant dimensions over the stages), but gamma/nc/rho vary with k
    g = [int(r["gamma"]) for r in R]
    nu = [int(r["nu_accel"]) for r in R]
    nx = [int(r["nx"]) for r in R]
    zf = [int(r["ng_true"]) * int(r["nz"]) / max(1, int(r["gamma"]) * int(r["nu_accel"])) for r in R]
    sq = sum(int(r["gamma"]) == int(r["nu_accel"]) for r in R)
    wide = sum(int(r["gamma"]) < int(r["nu_accel"]) for r in R)
    tall = sum(int(r["gamma"]) > int(r["nu_accel"]) for r in R)
    full = sum(int(r["rho"]) == min(int(r["gamma"]), int(r["nu_accel"])) for r in R)
    rowdef = sum(int(r["rho"]) < int(r["gamma"]) for r in R)
    nc = [int(r["nc"]) for r in R]
    print(f"{prefix}: {len(R)} stage factorizations from {len({r['problem'] for r in R})} problems")
    print(f"  rows gamma: {qs(g)}")
    print(f"  cols nu_accel = nu + nz: {qs(nu)}")
    print(f"  extra rows carried along (nx + 1 = rhs width of the solve): {qs([x + 1 for x in nx])}")
    print(f"  carried constraints nc: {qs(nc)}; stages with nc > 0: {sum(x > 0 for x in nc)}")
    print(f"  structural zero fraction ng_true*nz/(gamma*nu): {qs([100 * z for z in zf])} (percent)")
    print(f"  shape: square {sq}, wide (gamma < nu) {wide}, tall (gamma > nu) {tall}")
    print(f"  rank rho = min(gamma, nu): {full}; rho < gamma (constraints carried to the previous stage): {rowdef}")
    mx = max(max(g), max(nu))
    print(f"  largest dimension: {mx}")
