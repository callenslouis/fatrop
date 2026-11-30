# Implicit-integrator benchmark: SVD sampling of J and sparse LU alternatives

Two questions about `unittest/implicit/general_implicit_benchmark_standalone.cpp`. Everything ran in the container `docker_fatrop_implicit` (i7-1280P, WSL2, g++ 13.3, `-O3 -march=native`, BLASFEO `X64_INTEL_HASWELL`). All new files are in `unittest/implicit/claude_investigation/`. No original source, binary or result file was changed (see the checksum section at the end).

Labels used below:
- **[M]** measured here.
- **[A]** argued analytically, or estimated from measured parts.

Sample sizes are stated with every table.

## 0. What the solvers factorize (from reading the code)

| path | matrix that is factorized | what is computed from the factors |
|---|---|---|
| `impl` (`AugSystemSolver<ImplicitOcpType>::PreProcess`, `aug_system_solver.cpp:5480ff`) | only the implicit block **D** (nv × nz) of J = [D C; 0 −I]; the −I block and C are never factorized | `BAbt_z += BAbt_e·Cᵀ`, then `BAbt·P_l·L⁻¹·U⁻¹` on nu+nx+1 rows: a product of J⁻¹ with dense blocks, not only a solve |
| `accel` (`fatrop_lu_fact_blocked_transposed`, `aug_system_solver.cpp:2448`) | the stage constraint Jacobian with respect to the controls [u; z] of the *reformulated* problem: A_k = [G_u 0; M_u M_z], with γ_k = ng_true + nv + nc rows and nu + nz columns. The structural zero is "path constraints do not depend on z". J itself is not factorized: −D appears inside M_z, and C and −I are eliminated by the reformulation | LU 1 of G_u (rank ρ1), Schur complement, LU 2 (rank ρ2), and the transform of the nx+1 bottom rows ([A_x g]ᵀ·L⁻ᵀ). The recursion then forms `Ggt_tilde` with a trsm (nx+1 dense right-hand sides), the projected Hessian, and the carried constraints `Hh` (γ−ρ rows) |
| `reform` | the same A_k, but as one unstructured LU (`fatrop_lu_fact_transposed`) | same as accel |

All these LUs use `fatrop_lu_fact_transposed` (`lu_factorization.cpp:158`). It is a **scalar, complete-pivoting, rank-revealing** loop: it searches the whole remaining submatrix with `max_el` at every step, and it stops at the first pivot with |p| < `lu_fact_tol` = 1e-5, an **absolute** tolerance. The Riccati Cholesky declares `INDEFINITE` when a factor diagonal is below an absolute 1e-8 (`check_reg`, `aug_system_solver.cpp:125`).

---

## Question 1: SVD-based sampling J = U Σ Vᵀ

### Direct answer

- **Does it make sense? Yes, but only for the dense block D (nv × nz). Never for the whole J.** [A]
  - A dense U Σ Vᵀ for all of J breaks the [D C; 0 −I] structure. Three things depend on that structure:
    - the implicit solver checks it explicitly and throws otherwise (`PreProcess`);
    - the reformulated and accelerated problems are derived by eliminating the explicit states;
    - the accelerated solver's zero block relies on it.
  - The i.i.d. uniform sampler gives no control over κ(D), and its κ depends strongly on shape:
    - In `generalized` mode D is almost always rectangular, so it is well conditioned (median κ ≈ 6).
    - In `varying_implicit` and `fully_implicit` mode D is square, and κ has a heavy tail (up to 1e5–7e5).
- **Will it significantly change the results?**
  - **Timing: no.** [M] Paired timing ratios are 1.00 ± 0.01 for all four solvers up to κ(D) = 1e4. The only timing change appears at κ ≥ 1e6, where the absolute LU tolerance declares D rank deficient and the implicit solver then solves a structurally different problem (impl 1.1–1.6× slower). Restricted to pairs without such a rank change, the ratio is back to 1.00.
  - **Accuracy and robustness: yes, strongly.** [M]
    - On problems that are provably well posed (exact KKT inertia (n, m, 0)), the share flagged `INDEFINITE` rises from 2–3/130 (uniform) to 21–29/129 at κ = 1e3 and 40–45/127 at κ = 1e6 (`generalized` mode).
    - The implicit solver's accuracy degrades fastest. Its median error versus a dense reference goes from 8e-13 (uniform) to 3e-7 (κ = 1e4) and 4e-6 (κ = 1e6).
    - reform and accel keep median errors near 1e-12, but their 90th percentiles reach 1e-4.

### Reasoning

1. **Singular values of i.i.d. uniform [−1, 1] matrices.** [M] Monte Carlo with 2000 samples per shape, `runs/cond_uniform.csv`. The entry variance is 1/3, so σ_max ≈ (√m + √n)/√3.

   | shape | median κ | 99 % κ | max κ (2000) | median min-pivot (complete pivoting) | fraction of pivots < 1e-5 |
   |---|---|---|---|---|---|
   | 10×10 | 29 | 1.7e3 | 6.6e3 | 0.35 | 0 |
   | 20×20 | 67 | 5.0e3 | 7.7e4 | 0.37 | 0 |
   | 30×30 | 103 | 6.0e3 | 1.1e5 | 0.42 | 0 |
   | 11×10 | 14 | 121 | 479 | 0.60 | 0 |
   | 15×10 | 5.9 | 14 | 34 | 0.98 | 0 |
   | 20×10 / 10×20 | 4.0 / 6.0 | 7.1 / 15 | 9 / 22 | ≈1 | 0 |
   | 30×10 | 2.8 | 4.2 | 5.2 | 1.0 | 0 |

   - **Square case:** κ grows roughly linearly in n, with a heavy tail (P(κ > t·n) ∝ 1/t, as for Gaussian matrices).
   - **Non-square case:** κ concentrates near (1+√β)/(1−√β) with β = min/max, and the tail is light.
   - **In the benchmark itself** [M] (κ of D for the worst stage of each problem, uniform sampler, 200 problems per mode):
     - `generalized`: median 6.5, 99 % 242, max 607 (D square in only 7 of 185 problems);
     - `varying_implicit`: median 169, 99 % 2.2e4, max 1.8e5;
     - `fully_implicit`: median 341, 99 % 6.3e4, max 6.8e5.
   - **The uniform sampler never triggers the absolute pivot tolerance.** With SVD sampling it is triggered from about κ ≈ 1e6 (10×10: 40 %; 20×10: 86 %; 30×30: 0 % at 1e6 and 99.5 % at 1e7). This is because the 1e-5 tolerance is absolute while σ_max ≈ 3.7–6.3.
2. **Structure.** [A] Only D is "genuinely dense" in a way that matters:
   - **C** only enters as `BAbt_z + BAbt_e·Cᵀ`, so it does not affect solvability.
   - **The −I block** is required by all derived problems.

   So the sampler used here is **D = U Σ Vᵀ**, with:
   - U and V Haar (QR of a Gaussian matrix with the sign correction);
   - Σ log-uniform in [σ_max/κ, σ_max] with both endpoints pinned, so κ is exactly the target;
   - σ_max matched to the uniform sampler's largest singular value.

   It is applied in the implicit problem **before** the reformulated and accelerated problems are derived from it, so all four solvers still solve the same, consistent problem. All other blocks (BAbt, C, G, Hessians, FuFx) stay i.i.d. uniform.
3. **Why timing is data-independent.** [A + M]
   - Dense LU here performs the same operations for any data of a given size. The complete-pivoting search scans the whole submatrix regardless of values, and row and column swaps are always executed. BLASFEO kernels have no data-dependent branches.
   - The only data dependence is a **rank decision**: the loop stops early, and the recursion changes shape (ρ, carried constraints, new controls in impl). These decisions only change once σ_min of D drops below about 1e-5, i.e. κ ≳ 1e6 for the matched scale.
   - The explicit solver, whose problem is identical under all samplers, serves as a negative control. Its ratio is 1.00 [0.95, 1.05] throughout, which is the noise floor.

### Experiment setup

- **`bench_svd.cpp`** is a copy of the standalone benchmark. The `BenchmarkManager` class is verbatim except for:
  - the include of `random_matrix_ci.hpp`: the same `mt19937(0)` generator, but reseedable;
  - the optional overwrite of D (above);
  - two methods: a dense reference solution, and the KKT inertia.
- **New `main()`:**
  - For problem p, `srand(seed)` (dimensions) and the matrix generator are reseeded with `seed = 1 + p` for **every** sampler. All samplers therefore see identical dimensions and identical matrices except D. The SVD factors come from a separate generator seeded by (seed, k), so U and V are also shared across the κ regimes.
  - Failed problems are **recorded, not retried**, which keeps the pairing.
  - Each sampler runs 10 repetitions in shuffled solver order, as in the original. The order of samplers within a problem is also shuffled.
  - 3 warm-up problems are discarded.
- **Reference:**
  - The implicit problem's KKT matrix (inequalities eliminated as in the solvers) is solved with a dense LU plus 3 steps of iterative refinement, with residuals in long double. Its sign convention is validated by agreement to about 1e-12 with all solvers on well-conditioned problems.
  - Well-posedness comes from the exact inertia (symmetric eigenvalues) of the same KKT matrix.
  - `err_*` = max |(u, x) − (u, x)_ref| / max |(u, x)_ref|.
  - `diff_*` are the benchmark's own metrics (relative to `reform`).
- **Sample size:** 200 paired problems per mode × 7 samplers (`uniform`, `svd:1e1`, `1e2`, `1e3`, `1e4`, `1e6`, `1e10`), for 3 modes. The v1 runs were made without the inertia column; the v2 runs are identical in every status, flag and error (checked: 0 of 4,200 rows differ), so v2 is reported.

### Results (`generalized` mode, 200 paired problems; full tables for all modes in `runs/q1v2_summary.md`)

**Timing**, paired ratio t(sampler)/t(uniform): median [IQR] over the problems that succeed under both samplers (n pairs). [M]

| sampler | n | expl (control) | reform | accel | impl |
|---|---|---|---|---|---|
| svd:1e1 | 116 | 1.003 [0.96, 1.04] | 1.003 [0.98, 1.03] | 1.007 [0.98, 1.03] | 0.997 [0.96, 1.04] |
| svd:1e2 | 108 | 1.001 [0.95, 1.05] | 1.006 [0.97, 1.04] | 1.011 [0.97, 1.04] | 1.006 [0.97, 1.04] |
| svd:1e3 | 91 | 0.999 [0.96, 1.04] | 1.005 [0.97, 1.04] | 0.996 [0.97, 1.03] | 0.996 [0.96, 1.03] |
| svd:1e4 | 78 | 1.000 [0.96, 1.05] | 0.996 [0.98, 1.03] | 1.011 [0.96, 1.04] | 1.000 [0.96, 1.03] |
| svd:1e6 | 72 | 0.997 [0.96, 1.04] | 1.002 [0.97, 1.04] | 1.011 [0.96, 1.04] | 1.023 [0.99, 1.11] |
| svd:1e10 | 76 | 1.007 [0.97, 1.06] | 1.009 [0.97, 1.03] | 1.018 [0.98, 1.04] | **1.086 [1.02, 1.25]** |

- For impl at κ = 1e10, the ratio is 1.60 in `varying_implicit` and 1.52 in `fully_implicit`.
- Restricted to pairs where D stays full rank under both samplers, impl is 0.99–1.01 in all modes.
- The LU sub-timers (`lu_reform`, `lu_accel`) behave the same way: 0.99–1.03.
- Min-of-10 timings give the same picture.

**Robustness** (200 problems). [M] A "false fail" is a failure flag or exception on a problem whose KKT inertia is correct. A "missed" case is SUCCESS on an ill-posed problem.

| sampler | all 4 ok (what the original loop keeps) | well-posed | false fail reform / accel / impl | ill-posed: missed (r / a / i) | D declared rank deficient by impl LU |
|---|---|---|---|---|---|
| uniform | 116 | 131 | 3 / 3 / 2 | 0 / 0 / 0 | 0 / 185 |
| svd:1e1 | 117 | 130 | 2 / 2 / 2 | 1 / 1 / 1 | 0 / 185 |
| svd:1e2 | 108 | 130 | 12 / 12 / 11 | 1 / 1 / 1 | 0 / 185 |
| svd:1e3 | 91 | 129 | 28 / 29 / 21 | 1 / 1 / 1 | 0 / 185 |
| svd:1e4 | 78 | 129 | 42 / 45 / 27 | 1 / 1 / 1 | 0 / 185 |
| svd:1e6 | 72 | 127 | 44 / 45 / 40 | 2 / 2 / 1 | 133 / 185 |
| svd:1e10 | 76 | 126 | 45 / 45 / 27 | 3 / 3 / 3 | 171 / 185 |

- **The original loop's retries are mostly D-independent** [M]:
  - 61 of the 84 failed problems under the uniform sampler fail in the *explicit* problem too, which is a dimension issue.
  - About one third of all generated implicit problems are ill-posed (wrong inertia), under every sampler, and are correctly flagged.
- **All false failures are `INDEFINITE`.** They are not near-singular problems: median κ(KKT) of the falsely flagged problems is about 1e6, with minimum 1.5e4, against about 2e5 for the problems that succeed (`check_false_failures.py`).
- **Selection bias** [M]: the median KKT size of the successful problems drops under ill-conditioned D (`fully_implicit`: 412 → 236 at κ = 1e6). A retry-until-success benchmark therefore shifts its dimension mix.
- **Other modes:**
  - `varying_implicit`: false fails 8 / 9 / 9 (uniform) vs. 7 / 7 / 7 (svd:1e1).
  - `fully_implicit`: 10 / 10 / 11 (uniform) vs. 4 / 4 / 4 (svd:1e1).
  - In these square-D modes the uniform sampler sits between the svd:1e1 and svd:1e2 regimes.

**Accuracy** (well-posed problems where all solvers succeed): median / 90 % of err vs. the reference, and in parentheses the number of problems with err > 1e-6. [M]

| sampler | n | reform | accel | impl |
|---|---|---|---|---|
| uniform | 116 | 1.2e-12 / 3.4e-7 (10) | 2.9e-12 / 3.0e-7 (10) | 7.9e-13 / 2.2e-7 (11) |
| svd:1e1 | 117 | 2.3e-12 / 2.0e-6 (13) | 4.9e-12 / 5.0e-6 (14) | 1.5e-12 / 3.1e-7 (11) |
| svd:1e2 | 108 | 1.2e-11 / 9.1e-5 (17) | 2.1e-11 / 1.6e-4 (21) | 1.2e-10 / 3.1e-6 (14) |
| svd:1e3 | 91 | 4.1e-12 / 1.4e-4 (15) | 1.0e-11 / 1.2e-4 (16) | 4.8e-9 / 6.5e-6 (14) |
| svd:1e4 | 78 | 1.4e-12 / 2.2e-6 (9) | 3.1e-12 / 2.3e-6 (10) | 3.1e-7 / 4.6e-4 (28) |
| svd:1e6 | 72 | 7.2e-13 / 4.1e-7 (7) | 7.3e-13 / 1.8e-5 (8) | 3.7e-6 / 3.7e-3 (41) |
| svd:1e10 | 75 | 1.2e-12 / 2.0e-5 (11) | 1.6e-12 / 7.9e-6 (11) | 8.5e-6 / 1.2e-3 (47) |

- Even with the uniform sampler, about 9 % of the successful problems have err > 1e-6 in every solver. This comes from conditioning elsewhere in the problem, not from D.
- `diff_impl` and `diff_accel` (relative to `reform`) follow `err_impl` and `err_accel` closely. However, `reform` itself is off by more than 1e-6 in 7–17 of the problems in each regime. **`diff_*` is therefore not a ground-truth accuracy measure.**

### Commands

```bash
# baseline checksums (host), build (container)
docker exec docker_fatrop_implicit bash -c 'cd .../claude_investigation && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j16'
# (all runs below: cd .../claude_investigation/runs, after `ls` and `test -e <output>` showed each output absent)
../build/bench_svd generalized 5 tiny_gen uniform,svd:1e1,svd:1e3,svd:1e6,svd:1e10 10 1 2 1     # tiny timing run: 0.35 s
../build/cond_uniform 2000 > cond_uniform.csv
S=uniform,svd:1e1,svd:1e2,svd:1e3,svd:1e4,svd:1e6,svd:1e10
for mode in generalized varying_implicit fully_implicit; do ../build/bench_svd $mode 200 q1_${mode}_200   $S 10 1 3 1; done   # v1: 43 s / 37 s / 60 s
for mode in generalized varying_implicit fully_implicit; do ../build/bench_svd $mode 200 q1v2_${mode}_200 $S 10 1 3 1; done   # v2 (+KKT inertia): 83 s / 86 s / 122 s
python3 -I ../analyze_q1.py q1_summary.md   q1_generalized_200   q1_varying_implicit_200   q1_fully_implicit_200
python3 -I ../analyze_q1.py q1v2_summary.md q1v2_generalized_200 q1v2_varying_implicit_200 q1v2_fully_implicit_200
python3 -I ../check_false_failures.py q1v2_generalized_200 q1v2_varying_implicit_200 q1v2_fully_implicit_200
```

The v1/v2 equality check, the selection-bias medians and the LU-share medians (Q2) were short inline Python snippets over the same CSVs; they wrote no files.

### Limitations

- 200 problems per mode, but only 72–117 successful pairs per regime. One machine, no core pinning (hybrid P/E cores under WSL2): the timing noise floor is about ±4 % IQR per pair, while the medians are stable to about 1 %.
- Only D is resampled. The path-constraint and carried-constraint blocks, which produce the uniform-sampler baseline errors, stay uniform.
- The log-uniform Σ with σ_max matched to the uniform sampler is a modelling choice. Because the LU and Cholesky tolerances are absolute, the transition κ (about 1e6) scales with σ_max.
- The root cause of the `INDEFINITE` false failures (error growth in the null-space/Riccati elimination versus the absolute 1e-8 test) was **not** isolated. Only the fact that the problems are well posed was verified.

### Recommendation

- **Use SVD sampling of D (only D) as an explicit robustness/accuracy axis**, e.g. κ ∈ {1e1, 1e3, 1e5}. Keep the timing study on the current sampler, or on `svd:1e1`; timings will not change. [M]
- **If the thesis compares modes**, note the shape effect: "uniform" means κ ≈ 6 in `generalized` but κ ≈ 170–340 (heavy tail) in the square modes. [M] Realistic implicit-integrator Jacobians (J ≈ I − hA⊗∂f/∂x) are usually closer to the well-conditioned end. [A]
- **Report accuracy against a reference solution, not against `reform`**, and report the failure rate on well-posed problems separately from ill-posed and structural ones. In the original loop these are all mixed into "retries".

---

## Question 2: Sparse LU instead of the block-wise LU

### Direct answer

**No sparse LU package is a convincing replacement.** [M + A]

- **Measured on square, full-rank matrices** (the case most favorable to sparse codes):
  - KLU is the only candidate that beats the fatrop block-wise LU on numeric factorization plus solve: 0.9–1.4× at n = 10–60, or 1.5–1.9× with `klu_refactor`, which does not pivot.
  - Eigen `SparseLU`: 0.5–1.2×. UMFPACK, SuperLU and MUMPS are slower: 0.03–0.6×.
- **The real matrices are not square.** 84 % are wide, 29 % are row-rank-deficient, and the factorization must be rank revealing. KLU, SuperLU, Eigen `SparseLU`, MUMPS and PARDISO only handle square, nonsingular matrices.
- **The structure is too small to exploit.** It is a single zero block, with a median of 18 % structural zeros, in matrices of at most about 66 × 91.
- **The real bottleneck is fatrop's scalar complete-pivoting LU kernel, not missing sparsity.** The *dense* BLASFEO `dgetrf_rp` is 2.0–5.6× faster than the block-wise LU on the same matrices, and Eigen's dense partial-pivoting LU is 1.4–2.8× faster.

### Reasoning

1. **Sizes and patterns** [M] (`accel_dims_stats.py` on the uniform-sampler runs: 556 stage factorizations from 116 problems in `generalized`, 621 from 125 in `varying_implicit`):
   - **Rows** γ: median 23–25, 90 % 39–51, max 66–91.
   - **Columns** nu + nz: median 33–36, max 57.
   - **Extra rows transformed along** (nx + 1): median 29–31, max 60.
   - **Shape:** square 10 / 556, wide 468, tall 78.
   - **Rank:** ρ < γ in 159 / 556 stages (constraints carried to the previous stage). nc > 0 in 147 stages.
   - **Sparsity:** one structural zero block ng_true × nz, median 18 %, max 60 % of A_k. Everything else is dense. Because G_u is generally not square, its Schur complement fills in.
   - **J itself:** [D C; 0 −I], at most 60 × 60, about 50 % zeros, all in the identity part. The implicit solver already factors only D.
2. **What the factorization is used for** [A]: not just factor and solve. The recursion needs:
   - the rank and both permutations;
   - L⁻ᵀ applied to nx+1 dense extra rows;
   - U⁻ᵀ on nu − ρ + nx + 1 rows (`Ggt_tilde`);
   - the factors kept for the forward pass;
   - the Schur-complement rows γ − ρ (carried constraints).

   In sparse-solver terms this is a rank-revealing factorization of a rectangular matrix plus a solve with about 30–60 dense right-hand sides, and the result is dense. The dense multi-RHS solve dominates for the sparse codes (see the "solve" column).
3. **Fit of each candidate** [A]:

   | candidate | handles the real matrices? | other notes |
   |---|---|---|
   | KLU | no: square only, threshold partial pivoting, not rank revealing | lowest overhead; BTF ordering finds exactly the block-triangular structure when G_u is square |
   | UMFPACK | factorizes rectangular matrices, but solves square only | frontal overhead and per-RHS solves are too heavy at n ≤ 90 |
   | SuperLU, Eigen `SparseLU` | no: square only | supernodal machinery is overhead at these sizes |
   | MUMPS | no: square only; null-pivot detection and Schur-complement features exist | about 25 µs fixed cost per phase, more than a whole factorization here |
   | PARDISO | no: square only | not available in the container (MKL / Panua); same overhead class as MUMPS, so not tested |

   - **Symbolic analysis:** the pattern is fixed per stage and per IP iteration, so it can be amortized. In the benchmark all stages also share a pattern. It costs as much as one numeric factorization (KLU: 1.2–14 µs).
   - **Indirect addressing:** at 75–2700 nonzeros, the indexing overhead of sparse kernels outweighs the 18–25 % of zeros skipped. BLASFEO's register-blocked dense kernels win.

### Experiment setup

- **`sparse_lu_micro.cpp`** times, per configuration: symbolic analysis (repeated, then median), numeric factorization, and the solve with all w right-hand sides.
  - 10 random instances per configuration, 300 repetitions each (MUMPS: 60).
  - Reported value: median over instances of the per-instance median.
  - Dense in-place methods get a fresh copy outside the timer. Eigen's dense `compute()` includes one n² copy. The dense-to-CSC conversion is excluded for the sparse codes, which favors them.
- **Family A (accelerated LU):** square, full-rank A_k = [G_u 0; M_u M_z] with w = nx + 1, at sizes covering the measured range: n = 10, 20, 30, 28 (skewed blocks, ng_true = 8 and nu_true = 20), 50, 60.
  - `fatrop_blocked` calls the real member `AugSystemSolver<AcceleratedOcpType>::fatrop_lu_fact_blocked_transposed` on At = [Aᵀ; Bᵀ], followed by the recursion's `trsm_rlnn`. Its "numeric" time therefore already includes the L-transform of the bottom rows.
  - `fatrop_plain` is the reformulated solver's single LU.
- **Family J:** [D C; 0 −I] with w = nu + nx + 1.
  - `fatrop_Donly` replicates the implicit solver's `PreProcess` elimination.
- **Other methods:** BLASFEO `dgetrf_rp` + `drowpe` + 2 trsm, Eigen `PartialPivLU`, Eigen `SparseLU` (COLAMD), KLU (`klu_analyze` / `klu_factor` / `klu_solve`, plus `klu_refactor`), UMFPACK (IRSTEP = 0, `wsolve` per column), SuperLU (`get_perm_c` + `sp_preorder` once, `dgstrf` / `dgstrs`), MUMPS sequential (JOB = 1 / 2 / 3, silent, defaults).
- **Correctness:** every non-fatrop method has residual ≤ 3e-14. The fatrop paths reach full rank in every instance; their numerical correctness is covered by the benchmark itself.

### Results (µs; num+solve with symbolic analysis amortized; "×" = speed relative to the fatrop structured routine, > 1 is faster) [M]

| config (n, w) | fatrop_blocked | fatrop_plain | BLASFEO getrf | Eigen dense | Eigen SparseLU | KLU | KLU refactor | UMFPACK | SuperLU | MUMPS |
|---|---|---|---|---|---|---|---|---|---|---|
| A 5/5/5/5 (10, 11) | 1.6 | 1.9 (0.87×) | 0.8 (2.0×) | 1.2 (1.4×) | 3.6 (0.46×) | 1.9 (0.87×) | 1.0 (1.7×) | 7.5 (0.22×) | 4.7 (0.35×) | 57 (0.03×) |
| A 10/10/10/10 (20, 26) | 8.1 | 11.1 (0.73×) | 2.5 (3.3×) | 5.1 (1.6×) | 12.2 (0.66×) | 7.3 (1.11×) | 4.8 (1.7×) | 26 (0.31×) | 19 (0.43×) | 73 (0.11×) |
| A 15/15/15/15 (30, 31) | 17.3 | 28.1 (0.62×) | 4.5 (3.8×) | 9.4 (1.8×) | 22.1 (0.78×) | 14.7 (1.18×) | 10.3 (1.7×) | 39 (0.45×) | 35 (0.50×) | 83 (0.21×) |
| A 8/20/20/8 (28, 24) | 14.0 | 19.4 (0.72×) | 3.0 (4.6×) | 6.3 (2.2×) | 13.8 (1.02×) | 14.9 (0.94×) | 9.5 (1.5×) | 41 (0.34×) | 26 (0.54×) | 75 (0.19×) |
| A 25/25/25/25 (50, 41) | 56.2 | 103.5 (0.54×) | 11.1 (5.1×) | 22.4 (2.5×) | 50.3 (1.12×) | 40.9 (1.37×) | 30.3 (1.9×) | 96 (0.59×) | 106 (0.53×) | 171 (0.33×) |
| A 30/30/30/30 (60, 61) | 105.1 | 188.0 (0.56×) | 18.7 (5.6×) | 37.0 (2.8×) | 86.3 (1.22×) | 73.1 (1.44×) | 57.8 (1.8×) | 173 (0.61×) | 195 (0.54×) | 276 (0.38×) |
| J 5/5 (10, 26), ref = fatrop_Donly 0.7 | – | 2.2 (0.30×) | 0.7 (0.89×) | 1.6 (0.40×) | 3.8 (0.17×) | 1.6 (0.41×) | 1.1 (0.59×) | 6.6 (0.10×) | 5.7 (0.12×) | 49 (0.01×) |
| J 15/15 (30, 46), ref 4.2 | – | 29.7 (0.14×) | 4.3 (0.96×) | 10.8 (0.39×) | 20.0 (0.21×) | 10.9 (0.38×) | 8.8 (0.48×) | 32 (0.13×) | 28 (0.15×) | 91 (0.05×) |
| J 30/30 (60, 76), ref 23.5 | – | 205 (0.11×) | 18.1 (1.29×) | 43.0 (0.55×) | 79.9 (0.29×) | 52.1 (0.45×) | 44.5 (0.53×) | 122 (0.19×) | 128 (0.18×) | 304 (0.08×) |

- **Symbolic analysis**, if not amortized: KLU 1.2–14 µs, UMFPACK 2–27 µs, SuperLU 1.3–19 µs, Eigen 1–17 µs, MUMPS 21–45 µs.
- **Measured inside the benchmark** [M]: the LU sub-timer is 35 % (`generalized`), 38 % (`varying_implicit`) and 51 % (`fully_implicit`) of the accelerated solve (median, uniform sampler, 116–125 problems). The block-wise LU makes accel 1.11–1.22× faster than reform end to end.
- **Implied end-to-end gains** [A]:
  - Swapping in KLU (about 1.2–1.4× on the kernel, square full-rank cases only) would save at most about 10–15 % of an accel solve.
  - A dense BLASFEO-quality kernel (3–5×) would save about 25–40 %.

### Commands

```bash
docker exec docker_fatrop_implicit bash -c 'apt-get update && apt-get install -y libsuitesparse-dev libsuperlu-dev python3-numpy'
cd .../claude_investigation/runs
../build/sparse_lu_micro q2_tiny.csv 1 20          # tiny run, < 1 s
../build/sparse_lu_micro q2_micro.csv 10 300       # 10 s
python3 -I ../analyze_q2.py q2_micro.csv q2_summary.md
python3 -I ../accel_dims_stats.py q1v2_generalized_200 q1v2_varying_implicit_200
```

### Limitations

- The sparse codes were only measured on square, full-rank matrices. The real wide or rank-deficient cases would need an extra column-selection step, which makes them strictly worse.
- The container's system BLAS is netlib reference BLAS. UMFPACK, SuperLU and MUMPS dense kernels would be faster with OpenBLAS or MKL, but their solve and overhead terms already lose at these sizes.
- `klu_refactor` was timed with unchanged values and does not pivot, so it is not safe inside an interior-point loop without a fallback.
- PARDISO was not tested.
- The microbenchmark residual is not computed for the fatrop paths.
- 10 instances per configuration.

### Recommendation and sketch

**Do not integrate a sparse LU.** The measured upside is ≤ 1.4× on the kernel, only in the square full-rank case, and smaller still end to end. [M + A]

The larger lever is the dense kernel itself [A]:

- **Replace the scalar complete-pivoting loop** in `fatrop_lu_fact_transposed` with BLASFEO panel kernels, keeping the blocked structure of the accelerated path. For example:
  - partial (row) pivoting over the control rows of At (= `dgetrf_rp` on the nu × γ block), with a cheap rank check on the pivots, falling back to the complete-pivoting routine only when a pivot falls below the tolerance; or
  - rook pivoting.
- **Use relative tolerances**, scaled by the matrix norm, for both the LU (1e-5) and `check_reg` (1e-8). This would also remove the κ ≈ 1e6 rank-decision cliff seen in Q1.

This was not implemented: it changes the library and needs a careful rank-revealing design.

### Follow-up: can the kernel be replaced by a faster one? [M]

BLASFEO `dgetrf_rp` and Eigen `PartialPivLU` use partial (row) pivoting only and do not reveal rank (`PartialPivLU` also requires a square invertible matrix). Complete pivoting cannot be blocked, because each pivot choice needs the fully updated trailing matrix, so no library offers a BLAS-3 complete-pivoting LU. `lu_pivot_micro.cpp` therefore tests two candidate replacements on the real shapes: wide, square, tall, rank deficient and ill-conditioned matrices, with At = [Aᵀ; Bᵀ], n_max = nu and tol = 1e-5. Both candidates produce fatrop's exact output format (Uᵀ in the lower part, unit Lᵀ in the strict upper part, B L⁻ᵀ in the bottom rows, the same permutation conventions, the same rank).

- **`cp_opt`** keeps the algorithm and the pivot sequence (same search order and tie-breaking). It works on a column-major copy, with contiguous axpy updates, and fuses the pivot search into the rank-1 update.
- **`pp_fast`** runs BLASFEO `dgetrf_rp` on the nu × γ control block, which is partial pivoting over the controls (the choice of basic variables), then `dtrsm_runn` on the bottom rows and a diagonal rescaling to fatrop's format.
  - It falls back to complete pivoting if γ > nu or if any pivot is below tol. The fallback is fatrop's kernel, or `cp_opt` in `pp_fast_cpopt`.
  - In the full-row-rank case partial pivoting on At cannot break down, because a zero trailing column would imply rank deficiency.
- **`eigen_fullpiv`** (Eigen `FullPivLU` with the bottom-row transform) is a timing reference only.

Kernel time in µs, median over 10 instances × 300 repetitions (`runs/lu_pivot_micro.csv`); × is the speed-up versus fatrop:

| A (γ × nu), w | fatrop | cp_opt | pp_fast | pp_fast_cpopt | eigen_fullpiv |
|---|---|---|---|---|---|
| wide 12 × 18, 16 | 4.4 | 2.3 (1.87×) | 2.1 (2.04×) | 2.1 (2.04×) | 2.7 (1.64×) |
| wide 24 × 35, 30 | 43.2 | 24.1 (1.80×) | 15.5 (2.78×) | 14.9 (2.90×) | 24.2 (1.79×) |
| wide 45 × 57, 50 | 192.9 | 107.8 (1.79×) | 60.6 (3.18×) | 60.4 (3.19×) | 108.7 (1.78×) |
| square 30 × 30, 30 | 33.8 | 22.9 (1.48×) | 15.9 (2.13×) | 16.5 (2.05×) | 19.5 (1.74×) |
| square 60 × 60, 61 | 411.1 | 264.2 (1.56×) | 117.8 (3.49×) | 124.2 (3.31×) | 197.9 (2.08×) |
| tall 40 × 30, 30 (fallback, not tried) | 73.1 | 37.6 (1.95×) | 68.4 (1.07×) | 32.6 (2.24×) | 34.8 (2.10×) |
| wide 24 × 35, rank 18 (tried, fell back) | 25.7 | 15.4 (1.67×) | 29.2 (0.88×) | 18.1 (1.42×) | 15.5 (1.66×) |
| wide 24 × 35, κ = 1e3 … 1e6 | 27–38 | 1.71–1.91× | 2.94–3.09× | 2.35–3.25× | 1.66–1.91× |
| wide 24 × 35, κ = 1e7 (fell back) | 41.5 | 26.0 (1.59×) | 52.3 (0.79×) | 28.7 (1.45×) | 27.8 (1.49×) |

Decisions and accuracy, from 200 instances per configuration (`runs/lu_pivot_decisions.csv`, 1 repetition each, used only for this count):

- **`cp_opt` made exactly fatrop's decisions** (same rank and same Pl, Pr) in all 2,400 instances. Its factors differ only by rounding, at most 4.5e-11 absolute and 1.5e-13 in the well-conditioned cases.
- **`pp_fast` on wide matrices:** relative factor residual ≤ 1e-14, against about 1e-15 for complete pivoting.
- **`pp_fast` on square matrices:** residual up to 7.5e-12 (30 × 30) and 1.8e-11 (60 × 60). There is no spare column to choose from, and the rescaling into fatrop's format places the growth in the unit factor.
- **`pp_fast` rank decisions near the tolerance:** it accepted full rank where complete pivoting had declared rank deficiency in 6 / 200 instances at κ = 1e6 and 1 / 200 for square 60 × 60. Complete pivoting takes large pivots first, which pushes the smallness into the last pivot. It never reported a lower rank, because a failed check falls back. Eigen (relative threshold) sided with `pp_fast` in those cases.

Interpretation [A]:

- **Real mix of matrices.** The benchmark's stage factorizations are about 71 % full row rank (fast path), 14 % tall (fallback, not attempted) and 15 % wide rank-deficient (tried, then fell back). The weighted kernel speed-up is then about 1.75× for `cp_opt` and about 2.4× for `pp_fast_cpopt`.
- **End to end.** The LU sub-timer is 35–51 % of an accelerated solve, so this saves roughly 15–22 % (`cp_opt`) or 20–30 % (`pp_fast_cpopt`). The blocked variant also spends LU time in BLASFEO trsm and gemm calls, which neither change speeds up, so these figures are upper bounds.
- **Which to use.**
  - `cp_opt` is a drop-in with identical behaviour.
  - `pp_fast_cpopt` is faster but changes rank decisions near the tolerance and loses up to about 4 digits of backward accuracy on square matrices.
  - The two compose: `cp_opt` is the fallback inside `pp_fast_cpopt`.
- **Integration.** It would also need the offset and `nb_row_perm` / `nb_col_perm` overloads used by `fatrop_lu_fact_blocked_transposed`, plus a preallocated scratch buffer. This is not done here because it changes the library, and the end-to-end effect is not measured.

```bash
cd .../claude_investigation/runs
../build/lu_pivot_micro lu_pivot_tiny.csv 1 20          # tiny run
../build/lu_pivot_micro lu_pivot_micro.csv 10 300       # timing, 10 s
../build/lu_pivot_micro lu_pivot_decisions.csv 200 1    # rank decisions, 2 s
```

### Follow-up 2: `cp_opt` implemented as a drop-in and tested end to end [M]

**Result.**
- `cp_opt` now covers both dense overloads of `fatrop_lu_fact_transposed`: the plain one, and the offset one with swaps that extend beyond the block (`nb_row_perm` / `nb_col_perm`), which the blocked LU of the accelerated solver uses.
- It is **bit-identical** to the original kernel, in kernel tests and in full benchmark runs.
- With the kernels alternated inside one process, the solves get faster:
  - **reformulated:** 17–30 %;
  - **accelerated:** 4–16 %;
  - **explicit:** 11–15 %;
  - **implicit:** 10–19 %.
- Neither the library nor the original benchmark was changed. Everything below uses a patched copy of the library built in `claude_investigation/build/`.

**Implementation** (`cpopt/lu_cpopt.{hpp,cpp}`):
- **Algorithm.** It uses the same algorithm, with the same index bounds, search order, tie-breaking (including `max_el`'s start element), swap ranges and output.
- **Work area.** Only the block that the search and elimination touch is copied to a column-major buffer. There, the update is a contiguous axpy and the next pivot search is fused into it.
- **Swaps outside the block.** These parts of the swaps are applied afterwards. That is exact, because the elimination never touches them; column swaps and row swaps act on disjoint regions.
- **Rounding.** Bit-identity needed one non-obvious step. The original updates each column with a one-column `blasfeo_dgead`, and in this BLASFEO build that rounds differently depending on the row's position in the 4-row panels:
  - single leftover rows use multiply-then-add;
  - pairs and full 4-row blocks use FMA (GCC contracts the AVX kernels);
  - a 3-row run uses FMA, FMA, then multiply-then-add.

  `cpopt/gead_probe.cpp` measured this for every start offset and length, with no ambiguous rows. `cp_opt` reproduces it with explicit `std::fma` and `-ffp-contract=off`. This rule belongs to this BLASFEO build: a different BLASFEO target or compiler would need a new probe run, and otherwise only rounding-level differences would appear.

**Integration for testing** (`CMakeLists.txt`):
- `fatrop_ci_cpopt` is the unmodified library sources, except a copy of `lu_factorization.cpp` generated at configure time. In that copy the two dense kernels are renamed to `*_original`, and `cpopt/cpopt_dispatch.inc` routes calls to `cp_opt`.
- A runtime flag that defaults to `cp_opt` can select the original kernel again. It exists only for the alternating benchmark.

**Equivalence test** (`cpopt/lu_cpopt_test.cpp`, `runs/lu_cpopt_equiv.csv`):
- **7,985 / 7,985 cases are bit-identical** in the whole matrix, Pl, Pr and rank.
- The cases are about 2,000 each of:
  - the reformulated solver's call;
  - the blocked LU's first call;
  - the blocked LU's second call (offset);
  - random generic parameters: offsets with ai ≠ aj, partial swap ranges, tolerances up to 1.5.
- The data were uniform, small-integer (exact ties, exact zeros) and low-rank. About 29 % of the cases are rank-deficient.
- 57 degenerate generic cases (pivoting disabled through `nb_*_perm` = 0 or 1, values fatrop never uses) produce NaN. There, NaN payload bits are not compared, and everything else is identical.
- `lu_cpopt_test.csv` and `lu_cpopt_diag1–3.csv` are superseded runs of earlier versions that did not yet reproduce the FMA pattern and NaN start. `diag4` is the first passing run.

Kernel time per call in µs (median of 5 instances × 200 repetitions, from the same file):

| call (stage dims of At / block) | original | cp_opt | speed-up |
|---|---|---|---|
| reform, 19 × 8 | 4.0 | 2.2 | 1.82× |
| reform, 45 × 20 | 31.3 | 18.9 | 1.66× |
| reform, 65 × 26 | 72.9 | 42.3 | 1.72× |
| reform, 107 × 49 | 438 | 239 | 1.83× |
| blocked 1st LU, block 4 × 6 / 8 × 12 / 8 × 19 / 15 × 27 | 0.8 / 3.1 / 4.5 / 20.0 | 0.9 / 2.4 / 4.3 / 16.8 | 0.87× / 1.30× / 1.04× / 1.19× |
| blocked 2nd LU, block 4 × 6 / 12 × 16 / 18 × 27 / 34 × 42 | 1.3 / 7.4 / 22.5 / 130 | 1.2 / 5.7 / 16.4 / 87.7 | 1.03× / 1.30× / 1.37× / 1.48× |

The blocked LU gains less: its blocks are small, so the fixed costs of the copies and of the swaps outside the block weigh more.

**End to end, correctness** (`runs/e2e/`, `runs/cpopt_e2e_summary.md`):
- The **original benchmark source** (unmodified) was built against both libraries and run in `generalized` and `varying_implicit`, 110 runs each with 100 recorded, two rounds each. All non-timing columns are identical row by row: dimensions, `diff_impl` and `diff_accel`. The problem sequence is identical too, so every solver failure and retry happened in the same place.
- **`bench_svd`** ran 60 paired problems per mode (uniform sampler) × 2 rounds. All dumped primal solutions of all four solvers are **bit-identical** (240 / 240 lines per mode and round), and so are all return flags.

**End to end, timing.**
- **Separate runs** were too noisy on battery to use (`runs/cpopt_e2e_summary.md`): the same base binary on the same problems differed by a median factor of 0.73–1.41 between rounds.
- **Alternating build.** `bench_svd_alt` (the same source with `-DCI_LU_SWITCH`) therefore alternates the original and `cp_opt` kernels between repetitions of the same problem, 10 + 10 repetitions with the order inside each pair randomized (`runs/e2e_alt/`, `runs/cpopt_alt_summary.md`). Its solutions are also bit-identical to the base build.

Ratio of `cp_opt` to original time per problem: median [95 % bootstrap CI]; < 1 means `cp_opt` is faster.

| mode (n ok) | expl | reform | accel | impl | LU sub-timer reform | LU sub-timer accel |
|---|---|---|---|---|---|---|
| generalized (35) | 0.889 [0.81, 0.96] | 0.832 [0.81, 0.92] | 0.912 [0.88, 0.93] | 0.905 [0.83, 0.97] | 0.606 [0.57, 0.66] | 0.822 [0.76, 0.88] |
| varying_implicit (42) | 0.882 [0.83, 0.95] | 0.803 [0.77, 0.84] | 0.958 [0.90, 0.98] | 0.878 [0.84, 0.91] | 0.575 [0.55, 0.60] | 0.829 [0.79, 0.88] |
| fully_implicit (38) | 0.847 [0.77, 0.95] | 0.699 [0.69, 0.74] | 0.839 [0.82, 0.86] | 0.808 [0.77, 0.86] | 0.529 [0.50, 0.54] | 0.696 [0.66, 0.71] |

- **All four solvers get faster** because all four call this kernel: the explicit and reformulated solvers for the stage constraints and the initial stage; the accelerated solver in the blocked LU and the initial stage; the implicit solver in its recursion and its D elimination.
- **The gain grows with the LU share.** With the original kernel the LU sub-timer is 43–61 % of the reformulated solve and 34–52 % of the accelerated solve; `fully_implicit` has the largest share and the largest gain.
- **Effect on the solver comparison.** The relative advantage of the accelerated solver over the reformulated one shrinks with `cp_opt`, because the reformulated solver gains more.

**Limitations.**
- The problem counts are small: 35–42 successful problems per mode.
- All timing was done on battery. The alternation removes slow drift, but not the CPU's frequency scaling within a run.
- The bit-identity depends on this BLASFEO build's FMA pattern (see above).
- `cp_opt` uses a thread-local scratch buffer that grows to the largest block it has seen. A library version would preallocate it in the solver.

```bash
cd .../claude_investigation/runs
../build/lu_cpopt_test lu_cpopt_equiv.csv 2000 200                    # equivalence + kernel timings, 3 s
../build/gead_probe                                                     # BLASFEO dgead rounding pattern (stdout)
# e2e/ (fresh dir): R in 1 2, for each mode: base then cp_opt
CI_DUMP_SOLUTIONS=1 ../../build/bench_svd{,_cpopt} <mode> 60 svd_<mode>_<base|cpopt>_r<R> uniform 10 1 3 0
(mkdir orig_<mode>_<v>_r<R> && cd $_ && ../../../build/benchmark_orig_<base|cpopt> <mode> 110)
python3 -I ../analyze_cpopt.py e2e cpopt_e2e_summary.md
# e2e_alt/ (fresh dir)
CI_DUMP_SOLUTIONS=1 ../../build/bench_svd_alt <mode> 60 alt_<mode> uniform 20 1 3 0
python3 -I ../analyze_cpopt_alt.py cpopt_alt_summary.md e2e_alt/alt_generalized e2e_alt/alt_varying_implicit e2e_alt/alt_fully_implicit
```

(`bench_svd_alt` was later extended to three variants, see Follow-up 3; the two-variant runs above used the earlier version.)

### Follow-up 3: less overhead in the accelerated solver [M]

**Result.** All results stay bit-identical to the original library:
- **Blocked LU:** 2.4× faster than the original (total-time ratio 0.42) and 1.46× faster than with `cp_opt` alone (on 150 real stage configurations).
- **Accelerated solve:** 8–10 % faster than with `cp_opt` alone, and 20–32 % faster than the original library.
- **Not enough for the original lead.** The accelerated solver only gets back to **parity with the reformulated solver**: t_accel / t_reform = 0.96–0.99. It was 0.81–0.91 with the original library and 1.07–1.08 with `cp_opt` alone.
- **Bug found.** The analysis turned up a state-dependence bug in the original blocked LU (below).

**Profile** (`cpopt/blocked_lu_bench.cpp`, `runs/blocked_profile*.csv`). The harness:
- builds a real `AugSystemSolver<AcceleratedOcpType>` for each of 150 real stage configurations taken from the `q1v2_*_accel_dims.csv` files;
- times the library member (original kernel and `cp_opt`), a section-timed replica and the optimized version, interleaved repetition by repetition;
- checks every output bit for bit against the member: the whole stripe, Pl1, Pr1, Pl_rank, Pl2, Pr2, ρ1, ρ2 and ρ.

With the `cp_opt` kernel, the blocked LU spent its time as follows:
- second LU: 39–44 %;
- bottom [x; 1] rows: 34–37 %;
- first LU: 12 %;
- `Pl_rank` swaps: 6–7 %;
- Schur complement: 2 %.

**Changes** (`cpopt/blocked_lu_opt.cpp`, plus kernel changes in `cpopt/lu_cpopt.cpp`; all exact):
1. **Bottom rows.** `blasfeo_dtrsm_runu` has no optimized implementation in BLASFEO (`blasfeo_hp_dtrsm_runu` calls the scalar reference routine). The replacement is a register-blocked AVX solve on a column-major copy.
   - It uses the same operations per element in the same order.
   - It reproduces the reference routine's rounding as compiled here, which `cpopt/trsm_probe.cpp` measured with no exceptions: the first column of each pair is fused; the second column of a pair is fused except column 1; the odd last column is unfused.
2. **Bottom-row permutation.** The bottom rows are never read by the two LUs or the Schur step, only permuted. So their column swaps (first LU, `Pl_rank`, second LU) are replaced by one composed permutation, applied while gathering them for step 1 (`nb_row_perm = n_max`).
3. **`Pl_rank` self-swaps skipped.** In 78–84 % of stages ρ1 = ng_true, and then every swap is a swap with itself.
4. **`apply_Pr_on_rows` / `apply_Pr_on_cols`.** The swaps of the second permutation's identity prefix are skipped; these are full-row and full-column swaps of `RSQrqt_tilde` in every backward step.
5. **`cp_opt` kernel** (benefits all solvers):
   - the pivot search is done per step instead of per column: AVX column maxima, then the first column and first row that hold the global maximum, which equals the original first-occurrence and strict-`>` rule; with NaN, the step falls back to the original scalar scan;
   - the fully fused middle of every column update uses explicit AVX FMA.
   - The kernel equivalence test still gives 7,985 / 7,985 bit-identical cases (`runs/lu_cpopt_equiv4.csv`).

**Integration.**
- `fatrop_ci_cpopt` now also compiles a generated copy of `aug_system_solver.cpp`, made by `cpopt/gen_patched_solver.py`, which fails if a signature doesn't match exactly once.
- The generated copy adds a runtime dispatch at the top of `fatrop_lu_fact_blocked_transposed` (only on the `avoid_additional_perms` path the recursion uses), `apply_Pr_on_rows` and `apply_Pr_on_cols`. The flag `ci_blocked_opt` defaults to true, and the original bodies stay verbatim below the dispatch.

**End-to-end correctness.**
- `bench_svd_cpopt` (all optimizations, 60 problems per mode) gives solutions bit-identical to the base build in all three modes, with identical return flags (`runs/e2e_blk/`).
- The original benchmark source built against the patched library gives identical non-timing columns (100 rows each, `generalized` and `varying_implicit`).

**End-to-end timing** (`runs/accel_opt_summary.md`). `bench_svd_alt` now alternates three variants on the same problem, 10 repetitions each, with each group of three in random order:
- `orig`: original kernel and blocked LU;
- `cpopt`: `cp_opt` kernel only;
- `cpopt_blk`: `cp_opt` kernel plus all the changes above.

The values are medians over problems of the per-problem ratio:

| mode (n) | reform, cpopt / orig | accel, cpopt / orig | accel, cpopt_blk / orig | accel LU, cpopt_blk / orig | t_accel / t_reform: orig → cpopt → cpopt_blk |
|---|---|---|---|---|---|
| generalized (35) | 0.69 | 0.90 | 0.80 | 0.53 | 0.91 → 1.08 → 0.99 |
| varying_implicit (42) | 0.68 | 0.86 | 0.77 | 0.50 | 0.86 → 1.07 → 0.98 |
| fully_implicit (38) | 0.57 | 0.76 | 0.68 | 0.44 | 0.81 → 1.07 → 0.96 |

The full table with 95 % bootstrap confidence intervals is in the summary file. These `cpopt` numbers supersede Follow-up 2's, because the kernel got faster (the reformulated solver went from 0.70–0.83 to 0.57–0.69).

**Interpretation.**
- With a fast kernel, the accelerated solver's structural saving is small: it skips only the structural zero block (median 18 %) and two small LUs replace one larger LU.
- What remains of its LU time is mostly the second LU on small blocks: copy, per-column overhead and swaps outside the block.
- So on these benchmark sizes the accelerated and reformulated solvers are now about equally fast. The structural advantage could grow for problems with more path constraints per stage relative to nz, or with larger dimensions; that is not measured here.

**Bug in the original blocked LU (state dependence)** (`cpopt/plrank_stale_test.cpp`, original code path).
- `Pl_rank[k]` is written only at positions [ρ1, ρ1 + γ − ng_true) and never reset. The reset in `solve` is inside a commented-out block (around `aug_system_solver.cpp:1451`).
- After a call with a rank-deficient G_u (ρ1 = 3 < ng_true = 6), a later full-rank call on the same stage keeps the stale entries `Pl_rank` = [0 1 2 6 7 8 6 7 8 9 10] and swaps already-factorized G_u columns into the Schur step.
- Its result differs from a fresh solver's by up to 9.1, and the factorization is inconsistent.
- The benchmark is not affected: it builds new solvers per problem, and the rank stays constant over the repetitions. An interior-point run that reuses the solver while the rank of G_u changes would be affected.
- **Fix** (not applied; it changes the library): set `Pl_rank[k][i] = i` for i < γ before writing the entries.
- The optimized version reproduces the bug on purpose, so it stays bit-identical; with the fix, both would change in the same way.

**Limitations.**
- The emulated rounding patterns of `dgead` and `dtrsm_runu` belong to this BLASFEO build. Another target or compiler needs the probes rerun, and otherwise gives rounding-level differences only.
- The optimized blocked LU covers only the `avoid_additional_perms = true` path and the `OFFSET_FREE_P2` variant. Both are asserted by the generator, and both are what the recursion uses.
- Timing was on battery: 35–42 problems per mode, alternation within one process.

```bash
cd .../claude_investigation/runs
../build/blocked_lu_bench blocked_profile5.csv 150 100 q1v2_{generalized,varying_implicit,fully_implicit}_200_accel_dims.csv
python3 ../analyze_blocked.py blocked_profile5.csv
../build/lu_cpopt_test lu_cpopt_equiv4.csv 2000 200
../build/plrank_stale_test
# e2e_blk/ (fresh dir)
CI_DUMP_SOLUTIONS=1 ../../build/bench_svd_cpopt <mode> 60 svd_<mode>_blk uniform 10 1 3 0   # cmp with ../e2e/svd_<mode>_base_r1_solutions.txt
(mkdir orig_<mode>_blk && cd $_ && ../../../build/benchmark_orig_cpopt <mode> 110)
CI_DUMP_SOLUTIONS=1 ../../build/bench_svd_alt <mode> 60 alt3_<mode> uniform 30 1 3 0
python3 -I ../analyze_accel_opt.py accel_opt_summary.md e2e_blk/alt3_generalized e2e_blk/alt3_varying_implicit e2e_blk/alt3_fully_implicit
```

---

## Packages installed in the running container (not persistent)

`libsuitesparse-dev` 1:7.6.1+dfsg-1build1 (UMFPACK 6.3.2, KLU 2.3.2, AMD, COLAMD, BTF), `libsuperlu-dev` 6.0.1+dfsg1-1build1, `python3-numpy` 1:1.26.4. MUMPS 5.6.2 (sequential) and Eigen 3.4.0 were already installed. The Dockerfile was not changed.

## Files

- **Sources:** `bench_svd.cpp`, `random_matrix_ci.hpp`, `cond_uniform.cpp`, `sparse_lu_micro.cpp`, `lu_pivot_micro.cpp`, `cpopt/` (`lu_cpopt.{hpp,cpp}`, `cpopt_dispatch.inc`, `lu_cpopt_test.cpp`, `lu_cpopt_prof.cpp`, `gead_probe.cpp`, `trsm_probe.cpp`, `blocked_lu_opt.{hpp,cpp}`, `blocked_lu_bench.cpp`, `gen_patched_solver.py`, `plrank_stale_test.cpp`), `CMakeLists.txt` (own static copy of libfatrop, built from the unmodified `src/`, plus the patched copy `fatrop_ci_cpopt`). `bench_svd.cpp` later got an optional solution dump (`CI_DUMP_SOLUTIONS=1`) and the `CI_LU_SWITCH` alternation; its default behaviour is unchanged.
- **Analysis scripts:** `analyze_q1.py`, `analyze_q2.py`, `check_false_failures.py`, `accel_dims_stats.py`, `analyze_cpopt.py`, `analyze_cpopt_alt.py`, `analyze_blocked.py`, `analyze_accel_opt.py`.
- **Outputs in `runs/`:**
  - `tiny_gen_*`
  - `cond_uniform.csv`
  - `q1_*` (v1) and `q1v2_*` (v2): `*_runs.csv` and `*_accel_dims.csv`
  - `q1_summary.md`, `q1v2_summary.md`
  - `q2_tiny.csv`, `q2_micro.csv`, `q2_summary.md`
  - `lu_pivot_tiny.csv`, `lu_pivot_micro.csv`, `lu_pivot_decisions.csv`
  - `lu_cpopt_equiv.csv` (plus superseded `lu_cpopt_test*.csv`, `lu_cpopt_diag1–4.csv`), `e2e_tiny/`, `e2e/`, `e2e_alt/`, `cpopt_e2e_summary.md`, `cpopt_alt_summary.md`
  - `blocked_profile5.csv` (plus earlier profiles `blocked_tiny.csv`, `blocked_profile1–4.csv` of intermediate versions), `lu_cpopt_equiv2–4.csv`, `e2e_blk/`, `accel_opt_summary.md`
- **Build:** `build/` (not in git).
- **Not in git:** the full-precision solution dumps `runs/**/*_solutions.txt` (about 26 MB, only used for the bitwise comparisons). Their md5 sums are in `runs/solution_dumps.md5`: for each mode the base, cp_opt, blocked-LU-optimized and alternating runs (7 files) have the same hash.
- **Container:** the packages installed for this investigation are now in the repository `Dockerfile`; BLASFEO there is cloned unpinned, and the bit-identity of `cpopt/` was established with BLASFEO commit fb39d77 (X64_AUTOMATIC).

## Checksums of pre-existing files

- `checksums_before.md5` was recorded before any work. It covers 1,836 files: every csv/json/png/pdf/mtx/svg/gif/mp4/txt/tex/… outside `external/`, plus everything under `unittest/implicit/figures*/` and `benchmark_postprocess/`. This includes `build_docker/benchmark_results_generalized_20000_thesis_non_square_new.csv` (efb2d9f5…).
- `checksums_sources_binaries_before.md5` covers `build_docker/unittest/benchmark`, `build_docker/src/libfatrop.so.1.0.0`, the original benchmark source, `random_matrix.hpp`, `aug_system_solver.{cpp,hpp}` and `lu_factorization.cpp`.
- At the end, `md5sum -c` passed for **all 1,836 + 7 files: unchanged**. A `find -newer` over the repo (excluding this directory and `external/`) listed **no modified files**.
- No benchmark binary was ever run with `build_docker/` or any results directory as its working directory. All runs used `claude_investigation/runs/`, after confirming that their output files did not exist. The original `benchmark` target was not rebuilt, and no plotting script was run.
