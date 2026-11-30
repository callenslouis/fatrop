# Implicit recursion: profile and overhead reduction (and the other solvers)

Branch `implicit-recursion-overhead`, forked from `implicit-lu-investigation` (commit 9fbec2a).

## Summary

**All four solvers are faster, with bit-identical results.** On 3 × 150 random benchmark problems (`runs/allsolvers_timing_summary.md`), the new / baseline time ratios are:

| solver | new / baseline | speed-up |
|---|---|---|
| explicit | 0.81–0.82 | about 1.2× |
| reformulated | 0.51–0.63 | 1.6–2.0× |
| accelerated | 0.62–0.74 | 1.35–1.6× |
| implicit | 0.63–0.81 | 1.25–1.6× |

**On the larger profiling scenarios, the implicit solver is 1.2–2.0× faster** (ratios 0.50–0.83, table below).

**Correctness.** Every solution and return flag is bit-identical to the starting point. This was checked on 12,000 solutions from the four solvers, on the profiling scenarios with and without equality regularization, and with dedicated kernel tests. The project's unit tests give the same result as on the starting commit.

**Where the time went in the implicit solver:**
- **The LU of the implicit block D:** 37–60 % of a solve, in fatrop's scalar complete-pivoting kernel.
- **Data movement when D isn't square and full rank:** about 21 % of a solve. These are the row swaps, the two rotations through `scratch`, and the save/restore copies used to turn implicit states into controls.
- **Smaller overheads:**
  - BLASFEO routines that only exist as scalar reference code (`dtrsm_rlnn`; `dtrsm_runu` in the accelerated solver);
  - per-stage copies of matrices that weren't modified;
  - element-by-element scans.

**Implicit solver, final version** (wall-clock median over 3 interleaved rounds of the baseline and new builds, 20 solves per round, K = 20; per-round values in `runs/final3_summary.md`):

| scenario | nx, nu, nz, nv, ng, ng_ineq, rank D | baseline [µs] | new [µs] | new / baseline |
|---|---|---|---|---|
| A: square D | 60, 10, 40, 40, 5, 10, full | 2655 | 1741 | **0.66** |
| B: wide D (10 states become controls) | 60, 10, 40, 30, 5, 10, full | 3126 | 2569 | **0.82** |
| C: tall D (10 equations become path constraints) | 60, 20, 30, 40, 2, 20, full | 3167 | 2188 | **0.73** |
| D: rank-deficient D | 60, 10, 40, 40, 5, 10, 30 | 3779 | 2886 | **0.76** |
| E: fully implicit | 60, 10, 60, 60, 5, 10, full | 4803 | 2531 | **0.53** |
| F: fully implicit, wide D | 60, 10, 60, 50, 5, 10, full | 5046 | 3208 | **0.63** |
| Am … Fm: same shapes, nx = 30 | | 479–1040 | 332–664 | **0.54–0.83** |
| AX: square D, nx = 100 | 100, 20, 80, 80, 5, 10, full | 13585 | 8254 | **0.62** |
| BX: wide D, nx = 100 | 100, 20, 80, 60, 5, 10, full | 14462 | 10561 | **0.73** |
| EX: fully implicit, nx = 100 | 100, 20, 100, 100, 5, 10, full | 19711 | 9837 | **0.50** |

## Setup

- **Driver.** `implicit_profile.cpp` builds one implicit OCP with constant stage dimensions and J = [D C; 0 −I], with D nv × nz of chosen rank. The data are random, as in the benchmark.
  - It runs the factorizing solve repeatedly and records the total time, the solver's section timers, and the final solution at full precision.
  - It uses the `solve` overload with `D_x` and `D_s`; with `USE_DEQ=1` it uses the overload with `D_eq` instead.
  - Scenario files: `scenarios.txt` (large), `scenarios_medium.txt`, `scenarios_xl.txt`, and `scenarios_mod12.txt` (nu + nx mod 12 ∈ {4…7}, see below).
- **Builds.** `CMakeLists.txt` builds:
  - `fatrop_base`: the snapshot of 9fbec2a in `baseline/`, not in git;
  - `fatrop_cur`: the working tree;
  - their `-DPROFILE` variants (section timers);
  - `bench_svd_{base,cur}`: the benchmark copy from `../claude_investigation` with solution dumps of all four solvers;
  - the kernel tests and probes.
- **Instruction counts.** Callgrind runs collected only inside `solve` (`cg_compare.sh`, `cg_categories.py`). These counts are deterministic, so they were used to judge each individual change; wall-clock time drifted by up to ±10 % at times.
- **Bit-identity.** After every step, the solutions were compared bit for bit with the baseline (`compare_solutions.py`, `compare_allsolvers.py`).

## Baseline profile of the implicit solver

Section timers of the baseline `PROFILE` build in µs (median of 30 solves); "new" is the final version:

| section | A (square) | B (wide) | D (rank-deficient) | E (fully implicit) | F (fully implicit, wide) |
|---|---|---|---|---|---|
| total | 2731 → 1775 | 3244 → 2551 | 4031 → 2844 | 5021 → 2388 | 5332 → 3284 |
| PreProcess | 1519 → 662 | 1551 → 990 | 2052 → 1148 | 3490 → 1096 | 3457 → 1629 |
| … LU of D | 1003 → 240 | 651 → 172 | 1008 → 234 | 2872 → 624 | 2179 → 512 |
| … BAbt transformation + new controls | 269 → 227 | 692 → 621 | 797 → 697 | 369 → 308 | 1066 → 928 |
| recursion | 1169 → 1064 | 1573 → 1444 | 1809 → 1579 | 1450 → 1243 | 1697 → 1502 |
| … FuFx term | 342 → 339 | 424 → 411 | 426 → 417 | 500 → 499 | 421 → 422 |
| … `RSQrqt_underbar` copies | 59 → 1 | 62 → 58 | 71 → 63 | 75 → 1 | 74 → 60 |
| PostProcess | 45 → 42 | 128 → 117 | 148 → 131 | 75 → 56 | 169 → 139 |

**Callgrind, baseline.**
- The LU kernel accounted for 26–68 % of the instructions.
- BLAS-3 arithmetic (the useful work) was only 24–50 %.
- Permutations, copies, reference fallbacks and allocation together were 10–23 %; the most was in the cases with new controls.
- With new controls, the save copies, swaps, rotations and restore together took about 600 µs per solve (21 %). These figures come from the finer timers added to the structured branch of `PreProcess`.

## Changes, and where they apply

| change | explicit / reformulated (`AugSystemSolver<OcpType>`) | accelerated | implicit |
|---|---|---|---|
| 1. LU kernel | yes (shared) | yes (shared) | yes (LU of D, recursion) |
| 2. `dtrsm_rlnn` | yes (shared wrapper) | yes | yes |
| 3. `dtrsm_runu` | — (not used) | yes (blocked LU) | — |
| 4. blocked LU / `Pr` permutations | — | yes | — |
| 5.–8. implicit preprocessing | — (no implicit preprocessing) | — | yes |

The explicit and reformulated solvers have no structure like the implicit preprocessing. A callgrind profile of all four solvers found no other overhead of the kinds removed here: reference fallbacks, duplicated products, or unneeded copies or permutations. The one exception is a reference fallback in `dtrsm_rltn` with row offsets, about 7 calls per solve, which is negligible.

All changes give bit-identical results. The probes and tests that establish this are named with each change.

1. **LU kernel** (`src/linear_algebra/lu_cp_kernel.cpp`; both `fatrop_lu_fact_transposed` overloads forward to it). It takes the same decisions as before, so pivots, rank and permutations are unchanged.
   - It works on a column-major copy, updates four contiguous columns at a time with AVX (sharing the pivot-column loads), and runs a vectorized per-step pivot search. Swaps outside the block are applied afterwards.
   - It reproduces the per-row rounding of BLASFEO's one-column `dgead` and is compiled with `-ffp-contract=off`.
   - Test (`lu_kernel_test`): 7,985 / 7,985 cases bit-identical against the original kernel, including ties, exact zeros, rank deficiency, NaN and generic offsets.
   - Effect: the LU of D is 3.5–4.6× faster, and the LUs of the other solvers also get faster.
2. **`dtrsm_rlnn`** (`src/linear_algebra/trsm_rlnn.cpp`, through `blasfeo_trsm_rlnn_wrap`). BLASFEO only has the scalar reference version; `blasfeo_hp_dtrsm_rlnn` always calls it. All solvers use it for `Ggt_tilde` and for the first stage.
   - The new routine is a vectorized reimplementation with the same column-pair order, reciprocal caching (`use_dA`) and rounding. Every multiply-subtract is fused, except for the single column on an odd last row (`trsm_rlnn_probe.cpp`).
   - Test (`trsm_rlnn_test`): 20,000 / 20,000 cases bit-identical.
3. **`dtrsm_runu`** (`src/linear_algebra/trsm_runu.cpp`, through `blasfeo_trsm_runu_wrap` and in the accelerated blocked LU). This is also a reference-only routine in BLASFEO.
   - The new routine is vectorized, with the rounding measured in `../claude_investigation/cpopt/trsm_probe.cpp`. Pairs of columns are fused, except column 1 and an odd last column. It is used for `alpha = 1`, the only value fatrop passes; other values call BLASFEO's routine.
   - Test (`trsm_runu_test`): 20,000 / 20,000 cases bit-identical, including the fallback.
4. **Accelerated solver: blocked LU and permutations** (`fatrop_lu_fact_blocked_transposed` on the `avoid_additional_perms` path, `apply_Pr_on_rows` and `apply_Pr_on_cols`).
   - The bottom `[x; 1]` rows are only permuted by the two LUs, never read. So they get one composed column permutation in a single gather, and their triangular solve runs on that column-major copy (change 3).
   - Swaps of a column with itself in `Pl_rank` are skipped; every swap is one when ρ1 = ng_true.
   - The swaps of `Pr2`'s identity prefix are skipped. These are full rows and columns of `RSQrqt_tilde` in every backward step.
   - These changes were first developed in the previous investigation (`../claude_investigation`, Follow-up 3), with a bit-for-bit comparison against the original member function on 150 real stage configurations.
5. **New controls in the implicit preprocessing** (r < nz; `PermuteUpdateStateRows` / `PermuteUpdateStateCols`). This replaces the per-stage `Pr_extended`, the row and column swaps in place, and the two rotations through `scratch` per matrix (`TreatStatesAsInputs`). Only the nz implicit state rows or columns are gathered, permuted, updated and written back as `[y2 + U1U2t y1; y1]`.
   - Exactness depends on how BLASFEO's products round, which the probes measured:
     - **Row update (`blasfeo_dgemm_nn`):** the rounding depends on the row offsets, but only modulo the panel size 4 (`gemm_offset_probe.cpp`, `gemm_offset_probe2.cpp`). So this update runs in `scratch` at the original offsets modulo 4.
     - **Column update (`blasfeo_dgemm_nt`):** the result is independent of column offsets, but can depend on the position of a row (`gemm_rowpos_probe.cpp`: different kernels for full and partial row blocks). So the column update runs in `scratch` with every row at its original position, and the rows are rotated when the columns are written back.
   - A first version applied the column update after the row rotation. Over 600 benchmark problems it differed from the baseline in the last bits of two wide-D problems. That was found by bisection, and fixed as described above; the fix is verified on 12,000 solutions.
   - Effect: −10 to −13 % on this part of `PreProcess`.
6. **`RSQrqt_underbar` copies in the recursion.** A full per-stage copy is only needed when the next stage has new controls (the `GuGx` terms modify it). Otherwise `hessian.RSQrqt[k]` is read directly.
7. **Preprocessed `BAbt` for the fast `solve_rhs` path.** It's now kept by swapping buffers in `PostProcess` instead of being copied in every solve.
8. **`BAbt` column permutations** (`Pl` before the triangular solves, `Prᵀ` after them when r = nz) are gathered and scattered through a free buffer that the solves read and write, instead of being swapped in place. Also, the per-solve check of the explicit columns of J (−eᵢ) and the zero-column scan of `FuFx` now read the panel-major storage directly.

**Not applied: the `FuFx` term as one product plus its transpose.** `RSQrqt_tilde += BAbt FuFxᵀ + FuFx BAbtᵀ` could compute the second product as the transpose of the first, which saves about 5–12 % of the implicit solve. But `blasfeo_dgemm_nt` doesn't round both identically in the last partial row block when (nu + nx) mod 12 ∈ {4, 5, 6, 7}:
- in isolation, 0.17 % of the entries differ (`gemm_transpose_probe*.cpp`);
- inside the solver, one entry differs in 5 of 1,522 stages, by rounding only.

So it isn't bit-identical, and it is left out. It remains a safe option if bit-identity with the old code isn't required.

Two changes reproduce compiled rounding patterns of BLASFEO: the `dgead` emulation in the LU kernel and the reference `trsm_rlnn`/`trsm_runu`. Both were measured on BLASFEO commit fb39d77 (`X64_AUTOMATIC`). With another BLASFEO build the results remain correct but can differ from the old code in the last bits; to restore bit-identity, rerun the probes.

## Verification

- **All four solvers:** bit-identical, with identical return flags, on 3 modes × 1,000 random benchmark problems (`runs/allsolvers3/`, 12,000 solutions). Of these, 552 have a wide D, and about a third fail by design.
- **Implicit solver:** bit-identical, with identical return flags, in all 19 profiling scenarios, including the n mod 12 set. This holds for `solve` with `D_x`/`D_s` and for the overload with `D_eq`. The md5 sums of the dumps are in `runs/solution_dumps.md5`.
- **Kernel tests:** 7,985 LU cases, 20,000 `dtrsm_rlnn` cases and 20,000 `dtrsm_runu` cases, all bit-identical.
- **Unit tests** (whole project, `ci_implicit_build/`): 12 of 131 fail. The unmodified commit 9fbec2a, built the same way (`ci_baseline_tree/`), fails the same 12 tests:
  - `ImplicitHessianTestOperations`;
  - `ImplicitPdTest`;
  - `ImplicitNlpOcpTest` ×2;
  - `ImplicitIpSearchDirTest*` ×4;
  - `ImplicitIpInitializerTest` ×3;
  - `AcceleratedAugSystemSolverTest.TestRandomSolve`.

  So these failures were already there and are not caused by this work.

## What remains, and recommendations

1. **LU of D: 10–30 % of the implicit solve.** Complete pivoting is a choice of algorithm rather than overhead, and it can't be blocked.
   - A partial-pivoting fast path for full-rank D, falling back to complete pivoting when a pivot is small, would be another 2–4× on this part.
   - The cost: rank decisions near the tolerance change and the results are no longer bit-identical. I would add it only as an opt-in option.
2. **The `FuFx` term in one product: about 5–12 %, at rounding level** (see above).
3. **New controls: still about 20 % of the implicit solve in B, D and F.**
   - **Save/restore copies.** `FuFx`, `Gg_eqt` and `GuGx` are copied every solve and copied back. Writing into the second buffer and swapping back would remove both copies; that needs an O(1) storage swap for `MatRealAllocated`, which swaps by copying today.
   - **State gathers.** The gathers of change 5 are scalar loops over panel-major rows; a panel-aware kernel would speed them up.
4. **Copies on every solve** (about 3–5 %):
   - `Jacobian::PreProcess` and `Hessian::PreProcess` copy all of `BAbt` and `RSQrqt`;
   - the recursion's `GgLt` and `Llt_shift` copies are workarounds for BLASFEO row-offset limitations;
   - `trtr_l` fills upper triangles that are mostly overwritten.
5. **Panel-major storage.** Row operations are the costly direction in BLASFEO's panel-major storage, and every remaining row permutation pays for that. Storing state-indexed blocks transposed would be a larger change.
6. **Not touched:**
   - the general branch for unstructured J. It only runs when n_dyn < ne, never in the benchmark;
   - `ModifiedAugSystemSolver::solve_rhs`;
   - the unused `avoid_additional_perms = false` path of the blocked LU.
7. **Accelerated solver: the `Pl_rank` state issue is kept.** As found in the previous investigation, `Pl_rank[k]` is not reset between calls. This keeps results identical to the old code, but the fix (reset to the identity) is still recommended.

## Files and reproduction

Library changes:
- `src/linear_algebra/lu_cp_kernel.cpp`, `trsm_rlnn.cpp`, `trsm_runu.cpp` (all new).
- `src/linear_algebra/lu_factorization.cpp`.
- `include/fatrop/linear_algebra/blasfeo_wrapper.hpp`.
- `src/CMakeLists.txt`: the new files, with `-ffp-contract=off`.
- `src/ocp/aug_system_solver.cpp`:
  - the implicit `PreProcess`, `PostProcess` and recursion;
  - `PermuteUpdateState*`;
  - the accelerated `fatrop_lu_fact_blocked_transposed` and `apply_Pr_on_rows/cols`;
  - more section timers (with `PROFILE` only).
- `include/fatrop/ocp/aug_system_solver.hpp`: new members.
- `Dockerfile`: adds `valgrind`.

Profiling, in this directory:
- **Driver and scenarios:** `implicit_profile.cpp`, `scenarios*.txt`, `run_scenarios.sh`, `final_timing.sh`.
- **Analysis:** `summarize.py`, `summarize_final.py`, `compare_solutions.py`, `compare_allsolvers.py`, `allsolvers_timing.py`, `cg_compare.sh`, `cg_categories.py`.
- **Probes and tests:** `gemm_offset_probe*.cpp`, `gemm_rowpos_probe.cpp`, `gemm_transpose_probe*.cpp`, `trsm_rlnn_probe.cpp`, `trsm_rlnn_test.cpp`, `trsm_runu_test.cpp`, `lu_kernel_test.cpp`.
- **Results:** in `runs/`. Only the data behind the final tables are in git (see `.gitignore`):
  - the final timings: `final3/` with `final3_summary.md`, and `allsolvers_timing/` with `allsolvers_timing_summary.md`;
  - the section breakdown: `base_prof_final2/`, `cur_prof_final3/`;
  - the verification on 3,000 problems: `allsolvers3/`;
  - `solution_dumps.md5`.

  Not in git, and only in the local working copy:
  - the other run directories: intermediate steps, superseded runs (`final`, `final2`, from before the corrections described above), bisection, and one-off checks;
  - the solution dumps and callgrind outputs.

  All of them can be regenerated with the commands below.

```bash
# inside the container, from unittest/implicit/implicit_profiling
git archive 9fbec2a src include | tar -x -C baseline          # baseline snapshot (once)
cmake -S . -B build && cmake --build build -j8
./run_scenarios.sh fatrop_base runs/<a> 30 && ./run_scenarios.sh fatrop_cur runs/<b> 30
python3 compare_solutions.py runs/<a> runs/<b>                   # bit-identity, implicit solver
# all four solvers: per mode, base and cur, then compare
CI_DUMP_SOLUTIONS=1 build/bench_svd_base <mode> 1000 <dir>/<mode>_base uniform 1 1 2 0   # likewise bench_svd_cur
python3 compare_allsolvers.py <dir> generalized varying_implicit fully_implicit
./final_timing.sh runs/<c> 3 20 && python3 summarize_final.py runs/<c>
./build/lu_kernel_test runs/<f>.csv 2000 100 && ./build/trsm_rlnn_test && ./build/trsm_runu_test
```
