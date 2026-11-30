// Blocked LU of the accelerated solver (AugSystemSolver<AcceleratedOcpType>::fatrop_lu_fact_blocked_transposed, the
// avoid_additional_perms = true path used by the recursion):
//   ci_blocked_lu_replica : step-by-step transcription of the original, with optional section timers (profiling)
//   ci_blocked_lu_opt     : same results bit for bit, less overhead (see blocked_lu_opt.cpp)
#pragma once
#include "fatrop/ocp/aug_system_solver.hpp"
#include "fatrop/ocp/dims.hpp"
#include "fatrop/ocp/type.hpp"

namespace fatrop
{
    // sections (ns, accumulated if t != nullptr): 0 LU1, 1 Pl_rank, 2 Schur complement, 3 LU2, bottom rows: 4 permute/gather,
    // 5 triangular solve, 6 write back, 7 dgemm (t must have 8 entries)
    void ci_blocked_lu_replica(AugSystemSolver<AcceleratedOcpType> &s, const ProblemDims &dims, const Index k,
                               MAT *At, double *t = nullptr);
    void ci_blocked_lu_opt(AugSystemSolver<AcceleratedOcpType> &s, const ProblemDims &dims, const Index k, MAT *At,
                           double *t = nullptr);
    // apply_Pr_on_rows / apply_Pr_on_cols of the accelerated solver (OFFSET_FREE_P2 variant) without the swaps of a
    // row/column with itself (the first r1 entries of Pr2 are the identity)
    void ci_apply_Pr_on_rows_opt(PermutationMatrix &Pr1, PermutationMatrix &Pr2, const Index r1, const Index r2, MAT *A);
    void ci_apply_Pr_on_cols_opt(PermutationMatrix &Pr1, PermutationMatrix &Pr2, const Index r1, const Index r2, MAT *A);
    // runtime switch used by the patched library (default true; false = original code paths)
    extern bool ci_blocked_opt;
} // namespace fatrop
