// cp_opt: drop-in replacement for both dense overloads of fatrop_lu_fact_transposed (lu_factorization.cpp).
// Same algorithm (scalar complete pivoting, absolute tolerance), same pivot search order and tie-breaking, same index
// bounds, same swap ranges and the same output, but:
//   - the block that the elimination and the pivot search touch is copied to a column-major scratch buffer, so the
//     rank-1 updates are contiguous (vectorizable) axpys instead of one BLASFEO call per column;
//   - the pivot search of step i+1 is fused into the update of step i;
//   - the parts of the row/column swaps that fall outside that block (nb_row_perm / nb_col_perm larger than the block,
//     as in fatrop_lu_fact_blocked_transposed) are applied afterwards. This is exact: the elimination never reads or
//     writes outside the block, column swaps only move data in (rows outside) x (block columns) and row swaps only in
//     (block rows) x (columns outside), and these two regions are disjoint.
#pragma once
#include "fatrop/linear_algebra/linear_algebra.hpp"
#include "fatrop/linear_algebra/lu_factorization.hpp"

namespace fatrop
{
    void fatrop_lu_fact_transposed_cpopt(const Index m, const Index n, const Index n_max, Index &rank, MAT *At,
                                         PermutationMatrix &Pl, PermutationMatrix &Pr, double tol = 1e-5,
                                         Index nb_row_perm = -1, Index nb_col_perm = -1);
    void fatrop_lu_fact_transposed_cpopt(const Index m, const Index n, const Index n_max, Index &rank, MAT *At,
                                         const Index ai, const Index aj, PermutationMatrix &Pl,
                                         PermutationMatrix &Pr, double tol = 1e-5, Index nb_row_perm = -1,
                                         Index nb_col_perm = -1);
} // namespace fatrop
