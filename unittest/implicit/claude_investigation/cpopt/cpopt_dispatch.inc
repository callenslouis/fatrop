// Appended to the generated copy of lu_factorization.cpp (see CMakeLists.txt): the original dense kernels were renamed
// to fatrop_lu_fact_transposed_original; these definitions route every call to the cp_opt kernel, unless the runtime
// switch ci_lu_use_cpopt is set to false (only used by bench_svd_alt to alternate kernels within one process).
#include "lu_cpopt.hpp"
namespace fatrop
{
    bool ci_lu_use_cpopt = true;
    void fatrop_lu_fact_transposed(const Index m, const Index n, const Index n_max, Index &rank, MAT *At,
                                   PermutationMatrix &Pl, PermutationMatrix &Pr, double tol, Index nb_row_perm,
                                   Index nb_col_perm)
    {
        if (ci_lu_use_cpopt) fatrop_lu_fact_transposed_cpopt(m, n, n_max, rank, At, Pl, Pr, tol, nb_row_perm, nb_col_perm);
        else fatrop_lu_fact_transposed_original(m, n, n_max, rank, At, Pl, Pr, tol, nb_row_perm, nb_col_perm);
    }
    void fatrop_lu_fact_transposed(const Index m, const Index n, const Index n_max, Index &rank, MAT *At,
                                   const Index ai, const Index aj, PermutationMatrix &Pl, PermutationMatrix &Pr,
                                   double tol, Index nb_row_perm, Index nb_col_perm)
    {
        if (ci_lu_use_cpopt) fatrop_lu_fact_transposed_cpopt(m, n, n_max, rank, At, ai, aj, Pl, Pr, tol, nb_row_perm, nb_col_perm);
        else fatrop_lu_fact_transposed_original(m, n, n_max, rank, At, ai, aj, Pl, Pr, tol, nb_row_perm, nb_col_perm);
    }
} // namespace fatrop
