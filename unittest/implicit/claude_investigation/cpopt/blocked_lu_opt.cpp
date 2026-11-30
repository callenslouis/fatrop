// Compiled with -ffp-contract=off: the bottom-row solve places std::fma exactly where the BLASFEO routine it replaces
// fuses (see bottom_trsm_runu).
#include "blocked_lu_opt.hpp"
#include "fatrop/linear_algebra/lu_factorization.hpp"
#include <chrono>
#include <cmath>
#include <numeric>
#include <vector>
#if defined(__AVX__)
#include <immintrin.h>
#endif

namespace fatrop
{
    namespace
    {
        using Clock = std::chrono::steady_clock;
        struct Sec
        {
            double *t;
            Clock::time_point t0;
            explicit Sec(double *t_) : t(t_) { if (t) t0 = Clock::now(); }
            void lap(int i)
            {
                if (!t) return;
                const auto t1 = Clock::now();
                t[i] += std::chrono::duration<double, std::nano>(t1 - t0).count();
                t0 = t1;
            }
        };
    } // namespace

    // Transcription of fatrop_lu_fact_blocked_transposed(dims, k, At, avoid_additional_perms = true)
    // (src/ocp/aug_system_solver.cpp), only the members are accessed through s.
    void ci_blocked_lu_replica(AugSystemSolver<AcceleratedOcpType> &s, const ProblemDims &dims, const Index k,
                               MAT *At, double *t)
    {
        Index nu = dims.number_of_controls[k];
        Index nx = dims.number_of_states[k];
        Index ng = dims.number_of_eq_constraints[k];
        Index nx_next = (k < dims.K - 1) ? s.nb_of_zk_vars : 0;
        Index nf = (k < dims.K - 1) ? s.nb_of_dynamics_constraints : 0;
        if (nx_next < 0) { nx_next = dims.number_of_states[k + 1]; }
        if (nf < 0) { nf = nx_next; }
        Index nu_true = nu - nx_next;
        Index ng_true = ng - nf;
        Index m = s.gamma[k];
        Index nc = m - ng;
        Index n = nu + nx + 1;
        Index n_max = nu;
        Sec sec(t);

        fatrop_lu_fact_transposed(ng_true, nu_true, nu_true, s.rho1[k], At, s.Pl1[k], s.Pr1[k], s.lu_fact_tol, n, m);
        sec.lap(0);
        for (int i = 0; i < m - ng_true; i++) { s.Pl_rank[k][s.rho1[k] + i] = ng_true + i; }
        s.Pl_rank[k].apply_on_cols(m, At, 0, 0, n);
        sec.lap(1);
        blasfeo_dgecp(nu_true, nf + nc, At, 0, s.rho1[k], &s.scratch[0].mat(), 0, 0);
        blasfeo_dtrsm_llnn(s.rho1[k], nf + nc, 1.0, At, 0, 0, &s.scratch[0].mat(), 0, 0, At, 0, s.rho1[k]);
        blasfeo_dgemm_nn(n_max - nx_next - s.rho1[k], nf + nc, s.rho1[k], -1.0, At, s.rho1[k], 0, At, 0, s.rho1[k],
                         0.0, At, s.rho1[k], s.rho1[k], At, s.rho1[k], s.rho1[k]);
        if (s.rho1[k] > 0)
            blasfeo_dgead(nu_true - s.rho1[k], nf + nc, 1.0, &s.scratch[0].mat(), s.rho1[k], 0, At, s.rho1[k], s.rho1[k]);
        else
            blasfeo_dgecp(nu_true - s.rho1[k], nf + nc, &s.scratch[0].mat(), s.rho1[k], 0, At, s.rho1[k], s.rho1[k]);
        sec.lap(2);
        fatrop_lu_fact_transposed(nf + nc, nu - s.rho1[k], nu - s.rho1[k], s.rho2[k], At, s.rho1[k], s.rho1[k],
                                  s.Pl2[k], s.Pr2[k], s.lu_fact_tol, n, m);
        sec.lap(3);
        s.rho[k] = s.rho1[k] + s.rho2[k];
        if (n > n_max)
        {
            sec.lap(4);
            blasfeo_dtrsm_runu(n - n_max, s.rho[k], 1.0, At, 0, 0, At, n_max, 0, At, n_max, 0);
            sec.lap(5);
            sec.lap(6);
            blasfeo_dgemm_nn(n - n_max, m - s.rho[k], s.rho[k], -1.0, At, n_max, 0, At, 0, s.rho[k], 1.0, At, n_max,
                             s.rho[k], At, n_max, s.rho[k]);
        }
        sec.lap(7);
    }

    namespace
    {
        // X <- X U^-1 for the mb x rho bottom block X (column major, ld = mb), U = unit upper triangle of At[0:rho,
        // 0:rho]. Replaces blasfeo_dtrsm_runu, which has no optimized implementation in BLASFEO and runs the scalar
        // reference code. Same operations per element, in the same order (k ascending), and the same rounding as that
        // reference code as compiled here (measured with trsm_probe.cpp, independent of the row):
        //   columns in pairs (j < rho - rho % 2): every term fused, except column j = 1 (unfused);
        //   last column if rho is odd: every term unfused.
        // Rows are independent, so the loops run over whole columns (vectorized across rows).
        // Register blocked: 8 (then 4) rows are kept in registers over all terms of a column; the operations per
        // element and their order are unchanged.
        void bottom_trsm_runu(Index mb, Index rho, MAT *At, double *X)
        {
            thread_local std::vector<double> u;
            u.resize(size_t(rho) * rho);
            for (Index j = 0; j < rho; ++j)
                for (Index k = 0; k < j; ++k) u[k + size_t(j) * rho] = MATEL(At, k, j);
            auto fused_col = [rho](Index j) { return !(j == 1 || (rho % 2 == 1 && j == rho - 1)); };
            Index i0 = 0;
#if defined(__AVX__) && defined(__FMA__)
            for (; i0 + 8 <= mb; i0 += 8)
                for (Index j = 0; j < rho; ++j)
                {
                    double *xj = X + size_t(j) * mb + i0;
                    __m256d c0 = _mm256_loadu_pd(xj), c1 = _mm256_loadu_pd(xj + 4);
                    const double *uj = u.data() + size_t(j) * rho;
                    if (fused_col(j))
                        for (Index k = 0; k < j; ++k)
                        {
                            const double *xk = X + size_t(k) * mb + i0;
                            const __m256d b = _mm256_set1_pd(uj[k]);
                            c0 = _mm256_fnmadd_pd(_mm256_loadu_pd(xk), b, c0);
                            c1 = _mm256_fnmadd_pd(_mm256_loadu_pd(xk + 4), b, c1);
                        }
                    else
                        for (Index k = 0; k < j; ++k)
                        {
                            const double *xk = X + size_t(k) * mb + i0;
                            const __m256d b = _mm256_set1_pd(uj[k]);
                            c0 = _mm256_sub_pd(c0, _mm256_mul_pd(_mm256_loadu_pd(xk), b));
                            c1 = _mm256_sub_pd(c1, _mm256_mul_pd(_mm256_loadu_pd(xk + 4), b));
                        }
                    _mm256_storeu_pd(xj, c0);
                    _mm256_storeu_pd(xj + 4, c1);
                }
            for (; i0 + 4 <= mb; i0 += 4)
                for (Index j = 0; j < rho; ++j)
                {
                    double *xj = X + size_t(j) * mb + i0;
                    __m256d c0 = _mm256_loadu_pd(xj);
                    const double *uj = u.data() + size_t(j) * rho;
                    const bool f = fused_col(j);
                    for (Index k = 0; k < j; ++k)
                    {
                        const __m256d b = _mm256_set1_pd(uj[k]);
                        const __m256d x = _mm256_loadu_pd(X + size_t(k) * mb + i0);
                        c0 = f ? _mm256_fnmadd_pd(x, b, c0) : _mm256_sub_pd(c0, _mm256_mul_pd(x, b));
                    }
                    _mm256_storeu_pd(xj, c0);
                }
#endif
            for (; i0 < mb; ++i0)
                for (Index j = 0; j < rho; ++j)
                {
                    double c = X[size_t(j) * mb + i0];
                    const double *uj = u.data() + size_t(j) * rho;
                    const bool f = fused_col(j);
                    for (Index k = 0; k < j; ++k)
                    {
                        const double x = X[size_t(k) * mb + i0];
                        c = f ? std::fma(-x, uj[k], c) : c - x * uj[k];
                    }
                    X[size_t(j) * mb + i0] = c;
                }
        }
    } // namespace

    // Optimized version (identical results). Changes w.r.t. the original, all exact:
    //   1. Pl_rank: the permutation entries are written exactly as before, but swaps of a column with itself are
    //      skipped (in the full-rank case rho1 == ng_true every swap is one).
    //   2. The bottom rows [n_max, n) (the [x; 1] rows) are not read by the two LUs or the Schur complement step,
    //      only permuted by their column swaps (Pl1, Pl_rank, Pl2). Those swaps are restricted to the rows [0, n_max)
    //      (nb_row_perm = n_max), and the bottom rows get the composed permutation in one gather when they are
    //      copied for step 3.
    //   3. Bottom rows: X <- X U^-1 with bottom_trsm_runu on a column-major copy instead of the reference
    //      blasfeo_dtrsm_runu; the following blasfeo_dgemm_nn is unchanged.
    void ci_blocked_lu_opt(AugSystemSolver<AcceleratedOcpType> &s, const ProblemDims &dims, const Index k, MAT *At,
                           double *t)
    {
        Index nu = dims.number_of_controls[k];
        Index nx = dims.number_of_states[k];
        Index ng = dims.number_of_eq_constraints[k];
        Index nx_next = (k < dims.K - 1) ? s.nb_of_zk_vars : 0;
        Index nf = (k < dims.K - 1) ? s.nb_of_dynamics_constraints : 0;
        if (nx_next < 0) { nx_next = dims.number_of_states[k + 1]; }
        if (nf < 0) { nf = nx_next; }
        const Index nu_true = nu - nx_next;
        const Index ng_true = ng - nf;
        const Index m = s.gamma[k];
        const Index nc = m - ng;
        const Index n = nu + nx + 1;
        const Index n_max = nu;
        Sec sec(t);

        fatrop_lu_fact_transposed(ng_true, nu_true, nu_true, s.rho1[k], At, s.Pl1[k], s.Pr1[k], s.lu_fact_tol, n_max, m);
        const Index rho1 = s.rho1[k];
        sec.lap(0);
        PermutationMatrix &Plr = s.Pl_rank[k];
        for (Index i = 0; i < m - ng_true; i++) { Plr[rho1 + i] = ng_true + i; }
        for (Index i = 0; i < m; i++)
            if (Plr[i] != i) COLSW(n_max, At, 0, i, At, 0, Plr[i]);
        sec.lap(1);
        blasfeo_dgecp(nu_true, nf + nc, At, 0, rho1, &s.scratch[0].mat(), 0, 0);
        blasfeo_dtrsm_llnn(rho1, nf + nc, 1.0, At, 0, 0, &s.scratch[0].mat(), 0, 0, At, 0, rho1);
        blasfeo_dgemm_nn(n_max - nx_next - rho1, nf + nc, rho1, -1.0, At, rho1, 0, At, 0, rho1, 0.0, At, rho1, rho1,
                         At, rho1, rho1);
        if (rho1 > 0)
            blasfeo_dgead(nu_true - rho1, nf + nc, 1.0, &s.scratch[0].mat(), rho1, 0, At, rho1, rho1);
        else
            blasfeo_dgecp(nu_true - rho1, nf + nc, &s.scratch[0].mat(), rho1, 0, At, rho1, rho1);
        sec.lap(2);
        fatrop_lu_fact_transposed(nf + nc, nu - rho1, nu - rho1, s.rho2[k], At, rho1, rho1, s.Pl2[k], s.Pr2[k],
                                  s.lu_fact_tol, n_max, m);
        sec.lap(3);
        const Index rho = rho1 + s.rho2[k];
        s.rho[k] = rho;
        if (n > n_max)
        {
            const Index mb = n - n_max;
            // composed column permutation of the swaps above, in their original order
            thread_local std::vector<Index> idx;
            thread_local std::vector<double> X;
            idx.resize(m);
            std::iota(idx.begin(), idx.end(), Index(0));
            for (Index i = 0; i < rho1; ++i) std::swap(idx[i], idx[s.Pl1[k][i]]);
            for (Index i = 0; i < m; ++i) std::swap(idx[i], idx[Plr[i]]);
            for (Index i = 0; i < s.rho2[k]; ++i) std::swap(idx[rho1 + i], idx[s.Pl2[k][rho1 + i]]);
            // gather the bottom rows in permuted column order (column major), solve, write back
            X.resize(size_t(mb) * m);
            for (Index j = 0; j < m; ++j)
                blasfeo_unpack_dmat(mb, 1, At, n_max, idx[j], X.data() + size_t(j) * mb, mb);
            sec.lap(4);
            bottom_trsm_runu(mb, rho, At, X.data());
            sec.lap(5);
            blasfeo_pack_dmat(mb, m, X.data(), mb, At, n_max, 0);
            At->use_dA = 0;
            sec.lap(6);
            blasfeo_dgemm_nn(mb, m - rho, rho, -1.0, At, n_max, 0, At, 0, rho, 1.0, At, n_max, rho, At, n_max, rho);
        }
        sec.lap(7);
    }

    bool ci_blocked_opt = true;

    // Original (OFFSET_FREE_P2): Pr1.apply_on_rows(r1, A) (blasfeo_drowpe, which already skips i == Pr1[i]);
    // Pr2.apply_on_rows(r1 + r2, A, 0) = ROWSW(A->n, A, i, 0, A, Pr2[i], 0) for every i, also when Pr2[i] == i.
    void ci_apply_Pr_on_rows_opt(PermutationMatrix &Pr1, PermutationMatrix &Pr2, const Index r1, const Index r2, MAT *A)
    {
        Pr1.apply_on_rows(r1, A);
        for (Index i = 0; i < r1 + r2; i++)
            if (Pr2[i] != i) ROWSW(A->n, A, i, 0, A, Pr2[i], 0);
    }
    // Original: Pr1.apply_on_cols(r1, A) (blasfeo_dcolpe, skips i == Pr1[i]); Pr2.apply_on_cols(r1 + r2, A, 0, 0, A->m)
    // = COLSW(A->m, A, 0, i, A, 0, Pr2[i]) for every i.
    void ci_apply_Pr_on_cols_opt(PermutationMatrix &Pr1, PermutationMatrix &Pr2, const Index r1, const Index r2, MAT *A)
    {
        Pr1.apply_on_cols(r1, A);
        for (Index i = 0; i < r1 + r2; i++)
            if (Pr2[i] != i) COLSW(A->m, A, 0, i, A, 0, Pr2[i]);
    }
} // namespace fatrop
