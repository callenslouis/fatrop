//
// X <- X U^-1 with U unit upper triangular (blasfeo_dtrsm_runu semantics for alpha = 1).
//
// BLASFEO has no high-performance implementation of dtrsm_runu: blasfeo_hp_dtrsm_runu always runs the scalar reference
// routine. This is a vectorized reimplementation with the same results for alpha = 1: the same operations per element
// in the same order (k ascending) and the same rounding as the reference routine as compiled in this BLASFEO build
// (X64_AUTOMATIC, commit fb39d77; measured with unittest/implicit/claude_investigation/cpopt/trsm_probe.cpp,
// independent of the row): columns in pairs (j < n - n % 2): every term fused, except column j = 1 (unfused); the last
// column if n is odd: every term unfused. This file is compiled with -ffp-contract=off (src/CMakeLists.txt). Rows are
// independent: 8 (then 4) rows are kept in registers over all terms of a column. For alpha != 1 the reference routine is
// called (the compiler may fuse alpha * b with the first term there, which was not measured).
//
#include "fatrop/linear_algebra/blasfeo_wrapper.hpp"
#include <cmath>
#include <vector>
#if defined(__AVX__)
#include <immintrin.h>
#endif

namespace fatrop
{
    void fatrop_trsm_runu_colmajor(int m, int n, const MAT *sA, int ai, int aj, double *X, int ldx)
    {
        if (m <= 0 || n <= 0) return;
        thread_local std::vector<double> u;
        if (u.size() < size_t(n) * n) u.resize(size_t(n) * n);
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < j; ++k) u[k + size_t(j) * n] = MATEL(sA, ai + k, aj + j);
        auto fused_col = [n](int j) { return !(j == 1 || (n % 2 == 1 && j == n - 1)); };
        int i0 = 0;
#if defined(__AVX__) && defined(__FMA__)
        for (; i0 + 8 <= m; i0 += 8)
            for (int j = 0; j < n; ++j)
            {
                double *xj = X + size_t(j) * ldx + i0;
                __m256d c0 = _mm256_loadu_pd(xj), c1 = _mm256_loadu_pd(xj + 4);
                const double *uj = u.data() + size_t(j) * n;
                if (fused_col(j))
                    for (int k = 0; k < j; ++k)
                    {
                        const double *xk = X + size_t(k) * ldx + i0;
                        const __m256d b = _mm256_set1_pd(uj[k]);
                        c0 = _mm256_fnmadd_pd(_mm256_loadu_pd(xk), b, c0);
                        c1 = _mm256_fnmadd_pd(_mm256_loadu_pd(xk + 4), b, c1);
                    }
                else
                    for (int k = 0; k < j; ++k)
                    {
                        const double *xk = X + size_t(k) * ldx + i0;
                        const __m256d b = _mm256_set1_pd(uj[k]);
                        c0 = _mm256_sub_pd(c0, _mm256_mul_pd(_mm256_loadu_pd(xk), b));
                        c1 = _mm256_sub_pd(c1, _mm256_mul_pd(_mm256_loadu_pd(xk + 4), b));
                    }
                _mm256_storeu_pd(xj, c0);
                _mm256_storeu_pd(xj + 4, c1);
            }
        for (; i0 + 4 <= m; i0 += 4)
            for (int j = 0; j < n; ++j)
            {
                double *xj = X + size_t(j) * ldx + i0;
                __m256d c0 = _mm256_loadu_pd(xj);
                const double *uj = u.data() + size_t(j) * n;
                const bool f = fused_col(j);
                for (int k = 0; k < j; ++k)
                {
                    const __m256d b = _mm256_set1_pd(uj[k]);
                    const __m256d x = _mm256_loadu_pd(X + size_t(k) * ldx + i0);
                    c0 = f ? _mm256_fnmadd_pd(x, b, c0) : _mm256_sub_pd(c0, _mm256_mul_pd(x, b));
                }
                _mm256_storeu_pd(xj, c0);
            }
#endif
        for (; i0 < m; ++i0)
            for (int j = 0; j < n; ++j)
            {
                double c = X[size_t(j) * ldx + i0];
                const double *uj = u.data() + size_t(j) * n;
                const bool f = fused_col(j);
                for (int k = 0; k < j; ++k)
                {
                    const double x = X[size_t(k) * ldx + i0];
                    c = f ? std::fma(-x, uj[k], c) : c - x * uj[k];
                }
                X[size_t(j) * ldx + i0] = c;
            }
    }

    void fatrop_dtrsm_runu(int m, int n, double alpha, MAT *sA, int ai, int aj, MAT *sB, int bi, int bj, MAT *sD,
                           int di, int dj)
    {
        if (alpha != 1.0)
        {
            blasfeo_dtrsm_runu(m, n, alpha, sA, ai, aj, sB, bi, bj, sD, di, dj);
            return;
        }
        if (m <= 0 || n <= 0) return;
        sD->use_dA = 0; // as the reference routine
        thread_local std::vector<double> x;
        if (x.size() < size_t(m) * n) x.resize(size_t(m) * n);
        blasfeo_unpack_dmat(m, n, sB, bi, bj, x.data(), m);
        fatrop_trsm_runu_colmajor(m, n, sA, ai, aj, x.data(), m);
        blasfeo_pack_dmat(m, n, x.data(), m, sD, di, dj);
    }
} // namespace fatrop
