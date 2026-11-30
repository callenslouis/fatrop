//
// D = alpha * B * A^-1 with A lower triangular, non-unit (blasfeo_dtrsm_rlnn semantics).
//
// BLASFEO has no high-performance implementation of dtrsm_rlnn: blasfeo_hp_dtrsm_rlnn always runs the scalar reference
// routine. This is a vectorized reimplementation with the same results: the same operations per element in the same
// order (columns from the right in pairs (id, id+1), a single column 0 left over if n is odd; multiplication by the
// reciprocals of the diagonal, which are cached in A's dA array exactly as the reference does), and the same rounding as
// the reference routine as compiled in this BLASFEO build (X64_AUTOMATIC, commit fb39d77; measured with
// unittest/implicit/implicit_profiling/trsm_rlnn_probe.cpp): every multiply-subtract is fused, except the ones of the
// single column on the last row when the number of rows is odd. This file is compiled with -ffp-contract=off
// (src/CMakeLists.txt) so that the compiler does not fuse the latter. Rows are independent, so four rows are processed
// at a time.
//
#include "fatrop/linear_algebra/blasfeo_wrapper.hpp"
#include <cmath>
#include <vector>
#if defined(__AVX__)
#include <immintrin.h>
#endif

namespace fatrop
{
    void fatrop_dtrsm_rlnn(int m, int n, double alpha, MAT *sA, int ai, int aj, MAT *sB, int bi, int bj, MAT *sD,
                           int di, int dj)
    {
        if (m <= 0 || n <= 0) return;
        // as the reference routine: invalidate D's inverse diagonal, then use / refresh A's
        sD->use_dA = 0;
        double *dA = sA->dA;
        if (ai == 0 && aj == 0)
        {
            if (sA->use_dA < n)
            {
                for (int ii = 0; ii < n; ++ii) dA[ii] = 1.0 / MATEL(sA, ii, ii);
                sA->use_dA = n;
            }
        }
        else
        {
            for (int ii = 0; ii < n; ++ii) dA[ii] = 1.0 / MATEL(sA, ai + ii, aj + ii);
            sA->use_dA = 0;
        }
        // strictly lower part of A (column major) and B (column major, becomes D)
        thread_local std::vector<double> a, x;
        if (a.size() < size_t(n) * n) a.resize(size_t(n) * n);
        if (x.size() < size_t(m) * n) x.resize(size_t(m) * n);
        for (int c = 0; c < n; ++c)
            for (int kk = c + 1; kk < n; ++kk) a[kk + size_t(c) * n] = MATEL(sA, ai + kk, aj + c);
        blasfeo_unpack_dmat(m, n, sB, bi, bj, x.data(), m);

        const int mp = m - m % 2; // rows the reference processes in pairs (all but the last one if m is odd)
        // column c: d = alpha b; d -= a(kk, c) x(:, kk) for kk = k0..n-1; [d -= a(c+1, c) x(:, c+1)]; d *= dA[c]
        auto column = [&](int c, int k0, bool cross, bool single) {
            const double *ac = a.data() + size_t(c) * n;
            double *xc = x.data() + size_t(c) * m;
            int i = 0;
#if defined(__AVX__) && defined(__FMA__)
            const __m256d va = _mm256_set1_pd(alpha), vinv = _mm256_set1_pd(dA[c]);
            for (; i + 4 <= mp; i += 4)
            {
                __m256d d = _mm256_mul_pd(va, _mm256_loadu_pd(xc + i));
                for (int kk = k0; kk < n; ++kk)
                    d = _mm256_fnmadd_pd(_mm256_set1_pd(ac[kk]), _mm256_loadu_pd(x.data() + size_t(kk) * m + i), d);
                if (cross)
                    d = _mm256_fnmadd_pd(_mm256_set1_pd(ac[c + 1]), _mm256_loadu_pd(x.data() + size_t(c + 1) * m + i), d);
                _mm256_storeu_pd(xc + i, _mm256_mul_pd(d, vinv));
            }
#endif
            for (; i < m; ++i)
            {
                const bool unfused = single && (i >= mp); // the single column on the left-over row
                double d = alpha * xc[i];
                for (int kk = k0; kk < n; ++kk)
                {
                    const double p = x[size_t(kk) * m + i];
                    if (unfused) { const double t = ac[kk] * p; d = d - t; }
                    else d = std::fma(-ac[kk], p, d);
                }
                if (cross) d = std::fma(-ac[c + 1], x[size_t(c + 1) * m + i], d);
                xc[i] = d * dA[c];
            }
        };
        int jj = 0;
        for (; jj < n - 1; jj += 2)
        {
            const int id = n - jj - 2;
            column(id + 1, id + 2, false, false); // upper column of the pair
            column(id, id + 2, true, false);      // lower column, the term of column id+1 last
        }
        if (jj < n) column(0, 1, false, true);   // single column 0
        blasfeo_pack_dmat(m, n, x.data(), m, sD, di, dj);
    }
} // namespace fatrop
