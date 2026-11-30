// See lu_cpopt.hpp. Rounding: the original updates each column with a one-column blasfeo_dgead, whose result per row
// depends on the row's position in the 4-row panels (see gead_pattern below: some rows are computed with a fused
// multiply-add, some with a separate multiply and add). cp_opt reproduces that per row, with explicit std::fma and a
// plain multiply-add (this file is compiled with -ffp-contract=off), which makes it bit-identical to the original.
#include "lu_cpopt.hpp"
#include <algorithm>
#include <cmath>
#include <vector>
#if defined(__AVX__)
#include <immintrin.h>
#endif
#ifdef CI_CPOPT_PROFILE
#include <chrono>
namespace fatrop { double ci_cpopt_prof[4] = {0, 0, 0, 0}; int ci_cpopt_skip = 0; } // copy-in, elimination, write-back, out-of-block swaps; skip: 1 search, 2 update, 4 swaps (timing experiments only)
#define CI_PROF_T0 auto ci_t0 = std::chrono::steady_clock::now();
#define CI_PROF_LAP(i) { auto ci_t1 = std::chrono::steady_clock::now(); ci_cpopt_prof[i] += std::chrono::duration<double, std::nano>(ci_t1 - ci_t0).count(); ci_t0 = ci_t1; }
#else
#define CI_PROF_T0
#define CI_PROF_LAP(i)
#endif
#ifdef CI_CPOPT_PROFILE
#define CI_SKIP(b) (ci_cpopt_skip & (b))
#else
#define CI_SKIP(b) false
#endif

namespace fatrop
{
    namespace
    {
        // Rounding of a one-column blasfeo_dgead over the rows [s, s + len) of a panel-major matrix (BLASFEO
        // dgead_lib, same-alignment path, as built in this container: X64, GCC contracts the AVX kernels to FMA).
        // Measured with gead_probe.cpp for every start offset and length: kernel_dgead_1_0: M; _2_0: FF; _3_0: FFM;
        // _4_0 / _8_0: FFFF (F = fused multiply-add, M = multiply, then add). Head = (4 - s % 4) % 4 rows with the
        // matching kernel (a 1- or 2-row segment shorter than the head uses the 1- or 2-row kernel), then full 4-row
        // blocks, then a tail of len % 4 rows with the matching kernel.
        struct GeadPattern
        {
            Index h = 0, t = 0;
            bool hf[3] = {false, false, false}, tf[3] = {false, false, false};
        };
        inline void kernel_pattern(Index k, bool *f)
        {
            f[0] = (k >= 2);
            f[1] = true;
            f[2] = false;
        }
        GeadPattern gead_pattern(Index s, Index len)
        {
            GeadPattern p;
            if (len <= 0) return p;
            const Index mna = (4 - s % 4) % 4;
            Index pos = 0;
            if (mna > 0)
            {
                if (len < mna) { p.h = len; kernel_pattern(len, p.hf); return p; }
                p.h = mna;
                kernel_pattern(mna, p.hf);
                pos = mna;
            }
            p.t = (len - pos) % 4;
            if (p.t) kernel_pattern(p.t, p.tf);
            return p;
        }
        // Pivot search over one column segment x[0, len), exactly equivalent to the scalar loop
        //   for r: v = |x[r]|; if (!started || v > best) { best = v; br = r0 + r; bc = j; started = true; }
        // (first occurrence, strict '>', the first scanned element initializes). Vectorized: the column maximum is
        // computed with AVX and the column is scanned for its first occurrence only if it can win. A column that
        // contains NaN takes the scalar path, so NaN behaves exactly as in the original as well.
        inline void col_search(const double *x, Index len, Index r0, Index j, double &best, Index &br, Index &bc,
                               bool &started)
        {
#if defined(__AVX__)
            if (len >= 4)
            {
                const __m256d sign = _mm256_set1_pd(-0.0);
                __m256d vmax = _mm256_andnot_pd(sign, _mm256_loadu_pd(x));
                __m256d vnan = _mm256_cmp_pd(vmax, vmax, _CMP_UNORD_Q);
                Index r = 4;
                for (; r + 4 <= len; r += 4)
                {
                    const __m256d v = _mm256_andnot_pd(sign, _mm256_loadu_pd(x + r));
                    vnan = _mm256_or_pd(vnan, _mm256_cmp_pd(v, v, _CMP_UNORD_Q));
                    vmax = _mm256_max_pd(vmax, v);
                }
                double m4[4];
                _mm256_storeu_pd(m4, vmax);
                double cm = std::max(std::max(m4[0], m4[1]), std::max(m4[2], m4[3]));
                bool nan = _mm256_movemask_pd(vnan) != 0;
                for (; r < len; ++r)
                {
                    const double v = std::abs(x[r]);
                    nan = nan || (v != v);
                    cm = (v > cm) ? v : cm;
                }
                if (!nan)
                {
                    if (!started || cm > best)
                    {
                        Index q = 0;
                        while (std::abs(x[q]) != cm) ++q;
                        best = cm; br = r0 + q; bc = j; started = true;
                    }
                    return;
                }
            }
#endif
            for (Index r = 0; r < len; ++r)
            {
                const double v = std::abs(x[r]);
                if (!started || v > best) { best = v; br = r0 + r; bc = j; started = true; }
            }
        }
        inline void upd(double *cj, const double *ci, Index r, double mL, bool fused)
        {
            cj[r] = fused ? std::fma(mL, ci[r], cj[r]) : cj[r] + mL * ci[r];
        }

        // Literal transcription of the offset overload of fatrop_lu_fact_transposed; the plain overload is the same
        // with ai = aj = 0. Original, at step i (all indices absolute):
        //   search   rows [ai+i, n_max+aj) x cols [aj+i, m+ai), column outer / row inner, strict '>'
        //   break    if |max| < tol
        //   COLSW    rows [0, nb_row_perm) of cols aj+i <-> pc;   Pl[aj+i] = pc
        //   ROWSW    cols [0, nb_col_perm) of rows ai+i <-> pr;   Pr[ai+i] = pr
        //   update   for j in (i, m): L = A(ai+i, aj+j) / A(ai+i, aj+i); A(ai+i, aj+j) = L;
        //            A(ai+i+1 : ai+n, aj+j) += -L * A(ai+i+1 : ai+n, aj+i)
        void cp_core(const Index m, const Index n, const Index n_max, Index &rank, MAT *At, const Index ai,
                     const Index aj, PermutationMatrix &Pl, PermutationMatrix &Pr, const double tol,
                     Index nb_row_perm, Index nb_col_perm)
        {
            if (nb_row_perm < 0) nb_row_perm = n;
            if (nb_col_perm < 0) nb_col_perm = m;
            At->use_dA = 0;
            const Index minmn = std::min(m, n_max);
            if (minmn <= 0) { rank = 0; return; }
            const Index s_r1 = n_max + aj, s_c1 = m + ai;   // search bounds (exclusive, absolute)
            const Index u_r1 = ai + n, u_c1 = aj + m;       // update bounds (exclusive, absolute)
            const Index R0 = ai, R1 = std::max(u_r1, s_r1); // block rows [R0, R1)
            const Index C0 = aj, C1 = std::max(u_c1, s_c1); // block cols [C0, C1)
            const Index nr = R1 - R0, nc = C1 - C0, ld = nr;
            // in-block extent of the swaps (local)
            const Index sw_r = std::clamp<Index>(nb_row_perm - R0, 0, nr);
            const Index sw_c = std::clamp<Index>(nb_col_perm - C0, 0, nc);
            // fused search possible if the next search region lies inside the region the update just wrote
            const bool fused = (s_r1 <= u_r1) && (s_c1 <= u_c1);
            const Index lr1 = s_r1 - R0, lc1 = s_c1 - C0; // local search bounds

            CI_PROF_T0
            thread_local std::vector<double> buf;
            if (buf.size() < size_t(nr) * nc) buf.resize(size_t(nr) * nc);
            double *a = buf.data();
            blasfeo_unpack_dmat(nr, nc, At, R0, C0, a, ld);
            CI_PROF_LAP(0)
            auto A = [&](Index r, Index c) -> double & { return a[r + size_t(c) * ld]; };

            Index pr = 0, pc = 0;
            double pv = -1.;
            // like max_el: start from the element (i, i) (also when the search region is empty), then strict '>'
            auto full_search = [&](Index i) {
                pv = std::abs(A(i, i)); pr = i; pc = i;
                for (Index c = i; c < lc1; ++c)
                    for (Index r = i; r < lr1; ++r)
                    {
                        const double v = std::abs(A(r, c));
                        if (v > pv) { pv = v; pr = r; pc = c; }
                    }
            };
            full_search(0);
            Index rk = 0;
            for (Index i = 0; i < minmn; ++i)
            {
                if (!fused && i > 0) full_search(i);
                if (pv < tol) break;
                // column swap (local cols i <-> pc) over the in-block part of rows [0, nb_row_perm)
                if (pc != i && sw_r > 0 && !CI_SKIP(4)) std::swap_ranges(&A(0, i), &A(0, i) + sw_r, &A(0, pc));
                Pl[aj + i] = C0 + pc;
                // row swap (local rows i <-> pr) over the in-block part of cols [0, nb_col_perm)
                if (pr != i && !CI_SKIP(4))
                    for (Index c = 0; c < sw_c; ++c) std::swap(A(i, c), A(pr, c));
                Pr[ai + i] = R0 + pr;
                const double *ci = &A(0, i);
                const double piv = ci[i];
                const bool search = fused && (i + 1 < minmn);
                const Index rs = i + 1, len = n - rs;
                const GeadPattern gp = gead_pattern(R0 + rs, len);
                double best = -1.;
                bool started = false;
                Index br = i + 1, bc = i + 1;
                // step-level vectorized search: every column stores its 4-lane maximum, one global maximum per step,
                // then the first column (and in it the first row) that contains it = first occurrence in column-major
                // order, as the scalar strict '>' scan. Any NaN in the step: exact scalar rescan (full_search).
                const Index slen = lr1 - (i + 1);
#if defined(__AVX__)
                const bool vsearch = search && slen >= 4 && !CI_SKIP(1);
                const __m256d sgn = _mm256_set1_pd(-0.0);
                __m256d vglob = _mm256_set1_pd(-1.0), vnan = _mm256_setzero_pd();
                bool any = false;
                thread_local std::vector<double> cmx;
                if (vsearch && cmx.size() < 4 * size_t(nc)) cmx.resize(4 * size_t(nc));
#endif
                for (Index j = i + 1; j < m; ++j)
                {
                    double *cj = &A(0, j);
                    if (CI_SKIP(2)) { if (search && j < lc1 && lr1 > i + 1 && !CI_SKIP(1)) col_search(cj + (i + 1), lr1 - (i + 1), i + 1, j, best, br, bc, started); continue; }
                    const double L = cj[i] / piv;
                    cj[i] = L;
                    const double mL = -L;
                    for (Index k = 0; k < gp.h; ++k) upd(cj, ci, rs + k, mL, gp.hf[k]);
                    // middle: whole 4-row panel blocks, all fused (its length is a multiple of 4 by construction)
#if defined(__AVX__) && defined(__FMA__)
                    {
                        const __m256d vmL = _mm256_set1_pd(mL);
                        for (Index r = rs + gp.h; r < n - gp.t; r += 4)
                            _mm256_storeu_pd(cj + r, _mm256_fmadd_pd(vmL, _mm256_loadu_pd(ci + r), _mm256_loadu_pd(cj + r)));
                    }
#else
                    for (Index r = rs + gp.h; r < n - gp.t; ++r) cj[r] = std::fma(mL, ci[r], cj[r]);
#endif
                    for (Index k = 0; k < gp.t; ++k) upd(cj, ci, n - gp.t + k, mL, gp.tf[k]);
                    // like max_el: the first element of the region, (i+1, i+1), is the initial value (even if it
                    // is NaN), then strict '>'
                    if (search && j < lc1 && slen > 0 && !CI_SKIP(1))
                    {
#if defined(__AVX__)
                        if (vsearch)
                        {
                            const double *x = cj + (i + 1);
                            __m256d v = _mm256_andnot_pd(sgn, _mm256_loadu_pd(x));
                            __m256d vn = _mm256_cmp_pd(v, v, _CMP_UNORD_Q);
                            Index r = 4;
                            for (; r + 4 <= slen; r += 4)
                            {
                                const __m256d w = _mm256_andnot_pd(sgn, _mm256_loadu_pd(x + r));
                                vn = _mm256_or_pd(vn, _mm256_cmp_pd(w, w, _CMP_UNORD_Q));
                                v = _mm256_max_pd(v, w);
                            }
                            if (r < slen) // overlapping last vector (max is idempotent)
                            {
                                const __m256d w = _mm256_andnot_pd(sgn, _mm256_loadu_pd(x + slen - 4));
                                vn = _mm256_or_pd(vn, _mm256_cmp_pd(w, w, _CMP_UNORD_Q));
                                v = _mm256_max_pd(v, w);
                            }
                            _mm256_storeu_pd(&cmx[4 * size_t(j - (i + 1))], v);
                            vglob = _mm256_max_pd(vglob, v);
                            vnan = _mm256_or_pd(vnan, vn);
                            any = true;
                        }
                        else
#endif
                            col_search(cj + (i + 1), slen, i + 1, j, best, br, bc, started);
                    }
                }
                if (search)
                {
#if defined(__AVX__)
                    if (vsearch && any)
                    {
                        if (_mm256_movemask_pd(vnan) != 0) full_search(i + 1); // exact original semantics with NaN
                        else
                        {
                            double g4[4];
                            _mm256_storeu_pd(g4, vglob);
                            const double M = std::max(std::max(g4[0], g4[1]), std::max(g4[2], g4[3]));
                            const __m256d vM = _mm256_set1_pd(M);
                            Index jj = i + 1;
                            while (_mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(&cmx[4 * size_t(jj - (i + 1))]), vM, _CMP_EQ_OQ)) == 0) ++jj;
                            Index q = i + 1;
                            while (std::abs(A(q, jj)) != M) ++q;
                            pv = M; pr = q; pc = jj;
                        }
                    }
                    else
#endif
                    {
                        if (!started) { best = std::abs(A(i + 1, i + 1)); br = i + 1; bc = i + 1; } // empty region
                        pv = best; pr = br; pc = bc;
                    }
                }
                rk = i + 1;
            }
            CI_PROF_LAP(1)
            blasfeo_pack_dmat(nr, nc, a, ld, At, R0, C0);
            CI_PROF_LAP(2)

            // deferred out-of-block parts of the swaps, in the original order
            for (Index i = 0; i < rk; ++i)
            {
                const Index c1 = aj + i, c2 = Pl[aj + i];
                if (c1 != c2)
                {
                    for (Index r = 0; r < std::min(R0, nb_row_perm); ++r) std::swap(MATEL(At, r, c1), MATEL(At, r, c2));
                    for (Index r = R1; r < nb_row_perm; ++r) std::swap(MATEL(At, r, c1), MATEL(At, r, c2));
                }
                const Index r1 = ai + i, r2 = Pr[ai + i];
                if (r1 != r2)
                {
                    for (Index c = 0; c < std::min(C0, nb_col_perm); ++c) std::swap(MATEL(At, r1, c), MATEL(At, r2, c));
                    for (Index c = C1; c < nb_col_perm; ++c) std::swap(MATEL(At, r1, c), MATEL(At, r2, c));
                }
            }
            rank = rk;
            CI_PROF_LAP(3)
        }
    } // namespace

    void fatrop_lu_fact_transposed_cpopt(const Index m, const Index n, const Index n_max, Index &rank, MAT *At,
                                         PermutationMatrix &Pl, PermutationMatrix &Pr, double tol,
                                         Index nb_row_perm, Index nb_col_perm)
    {
        cp_core(m, n, n_max, rank, At, 0, 0, Pl, Pr, tol, nb_row_perm, nb_col_perm);
    }
    void fatrop_lu_fact_transposed_cpopt(const Index m, const Index n, const Index n_max, Index &rank, MAT *At,
                                         const Index ai, const Index aj, PermutationMatrix &Pl,
                                         PermutationMatrix &Pr, double tol, Index nb_row_perm, Index nb_col_perm)
    {
        cp_core(m, n, n_max, rank, At, ai, aj, Pl, Pr, tol, nb_row_perm, nb_col_perm);
    }
} // namespace fatrop
