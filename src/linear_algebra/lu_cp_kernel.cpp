//
// Ported unchanged from branch implicit-recursion-overhead (commit 76d0a508).
//
// Complete-pivoting LU kernel behind fatrop_lu_fact_transposed (lu_factorization.cpp).
//
// Same algorithm, pivot sequence, index bounds, swap ranges and results as the original scalar implementation, but
//   - the block that the elimination and the pivot search touch is copied to a column-major buffer, so the rank-1
//     updates are contiguous (vectorized) axpys instead of one blasfeo_dgead call per column;
//   - the pivot search of step i+1 is fused into the update of step i and vectorized per step;
//   - the parts of the row/column swaps outside that block (nb_row_perm / nb_col_perm larger than the block) are
//     applied afterwards (exact: the elimination never touches them).
// Rounding: the original updated every column with a one-column blasfeo_dgead, whose rounding depends on the row's
// position in the 4-row panels (gead_pattern below). This file reproduces that per row with explicit std::fma and a
// plain multiply-add, and is compiled with -ffp-contract=off (src/CMakeLists.txt), which makes the results
// bit-identical to the original kernel for the BLASFEO build it was measured on (X64_AUTOMATIC, commit fb39d77; see
// unittest/implicit/claude_investigation/cpopt/gead_probe.cpp on branch implicit-recursion-overhead). With another BLASFEO build the results can differ from
// the original kernel in the last bits, which does not affect correctness.
//
#include "fatrop/linear_algebra/lu_factorization.hpp"
#include "fatrop/linear_algebra/linear_algebra.hpp"
#include <algorithm>
#include <cmath>
#include <vector>
#if defined(__AVX__)
#include <immintrin.h>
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

            thread_local std::vector<double> buf;
            if (buf.size() < size_t(nr) * nc) buf.resize(size_t(nr) * nc);
            double *a = buf.data();
            blasfeo_unpack_dmat(nr, nc, At, R0, C0, a, ld);
            auto A = [&](Index r, Index c) -> double & { return a[r + size_t(c) * ld]; };

            Index pr = 0, pc = 0;
            double pv = -1.;
            // like max_el: start from the element (i, i) (also when the search region is empty), then strict '>'
            auto full_search = [&](Index i) {
                pv = std::abs(A(i, i)); pr = i; pc = i;
                bool started = true;
                if (lr1 > i)
                    for (Index c = i; c < lc1; ++c) col_search(&A(i, c), lr1 - i, i, c, pv, pr, pc, started);
            };
            full_search(0);
            Index rk = 0;
            for (Index i = 0; i < minmn; ++i)
            {
                if (!fused && i > 0) full_search(i);
                if (pv < tol) break;
                // column swap (local cols i <-> pc) over the in-block part of rows [0, nb_row_perm)
                if (pc != i && sw_r > 0) std::swap_ranges(&A(0, i), &A(0, i) + sw_r, &A(0, pc));
                Pl[aj + i] = C0 + pc;
                // row swap (local rows i <-> pr) over the in-block part of cols [0, nb_col_perm)
                if (pr != i)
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
                const bool vsearch = search && slen >= 4;
                const __m256d sgn = _mm256_set1_pd(-0.0);
                __m256d vglob = _mm256_set1_pd(-1.0), vnan = _mm256_setzero_pd();
                bool any = false;
                thread_local std::vector<double> cmx;
                if (vsearch && cmx.size() < 4 * size_t(nc)) cmx.resize(4 * size_t(nc));
#endif
                // pivot search contribution of column j (after its update), in increasing j
                auto search_col = [&](Index j, const double *cj) {
                    // like max_el: the first element of the region, (i+1, i+1), is the initial value (even if it
                    // is NaN), then strict '>'
                    if (!(search && j < lc1 && slen > 0)) return;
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
                        return;
                    }
#endif
                    col_search(cj + (i + 1), slen, i + 1, j, best, br, bc, started);
                };
                // update of the columns i+1..m-1: c_j[i] = L_j = c_j[i] / piv, c_j[i+1:n] -= L_j c_i[i+1:n], with the
                // rounding of the original per row (gead_pattern); four columns at a time share the loads of c_i
                Index j = i + 1;
#if defined(__AVX__) && defined(__FMA__)
                for (; j + 4 <= m; j += 4)
                {
                    double *c0 = &A(0, j), *c1 = &A(0, j + 1), *c2 = &A(0, j + 2), *c3 = &A(0, j + 3);
                    const double L0 = c0[i] / piv, L1 = c1[i] / piv, L2 = c2[i] / piv, L3 = c3[i] / piv;
                    c0[i] = L0; c1[i] = L1; c2[i] = L2; c3[i] = L3;
                    const double m0 = -L0, m1 = -L1, m2 = -L2, m3 = -L3;
                    for (Index k = 0; k < gp.h; ++k)
                    {
                        upd(c0, ci, rs + k, m0, gp.hf[k]); upd(c1, ci, rs + k, m1, gp.hf[k]);
                        upd(c2, ci, rs + k, m2, gp.hf[k]); upd(c3, ci, rs + k, m3, gp.hf[k]);
                    }
                    const __m256d v0 = _mm256_set1_pd(m0), v1 = _mm256_set1_pd(m1), v2 = _mm256_set1_pd(m2),
                                  v3 = _mm256_set1_pd(m3);
                    for (Index r = rs + gp.h; r < n - gp.t; r += 4)
                    {
                        const __m256d x = _mm256_loadu_pd(ci + r);
                        _mm256_storeu_pd(c0 + r, _mm256_fmadd_pd(v0, x, _mm256_loadu_pd(c0 + r)));
                        _mm256_storeu_pd(c1 + r, _mm256_fmadd_pd(v1, x, _mm256_loadu_pd(c1 + r)));
                        _mm256_storeu_pd(c2 + r, _mm256_fmadd_pd(v2, x, _mm256_loadu_pd(c2 + r)));
                        _mm256_storeu_pd(c3 + r, _mm256_fmadd_pd(v3, x, _mm256_loadu_pd(c3 + r)));
                    }
                    for (Index k = 0; k < gp.t; ++k)
                    {
                        const Index r = n - gp.t + k;
                        upd(c0, ci, r, m0, gp.tf[k]); upd(c1, ci, r, m1, gp.tf[k]);
                        upd(c2, ci, r, m2, gp.tf[k]); upd(c3, ci, r, m3, gp.tf[k]);
                    }
                    search_col(j, c0); search_col(j + 1, c1); search_col(j + 2, c2); search_col(j + 3, c3);
                }
#endif
                for (; j < m; ++j)
                {
                    double *cj = &A(0, j);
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
                    search_col(j, cj);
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
            blasfeo_pack_dmat(nr, nc, a, ld, At, R0, C0);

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
        }
    } // namespace


    void fatrop_lu_fact_transposed_kernel(const Index m, const Index n, const Index n_max, Index &rank, MAT *At,
                                          const Index ai, const Index aj, PermutationMatrix &Pl, PermutationMatrix &Pr,
                                          double tol, Index nb_row_perm, Index nb_col_perm)
    {
        cp_core(m, n, n_max, rank, At, ai, aj, Pl, Pr, tol, nb_row_perm, nb_col_perm);
    }
} // namespace fatrop
