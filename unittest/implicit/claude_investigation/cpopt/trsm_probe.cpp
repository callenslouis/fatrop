// Probe: rounding of BLASFEO blasfeo_dtrsm_runu (reference implementation in this build) per element.
// Candidates for D(i,j) (U unit upper): c = alpha*b(i,j); for k < j: c -= D(i,k) * U(k,j), where each subtraction
// is either fused (F) or multiply-then-subtract (M). Tested split: the 'pair' structure of the reference code
// (columns processed in pairs (jj, jj+1): the last term of the second column is a separate statement).
#include <blasfeo.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
int main()
{
    std::mt19937_64 g(3);
    std::uniform_real_distribution<double> U(-1., 1.);
    // pattern ids: 0 = all F, 1 = all M, 2 = loop F + pair-final M, 3 = loop M + pair-final F
    long cls[2][4][4] = {}, cnt[2][4] = {}, total = 0;
    for (int trial = 0; trial < 400; ++trial)
    {
        const int m = 1 + g() % 12, n = 1 + g() % 14, bi = g() % 8;
        blasfeo_dmat A, B;
        blasfeo_allocate_dmat(n, n, &A);
        blasfeo_allocate_dmat(bi + m, n, &B);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) BLASFEO_DMATEL(&A, i, j) = U(g);
        for (int i = 0; i < bi + m; ++i) for (int j = 0; j < n; ++j) BLASFEO_DMATEL(&B, i, j) = U(g);
        std::vector<double> b(m * n), a(n * n);
        for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) b[i + j * m] = BLASFEO_DMATEL(&B, bi + i, j);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) a[i + j * n] = BLASFEO_DMATEL(&A, i, j);
        blasfeo_dtrsm_runu(m, n, 1.0, &A, 0, 0, &B, bi, 0, &B, bi, 0);
        // per element: which candidates reproduce BLASFEO's value, using BLASFEO's own D(i, k < j) as inputs
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
            {
                const int rc = (i < m - m % 2) ? 0 : 1;                       // 0: row pair, 1: remainder row
                const int cc = (j >= n - n % 2) ? 2 : (j == 1 ? 3 : (j % 2));  // 0: 1st of pair, 1: 2nd (j>1), 2: odd last, 3: j == 1
                for (int pat = 0; pat < 4; ++pat)
                {
                    double c = b[i + j * m];
                    for (int k = 0; k < j; ++k)
                    {
                        const bool last = (k == j - 1);
                        const bool fused = (pat == 0) || (pat == 2 && !last) || (pat == 3 && last);
                        const double dk = BLASFEO_DMATEL(&B, bi + i, k);
                        if (fused) c = std::fma(-dk, a[k + j * n], c);
                        else { volatile double t = dk * a[k + j * n]; c = c - t; }
                    }
                    cls[rc][cc][pat] += (c == BLASFEO_DMATEL(&B, bi + i, j));
                }
                cnt[rc][cc]++;
            }
        ++total;
        blasfeo_free_dmat(&A); blasfeo_free_dmat(&B);
    }
    const char *rn[2] = {"row pair", "remainder row"}, *cn[4] = {"col 1st of pair", "col 2nd, j>1", "col odd last", "col j == 1"};
    for (int r = 0; r < 2; ++r) for (int c = 0; c < 4; ++c)
        std::printf("%-14s %-16s n=%5ld  allF %5ld  allM %5ld  F+lastM %5ld  M+lastF %5ld\n", rn[r], cn[c], cnt[r][c],
                    cls[r][c][0], cls[r][c][1], cls[r][c][2], cls[r][c][3]);
    std::printf("trials %ld\n", total);
    return 0;
}
