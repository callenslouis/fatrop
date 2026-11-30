// Probe: rounding of BLASFEO's reference blasfeo_dtrsm_rlnn (D = alpha B A^-1, A lower, non-unit) per element.
// Columns are processed from the right in pairs (id, id+1); a leftover single column 0 if n is odd. Per element:
//   upper col of a pair (id+1): d = alpha b; for kk = id+2..n-1: d -= A(kk,c) D(i,kk); d *= 1/A(c,c)
//   lower col (id):             d = alpha b; for kk = id+2..n-1: d -= A(kk,c) D(i,kk); d -= A(id+1,id) D(i,id+1); d *= 1/A(c,c)
//   single col (0):             d = alpha b; for kk = 1..n-1:    d -= A(kk,0) D(i,kk);  d *= 1/A(0,0)
// Candidates: loop terms fused (F) or multiply-then-subtract (M), cross term F or M.
#include <blasfeo.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
static double sub(double d, double a, double b, bool fused)
{
    if (fused) return std::fma(-a, b, d);
    volatile double t = a * b;
    return d - t;
}
int main()
{
    std::mt19937_64 g(5);
    std::uniform_real_distribution<double> U(-1., 1.);
    // [row class 0 paired / 1 leftover][col class 0 upper / 1 lower / 2 single][cand 0 FF,1 FM,2 MF,3 MM]
    long cnt[2][3] = {}, hit[2][3][4] = {};
    for (int t = 0; t < 500; ++t)
    {
        const int m = 1 + g() % 11, n = 1 + g() % 13, bi = g() % 8;
        const double alpha = (t % 2) ? -1.0 : 1.0;
        blasfeo_dmat A, B, D;
        blasfeo_allocate_dmat(n, n, &A);
        blasfeo_allocate_dmat(bi + m, n, &B);
        blasfeo_allocate_dmat(m, n, &D);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) BLASFEO_DMATEL(&A, i, j) = (i == j) ? 1.0 + U(g) * 0.5 + (U(g) > 0 ? 1.0 : -1.0) : U(g);
        for (int i = 0; i < bi + m; ++i) for (int j = 0; j < n; ++j) BLASFEO_DMATEL(&B, i, j) = U(g);
        A.use_dA = 0;
        blasfeo_dtrsm_rlnn(m, n, alpha, &A, 0, 0, &B, bi, 0, &D, 0, 0);
        auto a = [&](int i, int j) { return BLASFEO_DMATEL(&A, i, j); };
        auto Dv = [&](int i, int j) { return BLASFEO_DMATEL(&D, i, j); };
        for (int i = 0; i < m; ++i)
            for (int c = 0; c < n; ++c)
            {
                const int rc = (i < m - m % 2) ? 0 : 1;
                int cc, id;
                if (n % 2 == 1 && c == 0) { cc = 2; id = 0; }
                else { id = ((n - 1 - c) % 2 == 0) ? c - 1 : c; cc = (c == id + 1) ? 0 : 1; }
                const double inv = 1.0 / a(c, c);
                cnt[rc][cc]++;
                for (int cand = 0; cand < 4; ++cand)
                {
                    const bool lf = (cand < 2), xf = (cand % 2 == 0);
                    double d = alpha * BLASFEO_DMATEL(&B, bi + i, c);
                    const int k0 = (cc == 2) ? 1 : id + 2;
                    for (int kk = k0; kk < n; ++kk) d = sub(d, a(kk, c), Dv(i, kk), lf);
                    if (cc == 1) d = sub(d, a(id + 1, id), Dv(i, id + 1), xf);
                    d *= inv;
                    hit[rc][cc][cand] += (d == Dv(i, c));
                }
            }
        blasfeo_free_dmat(&A); blasfeo_free_dmat(&B); blasfeo_free_dmat(&D);
    }
    const char *rn[2] = {"paired row", "leftover row"}, *cn[3] = {"pair upper col", "pair lower col", "single col"};
    for (int r = 0; r < 2; ++r) for (int c = 0; c < 3; ++c)
        std::printf("%-13s %-15s n=%5ld  loopF/crossF %5ld  loopF/crossM %5ld  loopM/crossF %5ld  loopM/crossM %5ld\n", rn[r], cn[c],
                    cnt[r][c], hit[r][c][0], hit[r][c][1], hit[r][c][2], hit[r][c][3]);
    return 0;
}
