// Probe: which rows of a one-column blasfeo_dgead (as called by fatrop_lu_fact_transposed) are computed with a fused
// multiply-add? Prints, for every start row s (mod 8) and length, a string with F (fma), M (mul+add) or ? (ambiguous).
#include <blasfeo.h>
#include <cmath>
#include <cstdio>
#include <random>
int main()
{
    std::mt19937_64 g(1);
    std::uniform_real_distribution<double> U(-1., 1.);
    blasfeo_dmat A;
    const int Nr = 40, Nc = 3;
    blasfeo_allocate_dmat(Nr, Nc, &A);
    int bad = 0;
    for (int s = 0; s < 8; ++s)
        for (int len = 1; len <= 20; ++len)
        {
            char out[64] = {0};
            for (int r = 0; r < len; ++r) out[r] = '?';
            for (int trial = 0; trial < 50; ++trial)
            {
                double alpha = U(g);
                for (int r = 0; r < Nr; ++r) { BLASFEO_DMATEL(&A, r, 0) = U(g); BLASFEO_DMATEL(&A, r, 1) = U(g); }
                double a[64], c[64];
                for (int r = 0; r < len; ++r) { a[r] = BLASFEO_DMATEL(&A, s + r, 0); c[r] = BLASFEO_DMATEL(&A, s + r, 1); }
                blasfeo_dgead(len, 1, alpha, &A, s, 0, &A, s, 1);
                for (int r = 0; r < len; ++r)
                {
                    volatile double t = alpha * a[r];
                    const double m = c[r] + t, f = std::fma(alpha, a[r], c[r]), v = BLASFEO_DMATEL(&A, s + r, 1);
                    if (m == f) continue;
                    const char k = (v == f) ? 'F' : (v == m) ? 'M' : 'X';
                    if (out[r] == '?') out[r] = k;
                    else if (out[r] != k) out[r] = 'X';
                }
            }
            for (int r = 0; r < len; ++r) bad += (out[r] == 'X' || out[r] == '?');
            std::printf("s=%d len=%2d %s\n", s, len, out);
        }
    std::printf("unresolved/inconsistent rows: %d\n", bad);
    return 0;
}
