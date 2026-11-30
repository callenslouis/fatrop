// Probe 6: positions of the mismatches of B A^T vs (A B^T)^T, and the same comparison in the way the solver accumulates
// (C = S + M + M^T vs (S + M) + N with beta = 1), for given n, nf.
#include <blasfeo.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
int main(int argc, char **argv)
{
    const int n = std::atoi(argv[1]), nf = std::atoi(argv[2]);
    const int pad = (argc > 3) ? std::atoi(argv[3]) : 0; // extra allocated rows / columns (as the solver's buffers)
    std::mt19937_64 g(4);
    std::uniform_real_distribution<double> R(-1., 1.);
    blasfeo_dmat A, B, M, N, S1, S2, T;
    blasfeo_allocate_dmat(n + 1 + pad, nf + pad, &A); blasfeo_allocate_dmat(n + 1 + pad, nf + pad, &B);
    blasfeo_allocate_dmat(n + 1 + pad, n + pad, &M); blasfeo_allocate_dmat(n + 1 + pad, n + pad, &N);
    blasfeo_allocate_dmat(n + 1 + pad, n + pad, &S1); blasfeo_allocate_dmat(n + 1 + pad, n + pad, &S2); blasfeo_allocate_dmat(n + 1 + pad, n + pad, &T);
    for (int i = 0; i <= n; ++i) for (int l = 0; l < nf; ++l) BLASFEO_DMATEL(&A, i, l) = R(g);
    for (int i = 0; i < n; ++i) for (int l = 0; l < nf; ++l) BLASFEO_DMATEL(&B, i, l) = R(g);
    for (int i = 0; i <= n; ++i) for (int j = 0; j < n; ++j) BLASFEO_DMATEL(&S1, i, j) = BLASFEO_DMATEL(&S2, i, j) = R(g);
    blasfeo_dgemm_nt(n + 1, n, nf, 1.0, &A, 0, 0, &B, 0, 0, 0.0, &M, 0, 0, &M, 0, 0);
    blasfeo_dgemm_nt(n, n, nf, 1.0, &B, 0, 0, &A, 0, 0, 0.0, &N, 0, 0, &N, 0, 0);
    int shown = 0, cnt = 0;
    for (int i = 0; i < n; ++i) for (int j = 0; j <= i; ++j)
    {
        double a = BLASFEO_DMATEL(&N, i, j), b = BLASFEO_DMATEL(&M, j, i);
        if (std::memcmp(&a, &b, 8)) { ++cnt; if (shown++ < 12) std::printf("(%d,%d) ", i, j); }
    }
    std::printf("\nraw products: %d lower-triangle mismatches\n", cnt);
    // solver: original (S + M) + N with beta = 1 vs new S + M + M^T (gead, getr, gead)
    blasfeo_dgemm_nt(n + 1, n, nf, 1.0, &A, 0, 0, &B, 0, 0, 1.0, &S1, 0, 0, &S1, 0, 0);
    blasfeo_dgemm_nt(n, n, nf, 1.0, &B, 0, 0, &A, 0, 0, 1.0, &S1, 0, 0, &S1, 0, 0);
    blasfeo_dgead(n + 1, n, 1.0, &M, 0, 0, &S2, 0, 0);
    blasfeo_dgetr(n, n, &M, 0, 0, &T, 0, 0);
    blasfeo_dgead(n, n, 1.0, &T, 0, 0, &S2, 0, 0);
    cnt = 0;
    for (int i = 0; i <= n; ++i) for (int j = 0; j < n && j <= i; ++j)
    { double a = BLASFEO_DMATEL(&S1, i, j), b = BLASFEO_DMATEL(&S2, i, j); if (std::memcmp(&a, &b, 8)) ++cnt; }
    std::printf("solver accumulation: %d mismatches in the lower triangle and the last row\n", cnt);
}
