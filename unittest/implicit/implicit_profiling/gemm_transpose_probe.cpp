// Probe 4: is (A B^T)^T == B A^T bit for bit with blasfeo_dgemm_nt? A: (n+1) x nf (BAbt), B: n x nf (FuFx).
// M = A B^T ((n+1) x n), N = B A^T (n x n): compare N(i, j) with M(j, i) for i, j < n.
#include <blasfeo.h>
#include <cstdio>
#include <cstring>
#include <random>
int main()
{
    std::mt19937_64 g(4);
    std::uniform_real_distribution<double> R(-1., 1.);
    long diff = 0, total = 0, cd = 0, dlow = 0, cdlow = 0;
    for (int t = 0; t < 3000; ++t)
    {
        const int n = 1 + g() % 90, nf = 1 + g() % 70;
        blasfeo_dmat A, B, M, N;
        blasfeo_allocate_dmat(n + 1, nf, &A); blasfeo_allocate_dmat(n, nf, &B);
        blasfeo_allocate_dmat(n + 1, n, &M); blasfeo_allocate_dmat(n, n, &N);
        for (int i = 0; i <= n; ++i) for (int l = 0; l < nf; ++l) BLASFEO_DMATEL(&A, i, l) = R(g);
        for (int i = 0; i < n; ++i) for (int l = 0; l < nf; ++l) BLASFEO_DMATEL(&B, i, l) = R(g);
        blasfeo_dgemm_nt(n + 1, n, nf, 1.0, &A, 0, 0, &B, 0, 0, 0.0, &M, 0, 0, &M, 0, 0);
        blasfeo_dgemm_nt(n, n, nf, 1.0, &B, 0, 0, &A, 0, 0, 0.0, &N, 0, 0, &N, 0, 0);
        long c = 0, cl = 0;
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j)
        { double a = BLASFEO_DMATEL(&N, i, j), b = BLASFEO_DMATEL(&M, j, i); ++total;
          if (std::memcmp(&a, &b, 8)) { ++diff; ++c; if (i >= j) { ++dlow; ++cl; } } }
        cd += (c > 0); cdlow += (cl > 0);
        blasfeo_free_dmat(&A); blasfeo_free_dmat(&B); blasfeo_free_dmat(&M); blasfeo_free_dmat(&N);
    }
    std::printf("B A^T vs (A B^T)^T: %ld of %ld entries differ (%ld of 3000 cases); in the lower triangle i >= j: %ld entries (%ld cases)\n", diff, total, cd, dlow, cdlow);
    return 0;
}
