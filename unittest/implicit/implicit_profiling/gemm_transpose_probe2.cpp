// Probe 5: lower-triangle mismatches of B A^T vs (A B^T)^T (blasfeo_dgemm_nt) as a function of n and nf.
#include <blasfeo.h>
#include <cstdio>
#include <cstring>
#include <random>
int main()
{
    std::mt19937_64 g(4);
    std::uniform_real_distribution<double> R(-1., 1.);
    int bad_n[100] = {}, cnt_n[100] = {}, bad_f[100] = {}, cnt_f[100] = {};
    for (int n = 1; n <= 80; ++n)
        for (int nf = 1; nf <= 64; nf += 3)
        {
            blasfeo_dmat A, B, M, N;
            blasfeo_allocate_dmat(n + 1, nf, &A); blasfeo_allocate_dmat(n, nf, &B);
            blasfeo_allocate_dmat(n + 1, n, &M); blasfeo_allocate_dmat(n, n, &N);
            for (int i = 0; i <= n; ++i) for (int l = 0; l < nf; ++l) BLASFEO_DMATEL(&A, i, l) = R(g);
            for (int i = 0; i < n; ++i) for (int l = 0; l < nf; ++l) BLASFEO_DMATEL(&B, i, l) = R(g);
            blasfeo_dgemm_nt(n + 1, n, nf, 1.0, &A, 0, 0, &B, 0, 0, 0.0, &M, 0, 0, &M, 0, 0);
            blasfeo_dgemm_nt(n, n, nf, 1.0, &B, 0, 0, &A, 0, 0, 0.0, &N, 0, 0, &N, 0, 0);
            bool bad = false;
            for (int i = 0; i < n; ++i) for (int j = 0; j <= i; ++j)
            { double a = BLASFEO_DMATEL(&N, i, j), b = BLASFEO_DMATEL(&M, j, i); if (std::memcmp(&a, &b, 8)) bad = true; }
            bad_n[n] += bad; cnt_n[n]++; bad_f[nf] += bad; cnt_f[nf]++;
            blasfeo_free_dmat(&A); blasfeo_free_dmat(&B); blasfeo_free_dmat(&M); blasfeo_free_dmat(&N);
        }
    std::printf("n with mismatches (n:bad/total): ");
    for (int n = 1; n <= 80; ++n) if (bad_n[n]) std::printf("%d:%d/%d ", n, bad_n[n], cnt_n[n]);
    std::printf("\nnf with mismatches: ");
    for (int f = 1; f <= 64; ++f) if (bad_f[f]) std::printf("%d:%d/%d ", f, bad_f[f], cnt_f[f]);
    std::printf("\n");
}
