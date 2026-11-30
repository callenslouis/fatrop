// Probe 3: does blasfeo_dgemm_nt give the same result for a row when the rows of A/C/D are permuted (here: a block of
// rows rotated, as PermuteUpdateStateCols does before its column update)?
#include <blasfeo.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
int main()
{
    std::mt19937_64 g(3);
    std::uniform_real_distribution<double> R(-1., 1.);
    long diff = 0, total = 0, cases_with_diff = 0, cases = 0;
    for (int t = 0; t < 3000; ++t)
    {
        const int h = 1 + g() % 60, k = 1 + g() % 20, d = 1 + g() % 12;
        const int N = g() % (h), nz = 1 + g() % std::max(1, h - N), r = g() % (nz + 1);
        blasfeo_dmat A1, U, C1, A2, C2;
        blasfeo_allocate_dmat(h, k, &A1); blasfeo_allocate_dmat(h, k, &A2);
        blasfeo_allocate_dmat(d, k, &U);
        blasfeo_allocate_dmat(h, d, &C1); blasfeo_allocate_dmat(h, d, &C2);
        std::vector<int> pos(h); // row i of the original goes to row pos[i] of the rotated version
        for (int i = 0; i < h; ++i) pos[i] = i;
        if (N + nz <= h)
            for (int i = 0; i < nz; ++i) pos[N + i] = (i < r) ? N + (nz - r) + i : N + (i - r);
        for (int i = 0; i < d; ++i) for (int l = 0; l < k; ++l) BLASFEO_DMATEL(&U, i, l) = R(g);
        for (int i = 0; i < h; ++i)
        {
            for (int l = 0; l < k; ++l) { double v = R(g); BLASFEO_DMATEL(&A1, i, l) = v; BLASFEO_DMATEL(&A2, pos[i], l) = v; }
            for (int j = 0; j < d; ++j) { double v = R(g); BLASFEO_DMATEL(&C1, i, j) = v; BLASFEO_DMATEL(&C2, pos[i], j) = v; }
        }
        blasfeo_dgemm_nt(h, d, k, 1.0, &A1, 0, 0, &U, 0, 0, 1.0, &C1, 0, 0, &C1, 0, 0);
        blasfeo_dgemm_nt(h, d, k, 1.0, &A2, 0, 0, &U, 0, 0, 1.0, &C2, 0, 0, &C2, 0, 0);
        long dc = 0;
        for (int i = 0; i < h; ++i) for (int j = 0; j < d; ++j)
        {
            double a = BLASFEO_DMATEL(&C1, i, j), b = BLASFEO_DMATEL(&C2, pos[i], j);
            ++total; if (std::memcmp(&a, &b, 8)) { ++diff; ++dc; }
        }
        ++cases; cases_with_diff += (dc > 0);
        blasfeo_free_dmat(&A1); blasfeo_free_dmat(&A2); blasfeo_free_dmat(&U); blasfeo_free_dmat(&C1); blasfeo_free_dmat(&C2);
    }
    std::printf("gemm_nt with rotated rows: %ld of %ld entries differ (%ld of %ld cases)\n", diff, total, cases_with_diff, cases);
    return 0;
}
