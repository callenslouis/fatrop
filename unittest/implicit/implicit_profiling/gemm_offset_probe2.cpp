// Probe 2: does blasfeo_dgemm_nn depend only on the row offsets modulo 4 (panel size) and not on the matrix?
// Compares every (ob, oc) in [0, 16)^2 (B rows at ob, C/D rows at oc, in two different matrices or the same one)
// with the reference (ob % 4, oc % 4) computed in the same matrix.
#include <blasfeo.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
int main()
{
    std::mt19937_64 g(2);
    std::uniform_real_distribution<double> R(-1., 1.);
    long diff_same = 0, diff_sep = 0, n_cmp = 0;
    for (int t = 0; t < 100; ++t)
    {
        const int m = 1 + g() % 20, k = 1 + g() % 40, n = 1 + g() % 70;
        blasfeo_dmat U, X, Y;
        blasfeo_allocate_dmat(m, k, &U);
        blasfeo_allocate_dmat(k + m + 40, n, &X);
        blasfeo_allocate_dmat(k + m + 40, n, &Y);
        for (int i = 0; i < m; ++i) for (int j = 0; j < k; ++j) BLASFEO_DMATEL(&U, i, j) = R(g);
        std::vector<double> xb(k * n), cb(m * n);
        for (auto &v : xb) v = R(g);
        for (auto &v : cb) v = R(g);
        std::vector<double> ref[4][4];
        for (int pass = 0; pass < 2; ++pass)
            for (int ob = 0; ob < 16; ++ob)
                for (int oc = 0; oc < 16; ++oc)
                {
                    // same matrix: B rows [ob, ob+k), C rows [k+16+oc, ...) (non overlapping); separate: C in Y
                    const bool sep = (pass == 1);
                    blasfeo_dmat *Cm = sep ? &Y : &X;
                    const int cbase = sep ? oc : k + 16 + oc;
                    for (int l = 0; l < k; ++l) for (int j = 0; j < n; ++j) BLASFEO_DMATEL(&X, ob + l, j) = xb[l + j * k];
                    for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) BLASFEO_DMATEL(Cm, cbase + i, j) = cb[i + j * m];
                    blasfeo_dgemm_nn(m, n, k, 1.0, &U, 0, 0, &X, ob, 0, 1.0, Cm, cbase, 0, Cm, cbase, 0);
                    std::vector<double> res(m * n);
                    for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) res[i + j * m] = BLASFEO_DMATEL(Cm, cbase + i, j);
                    auto &r = ref[ob % 4][cbase % 4];
                    if (r.empty()) { r = res; continue; }
                    ++n_cmp;
                    for (size_t q = 0; q < res.size(); ++q)
                        if (std::memcmp(&res[q], &r[q], 8)) (sep ? diff_sep : diff_same)++;
                }
        blasfeo_free_dmat(&U); blasfeo_free_dmat(&X); blasfeo_free_dmat(&Y);
    }
    std::printf("comparisons %ld: entries differing from the result with the same offsets mod 4: same matrix %ld, "
                "B and C in different matrices %ld\n", n_cmp, diff_same, diff_sep);
    return 0;
}
