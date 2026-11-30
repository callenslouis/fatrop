// Probe: are BLASFEO dgemm_nn / dgemm_nt results independent of the row offsets of the operands?
// D[oc + i, j] = C[oc + i, j] + sum_l U[i, l] * X[ob + l, j]   (nn: rows y2 += U1U2t * rows y1)
// D[i, cj + j] = C[i, cj + j] + sum_l X[i, bj + l] * U[j, l]   (nt: cols y2 += cols y1 * U1U2t^T)
#include <blasfeo.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
int main()
{
    std::mt19937_64 g(1);
    std::uniform_real_distribution<double> R(-1., 1.);
    int diff_nn = 0, diff_nt = 0, tests = 0;
    for (int t = 0; t < 200; ++t)
    {
        const int m = 1 + g() % 20, k = 1 + g() % 40, n = 1 + g() % 70;
        blasfeo_dmat U, X, Y, Z;
        blasfeo_allocate_dmat(m, k, &U);
        blasfeo_allocate_dmat(k + m + 16, n + 1, &X);
        blasfeo_allocate_dmat(k + m + 16, n + 1, &Y);
        blasfeo_allocate_dmat(m, k + m + 16, &Z);
        for (int i = 0; i < m; ++i) for (int j = 0; j < k; ++j) BLASFEO_DMATEL(&U, i, j) = R(g);
        double ref_nn[64][80], ref_nt[80][64];
        std::vector<double> xb(k * n), cb(m * n);
        for (auto &v : xb) v = R(g);
        for (auto &v : cb) v = R(g);
        for (int ob = 0; ob < 8; ++ob)
            for (int oc = 0; oc < 8; ++oc)
            {
                // nn: X rows [ob, ob+k) = xb, C rows [oc, oc+m) of Y = cb
                for (int l = 0; l < k; ++l) for (int j = 0; j < n; ++j) BLASFEO_DMATEL(&X, ob + l, j) = xb[l + j * k];
                for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) BLASFEO_DMATEL(&Y, oc + i, j) = cb[i + j * m];
                blasfeo_dgemm_nn(m, n, k, 1.0, &U, 0, 0, &X, ob, 0, 1.0, &Y, oc, 0, &Y, oc, 0);
                for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j)
                {
                    const double v = BLASFEO_DMATEL(&Y, oc + i, j);
                    if (ob == 0 && oc == 0) ref_nn[i][j] = v;
                    else if (std::memcmp(&v, &ref_nn[i][j], 8)) diff_nn++;
                }
                // nt with column offsets: Z (rows i = n here reused as m rows) : D[:, oc+j] = C + X_cols[ob + l] U[j, l]
                // use Y^T-like layout: rows = n entries, columns offsets ob/oc
                blasfeo_dmat A2, D2;
                blasfeo_allocate_dmat(n, k + 8, &A2);
                blasfeo_allocate_dmat(n, m + 8, &D2);
                for (int i = 0; i < n; ++i) for (int l = 0; l < k; ++l) BLASFEO_DMATEL(&A2, i, ob + l < k + 8 ? ob + l : 0) = xb[l + i * k];
                for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) BLASFEO_DMATEL(&D2, i, oc + j < m + 8 ? oc + j : 0) = cb[j + i * m];
                if (ob + k <= k + 8 && oc + m <= m + 8)
                {
                    blasfeo_dgemm_nt(n, m, k, 1.0, &A2, 0, ob, &U, 0, 0, 1.0, &D2, 0, oc, &D2, 0, oc);
                    for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j)
                    {
                        const double v = BLASFEO_DMATEL(&D2, i, oc + j);
                        if (ob == 0 && oc == 0) ref_nt[i][j] = v;
                        else if (std::memcmp(&v, &ref_nt[i][j], 8)) diff_nt++;
                    }
                }
                blasfeo_free_dmat(&A2); blasfeo_free_dmat(&D2);
                ++tests;
            }
        blasfeo_free_dmat(&U); blasfeo_free_dmat(&X); blasfeo_free_dmat(&Y); blasfeo_free_dmat(&Z);
    }
    std::printf("offset combinations tested: %d; differing entries vs offset (0,0): gemm_nn (row offsets) %d, gemm_nt (column offsets) %d\n",
                tests, diff_nn, diff_nt);
    return 0;
}
