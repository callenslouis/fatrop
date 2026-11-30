// Bit-for-bit test of fatrop_dtrsm_rlnn (src/linear_algebra/trsm_rlnn.cpp) against blasfeo_dtrsm_rlnn: random sizes,
// offsets, alpha, B aliased with D, and the cached inverse diagonal of A (fresh, reused, stale).
#include "fatrop/linear_algebra/blasfeo_wrapper.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace fatrop { void fatrop_dtrsm_rlnn(int, int, double, MAT *, int, int, MAT *, int, int, MAT *, int, int); }
int main()
{
    std::mt19937_64 g(9);
    std::uniform_real_distribution<double> U(-1., 1.);
    long cases = 0, bad = 0;
    for (int t = 0; t < 20000; ++t)
    {
        const int m = g() % 40, n = g() % 32, ai = (t % 3 == 0) ? 0 : g() % 6, aj = (t % 3 == 0) ? 0 : g() % 6;
        const int bi = g() % 6, bj = g() % 6, di = g() % 6, dj = g() % 6;
        const bool alias = (t % 4 == 1);
        const double alpha = (t % 5 == 0) ? 0.7 : ((t % 2) ? -1.0 : 1.0);
        const int scen = t % 3; // 0 fresh cache, 1 reuse cache (second call), 2 stale cache (A changed, use_dA kept)
        blasfeo_dmat A[2], B[2], D[2];
        for (int v = 0; v < 2; ++v)
        {
            blasfeo_allocate_dmat(ai + n + 1, aj + n + 1, &A[v]);
            blasfeo_allocate_dmat(bi + m + 1, bj + n + 1, &B[v]);
            blasfeo_allocate_dmat(di + m + 1, dj + n + 1, &D[v]);
        }
        std::vector<double> va((ai + n + 1) * (aj + n + 1)), vb((bi + m + 1) * (bj + n + 1)), vd((di + m + 1) * (dj + n + 1));
        for (size_t i = 0; i < va.size(); ++i) va[i] = U(g);
        for (int i = 0; i < n; ++i) va[(ai + i) + (aj + i) * (ai + n + 1)] = 1.5 + U(g) * 0.4;
        for (auto &v : vb) v = U(g);
        for (auto &v : vd) v = U(g);
        for (int v = 0; v < 2; ++v)
        {
            blasfeo_pack_dmat(ai + n + 1, aj + n + 1, va.data(), ai + n + 1, &A[v], 0, 0);
            blasfeo_pack_dmat(bi + m + 1, bj + n + 1, vb.data(), bi + m + 1, &B[v], 0, 0);
            blasfeo_pack_dmat(di + m + 1, dj + n + 1, vd.data(), di + m + 1, &D[v], 0, 0);
            A[v].use_dA = 0;
        }
        auto run = [&](int v) {
            blasfeo_dmat *dst = alias ? &B[v] : &D[v];
            const int ddi = alias ? bi : di, ddj = alias ? bj : dj;
            if (v == 0) blasfeo_dtrsm_rlnn(m, n, alpha, &A[v], ai, aj, &B[v], bi, bj, dst, ddi, ddj);
            else fatrop::fatrop_dtrsm_rlnn(m, n, alpha, &A[v], ai, aj, &B[v], bi, bj, dst, ddi, ddj);
        };
        for (int v = 0; v < 2; ++v)
        {
            if (scen >= 1) run(v);                                            // first call fills the cache
            if (scen == 2 && n > 0) BLASFEO_DMATEL(&A[v], ai, aj) += 0.25;     // stale cache
            run(v);
        }
        bool same = A[0].use_dA == A[1].use_dA && D[0].use_dA == D[1].use_dA && B[0].use_dA == B[1].use_dA;
        auto eq = [&](blasfeo_dmat &X, blasfeo_dmat &Y) {
            for (int i = 0; i < X.m; ++i) for (int j = 0; j < X.n; ++j)
            { double p = BLASFEO_DMATEL(&X, i, j), q = BLASFEO_DMATEL(&Y, i, j); if (std::memcmp(&p, &q, 8)) return false; }
            return true;
        };
        same = same && eq(B[0], B[1]) && eq(D[0], D[1]);
        for (int i = 0; i < n && same; ++i) same = (std::memcmp(&A[0].dA[i], &A[1].dA[i], 8) == 0) || A[0].use_dA == 0;
        ++cases; bad += !same;
        for (int v = 0; v < 2; ++v) { blasfeo_free_dmat(&A[v]); blasfeo_free_dmat(&B[v]); blasfeo_free_dmat(&D[v]); }
    }
    std::printf("fatrop_dtrsm_rlnn vs blasfeo_dtrsm_rlnn: %ld cases, %ld differ (D, B, cached inverse diagonal, use_dA flags)\n", cases, bad);
    return bad != 0;
}
