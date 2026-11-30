// Does the original blocked LU of the accelerated solver depend on the previous call through Pl_rank? Pl_rank[k] is
// written only at positions [rho1, rho1 + m - ng_true) and never reset (the reset in solve() is commented out).
// Solver S1: stage data A (G_u rank deficient, rho1 = 3 < ng_true = 6), then data B (full rank). Solver S2 (fresh): B.
// If S1 and S2 differ on B, the factorization depends on stale state. Also checks the factorization of B by solving
// with it is not attempted here; only the state is compared. Uses the library member (original code path).
#include "fatrop/linear_algebra/linear_algebra.hpp"
#include "fatrop/ocp/aug_system_solver.hpp"
#include "fatrop/ocp/problem_info.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace fatrop { extern bool ci_lu_use_cpopt; extern bool ci_blocked_opt; }
using namespace fatrop;
int main()
{
    ci_lu_use_cpopt = false; ci_blocked_opt = false; // original kernel and original blocked LU
    const Index nu_true = 10, nz = 5, ng_true = 6, nv = 5, nx = 6, nu = nu_true + nz, ng = ng_true + nv;
    ProblemDims dims(2, std::vector<Index>{nu, nu}, std::vector<Index>{nx, nx}, std::vector<Index>{ng, 0}, std::vector<Index>{0, 0});
    ProblemInfo info(dims);
    AugSystemSolver<AcceleratedOcpType> S1(info), S2(info);
    for (auto *S : {&S1, &S2}) { S->set_nb_of_zk_vars(nz); S->set_nb_of_dynamics_constraints(nv); S->gamma[0] = ng; }
    std::mt19937_64 g(1);
    std::uniform_real_distribution<double> U(-1., 1.);
    const Index n = nu + nx + 1, m = ng;
    auto fill = [&](MatRealAllocated &M, bool deficient) {
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < m; ++j) M(i, j) = (i >= nu_true && i < nu && j < ng_true) ? 0. : U(g);
        if (deficient) // path-constraint columns 3..5 = combinations of 0..2 (in the u rows and everywhere else)
            for (Index j = 3; j < ng_true; ++j)
                for (Index i = 0; i < n; ++i) M(i, j) = 0.5 * M(i, j - 3) - 0.25 * M(i, (j - 2) % 3);
    };
    MatRealAllocated A(n, m), B(n, m);
    fill(A, true); fill(B, false);
    gecp(n, m, A, 0, 0, S1.Ggt_stripe[0], 0, 0);
    S1.fatrop_lu_fact_blocked_transposed(dims, 0, &S1.Ggt_stripe[0].mat(), true);
    std::printf("S1 on A: rho1 = %d (ng_true = %d), rho = %d\n", (int)S1.rho1[0], (int)ng_true, (int)S1.rho[0]);
    gecp(n, m, B, 0, 0, S1.Ggt_stripe[0], 0, 0);
    gecp(n, m, B, 0, 0, S2.Ggt_stripe[0], 0, 0);
    S1.fatrop_lu_fact_blocked_transposed(dims, 0, &S1.Ggt_stripe[0].mat(), true);
    S2.fatrop_lu_fact_blocked_transposed(dims, 0, &S2.Ggt_stripe[0].mat(), true);
    std::printf("on B: S1 rho1 = %d rho = %d | S2 rho1 = %d rho = %d\n", (int)S1.rho1[0], (int)S1.rho[0], (int)S2.rho1[0], (int)S2.rho[0]);
    std::printf("Pl_rank S1: "); for (Index i = 0; i < m; ++i) std::printf("%d ", S1.Pl_rank[0][i]); std::printf("\n");
    std::printf("Pl_rank S2: "); for (Index i = 0; i < m; ++i) std::printf("%d ", S2.Pl_rank[0][i]); std::printf("\n");
    double md = 0.;
    for (Index i = 0; i < n; ++i) for (Index j = 0; j < m; ++j) md = std::max(md, std::abs(S1.Ggt_stripe[0](i, j) - S2.Ggt_stripe[0](i, j)));
    std::printf("max |S1 - S2| over the factorized stripe: %.3e -> %s\n", md, md == 0. ? "no dependence on the previous call" : "RESULT DEPENDS ON THE PREVIOUS CALL");
    return 0;
}
