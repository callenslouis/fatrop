// Profiling driver for AugSystemSolver<ImplicitOcpType> (the implicit recursion).
//
// Builds one implicit OCP with constant stage dimensions, J = [D 0; Phi -I] (D nv x nz, optionally of reduced rank),
// random data as in general_implicit_benchmark_standalone.cpp, and runs the factorizing solve (D_x, D_s) repeatedly.
// Records per repetition the total time and the solver's own section timers (the fine-grained ones are only
// updated when the library is built with -DPROFILE), and writes the solution of the last repetition (full precision)
// for comparisons between builds.
//
// usage: implicit_profile <out_prefix> <reps> <name> <K> <nx> <nu> <nz> <nv> <ng> <ng_ineq> [rankD=-1] [warmup=3] [phi=0]
//   phi scales Phi (ne x nz, random), the default phi = 0 gives Phi = 0, which the baseline library also accepts
//   writes <out_prefix>_times.csv (one row per repetition) and <out_prefix>_solution.txt; refuses to overwrite.
#include "../../random_matrix.hpp"
#include "fatrop/linear_algebra/linear_algebra.hpp"
#include "fatrop/ocp/aug_system_solver.hpp"
#include "fatrop/ocp/dims.hpp"
#include "fatrop/ocp/hessian.hpp"
#include "fatrop/ocp/jacobian.hpp"
#include "fatrop/ocp/problem_info.hpp"
#include "fatrop/ocp/type.hpp"
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace fatrop;
using Clock = std::chrono::steady_clock;

int main(int argc, char **argv)
{
    if (argc < 11)
    {
        std::cerr << "usage: implicit_profile <out_prefix> <reps> <name> <K> <nx> <nu> <nz> <nv> <ng> <ng_ineq> [rankD] [warmup] [phi]\n";
        return 1;
    }
    const std::string prefix = argv[1];
    const int reps = std::atoi(argv[2]);
    const std::string name = argv[3];
    const int K = std::atoi(argv[4]), NX = std::atoi(argv[5]), NU = std::atoi(argv[6]), NZ = std::atoi(argv[7]),
              NV = std::atoi(argv[8]), NG = std::atoi(argv[9]), NGI = std::atoi(argv[10]);
    const int rankD = (argc > 11) ? std::atoi(argv[11]) : -1;
    const int warmup = (argc > 12) ? std::atoi(argv[12]) : 3;
    const double phi = (argc > 13) ? std::atof(argv[13]) : 0.0;
    const std::string f_times = prefix + "_times.csv", f_sol = prefix + "_solution.txt";
    for (const auto &fn : {f_times, f_sol})
        if (std::filesystem::exists(fn)) { std::cerr << "refusing to overwrite " << fn << "\n"; return 2; }

    // dimensions: all stages the same; the last stage has no dynamics
    const int NE = NX - NZ, NDYN = NV + NE;
    std::vector<Index> nu(K, NU), nx(K, NX), ng(K, NG), ngi(K, NGI), ndyn(K - 1, NDYN);
    ProblemDims dims{K, nu, nx, ng, ngi, ndyn};
    ProblemInfo info(dims);
    Jacobian<ImplicitOcpType> jac(dims);
    Hessian<ImplicitOcpType> hess(dims);
    AugSystemSolver<ImplicitOcpType> solver(info);
    solver.set_nb_of_implicit_states(std::vector<Index>(K - 1, NZ));

    for (Index k = 0; k < K; ++k)
    {
        if (k < K - 1)
        {
            jac.BAbt[k].block(NU + NX, NDYN, 0, 0) = test::random_matrix(NU + NX, NDYN);
            // Jt = J^T (nx_next x n_dyn): D^T in the first nz rows of the first nv columns, Phi^T and -I in the
            // columns of the explicit states
            jac.Jt[k].block(NX, NDYN, 0, 0) = test::empty_matrix(NX, NDYN);
            jac.Jt[k].block(NZ, NV, 0, 0) = test::random_matrix(NZ, NV);
            if (rankD >= 0)
            {
                // D^T (rows 0..nz-1 of the first nv columns) of rank rankD
                MatRealAllocated a = test::random_matrix(NZ, rankD), b = test::random_matrix(rankD, NV);
                for (Index i = 0; i < NZ; ++i)
                    for (Index j = 0; j < NV; ++j)
                    {
                        double s = 0.;
                        for (Index l = 0; l < rankD; ++l) s += a(i, l) * b(l, j);
                        jac.Jt[k](i, j) = s;
                    }
            }
            if (NE > 0)
            {
                MatRealAllocated phit = test::random_matrix(NZ, NE);
                for (Index i = 0; i < NZ; ++i)
                    for (Index j = 0; j < NE; ++j) phit(i, j) *= phi;
                jac.Jt[k].block(NZ, NE, 0, NV) = phit;
                jac.Jt[k].block(NE, NE, NZ, NV) = test::identity_matrix(NE, -1);
            }
            hess.FuFx[k].block(NU + NX, NX, 0, 0) = test::random_matrix(NU + NX, NX);
            if (NE > 0) hess.FuFx[k].block(NU + NX, NE, 0, NZ) = test::empty_matrix(NU + NX, NE);
        }
        jac.Gg_eqt[k].block(NU + NX, NG, 0, 0) = test::random_matrix(NU + NX, NG);
        jac.Gg_ineqt[k].block(NU + NX, NGI, 0, 0) = test::random_matrix(NU + NX, NGI);
        hess.RSQrqt[k].block(NU + NX, NU + NX, 0, 0) = test::random_spd_matrix(NU + NX);
    }
    VecRealAllocated x(info.number_of_primal_variables), mult(info.number_of_eq_constraints),
        f(info.number_of_primal_variables), g(info.number_of_eq_constraints), D_x(info.number_of_primal_variables),
        D_s(info.number_of_slack_variables);
    for (Index i = 0; i < info.number_of_primal_variables; ++i) { f(i) = 10 + 1.0 * i; D_x(i) = 1.0 * (i + 0.1); }
    for (Index i = 0; i < info.number_of_eq_constraints; ++i) g(i) = 1.0 * i;
    for (Index i = 0; i < info.number_of_slack_variables; ++i) D_s(i) = 1.0;
    const bool use_deq = std::getenv("USE_DEQ") && std::string(std::getenv("USE_DEQ")) == "1";
    VecRealAllocated D_eq(info.number_of_eq_constraints);
    for (Index i = 0; i < info.number_of_eq_constraints; ++i) D_eq(i) = 1e-6 * (1.0 + 0.01 * i);

    std::ofstream ft(f_times);
    ft << "name,K,nx,nu,nz,nv,ng,ng_ineq,rankD,rep,ret,t_total,pre,solve,post,"
          "pre_jac,pre_hess,pre_reg,pre_decomp,pre_info,pre_rhs,dec_copies,dec_decomp,dec_scale1,dec_scale2,dec_perm,dec_store,"
          "rec_backward,rec_initial,rec_forward,rec_lu,rec_RSQcopy,rec_FuFx,rec_GuGx,rec_GuGx_hat,rec_ukb,rec_lambda,rec_FuFx_fwd,"
          "post_rearrange,post_scale,post_reset_jac,post_reset_hess,post_reg"
#ifdef PROFILE_STRUCTURED
          ",st_BAbt,st_pathc,st_PrBAbt,st_save,st_RSQ,st_FuFx_k,st_BAbt_FuFx_kp1,st_Gg_kp1,st_to_controls,st_width"
#endif
          "\n";
    auto ns = [](std::chrono::nanoseconds d) { return (long long)d.count(); };
    for (int rep = -warmup; rep < reps; ++rep)
    {
        // accumulating timers: take differences
        auto &S = solver;
        const long long a0[] = {ns(S.duration_decomp_copies), ns(S.duration_decomp_decomp), ns(S.duration_decomp_scale1),
                                ns(S.duration_decomp_scale2), ns(S.duration_decomp_permutation), ns(S.duration_decomp_store),
                                ns(S.duration_preprocess_decomposition), ns(S.duration_preprocess_info),
                                ns(S.ModifiedAugSystemSolver::duration_backward_recursion),
                                ns(S.ModifiedAugSystemSolver::duration_initial_stage),
                                ns(S.ModifiedAugSystemSolver::duration_forward_recursion),
                                ns(S.ModifiedAugSystemSolver::duration_lu_factorization), ns(S.duration_RSQrqt_copy),
                                ns(S.duration_FuFx_addition), ns(S.duration_GuGx_addition), ns(S.duration_GuGx_hat_addition),
                                ns(S.duration_ukb_tilde_addition), ns(S.duration_lambdatilde_addition),
                                ns(S.duration_FuFx_addition_forward), ns(S.duration_post_rearrange_solution),
                                ns(S.duration_post_scale_solution), ns(S.duration_post_reset_jacobian_pre),
                                ns(S.duration_post_reset_hessian_pre), ns(S.duration_post_regularization)};
#ifdef PROFILE_STRUCTURED
        long long st0[10];
        for (int i = 0; i < 10; ++i) st0[i] = ns(S.duration_structured[i]);
#endif
        auto t0 = Clock::now();
        // USE_DEQ=1: the solve overload with equality-constraint regularization D_eq
        const Index ret = use_deq ? solver.solve(info, jac, hess, D_x, D_eq, D_s, f, g, x, mult)
                                  : solver.solve(info, jac, hess, D_x, D_s, f, g, x, mult);
        const long long tt = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
        const long long a1[] = {ns(S.duration_decomp_copies), ns(S.duration_decomp_decomp), ns(S.duration_decomp_scale1),
                                ns(S.duration_decomp_scale2), ns(S.duration_decomp_permutation), ns(S.duration_decomp_store),
                                ns(S.duration_preprocess_decomposition), ns(S.duration_preprocess_info),
                                ns(S.ModifiedAugSystemSolver::duration_backward_recursion),
                                ns(S.ModifiedAugSystemSolver::duration_initial_stage),
                                ns(S.ModifiedAugSystemSolver::duration_forward_recursion),
                                ns(S.ModifiedAugSystemSolver::duration_lu_factorization), ns(S.duration_RSQrqt_copy),
                                ns(S.duration_FuFx_addition), ns(S.duration_GuGx_addition), ns(S.duration_GuGx_hat_addition),
                                ns(S.duration_ukb_tilde_addition), ns(S.duration_lambdatilde_addition),
                                ns(S.duration_FuFx_addition_forward), ns(S.duration_post_rearrange_solution),
                                ns(S.duration_post_scale_solution), ns(S.duration_post_reset_jacobian_pre),
                                ns(S.duration_post_reset_hessian_pre), ns(S.duration_post_regularization)};
        if (rep < 0) continue;
        long long d[24];
        for (int i = 0; i < 24; ++i) d[i] = a1[i] - a0[i];
        ft << name << "," << K << "," << NX << "," << NU << "," << NZ << "," << NV << "," << NG << "," << NGI << ","
           << rankD << "," << rep << "," << ret << "," << tt << "," << ns(S.duration_preprocess) << ","
           << ns(S.duration_solve) << "," << ns(S.duration_postprocess) << "," << ns(S.duration_preprocess_jac) << ","
           << ns(S.duration_preprocess_hess) << "," << ns(S.duration_preprocess_regularization) << "," << d[6] << ","
           << d[7] << "," << ns(S.duration_preprocess_modify_rhs);
        for (int i = 0; i < 6; ++i) ft << "," << d[i];
        for (int i = 8; i < 19; ++i) ft << "," << d[i];
        for (int i = 19; i < 24; ++i) ft << "," << d[i];
#ifdef PROFILE_STRUCTURED
        for (int i = 0; i < 10; ++i) ft << "," << (ns(S.duration_structured[i]) - st0[i]);
#endif
        ft << "\n";
    }
    std::ofstream fs(f_sol);
    fs << std::setprecision(17);
    for (Index i = 0; i < x.m(); ++i) fs << x(i) << (i + 1 < x.m() ? " " : "\n");
    for (Index i = 0; i < mult.m(); ++i) fs << mult(i) << (i + 1 < mult.m() ? " " : "\n");
    return 0;
}
