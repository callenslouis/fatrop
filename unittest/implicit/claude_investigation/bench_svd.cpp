// CLAUDE INVESTIGATION COPY of unittest/implicit/general_implicit_benchmark_standalone.cpp
// Changes w.r.t. the original (BenchmarkManager is otherwise verbatim):
//  * uses random_matrix_ci.hpp (same generator, but reseedable per problem)
//  * optional SVD-based sampling of the dense implicit block D (nv x nz) of J = [D C; 0 -I]
//  * new main(): paired problems (same seed for every sampler), dense reference solution, no retries
#include "random_matrix_ci.hpp"
#include <Eigen/Dense>
#include <iomanip>
#include <map>
#include <sstream>
#include "fatrop/context/context.hpp"
#include "fatrop/linear_algebra/linear_algebra.hpp"
#include "fatrop/ocp/aug_system_solver.hpp"
#include "fatrop/ocp/dims.hpp" // inherit
#include "fatrop/ocp/hessian.hpp"
#include "fatrop/ocp/jacobian.hpp"
#include "fatrop/ocp/problem_info.hpp" //inherit
#include "fatrop/ocp/type.hpp"
#include <gtest/gtest.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <random>
#include <fstream>
#include <algorithm>
#include <string>
#include <cstdlib>

static const bool USE_GENERALIZATION = true;

using namespace fatrop;

// Which problems are generated (first command line argument of the benchmark)
//   generalized:             nz and nv are independent: the first nz states of x[k+1] are implicit and
//                            appear in nv implicit dynamics equations, so J is (nv + nx[k+1] - nz) x nx[k+1]
//                            (non-square unless nv = nz)
//   fully_implicit:          all states are implicit (nz = nv = nx)
//   varying_implicit:        the first nz states are implicit, the others have explicit dynamics (nv = nz)
//   generalized_independent: dimensions as in generalized, but every solver gets its own random problem
//                            and the implicit problem has a dense square J (the original benchmark)
// Except in generalized_independent, the implicit problem is generated first and the reformulated and
// accelerated problems are derived from it, so all solvers solve the same problem.
enum class ImplicitMode { generalized, fully_implicit, varying_implicit, generalized_independent };

class BenchmarkManager
{
// protected:
public:
    bool full_rank = true;
    bool constant_dimensions = true;
    bool use_generalization = USE_GENERALIZATION;
    ImplicitMode implicit_mode = ImplicitMode::varying_implicit;
    bool SameProblemForAllSolvers() const { return implicit_mode != ImplicitMode::generalized_independent; }

    int K;
    std::vector<Index> nx;
    std::vector<Index> r;
    std::vector<Index> nu;
    std::vector<Index> ng;
    std::vector<Index> ng_ineq;
    
    std::vector<Index> nv;
    std::vector<Index> nz;

    /// CLAUDE INVESTIGATION: sampler of the implicit block D of J = [D C; 0 -I] ///
    bool svd_sampler = false;      // false: i.i.d. uniform [-1, 1] (original), true: D = U S V^T
    double svd_kappa = 1.0;        // condition number of D for the SVD sampler
    unsigned long problem_seed = 0;
    std::vector<double> condD;     // sigma_max / sigma_min of D for every stage (computed for both samplers)
    std::vector<double> sminD;     // sigma_min of D for every stage

    static Eigen::MatrixXd HaarOrthogonal(int n, std::mt19937_64 &g){
        std::normal_distribution<double> N(0., 1.);
        Eigen::MatrixXd G(n, n);
        for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) G(i, j) = N(g);
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(G);
        Eigen::MatrixXd Q = qr.householderQ();
        Eigen::MatrixXd R = qr.matrixQR();
        for (int j = 0; j < n; ++j) if (R(j, j) < 0) Q.col(j) *= -1.0;   // sign correction -> Haar
        return Q;
    }
    // m x n matrix U S V^T with Haar U, V and min(m, n) singular values log-uniform in [smax / kappa, smax]
    // (extremes pinned, so the condition number is exactly kappa); smax = (sqrt(m) + sqrt(n)) / sqrt(3) is the
    // largest singular value of an m x n matrix with i.i.d. uniform [-1, 1] entries (variance 1/3)
    static Eigen::MatrixXd SampleSvdBlock(int m, int n, double kappa, std::mt19937_64 &g){
        const int p = std::min(m, n);
        if (p == 0) return Eigen::MatrixXd::Zero(m, n);
        Eigen::MatrixXd U = HaarOrthogonal(m, g);
        Eigen::MatrixXd V = HaarOrthogonal(n, g);
        std::uniform_real_distribution<double> U01(0., 1.);
        std::vector<double> t(p);
        for (int i = 0; i < p; ++i) t[i] = U01(g);
        std::sort(t.begin(), t.end());
        t[0] = 0.; if (p > 1) t[p - 1] = 1.;
        const double smax = (std::sqrt(double(m)) + std::sqrt(double(n))) / std::sqrt(3.);
        Eigen::VectorXd s(p);
        for (int i = 0; i < p; ++i) s(i) = smax * std::pow(kappa, -t[i]);
        return U.leftCols(p) * s.asDiagonal() * V.leftCols(p).transpose();
    }

    /// Explicit case ///
    std::optional<ProblemDims> dims_expl;
    std::optional<ProblemInfo> info_expl;
    std::optional<Jacobian<OcpType>> jacobian_expl;
    std::optional<Hessian<OcpType>> hessian_expl;
    std::optional<MatRealAllocated> full_matrix_jacobian_expl;
    std::optional<MatRealAllocated> full_matrix_hessian_expl;
    std::optional<VecRealAllocated> x_expl;
    std::optional<VecRealAllocated> mult_expl;
    std::optional<VecRealAllocated> rhs_x_expl;
    std::optional<VecRealAllocated> rhs_g_expl;
    std::optional<VecRealAllocated> D_x_expl;
    std::optional<VecRealAllocated> D_s_expl;
    std::optional<VecRealAllocated> D_eq_expl;
    std::optional<MatRealAllocated> full_kkt_matrix_expl;
    std::optional<AugSystemSolver<OcpType>> solver_expl;

    /// Reformulated case ///
    std::optional<ProblemDims> dims_reform;
    std::optional<ProblemInfo> info_reform;
    std::optional<Jacobian<OcpType>> jacobian_reform;
    std::optional<Hessian<OcpType>> hessian_reform;
    std::optional<MatRealAllocated> full_matrix_jacobian_reform;
    std::optional<MatRealAllocated> full_matrix_hessian_reform;
    std::optional<VecRealAllocated> x_reform;
    std::optional<VecRealAllocated> mult_reform;
    std::optional<VecRealAllocated> rhs_x_reform;
    std::optional<VecRealAllocated> rhs_g_reform;
    std::optional<VecRealAllocated> D_x_reform;
    std::optional<VecRealAllocated> D_s_reform;
    std::optional<VecRealAllocated> D_eq_reform;
    std::optional<MatRealAllocated> full_kkt_matrix_reform;
    std::optional<AugSystemSolver<OcpType>> solver_reform;

    /// Accelerated case ///
    std::optional<ProblemDims> dims_accel;
    std::optional<ProblemInfo> info_accel;
    std::optional<Jacobian<AcceleratedOcpType>> jacobian_accel;
    std::optional<Hessian<AcceleratedOcpType>> hessian_accel;
    // std::optional<Jacobian<OcpType>> jacobian_accel;
    // std::optional<Hessian<OcpType>> hessian_accel;
    std::optional<MatRealAllocated> full_matrix_jacobian_accel;
    std::optional<MatRealAllocated> full_matrix_hessian_accel;
    std::optional<VecRealAllocated> x_accel;
    std::optional<VecRealAllocated> mult_accel;
    std::optional<VecRealAllocated> rhs_x_accel;
    std::optional<VecRealAllocated> rhs_g_accel;
    std::optional<VecRealAllocated> D_x_accel;
    std::optional<VecRealAllocated> D_s_accel;
    std::optional<VecRealAllocated> D_eq_accel;
    std::optional<MatRealAllocated> full_kkt_matrix_accel;
    std::optional<AugSystemSolver<AcceleratedOcpType>> solver_accel;
    // std::optional<AugSystemSolver<OcpType>> solver_accel;

    /// Implicit case ///
    std::optional<ProblemDims> dims_impl;
    std::optional<ProblemInfo> info_impl;
    std::optional<Jacobian<ImplicitOcpType>> jacobian_impl;
    std::optional<Hessian<ImplicitOcpType>> hessian_impl;
    std::optional<MatRealAllocated> full_matrix_jacobian_impl;
    std::optional<MatRealAllocated> full_matrix_hessian_impl;
    std::optional<VecRealAllocated> x_impl;
    std::optional<VecRealAllocated> mult_impl;
    std::optional<VecRealAllocated> rhs_x_impl;
    std::optional<VecRealAllocated> rhs_g_impl;
    std::optional<VecRealAllocated> D_x_impl;
    std::optional<VecRealAllocated> D_s_impl;
    std::optional<VecRealAllocated> D_eq_impl;
    std::optional<MatRealAllocated> full_kkt_matrix_impl;
    std::optional<AugSystemSolver<ImplicitOcpType>> solver_impl;

    std::vector<int> RandomVector(int size, int min_val, int max_val)
    {
        std::vector<int> vec(size);
        if (size == 0){ return vec;}

        vec[0] = rand() % (max_val - min_val + 1) + min_val;
        for (int i = 0; i < size; ++i){
            if (constant_dimensions){
                vec[i] = vec[0];
            } else {
                vec[i] = rand() % (max_val - min_val + 1) + min_val;
            }
        }
        return vec;
    }

    void ClearOptionals(){
        solver_expl.reset();
        hessian_expl.reset();
        jacobian_expl.reset();
        info_expl.reset();
        dims_expl.reset();
        full_matrix_jacobian_expl.reset();
        full_matrix_hessian_expl.reset();
        x_expl.reset();
        mult_expl.reset();
        rhs_x_expl.reset();
        rhs_g_expl.reset();
        D_x_expl.reset();
        D_s_expl.reset();
        D_eq_expl.reset();
        full_kkt_matrix_expl.reset();
            
        solver_reform.reset();
        hessian_reform.reset();
        jacobian_reform.reset();
        info_reform.reset();
        dims_reform.reset();
        full_matrix_jacobian_reform.reset();
        full_matrix_hessian_reform.reset();
        x_reform.reset();
        mult_reform.reset();
        rhs_x_reform.reset();
        rhs_g_reform.reset();
        D_x_reform.reset();
        D_s_reform.reset();
        D_eq_reform.reset();
        full_kkt_matrix_reform.reset();

        solver_accel.reset();
        hessian_accel.reset();
        jacobian_accel.reset();
        info_accel.reset();
        dims_accel.reset();
        full_matrix_jacobian_accel.reset();
        full_matrix_hessian_accel.reset();
        x_accel.reset();
        mult_accel.reset();
        rhs_x_accel.reset();
        rhs_g_accel.reset();
        D_x_accel.reset();
        D_s_accel.reset();
        D_eq_accel.reset();
        full_kkt_matrix_accel.reset();

        solver_impl.reset();
        hessian_impl.reset();
        jacobian_impl.reset();
        info_impl.reset();
        dims_impl.reset();
        full_matrix_jacobian_impl.reset();
        full_matrix_hessian_impl.reset();
        x_impl.reset();
        mult_impl.reset();
        rhs_x_impl.reset();
        rhs_g_impl.reset();
        D_x_impl.reset();
        D_s_impl.reset();
        D_eq_impl.reset();
        full_kkt_matrix_impl.reset();
    }

    int GetRandomGeneralizedDimensions(){
        if (!constant_dimensions){ throw std::runtime_error("Invalid settings for Generalized Dimensions");}
        int max_val = 30;
        K = rand() % 10 + 2;
        nz = RandomVector(K, 0, max_val);
        nz[K-1] = 0;
        std::vector<Index> ng_true = RandomVector(K, 0, max_val);
        std::vector<Index> nu_true = RandomVector(K, 0, max_val);
        nx = RandomVector(K, nz[0], nz[0] + max_val);
        r = nx;
        ng_ineq = RandomVector(K, 0, max_val);
        nv = RandomVector(K, 0, max_val);

        nu = nu_true;
        ng = ng_true;

        if (implicit_mode == ImplicitMode::fully_implicit){
            // all states are implicit (same range of nx as in the other modes)
            nx = RandomVector(K, 0, 2 * max_val);
            r = nx;
            for (int k = 0; k < K; ++k){ nz[k] = (k < K - 1) ? nx[k] : 0; }
        }
        if (implicit_mode == ImplicitMode::fully_implicit || implicit_mode == ImplicitMode::varying_implicit){
            // one implicit dynamics equation for every implicit state (square J)
            nv = nz;
        }

        for (int i = 0; i < K - 1; ++i){
            if (nx[i] + nu_true[i] + nx[i+1] < nv[i] + (nx[i] - nz[i]) ||
                nx[i] + nu_true[i] + nz[i] < ng_true[i] + nv[i] ||
                nx[i+1] < nz[i]){
            // try again
            return 1 + GetRandomGeneralizedDimensions();
            }
        }
        if (ng_true[K-1] > nx[K-1] + nu_true[K-1]){
            // try again
            return 1 + GetRandomGeneralizedDimensions();
        }

        return 1;
    }

    void AllocateSolvers(){
        AllocateExplicitSolver();
        AllocateReformulatedSolver();
        AllocateAcceleratedSolver();
        AllocateImplicitSolver();
    }

    void AllocateExplicitSolver(){
        dims_expl.emplace(ProblemDims{K, nu, nx, ng, ng_ineq});
        info_expl.emplace(ProblemInfo(dims_expl.value()));
        jacobian_expl.emplace(Jacobian<OcpType>(dims_expl.value()));
        full_matrix_jacobian_expl.emplace(info_expl->number_of_eq_constraints, info_expl->number_of_primal_variables);
        hessian_expl.emplace(Hessian<OcpType>(dims_expl.value()));
        full_matrix_hessian_expl.emplace(info_expl->number_of_primal_variables, info_expl->number_of_primal_variables);
        x_expl.emplace(info_expl->number_of_primal_variables);
        mult_expl.emplace(info_expl->number_of_eq_constraints);
        rhs_x_expl.emplace(info_expl->number_of_primal_variables);
        rhs_g_expl.emplace(info_expl->number_of_eq_constraints);
        D_x_expl.emplace(info_expl->number_of_primal_variables);
        D_s_expl.emplace(info_expl->number_of_slack_variables);
        D_eq_expl.emplace(info_expl->number_of_g_eq_path);
        full_kkt_matrix_expl.emplace(info_expl->number_of_primal_variables + info_expl->number_of_eq_constraints,
                             info_expl->number_of_primal_variables + info_expl->number_of_eq_constraints);
        solver_expl.emplace(AugSystemSolver<OcpType>(info_expl.value()));
    }

    void AllocateReformulatedSolver(){
        std::vector<Index> nu_reform = nu;
        std::vector<Index> ng_reform = ng;
        for (int k = 0; k < K-1; ++k){
            if (use_generalization){
                nu_reform[k] += nz[k];
                ng_reform[k] += nv[k];
            } else {
                nu_reform[k] += nx[k+1];
                ng_reform[k] += nx[k+1];
            }
        }

        dims_reform.emplace(ProblemDims{K, nu_reform, nx, ng_reform, ng_ineq});
        info_reform.emplace(ProblemInfo(dims_reform.value()));
        jacobian_reform.emplace(Jacobian<OcpType>(dims_reform.value()));
        full_matrix_jacobian_reform.emplace(info_reform->number_of_eq_constraints, info_reform->number_of_primal_variables);
        hessian_reform.emplace(Hessian<OcpType>(dims_reform.value()));
        full_matrix_hessian_reform.emplace(info_reform->number_of_primal_variables, info_reform->number_of_primal_variables);
        x_reform.emplace(info_reform->number_of_primal_variables);
        mult_reform.emplace(info_reform->number_of_eq_constraints);
        rhs_x_reform.emplace(info_reform->number_of_primal_variables);
        rhs_g_reform.emplace(info_reform->number_of_eq_constraints);
        D_x_reform.emplace(info_reform->number_of_primal_variables);
        D_s_reform.emplace(info_reform->number_of_slack_variables);
        D_eq_reform.emplace(info_reform->number_of_g_eq_path);
        full_kkt_matrix_reform.emplace(info_reform->number_of_primal_variables + info_reform->number_of_eq_constraints,
                             info_reform->number_of_primal_variables + info_reform->number_of_eq_constraints);
        solver_reform.emplace(AugSystemSolver<OcpType>(info_reform.value()));
    }

    void AllocateAcceleratedSolver(){
        std::vector<Index> nu_accel = nu;
        std::vector<Index> ng_accel = ng;
        for (int k = 0; k < K-1; ++k){
            if (use_generalization){
                nu_accel[k] += nz[k];
                ng_accel[k] += nv[k];
            } else {
                nu_accel[k] += nx[k+1];
                ng_accel[k] += nx[k+1];
            }
        }

        dims_accel.emplace(ProblemDims{K, nu_accel, nx, ng_accel, ng_ineq});
        info_accel.emplace(ProblemInfo(dims_accel.value()));
        jacobian_accel.emplace(Jacobian<AcceleratedOcpType>(dims_accel.value()));
        // jacobian_accel.emplace(Jacobian<OcpType>(dims_accel.value()));
        full_matrix_jacobian_accel.emplace(info_accel->number_of_eq_constraints, info_accel->number_of_primal_variables);
        hessian_accel.emplace(Hessian<AcceleratedOcpType>(dims_accel.value()));
        // hessian_accel.emplace(Hessian<OcpType>(dims_accel.value()));
        full_matrix_hessian_accel.emplace(info_accel->number_of_primal_variables, info_accel->number_of_primal_variables);
        x_accel.emplace(info_accel->number_of_primal_variables);
        mult_accel.emplace(info_accel->number_of_eq_constraints);
        rhs_x_accel.emplace(info_accel->number_of_primal_variables);
        rhs_g_accel.emplace(info_accel->number_of_eq_constraints);
        D_x_accel.emplace(info_accel->number_of_primal_variables);
        D_s_accel.emplace(info_accel->number_of_slack_variables);
        D_eq_accel.emplace(info_accel->number_of_g_eq_path);
        full_kkt_matrix_accel.emplace(info_accel->number_of_primal_variables + info_accel->number_of_eq_constraints,
                             info_accel->number_of_primal_variables + info_accel->number_of_eq_constraints);
        solver_accel.emplace(AugSystemSolver<AcceleratedOcpType>(info_accel.value()));
        // solver_accel.emplace(AugSystemSolver<OcpType>(info_accel.value()));
    }

    // number of dynamics equations of the implicit problem: nv implicit equations and one explicit
    // equation for every explicit state
    std::vector<Index> NbOfImplicitDynamicsConstraints() const {
        std::vector<Index> n_dyn(K - 1);
        for (int k = 0; k < K - 1; ++k){
            n_dyn[k] = SameProblemForAllSolvers() ? nv[k] + nx[k + 1] - nz[k] : nx[k + 1];
        }
        return n_dyn;
    }

    void AllocateImplicitSolver(){
        dims_impl.emplace(ProblemDims{K, nu, nx, ng, ng_ineq, NbOfImplicitDynamicsConstraints()});
        info_impl.emplace(ProblemInfo(dims_impl.value()));
        jacobian_impl.emplace(Jacobian<ImplicitOcpType>(dims_impl.value()));
        hessian_impl.emplace(Hessian<ImplicitOcpType>(dims_impl.value()));
        full_matrix_jacobian_impl.emplace(info_impl->number_of_eq_constraints, info_impl->number_of_primal_variables);
        full_matrix_hessian_impl.emplace(info_impl->number_of_primal_variables, info_impl->number_of_primal_variables);
        x_impl.emplace(info_impl->number_of_primal_variables);
        mult_impl.emplace(info_impl->number_of_eq_constraints);
        rhs_x_impl.emplace(info_impl->number_of_primal_variables);
        rhs_g_impl.emplace(info_impl->number_of_eq_constraints);
        D_x_impl.emplace(info_impl->number_of_primal_variables);
        D_s_impl.emplace(info_impl->number_of_slack_variables);
        D_eq_impl.emplace(info_impl->number_of_g_eq_path);
        full_kkt_matrix_impl.emplace(info_impl->number_of_primal_variables + info_impl->number_of_eq_constraints,
                             info_impl->number_of_primal_variables + info_impl->number_of_eq_constraints);
        solver_impl.emplace(AugSystemSolver<ImplicitOcpType>(info_impl.value()));
    }

    void FillExplicitSolver(){
        x_expl = 0;
        full_matrix_jacobian_expl.value() = 0.;
        full_matrix_hessian_expl.value() = 0.;

        for (Index k = 0; k < info_expl.value().dims.K; ++k)
        {
            Index nu = info_expl.value().dims.number_of_controls[k];
            Index nx = info_expl.value().dims.number_of_states[k];
            Index offs_eq_dyn = info_expl.value().offsets_g_eq_dyn[k];
            Index offs_ux = info_expl.value().offsets_primal_u[k];
            Index offset_g_eq = info_expl.value().offsets_g_eq_path[k];
            Index offset_g_ineq = info_expl.value().offsets_g_eq_slack[k];
            Index ng = info_expl.value().dims.number_of_eq_constraints[k];
            Index ng_ineq = info_expl.value().dims.number_of_ineq_constraints[k];
            if (k < info_expl.value().dims.K - 1)
            {
                Index nx_next = info_expl.value().dims.number_of_states[k + 1];
                Index offs_x_next = info_expl.value().offsets_primal_x[k + 1];
                jacobian_expl.value().BAbt[k].block(nu + nx, nx_next, 0, 0) =
                    ::test::random_matrix(nu + nx, nx_next);
                full_matrix_jacobian_expl.value().block(nx_next, nu + nx, offs_eq_dyn, offs_ux) =
                transpose(jacobian_expl.value().BAbt[k].block(nu + nx, nx_next, 0, 0));
            }
            jacobian_expl.value().Gg_eqt[k].block(nu + nx, info_expl.value().dims.number_of_eq_constraints[k], 0, 0) =
                ::test::random_matrix(nu + nx, info_expl.value().dims.number_of_eq_constraints[k]);
            full_matrix_jacobian_expl.value().block(ng, nu + nx, offset_g_eq, offs_ux) =
                transpose(jacobian_expl.value().Gg_eqt[k].block(nu + nx, ng, 0, 0));

            jacobian_expl.value().Gg_ineqt[k].block(nu + nx, info_expl.value().dims.number_of_ineq_constraints[k], 0, 0) =
                ::test::random_matrix(nu + nx, info_expl.value().dims.number_of_ineq_constraints[k]);
            full_matrix_jacobian_expl.value().block(ng_ineq, nu + nx, offset_g_ineq, offs_ux) =
                transpose(jacobian_expl.value().Gg_ineqt[k].block(nu + nx, ng_ineq, 0, 0));

            hessian_expl.value().RSQrqt[k].block(nu + nx, nu + nx, 0, 0) = ::test::random_spd_matrix(nu + nx);
            full_matrix_hessian_expl.value().block(nu + nx, nu + nx, offs_ux, offs_ux) =
                hessian_expl.value().RSQrqt[k].block(nu + nx, nu + nx, 0, 0);
        }
        
        // set up the full KKT matrix
        full_kkt_matrix_expl.value().block(info_expl.value().number_of_primal_variables, info_expl.value().number_of_primal_variables, 0,
                              0) = full_matrix_hessian_expl.value();
        full_kkt_matrix_expl.value().block(info_expl.value().number_of_primal_variables, info_expl.value().number_of_eq_constraints, 0,
                              info_expl.value().number_of_primal_variables) = transpose(full_matrix_jacobian_expl.value());
        full_kkt_matrix_expl.value().block(info_expl.value().number_of_eq_constraints, info_expl.value().number_of_primal_variables,
                              info_expl.value().number_of_primal_variables, 0) = full_matrix_jacobian_expl.value();

        // fill the x vector with random values
        for (Index i = 0; i < info_expl.value().number_of_primal_variables; ++i){
            rhs_x_expl.value()(i) = 10 + 1.0 * i; D_x_expl.value()(i) = 1.0 * (i + 0.1);
        }
        // fill the mult vector with random values
        for (Index i = 0; i < info_expl.value().number_of_eq_constraints; ++i){
            rhs_g_expl.value()(i) = 1.0 * i;
        }
        for (Index i = 0; i < info_expl.value().number_of_g_eq_path; ++i){
            D_eq_expl.value()(i) = 10.0 * (i + 1);
        }
        for (Index i = 0; i < info_expl.value().number_of_slack_variables; ++i){
            D_s_expl.value()(i) =  1.0 + 0*10.0 * (i + 0.1);
        }
    }

    // Reformulate the implicit problem: the controls become [u; z] with x[k+1][0:nz] = -z, the explicit
    // dynamics are kept, and the nv implicit dynamics equations become path constraints (after eliminating
    // the explicit states). The primal solution (u, x) is the same for both problems.
    // Implicit dynamics equations: [nv implicit equations | one explicit equation for every explicit state].
    template <typename JacT, typename HessT>
    void FillFromImplicitProblem(const ProblemInfo &info, JacT &jacobian, HessT &hessian,
                                 VecRealAllocated &D_x, VecRealAllocated &D_s, VecRealAllocated &D_eq,
                                 VecRealAllocated &rhs_x, VecRealAllocated &rhs_g, VecRealAllocated &x){
        const ProblemInfo &info_i = info_impl.value();
        const Jacobian<ImplicitOcpType> &jac_i = jacobian_impl.value();
        const Hessian<ImplicitOcpType> &hess_i = hessian_impl.value();
        x = 0;
        for (Index k = 0; k < K; ++k){
            const Index nu_k = nu[k], nx_k = nx[k], ng_k = ng[k], ngi_k = ng_ineq[k];
            const Index nz_k = (k < K - 1) ? nz[k] : 0;
            // position of the implicit problem's variable [u; x](i) in the reformulated [u; z; x]
            auto idx = [&](Index i){ return i < nu_k ? i : i + nz_k; };
            const Index ou = info.offsets_primal_u[k], ou_i = info_i.offsets_primal_u[k];

            // Hessian: FuFx couples [u; x] with x[k+1][0:nz] = -z (its other columns are zero)
            for (Index i = 0; i < nu_k + nx_k; ++i){
                for (Index j = 0; j < nu_k + nx_k; ++j){ hessian.RSQrqt[k](idx(i), idx(j)) = hess_i.RSQrqt[k](i, j); }
                for (Index l = 0; l < nz_k; ++l){
                    hessian.RSQrqt[k](idx(i), nu_k + l) = -hess_i.FuFx[k](i, l);
                    hessian.RSQrqt[k](nu_k + l, idx(i)) = -hess_i.FuFx[k](i, l);
                }
                rhs_x(ou + idx(i)) = rhs_x_impl.value()(ou_i + i);
                D_x(ou + idx(i)) = D_x_impl.value()(ou_i + i);
            }
            for (Index l = 0; l < nz_k; ++l){ rhs_x(ou + nu_k + l) = 0.; D_x(ou + nu_k + l) = 0.; }

            // path constraints (independent of z)
            for (Index i = 0; i < nu_k + nx_k; ++i){
                for (Index j = 0; j < ng_k; ++j){ jacobian.Gg_eqt[k](idx(i), j) = jac_i.Gg_eqt[k](i, j); }
                for (Index j = 0; j < ngi_k; ++j){ jacobian.Gg_ineqt[k](idx(i), j) = jac_i.Gg_ineqt[k](i, j); }
            }
            for (Index j = 0; j < ng_k; ++j){ rhs_g(info.offsets_g_eq_path[k] + j) = rhs_g_impl.value()(info_i.offsets_g_eq_path[k] + j); }
            for (Index j = 0; j < ngi_k; ++j){
                rhs_g(info.offsets_g_eq_slack[k] + j) = rhs_g_impl.value()(info_i.offsets_g_eq_slack[k] + j);
                D_s(info.offsets_slack[k] + j) = D_s_impl.value()(info_i.offsets_slack[k] + j);
            }

            if (k < K - 1){
                const Index nx_next = nx[k + 1], ne = nx_next - nz_k, nv_k = nv[k];
                const Index od = info.offsets_g_eq_dyn[k], od_i = info_i.offsets_g_eq_dyn[k];
                // dynamics: x[k+1][0:nz] = -z, x[k+1][nz:] = explicit part of the implicit dynamics
                for (Index l = 0; l < nz_k; ++l){ jacobian.BAbt[k](nu_k + l, l) = -1.0; rhs_g(od + l) = 0.; }
                for (Index m = 0; m < ne; ++m){
                    for (Index i = 0; i < nu_k + nx_k; ++i){ jacobian.BAbt[k](idx(i), nz_k + m) = jac_i.BAbt[k](i, nv_k + m); }
                    rhs_g(od + nz_k + m) = rhs_g_impl.value()(od_i + nv_k + m);
                }
                // implicit equations: -D z + (BAbt_z + BAbt_e C^T)^T [u; x] + (g_z + C g_e) = 0
                for (Index j = 0; j < nv_k; ++j){
                    for (Index l = 0; l < nz_k; ++l){ jacobian.Gg_eqt[k](nu_k + l, ng_k + j) = -jac_i.Jt[k](l, j); }
                    for (Index i = 0; i < nu_k + nx_k; ++i){
                        Scalar value = jac_i.BAbt[k](i, j);
                        for (Index m = 0; m < ne; ++m){ value += jac_i.BAbt[k](i, nv_k + m) * jac_i.Jt[k](nz_k + m, j); }
                        jacobian.Gg_eqt[k](idx(i), ng_k + j) = value;
                    }
                    Scalar value = rhs_g_impl.value()(od_i + j);
                    for (Index m = 0; m < ne; ++m){ value += jac_i.Jt[k](nz_k + m, j) * rhs_g_impl.value()(od_i + nv_k + m); }
                    rhs_g(info.offsets_g_eq_path[k] + ng_k + j) = value;
                }
            }
        }
        for (Index i = 0; i < info.number_of_g_eq_path; ++i){ D_eq(i) = 10.0 * (i + 1); }
    }

    // max |(u, x) - (u, x) of the reformulated solver| / max |(u, x)|, only meaningful when all solvers
    // solve the same problem (the reformulated solver has the additional controls z after u)
    double RelativeDifferenceToReformulated(const ProblemInfo &info, const VecRealView &x) const {
        const ProblemInfo &info_r = info_reform.value();
        const VecRealView &x_r = x_reform.value();
        double diff = 0., scale = 0.;
        for (Index k = 0; k < K; ++k){
            for (Index i = 0; i < nu[k]; ++i){
                diff = std::max(diff, std::abs(x(info.offsets_primal_u[k] + i) - x_r(info_r.offsets_primal_u[k] + i)));
                scale = std::max(scale, std::abs(x_r(info_r.offsets_primal_u[k] + i)));
            }
            for (Index i = 0; i < nx[k]; ++i){
                diff = std::max(diff, std::abs(x(info.offsets_primal_x[k] + i) - x_r(info_r.offsets_primal_x[k] + i)));
                scale = std::max(scale, std::abs(x_r(info_r.offsets_primal_x[k] + i)));
            }
        }
        return diff / std::max(scale, 1e-300);
    }

    void FillReformulatedSolver(){
        if (SameProblemForAllSolvers()){
            FillFromImplicitProblem(info_reform.value(), jacobian_reform.value(), hessian_reform.value(), D_x_reform.value(),
                                    D_s_reform.value(), D_eq_reform.value(), rhs_x_reform.value(), rhs_g_reform.value(), x_reform.value());
            return;
        }
        x_reform = 0;
        full_matrix_jacobian_reform.value() = 0.;
        full_matrix_hessian_reform.value() = 0.;

        for (Index k = 0; k < info_reform.value().dims.K; ++k)
        {
            Index nu = info_reform.value().dims.number_of_controls[k];
            Index nx = info_reform.value().dims.number_of_states[k];
            Index offs_eq_dyn = info_reform.value().offsets_g_eq_dyn[k];
            Index offs_ux = info_reform.value().offsets_primal_u[k];
            Index offset_g_eq = info_reform.value().offsets_g_eq_path[k];
            Index offset_g_ineq = info_reform.value().offsets_g_eq_slack[k];
            Index ng = info_reform.value().dims.number_of_eq_constraints[k];
            Index ng_ineq = info_reform.value().dims.number_of_ineq_constraints[k];
            Index nu_true;
            Index ng_true;
            if (use_generalization){
                nu_true = (k < info_reform.value().dims.K - 1) ? nu - nz[k] : nu;
                ng_true = (k < info_reform.value().dims.K - 1) ? ng - nv[k] : ng;
            } else {
                nu_true = (k < info_reform.value().dims.K - 1) ? nu - info_reform.value().dims.number_of_states[k+1] : nu;
                ng_true = (k < info_reform.value().dims.K - 1) ? ng - info_reform.value().dims.number_of_states[k+1] : ng;
            }
            if (k < info_reform.value().dims.K - 1)
            {
                Index nx_next = info_reform.value().dims.number_of_states[k + 1];
                Index offs_x_next = info_reform.value().offsets_primal_x[k + 1];
                if (use_generalization){
                    // Bottom part of B
                    jacobian_reform.value().BAbt[k].block(nu_true, nx_next - nz[k], 0, nz[k]) =
                        ::test::random_matrix(nu_true, nx_next - nz[k]);
                    // Bottom part of A and b
                    jacobian_reform.value().BAbt[k].block(nx + 1, nx_next - nz[k], nu, nz[k]) =
                        ::test::random_matrix(nx + 1, nx_next - nz[k]);
                    // identity part in B
                    jacobian_reform.value().BAbt[k].block(nz[k], nz[k], nu_true, 0) =
                        ::test::identity_matrix(nz[k], -1);
                } else {
                    jacobian_reform.value().BAbt[k].block(nx_next, nx_next, nu_true, 0) =
                        ::test::identity_matrix(nx_next, -1);
                }
                full_matrix_jacobian_reform.value().block(nx_next, nu + nx, offs_eq_dyn, offs_ux) =
                    transpose(jacobian_reform.value().BAbt[k].block(nu + nx, nx_next, 0, 0));
            }
            jacobian_reform.value().Gg_eqt[k].block(nu + nx, info_reform.value().dims.number_of_eq_constraints[k], 0, 0) =
                ::test::random_matrix(nu + nx, info_reform.value().dims.number_of_eq_constraints[k]);
            jacobian_reform.value().Gg_eqt[k].block(nu - nu_true, ng_true, nu_true, 0) =
                ::test::empty_matrix(nu - nu_true, ng_true);
            full_matrix_jacobian_reform.value().block(ng, nu + nx, offset_g_eq, offs_ux) =
                transpose(jacobian_reform.value().Gg_eqt[k].block(nu + nx, ng, 0, 0));

            jacobian_reform.value().Gg_ineqt[k].block(nu + nx, info_reform.value().dims.number_of_ineq_constraints[k], 0, 0) =
                ::test::random_matrix(nu + nx, info_reform.value().dims.number_of_ineq_constraints[k]);
            jacobian_reform.value().Gg_ineqt[k].block(nu - nu_true, ng_ineq, nu_true, 0) =
                ::test::empty_matrix(nu - nu_true, ng_ineq);
            full_matrix_jacobian_reform.value().block(ng_ineq, nu + nx, offset_g_ineq, offs_ux) =
                transpose(jacobian_reform.value().Gg_ineqt[k].block(nu + nx, ng_ineq, 0, 0));

            hessian_reform.value().RSQrqt[k].block(nu + nx, nu + nx, 0, 0) = ::test::random_spd_matrix(nu + nx);
            // hessian_reform.value().RSQrqt[k].block(nu - nu_true, nu + nx, nu_true, 0) = ::test::empty_matrix(nu_true, nu + nx);
            // hessian_reform.value().RSQrqt[k].block(nu + nx, nu - nu_true, 0, nu_true) = ::test::empty_matrix(nu + nx, nu_true);
            full_matrix_hessian_reform.value().block(nu + nx, nu + nx, offs_ux, offs_ux) =
                hessian_reform.value().RSQrqt[k].block(nu + nx, nu + nx, 0, 0);
        }
        
        // set up the full KKT matrix
        full_kkt_matrix_reform.value().block(info_reform.value().number_of_primal_variables, info_reform.value().number_of_primal_variables, 0,
                              0) = full_matrix_hessian_reform.value();
        full_kkt_matrix_reform.value().block(info_reform.value().number_of_primal_variables, info_reform.value().number_of_eq_constraints, 0,
                              info_reform.value().number_of_primal_variables) = transpose(full_matrix_jacobian_reform.value());
        full_kkt_matrix_reform.value().block(info_reform.value().number_of_eq_constraints, info_reform.value().number_of_primal_variables,
                              info_reform.value().number_of_primal_variables, 0) = full_matrix_jacobian_reform.value();

        // fill the x vector with random values
        for (Index i = 0; i < info_reform.value().number_of_primal_variables; ++i){
            rhs_x_reform.value()(i) = 10 + 1.0 * i; D_x_reform.value()(i) = 1.0 * (i + 0.1);
        }
        // fill the mult vector with random values
        for (Index i = 0; i < info_reform.value().number_of_eq_constraints; ++i){
            rhs_g_reform.value()(i) = 1.0 * i;
        }
        for (Index i = 0; i < info_reform.value().number_of_g_eq_path; ++i){
            D_eq_reform.value()(i) = 10.0 * (i + 1);
        }
        for (Index i = 0; i < info_reform.value().number_of_slack_variables; ++i){
            D_s_reform.value()(i) =  1.0 + 0*10.0 * (i + 0.1);
        }
    }

    void FillAcceleratedSolver(){
        if (SameProblemForAllSolvers()){
            FillFromImplicitProblem(info_accel.value(), jacobian_accel.value(), hessian_accel.value(), D_x_accel.value(),
                                    D_s_accel.value(), D_eq_accel.value(), rhs_x_accel.value(), rhs_g_accel.value(), x_accel.value());
            solver_accel.value().set_nb_of_dynamics_constraints(nv[0]);
            solver_accel.value().set_nb_of_zk_vars(nz[0]);
            return;
        }
        x_accel = 0;
        full_matrix_jacobian_accel.value() = 0.;
        full_matrix_hessian_accel.value() = 0.;

        for (Index k = 0; k < info_accel.value().dims.K; ++k)
        {
            Index nu = info_accel.value().dims.number_of_controls[k];
            Index nx = info_accel.value().dims.number_of_states[k];
            Index offs_eq_dyn = info_accel.value().offsets_g_eq_dyn[k];
            Index offs_ux = info_accel.value().offsets_primal_u[k];
            Index offset_g_eq = info_accel.value().offsets_g_eq_path[k];
            Index offset_g_ineq = info_accel.value().offsets_g_eq_slack[k];
            Index ng = info_accel.value().dims.number_of_eq_constraints[k];
            Index ng_ineq = info_accel.value().dims.number_of_ineq_constraints[k];
            Index nu_true;
            Index ng_true;
            if (use_generalization){
                nu_true = (k < info_accel.value().dims.K - 1) ? nu - nz[k] : nu;
                ng_true = (k < info_accel.value().dims.K - 1) ? ng - nv[k] : ng;
            } else {
                nu_true = (k < info_accel.value().dims.K - 1) ? nu - info_accel.value().dims.number_of_states[k+1] : nu;
                ng_true = (k < info_accel.value().dims.K - 1) ? ng - info_accel.value().dims.number_of_states[k+1] : ng;
            }
            if (k < info_accel.value().dims.K - 1)
            {
                Index nx_next = info_accel.value().dims.number_of_states[k + 1];
                Index offs_x_next = info_accel.value().offsets_primal_x[k + 1];
                if (use_generalization){
                    // Bottom part of B
                    jacobian_accel.value().BAbt[k].block(nu_true, nx_next - nz[k], 0, nz[k]) =
                        ::test::random_matrix(nu_true, nx_next - nz[k]);
                    // Bottom part of A and b
                    jacobian_accel.value().BAbt[k].block(nx + 1, nx_next - nz[k], nu, nz[k]) =
                        ::test::random_matrix(nx + 1, nx_next - nz[k]);
                    // identity part in B
                    jacobian_accel.value().BAbt[k].block(nz[k], nz[k], nu_true, 0) =
                        ::test::identity_matrix(nz[k], -1);
                } else {
                    jacobian_accel.value().BAbt[k].block(nx_next, nx_next, nu_true, 0) =
                        ::test::identity_matrix(nx_next, -1);
                }
                full_matrix_jacobian_accel.value().block(nx_next, nu + nx, offs_eq_dyn, offs_ux) =
                    transpose(jacobian_accel.value().BAbt[k].block(nu + nx, nx_next, 0, 0));
            }
            jacobian_accel.value().Gg_eqt[k].block(nu + nx, info_accel.value().dims.number_of_eq_constraints[k], 0, 0) =
                ::test::random_matrix(nu + nx, info_accel.value().dims.number_of_eq_constraints[k]);
            jacobian_accel.value().Gg_eqt[k].block(nu - nu_true, ng_true, nu_true, 0) =
                ::test::empty_matrix(nu - nu_true, ng_true);
            full_matrix_jacobian_accel.value().block(ng, nu + nx, offset_g_eq, offs_ux) =
                transpose(jacobian_accel.value().Gg_eqt[k].block(nu + nx, ng, 0, 0));

            jacobian_accel.value().Gg_ineqt[k].block(nu + nx, info_accel.value().dims.number_of_ineq_constraints[k], 0, 0) =
                ::test::random_matrix(nu + nx, info_accel.value().dims.number_of_ineq_constraints[k]);
            jacobian_accel.value().Gg_ineqt[k].block(nu - nu_true, ng_ineq, nu_true, 0) =
                ::test::empty_matrix(nu - nu_true, ng_ineq);
            full_matrix_jacobian_accel.value().block(ng_ineq, nu + nx, offset_g_ineq, offs_ux) =
                transpose(jacobian_accel.value().Gg_ineqt[k].block(nu + nx, ng_ineq, 0, 0));

            hessian_accel.value().RSQrqt[k].block(nu + nx, nu + nx, 0, 0) = ::test::random_spd_matrix(nu + nx);
            // hessian_accel.value().RSQrqt[k].block(nu - nu_true, nu + nx, nu_true, 0) = ::test::empty_matrix(nu_true, nu + nx);
            // hessian_accel.value().RSQrqt[k].block(nu + nx, nu - nu_true, 0, nu_true) = ::test::empty_matrix(nu + nx, nu_true);
            full_matrix_hessian_accel.value().block(nu + nx, nu + nx, offs_ux, offs_ux) =
                hessian_accel.value().RSQrqt[k].block(nu + nx, nu + nx, 0, 0);
        }
        
        // set up the full KKT matrix
        full_kkt_matrix_accel.value().block(info_accel.value().number_of_primal_variables, info_accel.value().number_of_primal_variables, 0,
                              0) = full_matrix_hessian_accel.value();
        full_kkt_matrix_accel.value().block(info_accel.value().number_of_primal_variables, info_accel.value().number_of_eq_constraints, 0,
                              info_accel.value().number_of_primal_variables) = transpose(full_matrix_jacobian_accel.value());
        full_kkt_matrix_accel.value().block(info_accel.value().number_of_eq_constraints, info_accel.value().number_of_primal_variables,
                              info_accel.value().number_of_primal_variables, 0) = full_matrix_jacobian_accel.value();

        // fill the x vector with random values
        for (Index i = 0; i < info_accel.value().number_of_primal_variables; ++i){
            rhs_x_accel.value()(i) = 10 + 1.0 * i; D_x_accel.value()(i) = 1.0 * (i + 0.1);
        }
        // fill the mult vector with random values
        for (Index i = 0; i < info_accel.value().number_of_eq_constraints; ++i){
            rhs_g_accel.value()(i) = 1.0 * i;
        }
        for (Index i = 0; i < info_accel.value().number_of_g_eq_path; ++i){
            D_eq_accel.value()(i) = 10.0 * (i + 1);
        }
        for (Index i = 0; i < info_accel.value().number_of_slack_variables; ++i){
            D_s_accel.value()(i) =  1.0 + 0*10.0 * (i + 0.1);
        }

        // pass on options
        if (use_generalization){
            solver_accel.value().set_nb_of_dynamics_constraints(nv[0]);
            solver_accel.value().set_nb_of_zk_vars(nz[0]);
        }
    }

    void FillImplicitSolver(){
        condD.clear(); sminD.clear();
        x_impl = 0;
        full_matrix_jacobian_impl.value() = 0.;
        full_matrix_hessian_impl.value() = 0.;

        for (Index k = 0; k < info_impl.value().dims.K; ++k)
        {
            Index nu = info_impl.value().dims.number_of_controls[k];
            Index nx = info_impl.value().dims.number_of_states[k];
            Index offs_eq_dyn = info_impl.value().offsets_g_eq_dyn[k];
            Index offs_ux = info_impl.value().offsets_primal_u[k];
            Index offset_g_eq = info_impl.value().offsets_g_eq_path[k];
            Index offset_g_ineq = info_impl.value().offsets_g_eq_slack[k];
            Index ng = info_impl.value().dims.number_of_eq_constraints[k];
            Index ng_ineq = info_impl.value().dims.number_of_ineq_constraints[k];
            if (k < info_impl.value().dims.K - 1)
            {
                Index nx_next = info_impl.value().dims.number_of_states[k + 1];
                Index n_dyn = info_impl.value().dims.number_of_dyn_constraints[k];
                Index offs_x_next = info_impl.value().offsets_primal_x[k + 1];
                jacobian_impl.value().BAbt[k].block(nu + nx, n_dyn, 0, 0) =
                    ::test::random_matrix(nu + nx, n_dyn);
                if (SameProblemForAllSolvers()){
                    // J = [D C; 0 -I] with D nv x nz: the first nz states are implicit and appear in the nv implicit
                    // equations, the others have explicit dynamics
                    Index nz_k = nz[k], nv_k = nv[k];
                    jacobian_impl.value().Jt[k].block(nx_next, n_dyn, 0, 0) = ::test::empty_matrix(nx_next, n_dyn);
                    jacobian_impl.value().Jt[k].block(nx_next, nv_k, 0, 0) = ::test::random_matrix(nx_next, nv_k);   // [D C]^T
                    jacobian_impl.value().Jt[k].block(nx_next - nz_k, nx_next - nz_k, nz_k, nv_k) =
                        ::test::identity_matrix(nx_next - nz_k, -1);
                    // CLAUDE INVESTIGATION: the uniform block above is always drawn (same random stream for both
                    // samplers); the SVD sampler then overwrites D^T = Jt[0:nz, 0:nv] using its own generator
                    if (svd_sampler && nz_k > 0 && nv_k > 0){
                        std::mt19937_64 g(problem_seed * 7919ULL + 104729ULL * (unsigned long)k + 17ULL);
                        Eigen::MatrixXd D = SampleSvdBlock(nv_k, nz_k, svd_kappa, g);
                        for (Index i = 0; i < nv_k; ++i) for (Index j = 0; j < nz_k; ++j)
                            jacobian_impl.value().Jt[k](j, i) = D(i, j);
                    }
                    if (nz_k > 0 && nv_k > 0){
                        Eigen::MatrixXd D(nv_k, nz_k);
                        for (Index i = 0; i < nv_k; ++i) for (Index j = 0; j < nz_k; ++j)
                            D(i, j) = jacobian_impl.value().Jt[k](j, i);
                        Eigen::JacobiSVD<Eigen::MatrixXd> svd(D);
                        const Eigen::VectorXd s = svd.singularValues();
                        condD.push_back(s(0) / s(s.size() - 1));
                        sminD.push_back(s(s.size() - 1));
                    }
                } else {
                    jacobian_impl.value().Jt[k].block(nx_next, nx_next, 0, 0) = ::test::random_matrix(nx_next, nx_next);
                }
                full_matrix_jacobian_impl.value().block(n_dyn, nu + nx, offs_eq_dyn, offs_ux) =
                    transpose(jacobian_impl.value().BAbt[k].block(nu + nx, n_dyn, 0, 0));
                full_matrix_jacobian_impl.value().block(n_dyn, nx_next, offs_eq_dyn, offs_x_next) =
                    transpose(jacobian_impl.value().Jt[k].block(nx_next, n_dyn, 0, 0));

                hessian_impl.value().FuFx[k].block(nu + nx, nx_next, 0, 0) = ::test::random_matrix(nu + nx, nx_next);
                if (SameProblemForAllSolvers()){
                    // the explicit states only appear linearly in the dynamics
                    hessian_impl.value().FuFx[k].block(nu + nx, nx_next - nz[k], 0, nz[k]) =
                        ::test::empty_matrix(nu + nx, nx_next - nz[k]);
                }
                full_matrix_hessian_impl.value().block(nu + nx, nx_next, offs_ux, offs_x_next) =
                    hessian_impl.value().FuFx[k].block(nu + nx, nx_next, 0, 0);
            }
            jacobian_impl.value().Gg_eqt[k].block(nu + nx, info_impl.value().dims.number_of_eq_constraints[k], 0, 0) =
                ::test::random_matrix(nu + nx, info_impl.value().dims.number_of_eq_constraints[k]);
            full_matrix_jacobian_impl.value().block(ng, nu + nx, offset_g_eq, offs_ux) =
                transpose(jacobian_impl.value().Gg_eqt[k].block(nu + nx, ng, 0, 0));

            jacobian_impl.value().Gg_ineqt[k].block(nu + nx, info_impl.value().dims.number_of_ineq_constraints[k], 0, 0) =
                ::test::random_matrix(nu + nx, info_impl.value().dims.number_of_ineq_constraints[k]);
            full_matrix_jacobian_impl.value().block(ng_ineq, nu + nx, offset_g_ineq, offs_ux) =
                transpose(jacobian_impl.value().Gg_ineqt[k].block(nu + nx, ng_ineq, 0, 0));

            hessian_impl.value().RSQrqt[k].block(nu + nx, nu + nx, 0, 0) = ::test::random_spd_matrix(nu + nx);
            full_matrix_hessian_impl.value().block(nu + nx, nu + nx, offs_ux, offs_ux) =
                hessian_impl.value().RSQrqt[k].block(nu + nx, nu + nx, 0, 0);
        }

        // set up the full KKT matrix
        full_kkt_matrix_impl.value().block(info_impl.value().number_of_primal_variables, info_impl.value().number_of_primal_variables, 0,
                              0) = full_matrix_hessian_impl.value();
        full_kkt_matrix_impl.value().block(info_impl.value().number_of_primal_variables, info_impl.value().number_of_eq_constraints, 0,
                              info_impl.value().number_of_primal_variables) = transpose(full_matrix_jacobian_impl.value());
        full_kkt_matrix_impl.value().block(info_impl.value().number_of_eq_constraints, info_impl.value().number_of_primal_variables,
                              info_impl.value().number_of_primal_variables, 0) = full_matrix_jacobian_impl.value();

        // fill the x vector with random values
        for (Index i = 0; i < info_impl.value().number_of_primal_variables; ++i){
            rhs_x_impl.value()(i) = 10 + 1.0 * i; D_x_impl.value()(i) = 1.0 * (i + 0.1);
        }
        // fill the mult vector with random values
        for (Index i = 0; i < info_impl.value().number_of_eq_constraints; ++i){
            rhs_g_impl.value()(i) = 1.0 * i;
        }
        for (Index i = 0; i < info_impl.value().number_of_g_eq_path; ++i){
            D_eq_impl.value()(i) = 10.0 * (i + 1);
        }
        for (Index i = 0; i < info_impl.value().number_of_slack_variables; ++i){
            D_s_impl.value()(i) =  1.0 + 0*10.0 * (i + 0.1);
        }

        // pass on options
        if (SameProblemForAllSolvers()){
            solver_impl.value().set_nb_of_implicit_states(std::vector<Index>(nz.begin(), nz.end() - 1));
        }
    }

    void Randomize(){
        // std::cout << "randomizing dimensions" << std::endl;
        int nb_tries = GetRandomGeneralizedDimensions();
        // std::cout << "nb_tries: " << nb_tries << std::endl;

        // std::cout << "allocating solvers" << std::endl;
        AllocateSolvers();

        // std::cout << "filling solvers" << std::endl;
        // std::cout << "\texplicit:" << std::endl;
        FillExplicitSolver();
        if (SameProblemForAllSolvers()){
            // the reformulated and accelerated problems are derived from the implicit one
            FillImplicitSolver();
            FillReformulatedSolver();
            FillAcceleratedSolver();
            return;
        }
        // std::cout << "\treformulated:" << std::endl;
        FillReformulatedSolver();
        // std::cout << "\taccelerated:" << std::endl;
        FillAcceleratedSolver();
        // std::cout << "done" << std::endl;
        FillImplicitSolver();
    }


    /// CLAUDE INVESTIGATION: dense reference solution of the implicit problem ///
    // KKT of  min 1/2 w^T H w + f^T w  s.t.  A w + g = 0  with w = (u_0, x_0, ..., u_{K-1}, x_{K-1}), where
    //  H = RSQ blocks + FuFx cross blocks + diag(D_x) + Gi^T D_s^-1 Gi  (inequalities eliminated as in the solvers),
    //  f = rhs_x + Gi^T D_s^-1 g_i,  A = [dynamics: BAbt^T (u, x)_k + J_k x_{k+1}; path: Gg_eq^T (u, x)_k].
    // Must be called before the solvers run. Dense LU + 3 steps of iterative refinement (residual in long double).
    int kkt_npos = -1, kkt_nneg = -1, kkt_nzero = -1, kkt_n = -1, kkt_m = -1;
    double kkt_cond = -1;
    bool ReferenceSolution(Eigen::VectorXd &w_ref, double &rel_resid, int &kkt_size){
        const ProblemInfo &info = info_impl.value();
        const auto &jac = jacobian_impl.value();
        const auto &hess = hessian_impl.value();
        const Index n = info.number_of_primal_variables;
        Index m = 0;
        for (Index k = 0; k < K; ++k){
            m += ng[k];
            if (k < K - 1) m += info.dims.number_of_dyn_constraints[k];
        }
        const Index N = n + m;
        kkt_size = N;
        Eigen::MatrixXd KKT = Eigen::MatrixXd::Zero(N, N);
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(N);
        Index row = n;
        for (Index k = 0; k < K; ++k){
            const Index nu_k = nu[k], nx_k = nx[k], nux = nu_k + nx_k;
            const Index ou = info.offsets_primal_u[k];
            if (info.offsets_primal_x[k] != ou + nu_k) throw std::runtime_error("unexpected variable layout");
            for (Index i = 0; i < nux; ++i){
                for (Index j = 0; j < nux; ++j){
                    KKT(ou + i, ou + j) += hess.RSQrqt[k](std::max(i, j), std::min(i, j));   // lower part
                }
                KKT(ou + i, ou + i) += D_x_impl.value()(ou + i);
                rhs(ou + i) -= rhs_x_impl.value()(ou + i);
            }
            const Index ngi = ng_ineq[k];
            for (Index j = 0; j < ngi; ++j){
                const double ds = D_s_impl.value()(info.offsets_slack[k] + j);
                const double gi = rhs_g_impl.value()(info.offsets_g_eq_slack[k] + j);
                for (Index a = 0; a < nux; ++a){
                    const double Ga = jac.Gg_ineqt[k](a, j);
                    rhs(ou + a) -= Ga * gi / ds;
                    for (Index b = 0; b < nux; ++b) KKT(ou + a, ou + b) += Ga * jac.Gg_ineqt[k](b, j) / ds;
                }
            }
            for (Index j = 0; j < ng[k]; ++j, ++row){
                for (Index i = 0; i < nux; ++i){
                    KKT(row, ou + i) = jac.Gg_eqt[k](i, j);
                    KKT(ou + i, row) = jac.Gg_eqt[k](i, j);
                }
                rhs(row) = -rhs_g_impl.value()(info.offsets_g_eq_path[k] + j);
            }
            if (k < K - 1){
                const Index nx_next = nx[k + 1], ox_next = info.offsets_primal_x[k + 1];
                for (Index i = 0; i < nux; ++i){
                    for (Index l = 0; l < nx_next; ++l){
                        KKT(ou + i, ox_next + l) += hess.FuFx[k](i, l);
                        KKT(ox_next + l, ou + i) += hess.FuFx[k](i, l);
                    }
                }
                const Index n_dyn = info.dims.number_of_dyn_constraints[k];
                for (Index j = 0; j < n_dyn; ++j, ++row){
                    for (Index i = 0; i < nux; ++i){
                        KKT(row, ou + i) = jac.BAbt[k](i, j);
                        KKT(ou + i, row) = jac.BAbt[k](i, j);
                    }
                    for (Index l = 0; l < nx_next; ++l){
                        KKT(row, ox_next + l) = jac.Jt[k](l, j);
                        KKT(ox_next + l, row) = jac.Jt[k](l, j);
                    }
                    rhs(row) = -rhs_g_impl.value()(info.offsets_g_eq_dyn[k] + j);
                }
            }
        }
        if (row != N) throw std::runtime_error("KKT assembly size mismatch");
        // inertia and 2-norm condition number of the (symmetric) KKT matrix: a unique minimizer exists iff the
        // inertia is (n, m, 0) (constraint Jacobian full row rank and reduced Hessian positive definite)
        {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(KKT, Eigen::EigenvaluesOnly);
            const Eigen::VectorXd ev = es.eigenvalues();
            const double amax = ev.cwiseAbs().maxCoeff();
            const double tol = N * std::numeric_limits<double>::epsilon() * amax;
            kkt_npos = kkt_nneg = kkt_nzero = 0;
            for (Index i = 0; i < N; ++i){
                if (ev(i) > tol) kkt_npos++; else if (ev(i) < -tol) kkt_nneg++; else kkt_nzero++;
            }
            kkt_cond = amax / std::max(ev.cwiseAbs().minCoeff(), 1e-300);
            kkt_n = n; kkt_m = m;
        }
        Eigen::PartialPivLU<Eigen::MatrixXd> lu(KKT);
        Eigen::VectorXd sol = lu.solve(rhs);
        Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic> KKTl = KKT.cast<long double>();
        Eigen::Matrix<long double, Eigen::Dynamic, 1> rhsl = rhs.cast<long double>();
        Eigen::VectorXd r(N);
        for (int it = 0; it < 3; ++it){
            r = (rhsl - KKTl * sol.cast<long double>()).cast<double>();
            sol += lu.solve(r);
        }
        r = (rhsl - KKTl * sol.cast<long double>()).cast<double>();
        const double nK = KKT.cwiseAbs().rowwise().sum().maxCoeff();
        rel_resid = r.cwiseAbs().maxCoeff() / (nK * sol.cwiseAbs().maxCoeff() + rhs.cwiseAbs().maxCoeff());
        w_ref = sol.head(n);
        return std::isfinite(rel_resid);
    }

    // max |(u, x) - (u, x)_ref| / max |(u, x)_ref|, (u, x)_ref indexed as in the implicit problem
    double RelativeErrorToReference(const ProblemInfo &info, const VecRealView &x, const Eigen::VectorXd &w_ref) const {
        const ProblemInfo &info_i = info_impl.value();
        double diff = 0., scale = 0.;
        for (Index k = 0; k < K; ++k){
            for (Index i = 0; i < nu[k]; ++i){
                const double r = w_ref(info_i.offsets_primal_u[k] + i);
                diff = std::max(diff, std::abs(x(info.offsets_primal_u[k] + i) - r));
                scale = std::max(scale, std::abs(r));
            }
            for (Index i = 0; i < nx[k]; ++i){
                const double r = w_ref(info_i.offsets_primal_x[k] + i);
                diff = std::max(diff, std::abs(x(info.offsets_primal_x[k] + i) - r));
                scale = std::max(scale, std::abs(r));
            }
        }
        if (!std::isfinite(diff)) return std::numeric_limits<double>::infinity();
        return diff / std::max(scale, 1e-300);
    }
};


struct SamplerSpec { std::string name; bool svd; double kappa; };

static std::vector<SamplerSpec> ParseSamplers(const std::string &arg){
    std::vector<SamplerSpec> out;
    std::stringstream ss(arg);
    std::string tok;
    while (std::getline(ss, tok, ',')){
        if (tok == "uniform") out.push_back({tok, false, 1.0});
        else if (tok.rfind("svd:", 0) == 0) out.push_back({tok, true, std::stod(tok.substr(4))});
        else throw std::runtime_error("unknown sampler " + tok);
    }
    return out;
}

static std::string Sanitize(std::string s){
    for (char &c : s) if (c == ',' || c == '\n' || c == '\r' || c == '"') c = ';';
    return s.substr(0, 120);
}

// usage: bench_svd <mode> <nb_problems> <out_prefix> <samplers> [nb_reps=10] [first_seed=1] [nb_warmup=3] [with_ref=1]
//   samplers: comma separated list of "uniform" and "svd:<kappa>", e.g. uniform,svd:1e1,svd:1e3,svd:1e8
//   every problem p uses seed first_seed + p for srand() (dimensions) and for the matrix generator, so the
//   samplers see exactly the same dimensions and the same matrices except D. Failed problems are recorded,
//   not retried (so the pairing is kept).
#ifdef CI_LU_SWITCH
namespace fatrop { extern bool ci_lu_use_cpopt; extern bool ci_blocked_opt; }
#endif

int main(int argc, char **argv)
{
    if (argc < 5){
        std::cerr << "usage: bench_svd <mode> <nb_problems> <out_prefix> <samplers> [nb_reps] [first_seed] [nb_warmup] [with_ref]\n";
        return 1;
    }
    BenchmarkManager bm = BenchmarkManager();
    const std::string mode = argv[1];
    const int nb_problems = std::atoi(argv[2]);
    const std::string out_prefix = argv[3];
    const std::vector<SamplerSpec> samplers = ParseSamplers(argv[4]);
    const int nb_reps = (argc > 5) ? std::atoi(argv[5]) : 10;
    const int first_seed = (argc > 6) ? std::atoi(argv[6]) : 1;
    const int nb_warmup = (argc > 7) ? std::atoi(argv[7]) : 3;
    const bool with_ref = (argc > 8) ? (std::atoi(argv[8]) != 0) : true;
    if (mode == "fully_implicit") bm.implicit_mode = ImplicitMode::fully_implicit;
    else if (mode == "varying_implicit") bm.implicit_mode = ImplicitMode::varying_implicit;
    else if (mode == "generalized") bm.implicit_mode = ImplicitMode::generalized;
    else { std::cerr << "mode must be generalized, fully_implicit or varying_implicit\n"; return 1; }

    const std::string runs_file = out_prefix + "_runs.csv";
    const std::string dims_file = out_prefix + "_accel_dims.csv";
    for (const std::string &fn : {runs_file, dims_file}){
        if (std::filesystem::exists(fn)){
            std::cerr << "refusing to overwrite existing file " << fn << std::endl;
            return 2;
        }
    }
    // optional (env CI_DUMP_SOLUTIONS=1): full-precision primal solutions of all solvers, for bitwise comparisons
    const bool dump = std::getenv("CI_DUMP_SOLUTIONS") && std::string(std::getenv("CI_DUMP_SOLUTIONS")) == "1";
    const std::string sol_file = out_prefix + "_solutions.txt";
    if (dump && std::filesystem::exists(sol_file)){
        std::cerr << "refusing to overwrite existing file " << sol_file << std::endl;
        return 2;
    }
    std::ofstream fs;
    if (dump){ fs.open(sol_file); fs << std::setprecision(17); }
    // bench_svd_alt only: alternate NV library variants between repetitions (each group of NV repetitions in random
    // order) and write per-variant means to <prefix>_alt3.csv. Variants: 0 = original LU kernel and original
    // accelerated blocked LU; 1 = cp_opt kernel, original blocked LU; 2 = cp_opt kernel, optimized blocked LU and Pr
    // applications (cpopt/blocked_lu_opt.cpp).
#ifdef CI_LU_SWITCH
    const bool alt = true;
#else
    const bool alt = false;
#endif
    constexpr int NV = 3;
    const std::string alt_file = out_prefix + "_alt3.csv";
    if (alt && std::filesystem::exists(alt_file)){
        std::cerr << "refusing to overwrite existing file " << alt_file << std::endl;
        return 2;
    }
    std::ofstream fa;
    if (alt){
        fa.open(alt_file);
        fa << "problem,seed,status,reps_per_kernel";
        for (const char *v : {"orig", "cpopt", "cpopt_blk"})
            for (const char *k : {"t_expl", "t_reform", "t_accel", "t_impl", "lu_reform", "lu_accel"}) fa << "," << k << "_" << v;
        fa << "\n";
    }
    std::mt19937 coin(777);
    std::ofstream f(runs_file), fd(dims_file);
    f << "problem,seed,sampler,kappa_target,K,nu,nx,ng,ng_ineq,nz,nv,"
         "condD_k0,condD_max,sminD_min,rankD_impl_min,rankD_full,"
         "status,ret_expl,ret_reform,ret_accel,ret_impl,"
         "t_expl,t_reform,t_accel,t_impl,tmin_expl,tmin_reform,tmin_accel,tmin_impl,"
         "lu_reform,lu_accel,diff_impl,diff_accel,"
         "kkt_size,ref_resid,err_reform,err_accel,err_impl,kkt_n,kkt_m,kkt_npos,kkt_nneg,kkt_nzero,kkt_cond\n";
    fd << "problem,seed,k,K,nu_accel,nx,ng_accel,nu_true,nz,ng_true,nv,gamma,nc,rho1,rho2,rho\n";
    f << std::setprecision(6);

    std::mt19937 rng(12345);   // solver order / sampler order shuffling (fixed seed: reproducible)
    std::array<int, 4> order = {0, 1, 2, 3};
    auto t_start = std::chrono::steady_clock::now();
    for (int p = -nb_warmup; p < nb_problems; ++p){
        const unsigned long seed = (p >= 0) ? first_seed + p : 900000 + (unsigned long)(-p);
        std::vector<int> sorder(samplers.size());
        for (size_t i = 0; i < sorder.size(); ++i) sorder[i] = i;
        std::shuffle(sorder.begin(), sorder.end(), rng);
        for (int si : sorder){
            const SamplerSpec &S = samplers[si];
            srand(seed);
            ::test::global_gen().seed(seed);
            bm.svd_sampler = S.svd; bm.svd_kappa = S.kappa; bm.problem_seed = seed;
            bm.ClearOptionals();
            bm.Randomize();

            Eigen::VectorXd w_ref; double ref_resid = -1.; int kkt_size = -1;
            if (with_ref) bm.ReferenceSolution(w_ref, ref_resid, kkt_size);

            long ns[4] = {0, 0, 0, 0}, nsmin[4] = {LONG_MAX, LONG_MAX, LONG_MAX, LONG_MAX};
            int ret[4] = {-999, -999, -999, -999};
            std::string status = "ok";
            long ns_v[NV][4] = {}, lu_v[NV][2] = {};
            int reps_v[NV] = {};
            std::array<int, NV> vorder = {0, 1, 2};
            for (int rep = 0; rep < nb_reps && status == "ok"; ++rep){
                std::shuffle(order.begin(), order.end(), rng);
                if (rep % NV == 0) std::shuffle(vorder.begin(), vorder.end(), coin);
                const int kv = alt ? vorder[rep % NV] : 0;
#ifdef CI_LU_SWITCH
                fatrop::ci_lu_use_cpopt = (kv >= 1);
                fatrop::ci_blocked_opt = (kv == 2);
#endif
                reps_v[kv]++;
                try {
                    for (int idx : order){
                        const long lu0_r = bm.solver_reform.value().duration_lu_factorization.count();
                        const long lu0_a = bm.solver_accel.value().duration_lu_factorization.count();
                        auto t0 = std::chrono::steady_clock::now();
                        Index r;
                        if (idx == 0) r = bm.solver_expl.value().solve(bm.info_expl.value(), bm.jacobian_expl.value(), bm.hessian_expl.value(), bm.D_x_expl.value(), bm.D_s_expl.value(), bm.rhs_x_expl.value(), bm.rhs_g_expl.value(), bm.x_expl.value(), bm.mult_expl.value());
                        else if (idx == 1) r = bm.solver_reform.value().solve(bm.info_reform.value(), bm.jacobian_reform.value(), bm.hessian_reform.value(), bm.D_x_reform.value(), bm.D_s_reform.value(), bm.rhs_x_reform.value(), bm.rhs_g_reform.value(), bm.x_reform.value(), bm.mult_reform.value());
                        else if (idx == 2) r = bm.solver_accel.value().solve(bm.info_accel.value(), bm.jacobian_accel.value(), bm.hessian_accel.value(), bm.D_x_accel.value(), bm.D_s_accel.value(), bm.rhs_x_accel.value(), bm.rhs_g_accel.value(), bm.x_accel.value(), bm.mult_accel.value());
                        else r = bm.solver_impl.value().solve(bm.info_impl.value(), bm.jacobian_impl.value(), bm.hessian_impl.value(), bm.D_x_impl.value(), bm.D_s_impl.value(), bm.rhs_x_impl.value(), bm.rhs_g_impl.value(), bm.x_impl.value(), bm.mult_impl.value());
                        auto t1 = std::chrono::steady_clock::now();
                        long d = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
                        ns[idx] += d; nsmin[idx] = std::min(nsmin[idx], d); ret[idx] = r;
                        ns_v[kv][idx] += d;
                        lu_v[kv][0] += bm.solver_reform.value().duration_lu_factorization.count() - lu0_r;
                        lu_v[kv][1] += bm.solver_accel.value().duration_lu_factorization.count() - lu0_a;
                    }
                } catch (const std::exception &e){
                    status = "exception:" + Sanitize(e.what());
                    break;
                }
                for (int i = 0; i < 4; ++i){
                    if (ret[i] != LinsolReturnFlag::SUCCESS){ status = "flag"; }
                }
            }
            if (p < 0) continue;   // warm-up

            // the solver-internal LU durations accumulate over the repetitions of this problem (new solvers per problem)
            const int reps_done = nb_reps;
            Index rankD_min = 1 << 30; bool rankD_full = true;
            for (Index k = 0; k < bm.K - 1; ++k){
                const Index ne = bm.nx[k + 1] - bm.nz[k];
                const Index rD = bm.jacobian_impl.value().J_ranks[k] - ne;
                rankD_min = std::min(rankD_min, rD);
                if (rD != std::min(bm.nv[k], bm.nz[k])) rankD_full = false;
            }
            double condD_max = 0., sminD_min = std::numeric_limits<double>::infinity();
            for (double c : bm.condD) condD_max = std::max(condD_max, c);
            for (double s : bm.sminD) sminD_min = std::min(sminD_min, s);
            const double condD_k0 = bm.condD.empty() ? -1. : bm.condD[0];

            double diff_impl = -1, diff_accel = -1, err_reform = -1, err_accel = -1, err_impl = -1;
            if (status == "ok"){
                diff_impl = bm.RelativeDifferenceToReformulated(bm.info_impl.value(), bm.x_impl.value());
                diff_accel = bm.RelativeDifferenceToReformulated(bm.info_accel.value(), bm.x_accel.value());
                if (with_ref){
                    err_reform = bm.RelativeErrorToReference(bm.info_reform.value(), bm.x_reform.value(), w_ref);
                    err_accel = bm.RelativeErrorToReference(bm.info_accel.value(), bm.x_accel.value(), w_ref);
                    err_impl = bm.RelativeErrorToReference(bm.info_impl.value(), bm.x_impl.value(), w_ref);
                }
            }
            auto avg = [&](int i){ return status == "ok" ? ns[i] / reps_done : -1L; };
            auto mn = [&](int i){ return status == "ok" ? nsmin[i] : -1L; };
            f << p << "," << seed << "," << S.name << "," << S.kappa << "," << bm.K << "," << bm.nu[0] << "," << bm.nx[0] << ","
              << bm.ng[0] << "," << bm.ng_ineq[0] << "," << bm.nz[0] << "," << bm.nv[0] << ","
              << condD_k0 << "," << condD_max << "," << sminD_min << "," << (bm.K > 1 ? rankD_min : -1) << "," << rankD_full << ","
              << status << "," << ret[0] << "," << ret[1] << "," << ret[2] << "," << ret[3] << ","
              << avg(0) << "," << avg(1) << "," << avg(2) << "," << avg(3) << ","
              << mn(0) << "," << mn(1) << "," << mn(2) << "," << mn(3) << ","
              << (status == "ok" ? bm.solver_reform.value().duration_lu_factorization.count() / reps_done : -1L) << ","
              << (status == "ok" ? bm.solver_accel.value().duration_lu_factorization.count() / reps_done : -1L) << ","
              << diff_impl << "," << diff_accel << ","
              << kkt_size << "," << ref_resid << "," << err_reform << "," << err_accel << "," << err_impl << ","
              << bm.kkt_n << "," << bm.kkt_m << "," << bm.kkt_npos << "," << bm.kkt_nneg << "," << bm.kkt_nzero << "," << bm.kkt_cond << "\n";
            f.flush();
            if (alt){
                fa << p << "," << seed << "," << status << "," << std::min(reps_v[0], std::min(reps_v[1], reps_v[2]));
                for (int v = 0; v < NV; ++v){
                    const long nr = std::max(1, reps_v[v]);
                    for (int i = 0; i < 4; ++i) fa << "," << (status == "ok" ? ns_v[v][i] / nr : -1L);
                    fa << "," << (status == "ok" ? lu_v[v][0] / nr : -1L) << "," << (status == "ok" ? lu_v[v][1] / nr : -1L);
                }
                fa << "\n";
                fa.flush();
            }
            if (dump){
                // one line per solver: problem, sampler, solver, return flag, then x (empty if the solver did not run)
                const char *names[4] = {"expl", "reform", "accel", "impl"};
                const VecRealAllocated *xs[4] = {&bm.x_expl.value(), &bm.x_reform.value(), &bm.x_accel.value(), &bm.x_impl.value()};
                for (int i = 0; i < 4; ++i){
                    fs << p << "," << S.name << "," << names[i] << "," << ret[i] << ",";
                    if (ret[i] != -999) for (Index j = 0; j < xs[i]->m(); ++j) fs << (j ? " " : "") << (*xs[i])(j);
                    fs << "\n";
                }
            }
            if (!S.svd && status == "ok"){
                const auto &sa = bm.solver_accel.value();
                for (Index k = 0; k < bm.K; ++k){
                    const Index nzk = (k < bm.K - 1) ? bm.nz[k] : 0, nvk = (k < bm.K - 1) ? bm.nv[k] : 0;
                    const Index nu_a = bm.info_accel->dims.number_of_controls[k], ng_a = bm.info_accel->dims.number_of_eq_constraints[k];
                    fd << p << "," << seed << "," << k << "," << bm.K << "," << nu_a << "," << bm.nx[k] << "," << ng_a << ","
                       << nu_a - nzk << "," << nzk << "," << ng_a - nvk << "," << nvk << ","
                       << sa.gamma[k] << "," << sa.gamma[k] - ng_a << ","
                       << ((k < bm.K - 1) ? sa.rho1[k] : -1) << "," << sa.rho2[k] << "," << sa.rho[k] << "\n";
                }
            }
        }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::cout << "problem " << p + 1 << "/" << nb_problems << "  elapsed " << std::fixed << std::setprecision(1) << el << " s\n" << std::flush;
    }
    return 0;
}
