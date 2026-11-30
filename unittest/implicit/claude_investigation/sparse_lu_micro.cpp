// Microbenchmark: block-wise LU of the accelerated solver vs. dense and sparse LU codes.
//
// Family A ("accel"): the matrix the accelerated solver factorizes at stage k (square, full-rank case):
//     A = [ G_u  0   ]   rows: ng_true path constraints, nf implicit-dynamics constraints (no carried constraints)
//         [ M_u  M_z ]   cols: nu_true controls u, nz implicit states z (the reformulation's extra controls)
//   with w = nx + 1 right-hand sides B = constraint Jacobian w.r.t. [x; 1]; the recursion needs X = A^-1 B.
//   fatrop_blocked = AugSystemSolver<AcceleratedOcpType>::fatrop_lu_fact_blocked_transposed + trsm_rlnn,
//   fatrop_plain   = fatrop_lu_fact_transposed (reformulated solver) + trsm_rlnn, both on At = [A^T; B^T].
// Family J ("J"): J = [D C; 0 -I] (nz implicit, ne explicit states, square D) with w = nu + nx + 1 right-hand sides
//   (X = J^-1 BAbt^T); fatrop_Donly = the elimination of AugSystemSolver<ImplicitOcpType>::PreProcess (LU of D only).
//
// Times: symbolic analysis (once per sparsity pattern), numeric factorization, solve (all w right-hand sides).
// usage: sparse_lu_micro <out.csv> [nb_instances=8] [nb_reps=200]
#include "fatrop/linear_algebra/linear_algebra.hpp"
#include "fatrop/linear_algebra/lu_factorization.hpp"
#include "fatrop/ocp/aug_system_solver.hpp"
#include "fatrop/ocp/dims.hpp"
#include "fatrop/ocp/problem_info.hpp"
#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include <Eigen/SparseLU>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

extern "C" {
#include <klu.h>
#include <umfpack.h>
#include <slu_ddefs.h>
#include <dmumps_c.h>
#include <mpi.h>
}

using namespace fatrop;
using Clock = std::chrono::steady_clock;
static double ns_since(Clock::time_point t0) { return std::chrono::duration<double, std::nano>(Clock::now() - t0).count(); }
static double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n == 0 ? -1 : (n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]));
}

struct Config
{
    std::string family, name;
    int n1r, n1c, n2r, n2c; // A: G_u is n1r x n1c (ng_true x nu_true), [M_u M_z] has n2r rows, M_z has n2c cols (nz)
                            // J: n1r = n1c = nz (D), n2r = n2c = ne
    int w;                  // number of right-hand sides
};

struct Problem
{
    int n, w;
    Eigen::MatrixXd A, B;      // dense, column major
    std::vector<int> Ap, Ai;   // CSC pattern (exact zeros dropped)
    std::vector<double> Ax;
    std::vector<int> irn, jcn; // COO, 1-based (MUMPS)
};

static Problem MakeProblem(const Config &c, std::mt19937_64 &g)
{
    std::uniform_real_distribution<double> U(-1., 1.);
    Problem P;
    P.n = c.n1r + c.n2r;
    P.w = c.w;
    if (c.n1c + c.n2c != P.n) throw std::runtime_error("config is not square");
    P.A = Eigen::MatrixXd::Zero(P.n, P.n);
    if (c.family == "accel")
    {
        for (int i = 0; i < P.n; ++i)
            for (int j = 0; j < P.n; ++j)
                if (!(i < c.n1r && j >= c.n1c)) P.A(i, j) = U(g); // zero block: path constraints do not depend on z
    }
    else
    {
        for (int i = 0; i < c.n1r; ++i)
            for (int j = 0; j < P.n; ++j) P.A(i, j) = U(g); // [D C]
        for (int i = c.n1r; i < P.n; ++i) P.A(i, i) = -1.;  // [0 -I]
    }
    P.B = Eigen::MatrixXd(P.n, P.w);
    for (int i = 0; i < P.n; ++i)
        for (int j = 0; j < P.w; ++j) P.B(i, j) = U(g);
    P.Ap.push_back(0);
    for (int j = 0; j < P.n; ++j)
    {
        for (int i = 0; i < P.n; ++i)
            if (P.A(i, j) != 0.)
            {
                P.Ai.push_back(i);
                P.Ax.push_back(P.A(i, j));
                P.irn.push_back(i + 1);
                P.jcn.push_back(j + 1);
            }
        P.Ap.push_back(P.Ai.size());
    }
    return P;
}

struct Result
{
    std::string method;
    double t_sym = 0, t_fact = 0, t_solve = 0, resid = -1;
    int ok = 1;
};

static double Resid(const Problem &P, const Eigen::MatrixXd &X)
{
    double nA = P.A.cwiseAbs().rowwise().sum().maxCoeff();
    return (P.A * X - P.B).cwiseAbs().maxCoeff() / (nA * X.cwiseAbs().maxCoeff() + P.B.cwiseAbs().maxCoeff());
}

// ---------------------------------------------------------------- fatrop / BLASFEO dense paths
static void FillAt(const Problem &P, MatRealAllocated &At)
{
    // At = [A^T; B^T]  ((n + w) x n), as Ggt_stripe in the recursion (rows: controls, then [x; 1])
    for (int i = 0; i < P.n; ++i)
        for (int j = 0; j < P.n; ++j) At(i, j) = P.A(j, i);
    for (int l = 0; l < P.w; ++l)
        for (int j = 0; j < P.n; ++j) At(P.n + l, j) = P.B(j, l);
}

static Result RunFatropBlocked(const Config &c, const Problem &P, int R)
{
    // stage 0 of a K = 2 problem: nu = nu_true + nz controls, nx = w - 1 states, ng = ng_true + nf constraints
    const int nu = P.n, nx = P.w - 1, ng = P.n;
    ProblemDims dims(2, std::vector<Index>{nu, 0}, std::vector<Index>{nx, 1}, std::vector<Index>{ng, 0},
                     std::vector<Index>{0, 0});
    ProblemInfo info(dims);
    AugSystemSolver<AcceleratedOcpType> S(info);
    S.set_nb_of_zk_vars(c.n2c);
    S.set_nb_of_dynamics_constraints(c.n2r);
    MatRealAllocated At0(nu + nx + 1, ng), At(nu + nx + 1, ng), Out(nu + nx + 1, ng);
    FillAt(P, At0);
    Result r;
    r.method = "fatrop_blocked";
    std::vector<double> tf, ts;
    for (int rep = 0; rep < R; ++rep)
    {
        gecp(nu + nx + 1, ng, At0, 0, 0, At, 0, 0);
        S.gamma[0] = ng;
        auto t0 = Clock::now();
        S.fatrop_lu_fact_blocked_transposed(dims, 0, &At.mat(), true);
        tf.push_back(ns_since(t0));
        const int rank = S.rho[0];
        if (rank != P.n) r.ok = 0;
        t0 = Clock::now();
        trsm_rlnn(nu - rank + nx + 1, rank, -1.0, At, 0, 0, At, rank, 0, Out, 0, 0);
        ts.push_back(ns_since(t0));
    }
    r.t_fact = median(tf);
    r.t_solve = median(ts);
    return r;
}

static Result RunFatropPlain(const Problem &P, int R)
{
    const int nu = P.n, nx = P.w - 1, m = P.n;
    MatRealAllocated At0(nu + nx + 1, m), At(nu + nx + 1, m), Out(nu + nx + 1, m);
    PermutationMatrix Pl(nu + nx + 1), Pr(nu + nx + 1);
    FillAt(P, At0);
    Result r;
    r.method = "fatrop_plain";
    std::vector<double> tf, ts;
    for (int rep = 0; rep < R; ++rep)
    {
        gecp(nu + nx + 1, m, At0, 0, 0, At, 0, 0);
        Index rank;
        auto t0 = Clock::now();
        fatrop_lu_fact_transposed(m, nu + nx + 1, nu, rank, &At.mat(), Pl, Pr);
        tf.push_back(ns_since(t0));
        if (rank != P.n) r.ok = 0;
        t0 = Clock::now();
        trsm_rlnn(nu - rank + nx + 1, rank, -1.0, At, 0, 0, At, rank, 0, Out, 0, 0);
        ts.push_back(ns_since(t0));
    }
    r.t_fact = median(tf);
    r.t_solve = median(ts);
    return r;
}

// AugSystemSolver<ImplicitOcpType>::PreProcess for a square, full-rank D (nv = nz = r), w = nu + nx + 1 rows
static Result RunFatropDonly(const Config &c, const Problem &P, int R)
{
    const int nz = c.n1r, ne = c.n2r, n = P.n, w = P.w;
    MatRealAllocated Jt(n, n), Jt_LU(n, n), scratch(n, n), BAbt0(w, n), BAbt(w, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) Jt(i, j) = P.A(j, i);
    for (int l = 0; l < w; ++l)
        for (int j = 0; j < n; ++j) BAbt0(l, j) = P.B(j, l);
    PermutationMatrix Pl(n), Pr(n);
    Result r;
    r.method = "fatrop_Donly";
    std::vector<double> tf, ts;
    for (int rep = 0; rep < R; ++rep)
    {
        gecp(w, n, BAbt0, 0, 0, BAbt, 0, 0);
        Index rank;
        auto t0 = Clock::now();
        gecp(nz, nz, Jt, 0, 0, Jt_LU, 0, 0);
        lu_fact_transposed(nz, nz, nz, rank, Jt_LU, Pl, Pr, 1e-5);
        tf.push_back(ns_since(t0));
        if (rank != nz) r.ok = 0;
        t0 = Clock::now();
        if (ne > 0) gemm_nn(w, nz, ne, 1.0, BAbt, 0, nz, Jt, nz, 0, 1.0, BAbt, 0, 0, BAbt, 0, 0);
        Pl.apply_on_cols(rank, &BAbt.mat());
        getr(nz, nz, Jt_LU, 0, 0, scratch, 0, 0);
        scratch.mat().use_dA = 0;
        trsm_rltu(w, rank, 1.0, scratch, 0, 0, BAbt, 0, 0, BAbt, 0, 0);
        trsm_rutn(w, rank, -1.0, scratch, 0, 0, BAbt, 0, 0, BAbt, 0, 0);
        ts.push_back(ns_since(t0));
    }
    r.t_fact = median(tf);
    r.t_solve = median(ts);
    return r;
}

static Result RunBlasfeoGetrf(const Problem &P, int R)
{
    const int n = P.n, w = P.w;
    MatRealAllocated A0(n, n), A(n, n), B0(n, w), B(n, w);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) A0(i, j) = P.A(i, j);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < w; ++j) B0(i, j) = P.B(i, j);
    std::vector<int> ipiv(n);
    Result r;
    r.method = "blasfeo_getrf";
    std::vector<double> tf, ts;
    for (int rep = 0; rep < R; ++rep)
    {
        gecp(n, n, A0, 0, 0, A, 0, 0);
        gecp(n, w, B0, 0, 0, B, 0, 0);
        auto t0 = Clock::now();
        blasfeo_dgetrf_rp(n, n, &A.mat(), 0, 0, &A.mat(), 0, 0, ipiv.data());
        tf.push_back(ns_since(t0));
        t0 = Clock::now();
        blasfeo_drowpe(n, ipiv.data(), &B.mat());
        blasfeo_dtrsm_llnu(n, w, 1.0, &A.mat(), 0, 0, &B.mat(), 0, 0, &B.mat(), 0, 0);
        blasfeo_dtrsm_lunn(n, w, 1.0, &A.mat(), 0, 0, &B.mat(), 0, 0, &B.mat(), 0, 0);
        ts.push_back(ns_since(t0));
    }
    Eigen::MatrixXd X(n, w);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < w; ++j) X(i, j) = B(i, j);
    r.resid = Resid(P, X);
    r.t_fact = median(tf);
    r.t_solve = median(ts);
    return r;
}

static Result RunEigenDense(const Problem &P, int R)
{
    Eigen::PartialPivLU<Eigen::MatrixXd> lu(P.n);
    Eigen::MatrixXd X(P.n, P.w);
    Result r;
    r.method = "eigen_dense_pplu";
    std::vector<double> tf, ts;
    for (int rep = 0; rep < R; ++rep)
    {
        auto t0 = Clock::now();
        lu.compute(P.A); // includes the copy of A
        tf.push_back(ns_since(t0));
        t0 = Clock::now();
        X.noalias() = lu.solve(P.B);
        ts.push_back(ns_since(t0));
    }
    r.resid = Resid(P, X);
    r.t_fact = median(tf);
    r.t_solve = median(ts);
    return r;
}

// ---------------------------------------------------------------- sparse codes
static Result RunEigenSparse(const Problem &P, int R)
{
    Eigen::Map<const Eigen::SparseMatrix<double>> Sm(P.n, P.n, P.Ax.size(), P.Ap.data(), P.Ai.data(), P.Ax.data());
    Eigen::SparseMatrix<double> S = Sm;
    Result r;
    r.method = "eigen_SparseLU";
    std::vector<double> tsym, tf, ts;
    Eigen::MatrixXd X(P.n, P.w);
    for (int rep = 0; rep < std::max(5, R / 10); ++rep)
    {
        Eigen::SparseLU<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>> lu;
        auto t0 = Clock::now();
        lu.analyzePattern(S);
        tsym.push_back(ns_since(t0));
    }
    Eigen::SparseLU<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>> lu;
    lu.analyzePattern(S);
    for (int rep = 0; rep < R; ++rep)
    {
        auto t0 = Clock::now();
        lu.factorize(S);
        tf.push_back(ns_since(t0));
        if (lu.info() != Eigen::Success) r.ok = 0;
        t0 = Clock::now();
        X.noalias() = lu.solve(P.B);
        ts.push_back(ns_since(t0));
    }
    r.resid = Resid(P, X);
    r.t_sym = median(tsym);
    r.t_fact = median(tf);
    r.t_solve = median(ts);
    return r;
}

static std::vector<Result> RunKLU(const Problem &P, int R)
{
    klu_common Common;
    klu_defaults(&Common);
    int *Ap = const_cast<int *>(P.Ap.data()), *Ai = const_cast<int *>(P.Ai.data());
    double *Ax = const_cast<double *>(P.Ax.data());
    Result r, rr;
    r.method = "klu";
    rr.method = "klu_refactor";
    std::vector<double> tsym, tf, ts, trf;
    for (int rep = 0; rep < std::max(5, R / 10); ++rep)
    {
        auto t0 = Clock::now();
        klu_symbolic *Sy = klu_analyze(P.n, Ap, Ai, &Common);
        tsym.push_back(ns_since(t0));
        klu_free_symbolic(&Sy, &Common);
    }
    klu_symbolic *Sy = klu_analyze(P.n, Ap, Ai, &Common);
    std::vector<double> X(P.n * P.w);
    klu_numeric *Nu = nullptr;
    for (int rep = 0; rep < R; ++rep)
    {
        if (Nu) klu_free_numeric(&Nu, &Common);
        auto t0 = Clock::now();
        Nu = klu_factor(Ap, Ai, Ax, Sy, &Common);
        tf.push_back(ns_since(t0));
        if (!Nu) { r.ok = 0; break; }
        std::copy(P.B.data(), P.B.data() + P.n * P.w, X.begin());
        t0 = Clock::now();
        klu_solve(Sy, Nu, P.n, P.w, X.data(), &Common);
        ts.push_back(ns_since(t0));
        // refactor: same pivot sequence, new values (here: the same values), no pivoting -> not rank revealing
        t0 = Clock::now();
        if (!klu_refactor(Ap, Ai, Ax, Sy, Nu, &Common)) rr.ok = 0;
        trf.push_back(ns_since(t0));
    }
    r.resid = Resid(P, Eigen::Map<Eigen::MatrixXd>(X.data(), P.n, P.w));
    rr.resid = r.resid;
    if (Nu) klu_free_numeric(&Nu, &Common);
    klu_free_symbolic(&Sy, &Common);
    r.t_sym = median(tsym);
    r.t_fact = median(tf);
    r.t_solve = median(ts);
    rr.t_sym = r.t_sym;
    rr.t_fact = median(trf);
    rr.t_solve = r.t_solve;
    return {r, rr};
}

static Result RunUMFPACK(const Problem &P, int R)
{
    double Control[UMFPACK_CONTROL], Info[UMFPACK_INFO];
    umfpack_di_defaults(Control);
    Control[UMFPACK_IRSTEP] = 0; // no iterative refinement (the recursion does none either)
    const int *Ap = P.Ap.data(), *Ai = P.Ai.data();
    const double *Ax = P.Ax.data();
    Result r;
    r.method = "umfpack";
    std::vector<double> tsym, tf, ts;
    for (int rep = 0; rep < std::max(5, R / 10); ++rep)
    {
        void *Sy;
        auto t0 = Clock::now();
        umfpack_di_symbolic(P.n, P.n, Ap, Ai, Ax, &Sy, Control, Info);
        tsym.push_back(ns_since(t0));
        umfpack_di_free_symbolic(&Sy);
    }
    void *Sy;
    umfpack_di_symbolic(P.n, P.n, Ap, Ai, Ax, &Sy, Control, Info);
    std::vector<double> X(P.n * P.w), W(5 * P.n);
    std::vector<int> Wi(P.n);
    for (int rep = 0; rep < R; ++rep)
    {
        void *Nu;
        auto t0 = Clock::now();
        int st = umfpack_di_numeric(Ap, Ai, Ax, Sy, &Nu, Control, Info);
        tf.push_back(ns_since(t0));
        if (st != UMFPACK_OK) r.ok = 0;
        t0 = Clock::now();
        for (int j = 0; j < P.w; ++j) // UMFPACK solves one right-hand side at a time
            umfpack_di_wsolve(UMFPACK_A, Ap, Ai, Ax, X.data() + j * P.n, P.B.data() + j * P.n, Nu, Control, Info,
                              Wi.data(), W.data());
        ts.push_back(ns_since(t0));
        umfpack_di_free_numeric(&Nu);
    }
    umfpack_di_free_symbolic(&Sy);
    r.resid = Resid(P, Eigen::Map<Eigen::MatrixXd>(X.data(), P.n, P.w));
    r.t_sym = median(tsym);
    r.t_fact = median(tf);
    r.t_solve = median(ts);
    return r;
}

static Result RunSuperLU(const Problem &P, int R)
{
    Result r;
    r.method = "superlu";
    superlu_options_t options;
    set_default_options(&options);
    options.ColPerm = COLAMD;
    std::vector<double> a(P.Ax);
    std::vector<int_t> asub(P.Ai.begin(), P.Ai.end()), xa(P.Ap.begin(), P.Ap.end());
    SuperMatrix A, AC, L, U, B;
    dCreate_CompCol_Matrix(&A, P.n, P.n, a.size(), a.data(), asub.data(), xa.data(), SLU_NC, SLU_D, SLU_GE);
    std::vector<int> perm_c(P.n), perm_r(P.n), etree(P.n);
    SuperLUStat_t stat;
    StatInit(&stat);
    std::vector<double> tsym, tf, ts;
    for (int rep = 0; rep < std::max(5, R / 10); ++rep)
    {
        auto t0 = Clock::now();
        get_perm_c(options.ColPerm, &A, perm_c.data());
        sp_preorder(&options, &A, perm_c.data(), etree.data(), &AC);
        tsym.push_back(ns_since(t0));
        Destroy_CompCol_Permuted(&AC);
    }
    get_perm_c(options.ColPerm, &A, perm_c.data());
    sp_preorder(&options, &A, perm_c.data(), etree.data(), &AC);
    const int panel_size = sp_ienv(1), relax = sp_ienv(2);
    std::vector<double> X(P.n * P.w);
    dCreate_Dense_Matrix(&B, P.n, P.w, X.data(), P.n, SLU_DN, SLU_D, SLU_GE);
    for (int rep = 0; rep < R; ++rep)
    {
        GlobalLU_t Glu;
        int_t info = 0;
        auto t0 = Clock::now();
        dgstrf(&options, &AC, relax, panel_size, etree.data(), NULL, 0, perm_c.data(), perm_r.data(), &L, &U, &Glu,
               &stat, &info);
        tf.push_back(ns_since(t0));
        if (info != 0) { r.ok = 0; break; }
        std::copy(P.B.data(), P.B.data() + P.n * P.w, X.begin());
        int info2 = 0;
        t0 = Clock::now();
        dgstrs(NOTRANS, &L, &U, perm_c.data(), perm_r.data(), &B, &stat, &info2);
        ts.push_back(ns_since(t0));
        Destroy_SuperNode_Matrix(&L);
        Destroy_CompCol_Matrix(&U);
    }
    r.resid = Resid(P, Eigen::Map<Eigen::MatrixXd>(X.data(), P.n, P.w));
    Destroy_CompCol_Permuted(&AC);
    Destroy_SuperMatrix_Store(&A);
    Destroy_SuperMatrix_Store(&B);
    StatFree(&stat);
    r.t_sym = median(tsym);
    r.t_fact = median(tf);
    r.t_solve = median(ts);
    return r;
}

static Result RunMUMPS(const Problem &P, int R)
{
    Result r;
    r.method = "mumps";
    DMUMPS_STRUC_C id;
    std::vector<double> tsym, tf, ts;
    std::vector<int> irn(P.irn), jcn(P.jcn);
    std::vector<double> a(P.Ax), X(P.n * P.w);
    auto init = [&]() {
        id.comm_fortran = -987654; // USE_COMM_WORLD
        id.par = 1;
        id.sym = 0;
        id.job = -1;
        dmumps_c(&id);
        id.icntl[0] = -1; id.icntl[1] = -1; id.icntl[2] = -1; id.icntl[3] = 0; // silent
        id.n = P.n;
        id.nnz = a.size();
        id.irn = irn.data();
        id.jcn = jcn.data();
        id.a = a.data();
    };
    for (int rep = 0; rep < std::max(5, R / 10); ++rep)
    {
        init();
        id.job = 1;
        auto t0 = Clock::now();
        dmumps_c(&id);
        tsym.push_back(ns_since(t0));
        id.job = -2;
        dmumps_c(&id);
    }
    init();
    id.job = 1;
    dmumps_c(&id);
    for (int rep = 0; rep < R; ++rep)
    {
        id.job = 2;
        auto t0 = Clock::now();
        dmumps_c(&id);
        tf.push_back(ns_since(t0));
        if (id.infog[0] < 0) { r.ok = 0; break; }
        std::copy(P.B.data(), P.B.data() + P.n * P.w, X.begin());
        id.rhs = X.data();
        id.nrhs = P.w;
        id.lrhs = P.n;
        id.job = 3;
        t0 = Clock::now();
        dmumps_c(&id);
        ts.push_back(ns_since(t0));
    }
    r.resid = Resid(P, Eigen::Map<Eigen::MatrixXd>(X.data(), P.n, P.w));
    id.job = -2;
    dmumps_c(&id);
    r.t_sym = median(tsym);
    r.t_fact = median(tf);
    r.t_solve = median(ts);
    return r;
}

int main(int argc, char **argv)
{
    if (argc < 2) { std::cerr << "usage: sparse_lu_micro <out.csv> [nb_instances] [nb_reps]\n"; return 1; }
    const std::string out = argv[1];
    const int I = (argc > 2) ? std::atoi(argv[2]) : 8;
    const int R = (argc > 3) ? std::atoi(argv[3]) : 200;
    if (std::filesystem::exists(out)) { std::cerr << "refusing to overwrite " << out << "\n"; return 2; }
    int mpi_argc = 0; char **mpi_argv = nullptr;
    MPI_Init(&mpi_argc, &mpi_argv);
    std::ofstream f(out);
    f << "family,config,n,w,nnz,zero_frac,instance,method,t_sym_ns,t_fact_ns,t_solve_ns,resid,ok\n";
    // representative configurations (see REPORT.md: taken from the accelerated LU dimensions in the benchmark)
    // accel: {ng_true, nu_true, nf, nz, w = nx + 1};  J: {nz, nz, ne, ne, w = nu + nx + 1}
    std::vector<Config> cfgs = {
        {"accel", "A_small_5_5_5_5", 5, 5, 5, 5, 11},
        {"accel", "A_med_10_10_10_10", 10, 10, 10, 10, 26},
        {"accel", "A_med_15_15_15_15", 15, 15, 15, 15, 31},
        {"accel", "A_skew_8_20_20_8", 8, 20, 20, 8, 24},
        {"accel", "A_large_25_25_25_25", 25, 25, 25, 25, 41},
        {"accel", "A_max_30_30_30_30", 30, 30, 30, 30, 61},
        {"J", "J_small_5_5", 5, 5, 5, 5, 26},
        {"J", "J_med_15_15", 15, 15, 15, 15, 46},
        {"J", "J_large_30_30", 30, 30, 30, 30, 76},
    };
    std::mt19937_64 g(7);
    for (const Config &c : cfgs)
    {
        for (int inst = 0; inst < I; ++inst)
        {
            Problem P = MakeProblem(c, g);
            std::vector<Result> res;
            if (c.family == "accel")
            {
                res.push_back(RunFatropBlocked(c, P, R));
                res.push_back(RunFatropPlain(P, R));
            }
            else
            {
                res.push_back(RunFatropDonly(c, P, R));
                res.push_back(RunFatropPlain(P, R));
            }
            res.push_back(RunBlasfeoGetrf(P, R));
            res.push_back(RunEigenDense(P, R));
            res.push_back(RunEigenSparse(P, R));
            for (auto &x : RunKLU(P, R)) res.push_back(x);
            res.push_back(RunUMFPACK(P, R));
            res.push_back(RunSuperLU(P, R));
            res.push_back(RunMUMPS(P, std::max(20, R / 5)));
            const double zf = 1.0 - double(P.Ax.size()) / (double(P.n) * P.n);
            for (const Result &x : res)
                f << c.family << "," << c.name << "," << P.n << "," << P.w << "," << P.Ax.size() << "," << zf << ","
                  << inst << "," << x.method << "," << x.t_sym << "," << x.t_fact << "," << x.t_solve << "," << x.resid
                  << "," << x.ok << "\n";
            f.flush();
        }
        std::cout << "done " << c.name << std::endl;
    }
    MPI_Finalize();
    return 0;
}
