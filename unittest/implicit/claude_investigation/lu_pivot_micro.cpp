// Follow-up to Q2: can fatrop's scalar complete-pivoting LU (fatrop_lu_fact_transposed) be replaced by a faster kernel?
//
// Input exactly as in the reformulated / accelerated recursion: At = [A^T; B^T] (n x m), n = nu + w, m = gamma,
// pivot search restricted to the first n_max = nu rows (the controls), w = nx + 1 extra rows transformed along.
// A (gamma x nu) is the stage equality-constraint Jacobian w.r.t. [u; z]; the real shapes are mostly wide, sometimes
// tall, and sometimes row-rank deficient (see REPORT.md, Q2 reasoning step 1).
//
// Kernels (all produce fatrop's output format: lower part of At = U^T (pivots on the diagonal), strict upper part =
// unit L^T, bottom rows = B L^-T, Pl = constraint swaps, Pr = variable swaps, rank):
//   fatrop        fatrop_lu_fact_transposed (unmodified library routine)
//   cp_opt        same algorithm and same pivot sequence (same search order and tie-breaking), but on a column-major
//                 copy, with contiguous axpy updates and the pivot search fused into the update
//   pp_fast       BLASFEO dgetrf_rp (partial pivoting over the controls = rows of At) + dtrsm_runn for the bottom rows +
//                 diagonal rescaling to fatrop's format; if m > n_max or a pivot |u_ii| < tol, restore the input and
//                 fall back to the complete-pivoting kernel (fatrop's, or cp_opt for pp_fast_cpopt)
//   eigen_fullpiv Eigen::FullPivLU (complete pivoting, unblocked) on the top block + bottom-row transform; timing
//                 reference only (different output format, relative rank threshold)
// usage: lu_pivot_micro <out.csv> [nb_instances=10] [nb_reps=300]   (refuses to overwrite)
#include "fatrop/linear_algebra/linear_algebra.hpp"
#include "fatrop/linear_algebra/lu_factorization.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace fatrop;
using Clock = std::chrono::steady_clock;
static double ns_since(Clock::time_point t0) { return std::chrono::duration<double, std::nano>(Clock::now() - t0).count(); }
static double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n == 0 ? -1 : (n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]));
}

// ------------------------------------------------------------------ kernels
static void lu_cp_opt(int m, int n, int n_max, Index &rank, MAT *At, PermutationMatrix &Pl, PermutationMatrix &Pr,
                      double tol, std::vector<double> &buf)
{
    At->use_dA = 0;
    const int ld = n;
    buf.resize(size_t(n) * m);
    double *a = buf.data();
    blasfeo_unpack_dmat(n, m, At, 0, 0, a, ld);
    const int minmn = std::min(m, n_max);
    // first search: same order as fatrop's max_el (column outer, row inner, strict >, start at (0,0))
    int pr = 0, pc = 0;
    double pv = -1.;
    if (minmn > 0)
        for (int c = 0; c < m; ++c)
            for (int r = 0; r < n_max; ++r)
            {
                const double v = std::abs(a[r + size_t(c) * ld]);
                if (v > pv) { pv = v; pr = r; pc = c; }
            }
    int rk = 0;
    for (int i = 0; i < minmn; ++i)
    {
        if (pv < tol) break;
        if (pc != i) std::swap_ranges(a + size_t(i) * ld, a + size_t(i) * ld + n, a + size_t(pc) * ld); // all n rows
        Pl[i] = pc;
        if (pr != i)
            for (int c = 0; c < m; ++c) std::swap(a[i + size_t(c) * ld], a[pr + size_t(c) * ld]); // all m columns
        Pr[i] = pr;
        const double *ci = a + size_t(i) * ld;
        const double piv = ci[i];
        const bool search = (i + 1 < minmn);
        double best = -1.;
        int br = i + 1, bc = i + 1;
        for (int j = i + 1; j < m; ++j)
        {
            double *cj = a + size_t(j) * ld;
            const double L = cj[i] / piv;
            cj[i] = L;
            for (int r = i + 1; r < n; ++r) cj[r] -= L * ci[r];
            if (search)
                for (int r = i + 1; r < n_max; ++r)
                {
                    const double v = std::abs(cj[r]);
                    if (v > best) { best = v; br = r; bc = j; }
                }
        }
        pv = best; pr = br; pc = bc;
        rk = i + 1;
    }
    blasfeo_pack_dmat(n, m, a, ld, At, 0, 0);
    rank = rk;
}

// fallback: 0 = fast path accepted, 1 = tried and fell back (small pivot), 2 = not tried (m > n_max)
static void lu_pp_fast(int m, int n, int n_max, Index &rank, MAT *At, PermutationMatrix &Pl, PermutationMatrix &Pr,
                       double tol, MAT *save, std::vector<int> &ipiv, bool fb_cpopt, std::vector<double> &buf,
                       int &fallback)
{
    At->use_dA = 0;
    fallback = 2;
    if (m > 0 && m <= n_max)
    {
        blasfeo_dgecp(n, m, At, 0, 0, save, 0, 0);
        blasfeo_dgetrf_rp(n_max, m, At, 0, 0, At, 0, 0, ipiv.data());
        bool ok = true;
        for (int i = 0; i < m; ++i)
            if (!(std::abs(MATEL(At, i, i)) >= tol)) { ok = false; break; }
        if (ok)
        {
            if (n > n_max) blasfeo_dtrsm_runn(n - n_max, m, 1.0, At, 0, 0, At, n_max, 0, At, n_max, 0); // B U^-1
            // At_top = L' U' (BLASFEO: L' unit) = (L' D)(D^-1 U')  ->  fatrop: U^T = L' D, L^T = D^-1 U' (unit)
            for (int i = 0; i < m; ++i)
            {
                const double d = MATEL(At, i, i);
                for (int r = i + 1; r < n; ++r) MATEL(At, r, i) *= d;
                for (int c = i + 1; c < m; ++c) MATEL(At, i, c) /= d;
            }
            for (int i = 0; i < m; ++i) { Pr[i] = ipiv[i]; Pl[i] = i; }
            At->use_dA = 0;
            rank = m;
            fallback = 0;
            return;
        }
        blasfeo_dgecp(n, m, save, 0, 0, At, 0, 0);
        At->use_dA = 0;
        fallback = 1;
    }
    if (fb_cpopt) lu_cp_opt(m, n, n_max, rank, At, Pl, Pr, tol, buf);
    else fatrop_lu_fact_transposed(m, n, n_max, rank, At, Pl, Pr, tol);
}

// ------------------------------------------------------------------ problems
struct Config
{
    std::string name;
    int ng_true, nu_true, nf, nz, w;
    int rank_def;  // > 0: the last rank_def rows of A are combinations of the other rows
    double kappa;  // > 0: dense A = U diag(s) V^T, s log-spaced in [smax/kappa, smax] (no structural zeros)
};

static Eigen::MatrixXd Haar(int n, int r, std::mt19937_64 &g)
{
    std::normal_distribution<double> N(0., 1.);
    Eigen::MatrixXd G(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) G(i, j) = N(g);
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(G);
    Eigen::MatrixXd Q = qr.householderQ();
    Eigen::MatrixXd R = qr.matrixQR();
    for (int j = 0; j < n; ++j)
        if (R(j, j) < 0) Q.col(j) *= -1.;
    return Q.leftCols(r);
}

// returns At0 = [A^T; B^T] (n x m)
static Eigen::MatrixXd MakeAt(const Config &c, std::mt19937_64 &g)
{
    std::uniform_real_distribution<double> U(-1., 1.);
    const int gam = c.ng_true + c.nf, nu = c.nu_true + c.nz;
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(gam, nu);
    if (c.kappa > 0)
    {
        const int r = std::min(gam, nu);
        const double smax = (std::sqrt(double(gam)) + std::sqrt(double(nu))) / std::sqrt(3.);
        Eigen::VectorXd s(r);
        for (int i = 0; i < r; ++i) s(i) = smax * std::pow(c.kappa, -double(i) / std::max(1, r - 1));
        A = Haar(gam, r, g) * s.asDiagonal() * Haar(nu, r, g).transpose();
    }
    else
    {
        for (int i = 0; i < gam; ++i)
            for (int j = 0; j < nu; ++j)
                if (!(i < c.ng_true && j >= c.nu_true)) A(i, j) = U(g);
        for (int i = gam - c.rank_def; i < gam; ++i)
        {
            A.row(i).setZero();
            for (int k = 0; k < gam - c.rank_def; ++k) A.row(i) += U(g) * A.row(k) / std::sqrt(double(gam));
        }
    }
    Eigen::MatrixXd At0(nu + c.w, gam);
    At0.topRows(nu) = A.transpose();
    for (int i = 0; i < c.w; ++i)
        for (int j = 0; j < gam; ++j) At0(nu + i, j) = U(g);
    return At0;
}

static Eigen::MatrixXd ToEigen(MatRealAllocated &M, int n, int m)
{
    Eigen::MatrixXd E(n, m);
    blasfeo_unpack_dmat(n, m, &M.mat(), 0, 0, E.data(), n);
    return E;
}

// full-rank check of the fatrop format: Pvar * At0 * Pcon = [U^T; Bout] * L^T  (relative max-norm residual)
static double FactorResidual(const Eigen::MatrixXd &At0, const Eigen::MatrixXd &O, PermutationMatrix &Pl,
                             PermutationMatrix &Pr, int n_max, int m, int rank)
{
    if (rank != m) return -1.;
    const int n = At0.rows();
    Eigen::MatrixXd P = At0;
    for (int i = 0; i < rank; ++i) P.row(i).swap(P.row(Pr[i]));
    for (int i = 0; i < rank; ++i) P.col(i).swap(P.col(Pl[i]));
    Eigen::MatrixXd Lo = O, Lt = Eigen::MatrixXd::Identity(m, m);
    for (int r = 0; r < n_max; ++r)
        for (int c = r + 1; c < m; ++c) { Lt(r, c) = O(r, c); Lo(r, c) = 0.; }
    (void)n;
    return (P - Lo * Lt).cwiseAbs().maxCoeff() / At0.cwiseAbs().maxCoeff();
}

int main(int argc, char **argv)
{
    if (argc < 2) { std::cerr << "usage: lu_pivot_micro <out.csv> [nb_instances] [nb_reps]\n"; return 1; }
    const std::string out = argv[1];
    const int I = (argc > 2) ? std::atoi(argv[2]) : 10;
    const int R = (argc > 3) ? std::atoi(argv[3]) : 300;
    if (std::filesystem::exists(out)) { std::cerr << "refusing to overwrite " << out << "\n"; return 2; }
    const double tol = 1e-5; // lu_fact_tol, the library default
    // shapes from the measured accelerated-LU dimensions (gamma median 23-25, nu median 33-36, nx+1 median 29-31)
    std::vector<Config> cfgs = {
        {"wide_12x18_w16", 4, 10, 8, 8, 16, 0, 0},
        {"wide_24x35_w30", 8, 19, 16, 16, 30, 0, 0},
        {"wide_45x57_w50", 15, 27, 30, 30, 50, 0, 0},
        {"square_30x30_w30", 10, 10, 20, 20, 30, 0, 0},
        {"square_60x60_w61", 30, 30, 30, 30, 61, 0, 0},
        {"tall_40x30_w30", 15, 10, 25, 20, 30, 0, 0},
        {"rankdef6_24x35_w30", 8, 19, 16, 16, 30, 6, 0},
        {"kappa1e3_24x35_w30", 8, 19, 16, 16, 30, 0, 1e3},
        {"kappa1e4_24x35_w30", 8, 19, 16, 16, 30, 0, 1e4},
        {"kappa1e5_24x35_w30", 8, 19, 16, 16, 30, 0, 1e5},
        {"kappa1e6_24x35_w30", 8, 19, 16, 16, 30, 0, 1e6},
        {"kappa1e7_24x35_w30", 8, 19, 16, 16, 30, 0, 1e7},
    };
    std::ofstream f(out);
    f << "config,gamma,nu,w,instance,method,t_ns,rank,fallback,resid,same_as_fatrop,maxdiff_vs_fatrop\n";
    std::mt19937_64 g(11);
    for (const Config &c : cfgs)
    {
        const int m = c.ng_true + c.nf, nu = c.nu_true + c.nz, n = nu + c.w, n_max = nu;
        for (int inst = 0; inst < I; ++inst)
        {
            const Eigen::MatrixXd At0 = MakeAt(c, g);
            MatRealAllocated At(n, m), Save(n, m);
            const int np = std::max(n, m);
            PermutationMatrix Pl(np), Pr(np), Plf(np), Prf(np);
            std::vector<int> ipiv(np);
            std::vector<double> buf;
            Index rank = 0, rank_f = 0;
            int fb = -1;
            auto timeit = [&](auto &&kernel) {
                std::vector<double> t;
                for (int rep = 0; rep < R; ++rep)
                {
                    blasfeo_pack_dmat(n, m, const_cast<double *>(At0.data()), n, &At.mat(), 0, 0);
                    At.mat().use_dA = 0;
                    auto t0 = Clock::now();
                    kernel();
                    t.push_back(ns_since(t0));
                }
                return median(t);
            };
            // reference
            const double t_f = timeit([&] { fatrop_lu_fact_transposed(m, n, n_max, rank_f, &At.mat(), Plf, Prf, tol); });
            const Eigen::MatrixXd Of = ToEigen(At, n, m);
            auto row = [&](const std::string &meth, double t, Index rk, int fbk, double res, int same, double md) {
                f << c.name << "," << m << "," << nu << "," << c.w << "," << inst << "," << meth << "," << t << "," << rk
                  << "," << fbk << "," << res << "," << same << "," << md << "\n";
            };
            row("fatrop", t_f, rank_f, -1, FactorResidual(At0, Of, Plf, Prf, n_max, m, rank_f), 1, 0.);
            auto compare = [&](const Eigen::MatrixXd &O, Index rk, int &same) {
                same = (rk == rank_f);
                for (int i = 0; i < std::min<Index>(rk, rank_f); ++i)
                    if (Pl[i] != Plf[i] || Pr[i] != Prf[i]) same = 0;
                return (O - Of).cwiseAbs().maxCoeff();
            };
            // cp_opt
            {
                const double t = timeit([&] { lu_cp_opt(m, n, n_max, rank, &At.mat(), Pl, Pr, tol, buf); });
                const Eigen::MatrixXd O = ToEigen(At, n, m);
                int same;
                const double md = compare(O, rank, same);
                row("cp_opt", t, rank, -1, FactorResidual(At0, O, Pl, Pr, n_max, m, rank), same, md);
            }
            // pp_fast with both fallbacks
            for (int k = 0; k < 2; ++k)
            {
                const bool cpo = (k == 1);
                const double t = timeit([&] {
                    lu_pp_fast(m, n, n_max, rank, &At.mat(), Pl, Pr, tol, &Save.mat(), ipiv, cpo, buf, fb);
                });
                const Eigen::MatrixXd O = ToEigen(At, n, m);
                int same;
                const double md = compare(O, rank, same);
                row(cpo ? "pp_fast_cpopt" : "pp_fast", t, rank, fb, FactorResidual(At0, O, Pl, Pr, n_max, m, rank), same, md);
            }
            // Eigen FullPivLU (timing reference): factor top block, transform bottom rows
            {
                const Eigen::MatrixXd top = At0.topRows(n_max), bot = At0.bottomRows(c.w);
                Eigen::FullPivLU<Eigen::MatrixXd> lu(n_max, m);
                Index rk = 0;
                std::vector<double> t;
                for (int rep = 0; rep < R; ++rep)
                {
                    auto t0 = Clock::now();
                    lu.compute(top);
                    rk = lu.rank();
                    Eigen::MatrixXd Xt = (bot * lu.permutationQ()).leftCols(rk).transpose();
                    lu.matrixLU().topLeftCorner(rk, rk).triangularView<Eigen::Upper>().transpose().solveInPlace(Xt);
                    t.push_back(ns_since(t0));
                    if (Xt.size() && !std::isfinite(Xt(0, 0))) rk = -1;
                }
                row("eigen_fullpiv", median(t), rk, -1, -1., rk == rank_f, -1.);
            }
            f.flush();
        }
        std::cout << "done " << c.name << std::endl;
    }
    return 0;
}
