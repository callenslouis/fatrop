// Profiling and equivalence harness for the blocked LU of the accelerated solver, on real stage dimensions.
// For every stage configuration (taken from bench_svd *_accel_dims.csv files) it builds a real
// AugSystemSolver<AcceleratedOcpType>, fills its Ggt_stripe with random data that has the structural zero block
// (path constraints do not depend on z), and runs, interleaved repetition by repetition:
//   member_orig   the library member fatrop_lu_fact_blocked_transposed(..., true) with the original LU kernel
//   member_cpopt  the same member with the cp_opt kernel
//   replica       ci_blocked_lu_replica (cp_opt kernel)
//   opt           ci_blocked_lu_opt (cp_opt kernel)
// All outputs (whole Ggt_stripe, Pl1, Pr1, Pl_rank, Pl2, Pr2, rho1, rho2, rho) are compared bit for bit with member_orig.
// usage: blocked_lu_bench <out.csv> <max_configs> <reps> <dims.csv> [<dims.csv> ...]   (refuses to overwrite)
#include "blocked_lu_opt.hpp"
#include "fatrop/linear_algebra/linear_algebra.hpp"
#include "fatrop/ocp/problem_info.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fatrop { extern bool ci_lu_use_cpopt; }
using namespace fatrop;
using Clock = std::chrono::steady_clock;

struct Cfg { Index nu, nx, ng, nu_true, nz, ng_true, nv, gamma, nc; };

static std::vector<std::map<std::string, std::string>> ReadCsv(const std::string &fn)
{
    std::ifstream f(fn);
    std::string line;
    std::getline(f, line);
    std::vector<std::string> h;
    { std::stringstream ss(line); std::string x; while (std::getline(ss, x, ',')) h.push_back(x); }
    std::vector<std::map<std::string, std::string>> R;
    while (std::getline(f, line))
    {
        std::stringstream ss(line); std::string x; std::map<std::string, std::string> r; size_t i = 0;
        while (std::getline(ss, x, ',') && i < h.size()) r[h[i++]] = x;
        R.push_back(r);
    }
    return R;
}

struct Inst
{
    ProblemDims dims;
    ProblemInfo info;
    AugSystemSolver<AcceleratedOcpType> s;
    Inst(const Cfg &c)
        : dims(2, std::vector<Index>{c.nu, c.nu}, std::vector<Index>{c.nx, c.nx}, std::vector<Index>{c.ng, 0},
               std::vector<Index>{0, 0}),
          info(dims), s(info)
    {
        s.set_nb_of_zk_vars(c.nz);
        s.set_nb_of_dynamics_constraints(c.nv);
        s.gamma[0] = c.gamma;
    }
};

static std::vector<double> Unpack(MatRealAllocated &M)
{
    std::vector<double> a(size_t(M.m()) * M.n());
    blasfeo_unpack_dmat(M.m(), M.n(), &M.mat(), 0, 0, a.data(), M.m());
    return a;
}

static bool SameState(Inst &a, Inst &b)
{
    auto A = Unpack(a.s.Ggt_stripe[0]), B = Unpack(b.s.Ggt_stripe[0]);
    if (A.size() != B.size() || std::memcmp(A.data(), B.data(), A.size() * sizeof(double)) != 0) return false;
    if (a.s.rho1[0] != b.s.rho1[0] || a.s.rho2[0] != b.s.rho2[0] || a.s.rho[0] != b.s.rho[0]) return false;
    for (auto pm : {&AugSystemSolver<AcceleratedOcpType>::Pl1, &AugSystemSolver<AcceleratedOcpType>::Pr1,
                    &AugSystemSolver<AcceleratedOcpType>::Pl_rank, &AugSystemSolver<AcceleratedOcpType>::Pl2,
                    &AugSystemSolver<AcceleratedOcpType>::Pr2})
    {
        PermutationMatrix &p = (a.s.*pm)[0], &q = (b.s.*pm)[0];
        if (p.size() != q.size()) return false;
        for (Index i = 0; i < p.size(); ++i)
            if (p[i] != q[i]) return false;
    }
    return true;
}

int main(int argc, char **argv)
{
    if (argc < 5) { std::cerr << "usage: blocked_lu_bench <out.csv> <max_configs> <reps> <dims.csv>...\n"; return 1; }
    const std::string out = argv[1];
    const int maxc = std::atoi(argv[2]), R = std::atoi(argv[3]);
    if (std::filesystem::exists(out)) { std::cerr << "refusing to overwrite " << out << "\n"; return 2; }
    std::vector<Cfg> cfgs;
    {
        std::map<std::string, Cfg> uniq;
        for (int i = 4; i < argc; ++i)
            for (auto &r : ReadCsv(argv[i]))
            {
                if (std::stoi(r["k"]) >= std::stoi(r["K"]) - 1) continue;
                Cfg c{std::stoi(r["nu_accel"]), std::stoi(r["nx"]), std::stoi(r["ng_accel"]), std::stoi(r["nu_true"]),
                      std::stoi(r["nz"]), std::stoi(r["ng_true"]), std::stoi(r["nv"]), std::stoi(r["gamma"]),
                      std::stoi(r["nc"])};
                std::ostringstream key;
                key << c.nu << "_" << c.nx << "_" << c.ng << "_" << c.nu_true << "_" << c.nz << "_" << c.ng_true << "_"
                    << c.nv << "_" << c.gamma << "_" << c.nc;
                uniq.emplace(key.str(), c);
            }
        for (auto &kv : uniq) cfgs.push_back(kv.second);
        std::mt19937_64 g(5);
        std::shuffle(cfgs.begin(), cfgs.end(), g);
        if ((int)cfgs.size() > maxc) cfgs.resize(maxc);
    }
    std::ofstream f(out);
    f << "nu,nx,ng,nu_true,nz,ng_true,nv,gamma,nc,rho1,rho2,"
         "same_member_cpopt,same_replica,same_opt,"
         "t_member_orig,t_member_cpopt,t_replica,t_opt,"
         "rep_lu1,rep_plrank,rep_schur,rep_lu2,rep_gather,rep_trsm,rep_pack,rep_gemm,"
         "opt_lu1,opt_plrank,opt_schur,opt_lu2,opt_gather,opt_trsm,opt_pack,opt_gemm\n";
    std::mt19937_64 g(9);
    std::uniform_real_distribution<double> U(-1., 1.);
    long n_same = 0;
    for (const Cfg &c : cfgs)
    {
        const Index n = c.nu + c.nx + 1, m = c.gamma;
        Inst I0(c), I1(c), I2(c), I3(c);
        Inst *I[4] = {&I0, &I1, &I2, &I3};
        // input: random, zero block rows [nu_true, nu) x cols [0, ng_true); rest of the stripe random as well
        MatRealAllocated &S0 = I0.s.Ggt_stripe[0];
        std::vector<double> in(size_t(S0.m()) * S0.n());
        for (Index j = 0; j < S0.n(); ++j)
            for (Index i = 0; i < S0.m(); ++i)
                in[i + size_t(j) * S0.m()] = (i >= c.nu_true && i < c.nu && j < c.ng_true) ? 0. : U(g);
        auto load = [&](Inst &x) {
            blasfeo_pack_dmat(S0.m(), S0.n(), in.data(), S0.m(), &x.s.Ggt_stripe[0].mat(), 0, 0);
            x.s.Ggt_stripe[0].mat().use_dA = 0;
        };
        auto run = [&](int v, double *sec) {
            Inst &x = *I[v];
            MAT *At = &x.s.Ggt_stripe[0].mat();
            ci_lu_use_cpopt = (v != 0);
            ci_blocked_opt = false; // the member functions run their original bodies (v = 0, 1)
            if (v <= 1) x.s.fatrop_lu_fact_blocked_transposed(x.dims, 0, At, true);
            else if (v == 2) ci_blocked_lu_replica(x.s, x.dims, 0, At, sec);
            else ci_blocked_lu_opt(x.s, x.dims, 0, At, sec);
        };
        // equivalence (first call on fresh solvers)
        for (int v = 0; v < 4; ++v) { load(*I[v]); run(v, nullptr); }
        bool s1 = SameState(I0, I1), s2 = SameState(I0, I2), s3 = SameState(I0, I3);
        // permutation application of the recursion (RSQrqt_tilde-sized), with the permutations of this stage
        {
            const Index qr = c.nu + c.nx + 1, qc = c.nu + c.nx;
            MatRealAllocated Q0(qr, qc), Q1(qr, qc), Q2(qr, qc);
            for (Index i = 0; i < qr; ++i) for (Index j = 0; j < qc; ++j) Q0(i, j) = U(g);
            gecp(qr, qc, Q0, 0, 0, Q1, 0, 0);
            gecp(qr, qc, Q0, 0, 0, Q2, 0, 0);
            auto &S = I0.s;
            ci_blocked_opt = false;
            S.apply_Pr_on_rows(S.Pr1[0], S.Pr2[0], S.rho1[0], S.rho2[0], &Q1.mat());
            S.apply_Pr_on_cols(S.Pr1[0], S.Pr2[0], S.rho1[0], S.rho2[0], &Q1.mat());
            ci_apply_Pr_on_rows_opt(S.Pr1[0], S.Pr2[0], S.rho1[0], S.rho2[0], &Q2.mat());
            ci_apply_Pr_on_cols_opt(S.Pr1[0], S.Pr2[0], S.rho1[0], S.rho2[0], &Q2.mat());
            auto a = Unpack(Q1), b = Unpack(Q2);
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) != 0) s3 = false;
        }
        n_same += s1 && s2 && s3;
        // timing, interleaved
        std::vector<double> ts[4];
        for (int rep = 0; rep < R; ++rep)
            for (int v = 0; v < 4; ++v)
            {
                load(*I[v]);
                auto t0 = Clock::now();
                run(v, nullptr);
                ts[v].push_back(std::chrono::duration<double, std::nano>(Clock::now() - t0).count());
            }
        // section profile (separate pass, timers on)
        std::vector<double> sec[2][8];
        for (int rep = 0; rep < R; ++rep)
            for (int w = 0; w < 2; ++w)
            {
                double t8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                load(*I[2 + w]);
                run(2 + w, t8);
                for (int i = 0; i < 8; ++i) sec[w][i].push_back(t8[i]);
            }
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        f << c.nu << "," << c.nx << "," << c.ng << "," << c.nu_true << "," << c.nz << "," << c.ng_true << "," << c.nv
          << "," << c.gamma << "," << c.nc << "," << I0.s.rho1[0] << "," << I0.s.rho2[0] << "," << s1 << "," << s2
          << "," << s3;
        for (int v = 0; v < 4; ++v) f << "," << med(ts[v]);
        for (int w = 0; w < 2; ++w)
            for (int i = 0; i < 8; ++i) f << "," << med(sec[w][i]);
        f << "\n";
        (void)n; (void)m;
    }
    std::cout << "configs " << cfgs.size() << ", all outputs bit-identical to the original member in " << n_same << "\n";
    return n_same == (long)cfgs.size() ? 0 : 3;
}
