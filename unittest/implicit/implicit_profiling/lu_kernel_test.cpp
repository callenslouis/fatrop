// Bit-for-bit equivalence test of the library kernel (src/linear_algebra/lu_cp_kernel.cpp) against the original
// fatrop_lu_fact_transposed of the baseline snapshot
// (linked from the unmodified library sources), plus kernel timings for the call patterns of the solvers.
// usage: lu_cpopt_test <out.csv> [nb_cases_per_pattern=2000] [nb_timing_reps=200]   (refuses to overwrite)
#include "fatrop/linear_algebra/lu_factorization.hpp"
#include "fatrop/linear_algebra/linear_algebra.hpp"
namespace fatrop {
    void fatrop_lu_fact_transposed_kernel(const Index m, const Index n, const Index n_max, Index &rank, MAT *At,
                                          const Index ai, const Index aj, PermutationMatrix &Pl, PermutationMatrix &Pr,
                                          double tol, Index nb_row_perm, Index nb_col_perm);
}
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace fatrop;
using Clock = std::chrono::steady_clock;

struct Call
{
    std::string pattern;
    Index Nr, Nc;          // size of At
    bool offset;           // use the offset overload
    Index m, n, n_max, ai, aj, nb_row, nb_col;
    double tol;
};

static void Fill(MatRealAllocated &M, Index Nr, Index Nc, std::mt19937_64 &g, int kind)
{
    std::uniform_real_distribution<double> U(-1., 1.);
    std::uniform_int_distribution<int> I(-2, 2);
    // kind 0: uniform; 1: small integers (ties, exact zeros, exact rank deficiency); 2: uniform with a rank-3 part
    std::vector<double> a(Nr * Nc);
    for (auto &x : a) x = (kind == 1) ? double(I(g)) : U(g);
    if (kind == 2)
    {
        std::vector<double> u(Nr * 3), v(Nc * 3);
        for (auto &x : u) x = U(g);
        for (auto &x : v) x = U(g);
        for (Index r = 0; r < Nr; ++r)
            for (Index c = 0; c < Nc; ++c)
                a[r + c * Nr] = u[r] * v[c] + u[r + Nr] * v[c + Nc] + u[r + 2 * Nr] * v[c + 2 * Nc];
    }
    blasfeo_pack_dmat(Nr, Nc, a.data(), Nr, &M.mat(), 0, 0);
}

static void Run(const Call &c, MatRealAllocated &M, PermutationMatrix &Pl, PermutationMatrix &Pr, Index &rank, bool opt)
{
    if (!c.offset)
    {
        if (opt) fatrop_lu_fact_transposed_kernel(c.m, c.n, c.n_max, rank, &M.mat(), 0, 0, Pl, Pr, c.tol, c.nb_row, c.nb_col);
        else fatrop_lu_fact_transposed(c.m, c.n, c.n_max, rank, &M.mat(), Pl, Pr, c.tol, c.nb_row, c.nb_col);
    }
    else
    {
        if (opt) fatrop_lu_fact_transposed_kernel(c.m, c.n, c.n_max, rank, &M.mat(), c.ai, c.aj, Pl, Pr, c.tol, c.nb_row, c.nb_col);
        else fatrop_lu_fact_transposed(c.m, c.n, c.n_max, rank, &M.mat(), c.ai, c.aj, Pl, Pr, c.tol, c.nb_row, c.nb_col);
    }
}

// the three call patterns of the solvers, with the stage dimensions of the accelerated recursion
static Call ReformCall(Index gam, Index nu, Index w) { return {"reform", nu + w, gam, false, gam, nu + w, nu, 0, 0, -1, -1, 1e-5}; }
static Call Blocked1(Index ngt, Index nut, Index nf, Index nc, Index nz, Index w)
{
    const Index N = nut + nz + w, M = ngt + nf + nc;
    return {"blocked1", N, M, false, ngt, nut, nut, 0, 0, N, M, 1e-5};
}
static Call Blocked2(Index ngt, Index nut, Index nf, Index nc, Index nz, Index w, Index rho1)
{
    const Index N = nut + nz + w, M = ngt + nf + nc, nu = nut + nz;
    return {"blocked2", N, M, true, nf + nc, nu - rho1, nu - rho1, rho1, rho1, N, M, 1e-5};
}

int main(int argc, char **argv)
{
    if (argc < 2) { std::cerr << "usage: lu_cpopt_test <out.csv> [nb_cases_per_pattern] [nb_timing_reps]\n"; return 1; }
    const std::string out = argv[1];
    const int NC = (argc > 2) ? std::atoi(argv[2]) : 2000;
    const int TR = (argc > 3) ? std::atoi(argv[3]) : 200;
    if (std::filesystem::exists(out)) { std::cerr << "refusing to overwrite " << out << "\n"; return 2; }
    std::ofstream f(out);
    f << "section,pattern,case,kind,Nr,Nc,m,n,n_max,ai,aj,nb_row,nb_col,tol,rank_orig,rank_opt,identical,t_orig_ns,t_opt_ns,perms_same,maxdiff\n";
    std::mt19937_64 g(2024);
    std::uniform_int_distribution<int> D(0, 1 << 30);
    auto rnd = [&](int lo, int hi) { return lo + D(g) % (hi - lo + 1); };

    long n_cases = 0, n_identical = 0, n_perms = 0, n_nan = 0;
    double max_diff_perm_ok = 0.;
    std::vector<long> fails(4, 0);
    auto check = [&](const Call &c, int kind, int cs, const std::string &section) {
        MatRealAllocated A0(c.Nr, c.Nc), A1(c.Nr, c.Nc), A2(c.Nr, c.Nc);
        Fill(A0, c.Nr, c.Nc, g, kind);
        const Index np = std::max(c.Nr, c.Nc) + 1;
        PermutationMatrix Pl1(np), Pr1(np), Pl2(np), Pr2(np);
        gecp(c.Nr, c.Nc, A0, 0, 0, A1, 0, 0);
        gecp(c.Nr, c.Nc, A0, 0, 0, A2, 0, 0);
        Index r1 = -1, r2 = -2;
        Run(c, A1, Pl1, Pr1, r1, false);
        Run(c, A2, Pl2, Pr2, r2, true);
        std::vector<double> a1(c.Nr * c.Nc), a2(c.Nr * c.Nc);
        blasfeo_unpack_dmat(c.Nr, c.Nc, &A1.mat(), 0, 0, a1.data(), c.Nr);
        blasfeo_unpack_dmat(c.Nr, c.Nc, &A2.mat(), 0, 0, a2.data(), c.Nr);
        bool perms = (r1 == r2);
        for (Index i = 0; i < np; ++i)
            if (Pl1[i] != Pl2[i] || Pr1[i] != Pr2[i]) perms = false;
        double md = 0.;
        bool bits = true, has_nan = false;
        for (size_t i = 0; i < a1.size(); ++i)
        {
            const bool n1 = std::isnan(a1[i]), n2 = std::isnan(a2[i]);
            has_nan = has_nan || n1 || n2;
            if (n1 && n2) continue; // NaN payload/sign bits are not compared
            if (std::memcmp(&a1[i], &a2[i], sizeof(double)) != 0) bits = false;
            md = std::max(md, std::abs(a1[i] - a2[i]));
        }
        n_nan += has_nan;
        const bool same = perms && bits;
        n_perms += perms;
        max_diff_perm_ok = perms ? std::max(max_diff_perm_ok, md) : max_diff_perm_ok;
        ++n_cases;
        n_identical += same;
        f << section << "," << c.pattern << "," << cs << "," << kind << "," << c.Nr << "," << c.Nc << "," << c.m << "," << c.n
          << "," << c.n_max << "," << c.ai << "," << c.aj << "," << c.nb_row << "," << c.nb_col << "," << c.tol << "," << r1
          << "," << r2 << "," << same << ",,," << perms << "," << md << "\n";
        if (!same && fails[0]++ < 5)
            std::cout << "MISMATCH " << c.pattern << " case " << cs << " kind " << kind << " rank " << r1 << "/" << r2 << " perms_same " << perms << " maxdiff " << md << "\n";
    };

    // 1) solver call patterns with random stage dimensions in the measured range
    for (int cs = 0; cs < NC; ++cs)
    {
        const Index ngt = rnd(0, 20), nut = rnd(1, 30), nf = rnd(0, 30), nc = rnd(0, 6), nz = rnd(0, 30), w = rnd(1, 40);
        const int kind = cs % 3;
        const Index gam = ngt + nf + nc, nu = nut + nz;
        if (gam == 0) continue;
        check(ReformCall(gam, nu, w), kind, cs, "equiv");
        check(Blocked1(ngt, nut, nf, nc, nz, w), kind, cs, "equiv");
        if (nf + nc > 0) check(Blocked2(ngt, nut, nf, nc, nz, w, rnd(0, std::min(ngt, nut))), kind, cs, "equiv");
    }
    // 2) generic random parameters (offsets ai != aj, partial swap ranges, large tolerances)
    for (int cs = 0; cs < NC; ++cs)
    {
        Call c;
        c.pattern = "generic";
        c.offset = (cs % 2 == 1);
        c.m = rnd(0, 25); c.n = rnd(0, 30); c.n_max = rnd(0, c.n);
        c.ai = c.offset ? rnd(0, 8) : 0; c.aj = c.offset ? rnd(0, 8) : 0;
        c.Nr = std::max(c.ai + c.n, c.n_max + c.aj) + rnd(0, 6);
        c.Nc = std::max(c.aj + c.m, c.m + c.ai) + rnd(0, 6);
        c.Nr = std::max<Index>(c.Nr, 1); c.Nc = std::max<Index>(c.Nc, 1);
        c.nb_row = (rnd(0, 2) == 0) ? -1 : rnd(0, c.Nr);
        c.nb_col = (rnd(0, 2) == 0) ? -1 : rnd(0, c.Nc);
        // default nb_row = n / nb_col = m must stay inside At
        if (c.nb_row < 0 && c.n > c.Nr) c.nb_row = c.Nr;
        if (c.nb_col < 0 && c.m > c.Nc) c.nb_col = c.Nc;
        const double tols[4] = {1e-5, 1e-2, 0.3, 1.5};
        c.tol = tols[cs % 4];
        check(c, (cs / 4) % 3, cs, "equiv");
    }
    std::cout << "equivalence: " << n_identical << " / " << n_cases << " cases bit-identical (matrix, Pl, Pr, rank); "
              << n_perms << " with identical rank and permutations; max |diff| when permutations agree " << max_diff_perm_ok
              << "; cases containing NaN/Inf-derived NaN: " << n_nan << "\n";

    // 3) timings of the call patterns at representative stage dimensions (uniform data)
    struct TD { Index ngt, nut, nf, nc, nz, w; };
    const std::vector<TD> tds = {{4, 6, 4, 0, 4, 9}, {8, 12, 12, 0, 12, 21}, {8, 19, 16, 2, 16, 30}, {15, 27, 30, 4, 30, 50}};
    for (const TD &t : tds)
    {
        const Index gam = t.ngt + t.nf + t.nc, nu = t.nut + t.nz;
        for (int pat = 0; pat < 3; ++pat)
        {
            for (int inst = 0; inst < 5; ++inst)
            {
                // rho1 for blocked2: run blocked1 once to get it
                Call c1 = Blocked1(t.ngt, t.nut, t.nf, t.nc, t.nz, t.w);
                MatRealAllocated A0(c1.Nr, c1.Nc), A(c1.Nr, c1.Nc);
                Fill(A0, c1.Nr, c1.Nc, g, 0);
                Index rho1 = 0;
                {
                    PermutationMatrix Pl(c1.Nr + c1.Nc), Pr(c1.Nr + c1.Nc);
                    gecp(c1.Nr, c1.Nc, A0, 0, 0, A, 0, 0);
                    Run(c1, A, Pl, Pr, rho1, false);
                }
                Call c = (pat == 0) ? ReformCall(gam, nu, t.w) : (pat == 1) ? c1 : Blocked2(t.ngt, t.nut, t.nf, t.nc, t.nz, t.w, rho1);
                PermutationMatrix Pl(c.Nr + c.Nc), Pr(c.Nr + c.Nc);
                double tm[2];
                Index rk[2];
                for (int opt = 0; opt < 2; ++opt)
                {
                    std::vector<double> ts;
                    for (int rep = 0; rep < TR; ++rep)
                    {
                        gecp(c.Nr, c.Nc, A0, 0, 0, A, 0, 0);
                        auto t0 = Clock::now();
                        Run(c, A, Pl, Pr, rk[opt], opt == 1);
                        ts.push_back(std::chrono::duration<double, std::nano>(Clock::now() - t0).count());
                    }
                    std::sort(ts.begin(), ts.end());
                    tm[opt] = ts[ts.size() / 2];
                }
                f << "timing," << c.pattern << "," << inst << ",0," << c.Nr << "," << c.Nc << "," << c.m << "," << c.n << ","
                  << c.n_max << "," << c.ai << "," << c.aj << "," << c.nb_row << "," << c.nb_col << "," << c.tol << "," << rk[0]
                  << "," << rk[1] << ",," << tm[0] << "," << tm[1] << ",,\n";
            }
        }
    }
    return n_identical == n_cases ? 0 : 3;
}
