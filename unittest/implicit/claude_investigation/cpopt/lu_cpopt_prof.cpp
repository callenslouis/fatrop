// Internal profile of cp_opt (built with -DCI_CPOPT_PROFILE). usage: lu_cpopt_prof [reps=2000]
#include "lu_cpopt.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
namespace fatrop { extern double ci_cpopt_prof[4]; extern int ci_cpopt_skip; }
using namespace fatrop;
int main(int argc, char **argv)
{
    const int R = argc > 1 ? std::atoi(argv[1]) : 2000;
    std::mt19937_64 g(1);
    std::uniform_real_distribution<double> U(-1., 1.);
    struct C { const char *name; Index Nr, Nc, m, n, n_max, ai, aj, nbr, nbc; };
    const C cs[] = {{"blocked2 16x27 @(8,8)", 66, 40, 16, 27, 27, 8, 8, 35, 40},
                    {"blocked1 8x19", 66, 40, 8, 19, 19, 0, 0, 35, 40},
                    {"reform 24x65", 65, 24, 24, 65, 35, 0, 0, -1, -1}};
    for (int skip : {0, 1, 2, 4, 7})
    for (const C &c : cs)
    {
        ci_cpopt_skip = skip;
        MatRealAllocated A0(c.Nr, c.Nc), A(c.Nr, c.Nc);
        for (Index i = 0; i < c.Nr; ++i) for (Index j = 0; j < c.Nc; ++j) A0(i, j) = U(g);
        PermutationMatrix Pl(c.Nr + c.Nc), Pr(c.Nr + c.Nc);
        for (int i = 0; i < 4; ++i) ci_cpopt_prof[i] = 0;
        Index rank;
        for (int r = 0; r < R; ++r)
        {
            gecp(c.Nr, c.Nc, A0, 0, 0, A, 0, 0);
            if (c.ai == 0 && c.aj == 0) fatrop_lu_fact_transposed_cpopt(c.m, c.n, c.n_max, rank, &A.mat(), Pl, Pr, 1e-5, c.nbr, c.nbc);
            else fatrop_lu_fact_transposed_cpopt(c.m, c.n, c.n_max, rank, &A.mat(), c.ai, c.aj, Pl, Pr, 1e-5, c.nbr, c.nbc);
        }
        std::printf("skip=%d %-24s rank %d  per call (ns): copy-in %.0f  elimination %.0f  write-back %.0f  out-of-block swaps %.0f\n",
                    skip, c.name, rank, ci_cpopt_prof[0] / R, ci_cpopt_prof[1] / R, ci_cpopt_prof[2] / R, ci_cpopt_prof[3] / R);
    }
    return 0;
}
