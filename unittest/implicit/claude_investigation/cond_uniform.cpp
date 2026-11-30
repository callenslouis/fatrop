// Monte Carlo: singular values / condition number of m x n matrices with i.i.d. uniform [-1, 1] entries
// (the sampler of unittest/random_matrix.hpp), and the smallest pivot of a complete-pivoting LU (what the
// absolute tolerance lu_fact_tol = 1e-5 of fatrop_lu_fact_transposed acts on), for uniform and SVD samples.
// usage: cond_uniform <nb_samples>   (CSV on stdout)
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

static Eigen::MatrixXd Haar(int n, std::mt19937_64 &g)
{
    std::normal_distribution<double> N(0., 1.);
    Eigen::MatrixXd G(n, n);
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) G(i, j) = N(g);
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(G);
    Eigen::MatrixXd Q = qr.householderQ(), R = qr.matrixQR();
    for (int j = 0; j < n; ++j) if (R(j, j) < 0) Q.col(j) *= -1.;
    return Q;
}
// same construction as BenchmarkManager::SampleSvdBlock in bench_svd.cpp
static Eigen::MatrixXd Svd(int m, int n, double kappa, std::mt19937_64 &g)
{
    int p = std::min(m, n);
    Eigen::MatrixXd U = Haar(m, g), V = Haar(n, g);
    std::uniform_real_distribution<double> U01(0., 1.);
    std::vector<double> t(p);
    for (auto &x : t) x = U01(g);
    std::sort(t.begin(), t.end());
    t[0] = 0.; if (p > 1) t[p - 1] = 1.;
    double smax = (std::sqrt(double(m)) + std::sqrt(double(n))) / std::sqrt(3.);
    Eigen::VectorXd s(p);
    for (int i = 0; i < p; ++i) s(i) = smax * std::pow(kappa, -t[i]);
    return U.leftCols(p) * s.asDiagonal() * V.leftCols(p).transpose();
}
static double Quantile(std::vector<double> v, double q)
{
    std::sort(v.begin(), v.end());
    double pos = q * (v.size() - 1);
    size_t i = (size_t)pos;
    double fr = pos - i;
    return (i + 1 < v.size()) ? v[i] * (1 - fr) + v[i + 1] * fr : v[i];
}
// smallest |pivot| among the first min(m, n) pivots of a complete-pivoting LU
static double MinPivot(const Eigen::MatrixXd &A)
{
    Eigen::FullPivLU<Eigen::MatrixXd> lu(A);
    lu.setThreshold(0.);
    int p = std::min(A.rows(), A.cols());
    return lu.matrixLU().diagonal().head(p).cwiseAbs().minCoeff();
}

int main(int argc, char **argv)
{
    int S = (argc > 1) ? std::atoi(argv[1]) : 2000;
    std::mt19937_64 g(2026);
    std::uniform_real_distribution<double> Ud(-1., 1.);
    std::cout << "sampler,kappa_target,m,n,samples,smax_med,smin_med,smin_q01,cond_med,cond_q90,cond_q99,cond_max,"
                 "minpiv_med,minpiv_q01,frac_minpiv_lt_1e-5\n";
    std::vector<std::pair<int, int>> shapes = {{1, 1}, {2, 2}, {5, 5}, {10, 10}, {15, 15}, {20, 20}, {30, 30},
                                               {11, 10}, {12, 10}, {15, 10}, {20, 10}, {30, 10}, {30, 20}, {30, 25},
                                               {10, 11}, {10, 15}, {10, 30}, {20, 30}};
    for (auto sh : shapes)
    {
        int m = sh.first, n = sh.second;
        std::vector<double> smax, smin, cond, mp;
        for (int s = 0; s < S; ++s)
        {
            Eigen::MatrixXd A(m, n);
            for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) A(i, j) = Ud(g);
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(A);
            Eigen::VectorXd sv = svd.singularValues();
            smax.push_back(sv(0)); smin.push_back(sv(sv.size() - 1)); cond.push_back(sv(0) / sv(sv.size() - 1));
            mp.push_back(MinPivot(A));
        }
        double frac = std::count_if(mp.begin(), mp.end(), [](double x) { return x < 1e-5; }) / double(S);
        std::cout << "uniform,0," << m << "," << n << "," << S << "," << Quantile(smax, .5) << "," << Quantile(smin, .5) << ","
                  << Quantile(smin, .01) << "," << Quantile(cond, .5) << "," << Quantile(cond, .9) << "," << Quantile(cond, .99) << ","
                  << *std::max_element(cond.begin(), cond.end()) << "," << Quantile(mp, .5) << "," << Quantile(mp, .01) << "," << frac << "\n";
    }
    // SVD sampler: where does the absolute LU pivot tolerance 1e-5 start to declare rank deficiency?
    std::vector<std::pair<int, int>> shapes2 = {{10, 10}, {30, 30}, {20, 10}, {10, 20}};
    for (auto sh : shapes2)
        for (double kappa : {1e1, 1e3, 1e5, 1e6, 1e7, 1e8, 1e10})
        {
            int m = sh.first, n = sh.second, S2 = std::max(200, S / 10);
            std::vector<double> mp, smin;
            for (int s = 0; s < S2; ++s)
            {
                Eigen::MatrixXd A = Svd(m, n, kappa, g);
                mp.push_back(MinPivot(A));
            }
            double smax_t = (std::sqrt(double(m)) + std::sqrt(double(n))) / std::sqrt(3.);
            double frac = std::count_if(mp.begin(), mp.end(), [](double x) { return x < 1e-5; }) / double(S2);
            std::cout << "svd," << kappa << "," << m << "," << n << "," << S2 << "," << smax_t << "," << smax_t / kappa << ","
                      << smax_t / kappa << "," << kappa << "," << kappa << "," << kappa << "," << kappa << ","
                      << Quantile(mp, .5) << "," << Quantile(mp, .01) << "," << frac << "\n";
        }
    return 0;
}
