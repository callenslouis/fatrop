//
// Hints from the interior-point algorithm to the linear solvers.
//

#ifndef __fatrop_common_solve_hints_hpp__
#define __fatrop_common_solve_hints_hpp__

namespace fatrop
{
    namespace hints
    {
        // True only during the factorization of an inertia-correction retry in IpSearchDirImpl::compute_search_dir:
        // the Jacobian, the Hessian and the rhs are those of the previous factorization, only the regularization
        // (D_x, and through it D_s; D_eq) changed. Used by AugSystemSolver<ImplicitOcpType> (option
        // linsol_implicit_reuse_preprocessing) to reuse the Jacobian part of its preprocessing.
        extern bool kkt_matrices_unchanged;
    } // namespace hints
} // namespace fatrop

#endif // __fatrop_common_solve_hints_hpp__
