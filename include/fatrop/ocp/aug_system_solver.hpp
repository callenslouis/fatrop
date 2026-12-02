//
// Copyright (C) 2024 Lander Vanroye, KU Leuven
//

#ifndef __fatrop_ocp_aug_system_solver_hpp__
#define __fatrop_ocp_aug_system_solver_hpp__
#include "fatrop/context/context.hpp"
#include "fatrop/nlp/aug_system_solver.hpp"
#include "fatrop/linear_algebra/lu_factorization.hpp"
#include "fatrop/linear_algebra/matrix.hpp"
#include "fatrop/ocp/fwd.hpp"
#include "fatrop/linear_algebra/linear_solver_return_flags.hpp"
#include "fatrop/common/options.hpp"
#include <vector>
#include <chrono>
#include <memory>
#include <algorithm>

namespace fatrop
{
    /**
     * @class AugSystemSolver<OcpType>
     * @brief Solves a system of equations for optimal control problems with augmented system
     * structure.
     *
     * This solver handles systems of the following form:
     *
     * \f[
     * \begin{bmatrix}
     *     H + D_x & A_e^T &  A_d^T &  A_i^T \\
     *     A_e     & -D_e  &  0     &  0     \\
     *     A_d     & 0     &  0     &  0     \\
     *     A_i     & 0     &  0     &  -D_i
     * \end{bmatrix}
     * \begin{bmatrix}
     *     x \\
     *     \lambda_e \\
     *     \lambda_d \\
     *     \lambda_i
     * \end{bmatrix} =
     * -\begin{bmatrix}
     *     f \\
     *     g_e \\
     *     g_d \\
     *     g_i
     * \end{bmatrix}
     * \f]
     *
     * where:
     * - \f$ H \f$ is the Lagrangian Hessian matrix.
     * - \f$ A_e \f$ is the Jacobian matrix of equality constraints.
     * - \f$ A_d \f$ is the Jacobian matrix of dynamics constraints.
     * - \f$ A_i \f$ is the Jacobian matrix of inequality constraints.
     * - \f$ D_x \f$, \f$ D_e \f$, and \f$ D_i \f$ are diagonal regularization matrices for primal variables,
     *   equality constraints, and inequality constraints, respectively.
     * - \f$ x \f$ represents the primal variables.
     * - \f$ \lambda_e \f$, \f$ \lambda_d \f$, and \f$ \lambda_i \f$ are the Lagrange multipliers for equality,
     *   dynamics, and inequality constraints, respectively.
     * - \f$ f, g_e, g_d, g_i \f$ are the corresponding residual vectors.
     *
     * The solver uses various numerical techniques, including LU factorization and iterative refinement,
     * to efficiently solve this system while handling potential numerical issues.
     */
    template<>
    class AugSystemSolver<OcpType>
    {
    public:
        /**
         * @brief Constructs an AugSystemSolver<OcpType> object.
         * @param info Problem information for the optimal control problem.
         */
        AugSystemSolver(const ProblemInfo &info);

        /**
         * @brief Solves the augmented system without path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_x Diagonal regularization for primal variables.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve(const ProblemInfo &info, Jacobian<OcpType> &jacobian,
                                       Hessian<OcpType> &hessian, const VecRealView &D_x,
                                       const VecRealView &D_s, const VecRealView &f, const VecRealView &g,
                                       VecRealView &x, VecRealView &eq_mult);

        /**
         * @brief Solves the augmented system with path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_x Diagonal regularization for primal variables.
         * @param D_eq Diagonal regularization for equality constraints.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve(const ProblemInfo &info, Jacobian<OcpType> &jacobian,
                                       Hessian<OcpType> &hessian, const VecRealView &D_x,
                                       const VecRealView &D_eq, const VecRealView &D_s,
                                       const VecRealView &f, const VecRealView &g, VecRealView &x,
                                       VecRealView &eq_mult);

        /**
         * @brief Solves the system for a new right-hand side without path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve_rhs(const ProblemInfo &info,
                                           const Jacobian<OcpType> &jacobian,
                                           const Hessian<OcpType> &hessian, const VecRealView &D_s,
                                           const VecRealView &f, const VecRealView &g, VecRealView &x,
                                           VecRealView &eq_mult);

        /**
         * @brief Solves the system for a new right-hand side with path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_eq Diagonal regularization for equality constraints.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve_rhs(const ProblemInfo &info,
                                           const Jacobian<OcpType> &jacobian,
                                           const Hessian<OcpType> &hessian, const VecRealView &D_eq,
                                           const VecRealView &D_s, const VecRealView &f,
                                           const VecRealView &g, VecRealView &x, VecRealView &eq_mult);

        /**
         * @brief Registers the solver options with the provided options registry.
         * @param registry The options registry to register with.
         */
        void register_options(OptionRegistry &registry);

        // Option setters
        void set_it_ref(const bool &value) { it_ref = value; }
        void set_perturbed_mode(const bool &value) { perturbed_mode = value; }
        void set_perturbed_mode_param(const double &value) { perturbed_mode_param = value; }
        void set_lu_fact_tol(const Scalar &value) { lu_fact_tol = value; }
        void set_diagnostic(const bool &value) { diagnostic = value; }
        void set_increased_accuracy(const bool &value) { increased_accuracy = value; }

        std::chrono::nanoseconds duration_lu_factorization = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_backward_recursion = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_initial_stage = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_forward_recursion = std::chrono::nanoseconds(0);
    private:
        // temporaries, pre-allocated during construction to avoid allocation during
        // optimization
        std::vector<MatRealAllocated> Ppt;
        std::vector<MatRealAllocated> Hh;
        std::vector<MatRealAllocated> AL;
        std::vector<MatRealAllocated> RSQrqt_tilde;
        std::vector<MatRealAllocated> Ggt_stripe;
        std::vector<MatRealAllocated> Ggt_tilde;
        std::vector<MatRealAllocated> GgLt;
        std::vector<MatRealAllocated> RSQrqt_hat;
        std::vector<MatRealAllocated> Llt;
        std::vector<MatRealAllocated> Llt_shift;
        std::vector<MatRealAllocated> GgIt_tilde;
        std::vector<MatRealAllocated> GgLIt;
        std::vector<MatRealAllocated> HhIt;
        std::vector<MatRealAllocated> PpIt_hat;
        std::vector<MatRealAllocated> LlIt;
        std::vector<MatRealAllocated> Ggt_ineq_temp;
        std::vector<VecRealAllocated> v_Ppt;
        std::vector<VecRealAllocated> v_Hh;
        std::vector<VecRealAllocated> v_AL;
        std::vector<VecRealAllocated> v_RSQrqt_tilde;
        std::vector<VecRealAllocated> v_Ggt_stripe;
        std::vector<VecRealAllocated> v_Ggt_tilde;
        std::vector<VecRealAllocated> v_GgLt;
        std::vector<VecRealAllocated> v_RSQrqt_hat;
        std::vector<VecRealAllocated> v_Llt;
        std::vector<VecRealAllocated> v_Llt_shift;
        std::vector<VecRealAllocated> v_GgIt_tilde;
        std::vector<VecRealAllocated> v_GgLIt;
        std::vector<VecRealAllocated> v_HhIt;
        std::vector<VecRealAllocated> v_PpIt_hat;
        std::vector<VecRealAllocated> v_LlIt;
        std::vector<VecRealAllocated> v_Ggt_ineq_temp;
        std::vector<VecRealAllocated> v_tmp;
        std::vector<PermutationMatrix> Pl;
        std::vector<PermutationMatrix> Pr;
        std::vector<PermutationMatrix> PlI;
        std::vector<PermutationMatrix> PrI;
        std::vector<Index> gamma;
        std::vector<Index> rho;
        Index rankI = 0;
        bool it_ref = true;
        bool perturbed_mode = false;
        double perturbed_mode_param = 1e-6;
        Scalar lu_fact_tol = 1e-5;
        bool diagnostic = false;
        bool increased_accuracy = true;
    };



    template<>
    class AugSystemSolver<AcceleratedOcpType>
    {
    public:
        /**
         * @brief Constructs an AugSystemSolver<OcpType> object.
         * @param info Problem information for the optimal control problem.
         */
        AugSystemSolver<AcceleratedOcpType>(const ProblemInfo &info);

        /**
         * @brief Solves the augmented system without path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_x Diagonal regularization for primal variables.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve(const ProblemInfo &info, Jacobian<AcceleratedOcpType> &jacobian,
                                       Hessian<AcceleratedOcpType> &hessian, const VecRealView &D_x,
                                       const VecRealView &D_s, const VecRealView &f, const VecRealView &g,
                                       VecRealView &x, VecRealView &eq_mult);

        /**
         * @brief Solves the augmented system with path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_x Diagonal regularization for primal variables.
         * @param D_eq Diagonal regularization for equality constraints.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve(const ProblemInfo &info, Jacobian<AcceleratedOcpType> &jacobian,
                                       Hessian<AcceleratedOcpType> &hessian, const VecRealView &D_x,
                                       const VecRealView &D_eq, const VecRealView &D_s,
                                       const VecRealView &f, const VecRealView &g, VecRealView &x,
                                       VecRealView &eq_mult);

        /**
         * @brief Solves the system for a new right-hand side without path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve_rhs(const ProblemInfo &info,
                                           const Jacobian<AcceleratedOcpType> &jacobian,
                                           const Hessian<AcceleratedOcpType> &hessian, const VecRealView &D_s,
                                           const VecRealView &f, const VecRealView &g, VecRealView &x,
                                           VecRealView &eq_mult);

        /**
         * @brief Solves the system for a new right-hand side with path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_eq Diagonal regularization for equality constraints.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve_rhs(const ProblemInfo &info,
                                           const Jacobian<AcceleratedOcpType> &jacobian,
                                           const Hessian<AcceleratedOcpType> &hessian, const VecRealView &D_eq,
                                           const VecRealView &D_s, const VecRealView &f,
                                           const VecRealView &g, VecRealView &x, VecRealView &eq_mult);

        void TestPermutationFunctions(const ProblemInfo& info, int k=-1);

        /**
         * @brief Registers the solver options with the provided options registry.
         * @param registry The options registry to register with.
         */
        void register_options(OptionRegistry &registry);

        // Option setters
        void set_it_ref(const bool &value) { it_ref = value; }
        void set_perturbed_mode(const bool &value) { perturbed_mode = value; }
        void set_perturbed_mode_param(const double &value) { perturbed_mode_param = value; }
        void set_lu_fact_tol(const Scalar &value) { lu_fact_tol = value; }
        void set_diagnostic(const bool &value) { diagnostic = value; }
        void set_increased_accuracy(const bool &value) { increased_accuracy = value; }
        void set_nb_of_dynamics_constraints(const Index &value) { nb_of_dynamics_constraints = value; }
        void set_nb_of_zk_vars(const Index &value) { nb_of_zk_vars = value; }

        std::chrono::nanoseconds duration_lu_factorization = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_backward_recursion = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_initial_stage = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_forward_recursion = std::chrono::nanoseconds(0);
        std::vector<PermutationMatrix> Pl_rank;
    // private:
        void fatrop_lu_fact_blocked_transposed(const ProblemDims& dims, const Index k, MAT *At, bool avoid_additional_perms=false);
        bool verify_blocked_lu_new(const MatRealAllocated& LU, 
            const MatRealAllocated& A_original,
            PermutationMatrix& Pl1, PermutationMatrix& Pr1, int rank1,
            PermutationMatrix& Pl_rank,
            PermutationMatrix& Pl2, PermutationMatrix& Pr2, int rank2,
            int ng, int nu, int nx, int nc=0);

        void apply_Pl_on_cols(
            PermutationMatrix& Pl1, PermutationMatrix& Pl_rank, PermutationMatrix& Pl2, 
            const Index r1, const Index r2, const Index m, MAT* A, const Index row_start);
        void apply_Pl(
            PermutationMatrix& Pl1, PermutationMatrix& Pl_rank, PermutationMatrix& Pl2, 
            const Index r1, const Index r2, const Index m, VEC *vec, const Index ai);
        void apply_Pl_inverse(
            PermutationMatrix& Pl1, PermutationMatrix& Pl_rank, PermutationMatrix& Pl2, 
            const Index r1, const Index r2, const Index m, VEC *vec, const Index ai);
        void apply_Pr_on_rows(
            PermutationMatrix& Pr1, PermutationMatrix& Pr2, const Index r1, const Index r2, MAT* A);
        void apply_Pr_on_cols(
            PermutationMatrix& Pr1, PermutationMatrix& Pr2, const Index r1, const Index r2, MAT* A);
        void apply_Pr(
            PermutationMatrix& Pr1, PermutationMatrix& Pr2, const Index r1, const Index r2, VEC *vec, const Index ai);
        void apply_Pr_inverse(
            PermutationMatrix& Pr1, PermutationMatrix& Pr2, const Index r1, const Index r2, VEC *vec, const Index ai);

        // temporaries, pre-allocated during construction to avoid allocation during
        // optimization
        std::vector<MatRealAllocated> Ppt;
        std::vector<MatRealAllocated> Hh;
        std::vector<MatRealAllocated> AL;
        std::vector<MatRealAllocated> RSQrqt_tilde;
        std::vector<MatRealAllocated> Ggt_stripe;
        std::vector<MatRealAllocated> Ggt_tilde;
        std::vector<MatRealAllocated> GgLt;
        std::vector<MatRealAllocated> RSQrqt_hat;
        std::vector<MatRealAllocated> Llt;
        std::vector<MatRealAllocated> Llt_shift;
        std::vector<MatRealAllocated> GgIt_tilde;
        std::vector<MatRealAllocated> GgLIt;
        std::vector<MatRealAllocated> HhIt;
        std::vector<MatRealAllocated> PpIt_hat;
        std::vector<MatRealAllocated> LlIt;
        std::vector<MatRealAllocated> Ggt_ineq_temp;
        std::vector<VecRealAllocated> v_Ppt;
        std::vector<VecRealAllocated> v_Hh;
        std::vector<VecRealAllocated> v_AL;
        std::vector<VecRealAllocated> v_RSQrqt_tilde;
        std::vector<VecRealAllocated> v_Ggt_stripe;
        std::vector<VecRealAllocated> v_Ggt_tilde;
        std::vector<VecRealAllocated> v_GgLt;
        std::vector<VecRealAllocated> v_RSQrqt_hat;
        std::vector<VecRealAllocated> v_Llt;
        std::vector<VecRealAllocated> v_Llt_shift;
        std::vector<VecRealAllocated> v_GgIt_tilde;
        std::vector<VecRealAllocated> v_GgLIt;
        std::vector<VecRealAllocated> v_HhIt;
        std::vector<VecRealAllocated> v_PpIt_hat;
        std::vector<VecRealAllocated> v_LlIt;
        std::vector<VecRealAllocated> v_Ggt_ineq_temp;
        std::vector<VecRealAllocated> v_tmp;
        
        std::vector<PermutationMatrix> Pl1;
        std::vector<PermutationMatrix> Pl2;
        std::vector<PermutationMatrix> Pr1;
        std::vector<PermutationMatrix> Pr2;
        std::vector<MatRealAllocated> scratch;
        
        std::vector<PermutationMatrix> PlI;
        std::vector<PermutationMatrix> PrI;
        std::vector<Index> gamma;
        std::vector<Index> rho;
        std::vector<Index> rho1;
        std::vector<Index> rho2;
        Index rankI = 0;
        bool it_ref = true;
        bool perturbed_mode = false;
        double perturbed_mode_param = 1e-6;
        Scalar it_ref_acc = 1e-8;
        Scalar lu_fact_tol = 1e-5;
        bool diagnostic = false;
        bool increased_accuracy = true;
        Index nb_of_dynamics_constraints = -1; // default value -1, nx will be used in this case
        Index nb_of_zk_vars = -1; // default value -1, nx will be used in this case
        // work space of fatrop_lu_fact_blocked_transposed (bottom rows)
        std::vector<Index> bottom_perm;
        std::vector<double> bottom_rows;

        private:
    };


    class ModifiedAugSystemSolver
    {
    public:
        ModifiedAugSystemSolver(const ProblemInfo &info);

        /**
         * @brief Solves the augmented system without path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_x Diagonal regularization for primal variables.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve(const ProblemInfo &info, Jacobian<ImplicitOcpType> &jacobian,
                                       Hessian<ImplicitOcpType> &hessian, const VecRealView &D_x,
                                       const VecRealView &D_s, const VecRealView &f, const VecRealView &g,
                                       VecRealView &x, VecRealView &eq_mult);

        /**
         * @brief Solves the augmented system with path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_x Diagonal regularization for primal variables.
         * @param D_eq Diagonal regularization for equality constraints.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve(const ProblemInfo &info, Jacobian<ImplicitOcpType> &jacobian,
                                       Hessian<ImplicitOcpType> &hessian, const VecRealView &D_x,
                                       const VecRealView &D_eq, const VecRealView &D_s,
                                       const VecRealView &f, const VecRealView &g, VecRealView &x,
                                       VecRealView &eq_mult);

        /**
         * @brief Solves the system for a new right-hand side without path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve_rhs(const ProblemInfo &info,
                                           const Jacobian<ImplicitOcpType> &jacobian,
                                           const Hessian<ImplicitOcpType> &hessian, const VecRealView &D_s,
                                           const VecRealView &f, const VecRealView &g, VecRealView &x,
                                           VecRealView &eq_mult);

        /**
         * @brief Solves the system for a new right-hand side with path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_eq Diagonal regularization for equality constraints.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve_rhs(const ProblemInfo &info,
                                           const Jacobian<ImplicitOcpType> &jacobian,
                                           const Hessian<ImplicitOcpType> &hessian, const VecRealView &D_eq,
                                           const VecRealView &D_s, const VecRealView &f,
                                           const VecRealView &g, VecRealView &x, VecRealView &eq_mult);

        void set_performance_mode(bool set);
        void set_factorization_file_name(const std::string &name){factorization_file_name = name;};

        /**
         * @brief Registers the solver options with the provided options registry.
         * @param registry The options registry to register with.
         */
        void register_options(OptionRegistry &registry);

        // Option setters
        void set_it_ref(const bool &value) { it_ref = value; }
        void set_perturbed_mode(const bool &value) { perturbed_mode = value; }
        void set_perturbed_mode_param(const double &value) { perturbed_mode_param = value; }
        void set_lu_fact_tol(const Scalar &value) { lu_fact_tol = value; }
        void set_diagnostic(const bool &value) { diagnostic = value; }
        void set_increased_accuracy(const bool &value) { increased_accuracy = value; }


        std::chrono::nanoseconds duration_lu_factorization = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_RSQrqt_copy = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_FuFx_addition = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_GuGx_addition = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_GuGx_hat_addition = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_ukb_tilde_addition = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_lambdatilde_addition = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_FuFx_addition_forward = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_inner_solve = std::chrono::nanoseconds(0);

        std::chrono::nanoseconds duration_backward_recursion = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_initial_stage = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_forward_recursion = std::chrono::nanoseconds(0);

    protected:
        // number of leading columns of FuFx[k] that can be nonzero (the remaining columns are zero),
        // a negative value (or a missing entry) means all nx[k+1] columns
        std::vector<Index> FuFx_width;
        Index FuFx_effective_width(Index k, Index nxp1) const
        {
            return (k < static_cast<Index>(FuFx_width.size()) && FuFx_width[k] >= 0) ? std::min(FuFx_width[k], nxp1) : nxp1;
        }

    private:
        // temporaries, pre-allocated during construction to avoid allocation during
        // optimization
        std::vector<MatRealAllocated> FuFx_underbar;
        std::vector<MatRealAllocated> GuGx_tilde;
        std::vector<MatRealAllocated> GuGx_hat;
        std::vector<MatRealAllocated> RSQrqt_underbar;
        std::vector<MatRealAllocated> v_r_tilde;
        // solve_rhs: GuGx contributions of stage k+1 to the rhs [r; q] of stage k (the vector counterpart of
        // the updates of the last row of RSQrqt_underbar[k] in solve)
        std::vector<VecRealAllocated> v_RSQrqt_underbar;

        std::vector<MatRealAllocated> Ppt;
        std::vector<MatRealAllocated> Hh;
        std::vector<MatRealAllocated> AL;
        std::vector<MatRealAllocated> RSQrqt_tilde;
        std::vector<MatRealAllocated> Ggt_stripe;
        std::vector<MatRealAllocated> Ggt_tilde;
        std::vector<MatRealAllocated> GgLt;
        std::vector<MatRealAllocated> RSQrqt_hat;
        std::vector<MatRealAllocated> Llt;
        std::vector<MatRealAllocated> Llt_shift;
        std::vector<MatRealAllocated> GgIt_tilde;
        std::vector<MatRealAllocated> GgLIt;
        std::vector<MatRealAllocated> HhIt;
        std::vector<MatRealAllocated> PpIt_hat;
        std::vector<MatRealAllocated> LlIt;
        std::vector<MatRealAllocated> Ggt_ineq_temp;
        std::vector<VecRealAllocated> v_Ppt;
        std::vector<VecRealAllocated> v_Hh;
        std::vector<VecRealAllocated> v_AL;
        std::vector<VecRealAllocated> v_RSQrqt_tilde;
        std::vector<VecRealAllocated> v_Ggt_stripe;
        std::vector<VecRealAllocated> v_Ggt_tilde;
        std::vector<VecRealAllocated> v_GgLt;
        std::vector<VecRealAllocated> v_RSQrqt_hat;
        std::vector<VecRealAllocated> v_Llt;
        std::vector<VecRealAllocated> v_Llt_shift;
        std::vector<VecRealAllocated> v_GgIt_tilde;
        std::vector<VecRealAllocated> v_GgLIt;
        std::vector<VecRealAllocated> v_HhIt;
        std::vector<VecRealAllocated> v_PpIt_hat;
        std::vector<VecRealAllocated> v_LlIt;
        std::vector<VecRealAllocated> v_Ggt_ineq_temp;
        std::vector<VecRealAllocated> v_tmp;
        std::vector<PermutationMatrix> Pl;
        std::vector<PermutationMatrix> Pr;
        std::vector<PermutationMatrix> PlI;
        std::vector<PermutationMatrix> PrI;
        std::vector<Index> gamma;
        std::vector<Index> rho;
        Index rankI = 0;
        bool it_ref = true;
        bool perturbed_mode = false;
        double perturbed_mode_param = 1e-6;
        Scalar it_ref_acc = 1e-8;
        Scalar lu_fact_tol = 1e-5;
        bool diagnostic = false;
        bool increased_accuracy = true;

        bool print_debug_lines = false;
        bool print_initial_stage = false;
        bool write_factorization_file = false;
        std::string factorization_file_name = "factorization_info.py";

        // for debugging
        std::vector<Index> rank_k_values;
        std::vector<MatRealAllocated> LU;
        std::vector<Index> gamma_k_values;
        std::vector<MatRealAllocated> Ggt_eq;
        std::vector<MatRealAllocated> R_shur;
    };

    // define ImplicitOcpType augmented system solver
    template<>
    class AugSystemSolver<ImplicitOcpType> : public ModifiedAugSystemSolver
    {
    public:
        /**
         * @brief Constructs an AugSystemSolver<ImplicitOcpType> object.
         * @param info Problem information for the optimal control problem.
         */
        AugSystemSolver(const ProblemInfo &info);

        /**
         * @brief Registers the options of the base class and linsol_nb_of_implicit_states
         * (see set_nb_of_implicit_states).
         */
        void register_options(OptionRegistry &registry);

        /**
         * @brief Solves the augmented system without path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_x Diagonal regularization for primal variables.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve(const ProblemInfo &info, Jacobian<ImplicitOcpType> &jacobian,
                                       Hessian<ImplicitOcpType> &hessian, const VecRealView &D_x,
                                       const VecRealView &D_s, const VecRealView &f, const VecRealView &g,
                                       VecRealView &x, VecRealView &eq_mult);

        /**
         * @brief Solves the augmented system with path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_x Diagonal regularization for primal variables.
         * @param D_eq Diagonal regularization for equality constraints.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve(const ProblemInfo &info, Jacobian<ImplicitOcpType> &jacobian,
                                       Hessian<ImplicitOcpType> &hessian, const VecRealView &D_x,
                                       const VecRealView &D_eq, const VecRealView &D_s,
                                       const VecRealView &f, const VecRealView &g, VecRealView &x,
                                       VecRealView &eq_mult);

        /**
         * @brief Solves the system for a new right-hand side without path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve_rhs(const ProblemInfo &info,
                                           Jacobian<ImplicitOcpType> &jacobian,
                                           Hessian<ImplicitOcpType> &hessian, const VecRealView &D_s,
                                           const VecRealView &f, const VecRealView &g, VecRealView &x,
                                           VecRealView &eq_mult);

        /**
         * @brief Solves the system for a new right-hand side with path equality constraint regularization.
         * @param info Problem information.
         * @param jacobian Jacobian of the constraints.
         * @param hessian Hessian of the Lagrangian.
         * @param D_eq Diagonal regularization for equality constraints.
         * @param D_s Diagonal regularization for slack variables.
         * @param f Gradient of the objective function.
         * @param g Constraint residuals.
         * @param x [out] Solution vector for primal variables.
         * @param eq_mult [out] Solution vector for equality constraint multipliers.
         * @return Status flag indicating the outcome of the solve operation.
         */
        virtual LinsolReturnFlag solve_rhs(const ProblemInfo &info,
                                           Jacobian<ImplicitOcpType> &jacobian,
                                           Hessian<ImplicitOcpType> &hessian, const VecRealView &D_eq,
                                           const VecRealView &D_s, const VecRealView &f,
                                           const VecRealView &g, VecRealView &x, VecRealView &eq_mult);


        void set_performance_mode(bool set);
        void set_preprocessing_file_name(const std::string &name){preprocessing_file_name = name;};

        /**
         * @brief Sets the number of states of x[k+1] that appear implicitly in the dynamics.
         *
         * The first nz states of x[k+1] (zeta) are implicit, the remaining ne = nx[k+1] - nz states (y) are
         * explicit. The first nv = n_dyn[k] - ne dynamics equations are implicit and only depend on zeta,
         * the explicit equation nv + i reads -y[i] + f_i(u[k], x[k], zeta) = 0:
         * J = [D 0; Phi -I] with D of size nv x nz (nv can differ from nz) and Phi of size ne x nz. In terms
         * of Jt[k] = J^T this means Jt[k][nz:, 0:nv] = 0 (checked, a nonzero block throws) and
         * Jt[k][nz:, nv:] = -I (checked), Jt[k][0:nz, nv:] = Phi^T is arbitrary. Only D is factorized: with
         * rank r, r implicit equations determine r implicit states, the other nv - r implicit equations
         * become path constraints and the other nz - r implicit states become controls of the next stage.
         * The explicit states are replaced by y - Phi zeta in the modified problem (skipped when Phi = 0).
         * By default all states are implicit (J = D). If nv < 0, the full J is factorized.
         * @param nz Number of implicit states, the same for every stage (clipped to nx[k+1]).
         */
        void set_nb_of_implicit_states(const Index &nz);
        /**
         * @brief Sets the number of implicit states per stage (nz[k] refers to x[k+1], k = 0, ..., K-2).
         */
        void set_nb_of_implicit_states(const std::vector<Index> &nz);

        /**
         * @brief Enables the fast solve_rhs (option linsol_implicit_rhs_fast_path, default true): when every
         * J[k] is structured with a full rank implicit block D, solve_rhs reuses the preprocessed matrices of
         * the last solve and only transforms the rhs vectors (instead of preprocessing all matrices again).
         */
        void set_rhs_fast_path(const bool &value) { use_rhs_fast_path = value; }

        /**
         * @brief Chooses how Phi != 0 (J = [D 0; Phi -I]) is handled on stages where D has full column rank
         * (rank nz) (option linsol_implicit_phi_dl_route, default true).
         *
         * true: D_L route. Phi Z_R^-1 [-I 0] Z_L^-1 times the implicit equations is subtracted from the explicit
         * equations (D_L = [0 Z_L; I X Z_L], D_R a permutation), i.e. y = f(u, x, zeta(u, x)) is substituted into the
         * explicit dynamics of stage k: one product on BAbt[k], stage k+1 is left untouched.
         * false: D_R route on every stage. The explicit states are replaced by y - Phi zeta (D_L a permutation,
         * D_R = [-Phi I; Z_R 0]), which transforms all matrices acting on x[k+1]. Stages where D has rank < nz always
         * use the D_R route.
         */
        void set_phi_dl_route(const bool &value) { use_phi_dl_route = value; }

        /**
         * @brief Reuse the Jacobian part of the preprocessing for inertia-correction retries (option
         * linsol_implicit_reuse_preprocessing, default true): when the interior-point algorithm refactorizes the same
         * KKT matrices with another regularization (hints::kkt_matrices_unchanged), the factorization of D, the
         * transformation of BAbt and the structure checks of the previous factorization are reused. Only when every
         * stage is structured with a full rank D (the fast solve_rhs path is valid), no stage uses the D_R route and
         * there is no equality penalty D_eq; the results are bit-identical.
         */
        void set_reuse_preprocessing(const bool &value) { use_reuse_preprocessing = value; }

        std::chrono::nanoseconds duration_preprocess = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_preprocess_jac = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_preprocess_hess = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_preprocess_regularization = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_preprocess_decomposition = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_printing_preprocessed = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_decomp_copies = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_decomp_decomp = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_decomp_scale1 = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_decomp_scale2 = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_decomp_permutation = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_decomp_store = std::chrono::nanoseconds(0);
        // structured stages of PreProcess (only with PROFILE): 0 BAbt transformation, 1 implicit equations -> path
        // constraints, 2 P_r^T on BAbt (r == nz), 3 saving matrices, 4 RSQrqt[k+1], 5 FuFx[k] -> GuGx[k],
        // 6 BAbt[k+1] and FuFx[k+1] rows, 7 Gg_eqt[k+1] rows, 8 states -> controls (TreatStatesAsInputs), 9 FuFx width,
        // 10 substitution y~ = y - Phi zeta (only for Phi != 0)
        std::chrono::nanoseconds duration_structured[11] = {};
        std::chrono::nanoseconds duration_preprocess_info = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_preprocess_modify_rhs = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_solve = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_postprocess = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_copying_rhs = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_post_rearrange_solution = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_post_scale_solution = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_post_reset_jacobian_pre = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_post_reset_hessian_pre = std::chrono::nanoseconds(0);
        std::chrono::nanoseconds duration_post_regularization = std::chrono::nanoseconds(0);
    private:
        // returns info itself when no stage is rank deficient, the modified problem info otherwise
        const ProblemInfo &PreProcess(const ProblemInfo &info,
                        Jacobian<ImplicitOcpType> &jacobian,
                        Hessian<ImplicitOcpType> &hessian,
                        VecRealView &f, VecRealView &g,
                        VecRealView* D_x, VecRealView* D_eq, VecRealView* D_s);

        // save the matrices that are modified during the preprocessing only when they are modified
        void SaveGg_eqt(const ProblemInfo &info, Jacobian<ImplicitOcpType> &jacobian, Index k);
        void SaveGg_ineqt(const ProblemInfo &info, Jacobian<ImplicitOcpType> &jacobian, Index k);
        void SaveFuFx(const ProblemInfo &info, Hessian<ImplicitOcpType> &hessian, Index k);
        void SaveGuGx(const ProblemInfo &info, Hessian<ImplicitOcpType> &hessian, Index k);
        void RestoreSavedMatrices(const ProblemInfo &info, Jacobian<ImplicitOcpType> &jacobian, Hessian<ImplicitOcpType> &hessian);

        void PostProcess(const ProblemInfo &info,
                         const ProblemInfo &modified_info,
                         Jacobian<ImplicitOcpType> &jacobian,
                         Hessian<ImplicitOcpType> &hessian,
                         VecRealView &x, VecRealView &eq_mult,
                         const VecRealView* D_s, const VecRealView* D_eq,
                         const VecRealView &g,
                         bool reset_matrices = true);

        // fast solve_rhs: the rhs part of PreProcess (for structured stages with a full rank D only), it maps
        // (f, g) of the original problem to (f_out, g_out) of the modified problem without touching any matrix
        void PreProcessRhs(const ProblemInfo &info, const ProblemInfo &modified_info,
                           const Jacobian<ImplicitOcpType> &jacobian,
                           const VecRealView &f, const VecRealView &g, const VecRealView &D_s,
                           VecRealView &f_out, VecRealView &g_out);

        // take last (nx_next - rank) columns (or rows) and insert them after
        // the first nu_next columns (or rows) of A, while shifting all
        // remaining columns (or rows) to the end of A
        // structured stages with new controls: permute the implicit state rows / columns of A (starting at row /
        // column N) by state_perm, add the U1U2t contribution of y1 to y2 and store them as [y2; y1]
        void PermuteUpdateStateRows(MatRealAllocated &A, Index N, Index nz, Index r, Index w, const MatRealAllocated &U1U2t);
        void PermuteUpdateStateCols(MatRealAllocated &A, Index N, Index nz, Index r, Index h, const MatRealAllocated &U1U2t);
        std::vector<Index> state_perm;
        std::vector<Index> col_perm; // column permutations of BAbt in the structured preprocessing
        void TreatStatesAsInputs(Index nu_next, Index nx_next, Index rank, 
                                 MatRealAllocated& A, bool rows=false);

        bool print_debug = false;
        bool print_preprocessed_system = false;
        bool write_preprocessing_file = false;
        std::string preprocessing_file_name = "preprocess_info..py";
        bool verify_preprocessed_solution = false;
        bool print_final_solution = false;

        double lu_fact_tol = 1e-5;

        // memory allocations
        std::vector<Index> number_of_states;
        std::vector<Index> number_of_controls;
        std::vector<Index> number_of_eq_constraints;
        std::vector<Index> number_of_ineq_constraints;
        std::vector<VecRealAllocated> f_copy;
        std::vector<VecRealAllocated> g_copy;
        std::vector<VecRealAllocated> D_x_copy;
        std::vector<VecRealAllocated> D_s_copy;
        std::vector<VecRealAllocated> D_eq_copy;
        std::vector<VecRealAllocated> x_copy;
        std::vector<VecRealAllocated> eq_mult_copy;

        std::unique_ptr<MatRealAllocated> scratch = std::make_unique<MatRealAllocated>(0,0);
        std::vector<MatRealAllocated> JBAbt;
        std::vector<MatRealAllocated> JBAbt_modified;
        // solve_rhs: [g_ineq / D_s]^T, used to add the inequality contribution to the last row of RSQrqt
        std::vector<MatRealAllocated> ineq_rhs_row;
        // solve: Gg_ineqt D_s^-1
        std::vector<MatRealAllocated> ineq_scaled;
        // std::vector<PermutationMatrix> Pr_extended;

        // number of implicit states of x[k+1] (see set_nb_of_implicit_states)
        std::vector<Index> nb_implicit_states;
        // true when J[k] = [D 0; Phi -I] was handled by factorizing only the implicit block D
        std::vector<bool> structured_stage;
        // structured stages: true when Phi (the dependence of the explicit dynamics on the implicit states of
        // x[k+1]) is nonzero, determined in PreProcess while checking the structure of J[k]. Only then are the
        // matrices of stage k+1 (and the columns of FuFx[k]) transformed by D_R^-1 = [I 0; Phi I].
        std::vector<bool> phi_nonzero;
        // structured stages with Phi != 0 that use the D_L route (rank of D == nz and use_phi_dl_route), see
        // set_phi_dl_route; the other stages with Phi != 0 use the D_R route
        std::vector<bool> phi_dl;
        bool use_phi_dl_route = true;
        // true when the modified problem has other dimensions than the original one, i.e. when some
        // dynamics constraints are treated as path constraints or some states as controls
        // (rank(J[k]) < n_dyn[k] or rank(J[k]) < nx[k+1])
        bool dims_modified = false;
        std::shared_ptr<ProblemInfo> modified_info_storage; // (ProblemInfo is incomplete here)
        std::vector<bool> Gg_eqt_saved;
        std::vector<bool> Gg_ineqt_saved;
        std::vector<bool> FuFx_saved;
        std::vector<bool> GuGx_saved;

        // fast solve_rhs (see set_rhs_fast_path)
        bool use_rhs_fast_path = true;
        // set by the preprocessing of solve: true when every stage is structured with a full rank D, so that the
        // variables of the modified problem are those of the original one up to the substitution y - Phi zeta
        // (solve_rhs then only needs the preprocessed BAbt, cached below, and the transformed rhs)
        bool rhs_fast_path_valid = false;
        std::vector<MatRealAllocated> BAbt_preprocessed;
        std::vector<VecRealAllocated> v_rhs_dyn;  // dynamics rhs of one stage
        std::vector<VecRealAllocated> v_rhs_ineq; // g_ineq / D_s of one stage

        // reuse of the preprocessing for inertia-correction retries (see set_reuse_preprocessing)
        bool use_reuse_preprocessing = true;
        bool reuse_valid = false;                  // the last factorization can be reused
        std::vector<VecRealAllocated> g_saved_orig; // g of the last factorization (its dynamics rhs is compared)
        std::vector<VecRealAllocated> g_saved_pre;  // transformed g of the last factorization (dynamics rhs)
        // PreProcess transforms BAbt out of place (from BAbt_original into BAbt): true when BAbt[k] already holds
        // valid data (the transformed matrix, or a copy of the original one that is then transformed in place)
        std::vector<char> babt_ready;
    };

} // namespace fatrop

#endif //__fatrop_ocp_aug_system_solver_hpp__
