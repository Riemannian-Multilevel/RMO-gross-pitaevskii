/**
 * @file
 * @brief Checks the transposes of lac.h with a nonsymmetric matrix \f$ A \f$.
 *
 * - TransposeMatrix of a non-square matrix: its sizes, vmult() is \f$ A^\top \f$ and Tvmult() is \f$ A \f$.
 * - InverseMatrix::Tvmult() and PreconditionInverse::Tvmult() solve \f$ A^\top x = b \f$ (GMRES, each
 *   preconditioner) to the relative tolerance. \f$ \|b\|_2 \f$ is about 1e-2, so that a solve to the absolute
 *   tolerance would leave a relative residual about 100 times too large.
 * - They use the transposed preconditioner. \f$ A \f$ is tridiagonal, so its ILU has no fill-in and is exact: the
 *   preconditioner applies \f$ P^{-1} = A^{-1} \f$. GMRES for \f$ A \f$ with \f$ P^{-1} \f$, and for \f$ A^\top \f$
 *   with \f$ P^{-\top} = A^{-\top} \f$, converges in one step; a second one happens when the residual estimate after
 *   the first rounds above the tolerance. For \f$ A^\top \f$ with \f$ P^{-1} \f$ it takes about n steps (51 for
 *   n = 50), since \f$ A^\top A^{-1} \neq I \f$.
 */
#include "check.h"

#include <rmo/lac.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_ilu.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <cmath>
#include <string>
#include <utility>

using namespace rmo;
using namespace rmo::test;
using namespace dealii;

namespace
{
constexpr unsigned n       = 50;
constexpr double   tol     = 1e-10;    // relative tolerance of the solves
constexpr double   tol_res = 2 * tol;  // bound of the recomputed relative residuals (GMRES measures them, see lac.h)
constexpr unsigned max_steps_exact = 2;  // GMRES steps with the exact preconditioner (header)

//! Tridiagonal \f$ [-1 - c, d_i, -1 + c] \f$ with \f$ d_i = 2 + i / n \f$ (central-difference
//! convection-diffusion-reaction): nonsymmetric for \f$ c \neq 0 \f$; the diagonal varies, so that the
//! DIAGONAL preconditioner differs from none.
struct NonsymmetricMatrix
{
    explicit NonsymmetricMatrix(const double c)
    {
        DynamicSparsityPattern dsp(n, n);
        for (unsigned i = 0; i < n; i++) {
            for (unsigned j = (i > 0 ? i - 1 : 0); j <= std::min(i + 1, n - 1); j++) {
                dsp.add(i, j);
            }
        }
        sparsity.copy_from(dsp);
        A.reinit(sparsity);

        for (unsigned i = 0; i < n; i++) {
            A.set(i, i, 2.0 + static_cast<double>(i) / n);
            if (i > 0) {
                A.set(i, i - 1, -1.0 - c);
            }
            if (i + 1 < n) {
                A.set(i, i + 1, -1.0 + c);
            }
        }
    }

    SparsityPattern      sparsity;
    SparseMatrix<double> A;
};

//! \f$ \| A^\top x - b \|_2 / \| b \|_2 \f$
double transpose_residual(const SparseMatrix<double>& A, const Vector<double>& x, const Vector<double>& b)
{
    Vector<double> r(b.size());
    A.Tvmult(r, x);
    r -= b;
    return r.l2_norm() / b.l2_norm();
}

//! \f$ \| A x - b \|_2 / \| b \|_2 \f$
double residual(const SparseMatrix<double>& A, const Vector<double>& x, const Vector<double>& b)
{
    Vector<double> r(b.size());
    A.vmult(r, x);
    r -= b;
    return r.l2_norm() / b.l2_norm();
}

SolverOptions gmres(const Precondition precond)
{
    return SolverOptions{.max_inner = 1000, .tol_inner = tol, .solver = SolverMethod::GMRES, .precond = precond};
}

} // namespace


int main()
{
    return run_tests([](CheckReport& report) {
        // TransposeMatrix of a 2 x 3 matrix
        FullMatrix<double> B(2, 3);
        for (unsigned i = 0; i < 2; i++) {
            for (unsigned j = 0; j < 3; j++) {
                B(i, j) = 1.0 + i + 10.0 * j;
            }
        }
        const TransposeMatrix<FullMatrix<double>, Vector<double>> B_t(B);
        report.check(B_t.m() == 3 && B_t.n() == 2, "TransposeMatrix: m() = A.n(), n() = A.m()",
                     "m() " + std::to_string(B_t.m()) + ", n() " + std::to_string(B_t.n()));

        Vector<double> u(2), Bt_u(3), B_Tvmult_u(3);
        u[0] = 1.0;
        u[1] = -2.0;
        B_t.vmult(Bt_u, u);
        B.Tvmult(B_Tvmult_u, u);
        Bt_u -= B_Tvmult_u;
        report.check(Bt_u.l2_norm() == 0.0, "TransposeMatrix::vmult() = A.Tvmult()");

        Vector<double> w(3), Bt_T_w(2), B_w(2);
        w[0] = 1.0;
        w[1] = -2.0;
        w[2] = 3.0;
        B_t.Tvmult(Bt_T_w, w);
        B.vmult(B_w, w);
        Bt_T_w -= B_w;
        report.check(Bt_T_w.l2_norm() == 0.0, "TransposeMatrix::Tvmult() = A.vmult()");

        // A^T x = b and A x = b, nonsymmetric A
        const NonsymmetricMatrix nm(0.5);
        const SparseMatrix<double>& A = nm.A;
        Vector<double> b(n), x(n);
        for (unsigned i = 0; i < n; i++) {
            b[i] = 1e-3 * (1.0 + std::sin(1.0 + i));
        }

        // InverseMatrix with the exact ILU preconditioner
        SparseILU<double> ilu;
        ilu.initialize(A);
        const InverseMatrix<SparseMatrix<double>, SparseILU<double>> inv_ilu(A, gmres(Precondition::SPARSE_ILU), ilu);

        inv_ilu.vmult(x, b);
        const unsigned steps_exact = inv_ilu.control().last_step();
        report.check(residual(A, x, b) < tol_res, "InverseMatrix::vmult(): A x = b",
                     "residual " + sci(residual(A, x, b)));
        report.check(steps_exact <= max_steps_exact, "InverseMatrix::vmult(): one or two steps with the exact ILU",
                     "GMRES iterations " + std::to_string(steps_exact));
        report.check(transpose_residual(A, x, b) > 1e-2, "A x = b and A^T x = b have different solutions",
                     "A^T residual of the solution of A x = b " + sci(transpose_residual(A, x, b)));

        inv_ilu.Tvmult(x, b);
        report.check(transpose_residual(A, x, b) < tol_res, "InverseMatrix::Tvmult(): A^T x = b",
                     "residual " + sci(transpose_residual(A, x, b)));
        report.check(inv_ilu.control().last_step() <= max_steps_exact,
                     "InverseMatrix::Tvmult() preconditions with the transpose",
                     "GMRES iterations with the exact ILU " + std::to_string(inv_ilu.control().last_step()));

        // InverseMatrix without a preconditioner
        const PreconditionIdentity identity;
        const InverseMatrix<SparseMatrix<double>, PreconditionIdentity> inv(A, gmres(Precondition::NONE), identity);
        inv.Tvmult(x, b);
        report.check(transpose_residual(A, x, b) < tol_res, "InverseMatrix::Tvmult(), no preconditioner: A^T x = b",
                     "residual " + sci(transpose_residual(A, x, b)));

        // PreconditionInverse of a LinearCombination, each preconditioner
        LinearCombination<Vector<double>, SparseMatrix<double>> op;
        op.add_component(1.0, A);
        op.reinit(n);

        using Named = std::pair<Precondition, std::string>;
        for (const auto& [precond, name] : {Named{Precondition::NONE, "NONE"},
                                            Named{Precondition::DIAGONAL, "DIAGONAL"},
                                            Named{Precondition::SPARSE_ILU, "SPARSE_ILU"}}) {
            PreconditionInverse<decltype(op), SparseMatrix<double>> inv_op(op, gmres(precond));
            inv_op.update_static(A);
            inv_op.update_dynamic(op.diagonal());

            inv_op.Tvmult(x, b);
            report.check(transpose_residual(A, x, b) < tol_res,
                         "PreconditionInverse::Tvmult(), " + name + ": A^T x = b",
                         "residual " + sci(transpose_residual(A, x, b)) + ", "
                         + std::to_string(inv_op.n_steps()) + " iterations");
            if (precond == Precondition::SPARSE_ILU) {
                report.check(inv_op.n_steps() <= max_steps_exact,
                             "PreconditionInverse::Tvmult() preconditions with the transpose",
                             "GMRES iterations with the exact ILU " + std::to_string(inv_op.n_steps()));
            }
        }
    });
}
