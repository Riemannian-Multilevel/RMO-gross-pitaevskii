/**
 * @file
 * @brief Checks the matrix form of the grid transfers between the meshes of two consecutive levels, for
 * LinearTransferMG (used by main_coarse) and LinearTransfer (used by main_bench).
 *
 * Meshes, elements and constraints are those of GrossPitaevskiiPackage on \f$ [-1, 1]^d \f$: Q1 and Q2 in 2D and 3D,
 * P1 and P2 with bubble on triangles, each with Neumann (no constraints) and homogeneous Dirichlet boundary
 * conditions. \f$ P \f$ is to_fine_mesh(), \f$ R \f$ is to_coarse_mesh(), \f$ \varphi_j \f$ is the basis function of
 * the coarse DoF \f$ j \f$, and a DoF is free if it is not constrained. The checks:
 *
 * - Column \f$ j \f$ of \f$ P \f$ holds the values of \f$ \varphi_j \f$ at the fine support points (the spaces are
 *   nested), for free \f$ j \f$; rows of constrained fine DoFs are zero. The reference evaluates \f$ \varphi_j \f$ by
 *   point location (FEFieldFunction), independently of the transfer code.
 * - Without constraints, the rows of \f$ P \f$ sum to 1.
 * - \f$ R \f$ is injection: a free row has a single entry 1, a constrained row is zero. \f$ R P = I \f$ on the free
 *   DoFs then holds only if row \f$ i \f$ picks the fine DoF at the support point of the coarse DoF \f$ i \f$.
 * - LinearTransferMG::Tfine() is \f$ P^\top \f$. Its rows sum to up to \f$ 2^d \f$ for Q1, those of \f$ R \f$ to 1.
 * - \f$ P^\top M_h P = M_H - D_H \f$ with the constrained mass matrices (fe::assemble_mass(), as in the runs) and
 *   \f$ D_H \f$ the diagonal of \f$ M_H \f$ at the constrained DoFs: on the free DoFs, the adjoint transports,
 *   written with \f$ P \f$, are Version III (gpe/transport.h). It needs a quadrature that is exact for products of
 *   two basis functions: that of the runs, except for P2 with bubble (cubic bubble), for which the test uses
 *   QGaussSimplex(4).
 *
 * P2 with bubble is not checked with Dirichlet constraints: MGTwoLevelTransfer::reinit() (deal.II 9.7.1) aborts for
 * FE_SimplexP_Bubbles if the coarse constraints are not empty.
 */
#include "check.h"

#include <rmo/fe/assemble.h>
#include <rmo/fe/interpolate.h>
#include <rmo/fe/util.h>
#include <rmo/gpe/gpe.h>

#include <deal.II/base/multithread_info.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/fe_field_function.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace rmo;
using namespace rmo::gpe;
using namespace rmo::test;
using namespace dealii;

namespace
{
constexpr double tol = 1e-12;

//! Selection of the rows (or columns) of a matrix: row i is selected if entry i is true.
using Mask = std::vector<bool>;

using TransferMethod = void (LinearTransferBase::*)(const Vector<double>&, Vector<double>&) const;

//! Matrix of a method of @p transfer, with column j the image of the unit vector e_j.
FullMatrix<double> matrix_of(const LinearTransferBase& transfer, TransferMethod method, unsigned n_src, unsigned n_dst)
{
    FullMatrix<double> A(n_dst, n_src);
    Vector<double> e_j(n_src), col(n_dst);

    for (unsigned j = 0; j < n_src; j++) {
        e_j    = 0.0;
        e_j[j] = 1.0;
        (transfer.*method)(e_j, col);

        for (unsigned i = 0; i < n_dst; i++) {
            A(i, j) = col[i];
        }
    }
    return A;
}

//! Column j: the coarse basis function of DoF j, interpolated on the fine mesh by point evaluation.
template <int dim>
FullMatrix<double> interpolation_matrix(const GrossPitaevskiiPackage<dim>& coarse,
                                        const GrossPitaevskiiPackage<dim>& fine)
{
    FullMatrix<double> A(fine.n_dofs(), coarse.n_dofs());
    Vector<double> e_j(coarse.n_dofs()), col(fine.n_dofs());

    for (unsigned j = 0; j < A.n(); j++) {
        e_j    = 0.0;
        e_j[j] = 1.0;
        const Functions::FEFieldFunction<dim> phi_j(coarse.get_dofs(), e_j, coarse.get_mapping());
        VectorTools::interpolate(fine.get_mapping(), fine.get_dofs(), phi_j, col);

        for (unsigned i = 0; i < A.m(); i++) {
            A(i, j) = col[i];
        }
    }
    return A;
}

//! Consistent mass matrix of @p package with @p quadrature, assembled as in the runs (fe::assemble_mass()) with
//! @p constraints: a constrained row and column is zero except for a positive diagonal entry.
template <int dim>
FullMatrix<double> mass_matrix(const GrossPitaevskiiPackage<dim>& package, const Quadrature<dim>& quadrature,
                               const AffineConstraints<double>& constraints)
{
    SparsityPattern sparsity;
    sparsity.copy_from(fe::make_sparsity_pattern(package.get_dofs(), constraints));

    SparseMatrix<double> M(sparsity);
    fe::assemble_mass(M, package.get_dofs(), quadrature, package.get_mapping(), constraints);

    FullMatrix<double> F(M.m());
    F.copy_from(M);
    return F;
}

FullMatrix<double> transpose(const FullMatrix<double>& A)
{
    FullMatrix<double> At(A.n(), A.m());
    At.copy_transposed(A);
    return At;
}

FullMatrix<double> difference(const FullMatrix<double>& A, const FullMatrix<double>& B)
{
    FullMatrix<double> D(A);
    D.add(-1.0, B);
    return D;
}

//! Largest \f$ |A_{ij}| \f$ over the selected rows i and columns j; NaN if one of these entries is NaN.
double max_abs(const FullMatrix<double>& A, const Mask& rows, const Mask& cols)
{
    AssertDimension(A.m(), rows.size());
    AssertDimension(A.n(), cols.size());

    double result = 0.0;
    for (unsigned i = 0; i < A.m(); i++) {
        for (unsigned j = 0; j < A.n(); j++) {
            if (rows[i] && cols[j]) {
                result = max_or_nan(result, std::abs(A(i, j)));
            }
        }
    }
    return result;
}

//! Largest \f$ |P_{ij} - (P_{ref})_{ij}| \f$ over the free coarse DoFs j, and largest \f$ |P_{ij}| \f$ over the
//! constrained fine DoFs i.
double error_interpolation(const FullMatrix<double>& P, const FullMatrix<double>& P_ref, const Mask& free_c,
                           const Mask& constrained_f)
{
    const Mask all_c(P.n(), true), all_f(P.m(), true);
    return max_or_nan(max_abs(difference(P, P_ref), all_f, free_c), max_abs(P, constrained_f, all_c));
}

//! Largest deviation of a row sum of @p P from 1; NaN if one is NaN.
double error_row_sums(const FullMatrix<double>& P)
{
    double result = 0.0;
    for (unsigned i = 0; i < P.m(); i++) {
        double sum = 0.0;
        for (unsigned j = 0; j < P.n(); j++) {
            sum += P(i, j);
        }
        result = max_or_nan(result, std::abs(sum - 1.0));
    }
    return result;
}

//! Number of rows of @p R that do not have the form of an injection: a free row has a single nonzero entry, equal
//! to 1, a constrained row is zero.
unsigned n_rows_not_injection(const FullMatrix<double>& R, const Mask& free_c)
{
    unsigned n_bad = 0;
    for (unsigned i = 0; i < R.m(); i++) {
        unsigned n_nonzero = 0;
        bool     is_one    = true;
        for (unsigned j = 0; j < R.n(); j++) {
            if (!(std::abs(R(i, j)) <= tol)) {  // NaN counts as nonzero
                n_nonzero++;
                is_one = is_one && std::abs(R(i, j) - 1.0) <= tol;
            }
        }
        n_bad += n_nonzero != (free_c[i] ? 1u : 0u) || !is_one;
    }
    return n_bad;
}

//! Largest \f$ |(R P - I)_{ij}| \f$ over the free coarse DoFs i and j.
double error_left_inverse(const FullMatrix<double>& R, const FullMatrix<double>& P, const Mask& free_c)
{
    FullMatrix<double> RP(R.m(), P.n());
    R.mmult(RP, P);
    for (unsigned i = 0; i < RP.m(); i++) {
        RP(i, i) -= 1.0;
    }
    return max_abs(RP, free_c, free_c);
}

//! Checks that the errors of LinearTransfer and LinearTransferMG are at most tol (NaN fails).
void check_both(CheckReport& report, double error, double error_mg, const std::string& name)
{
    report.check(error <= tol && error_mg <= tol, name,
                 "max diff LinearTransfer " + sci(error) + ", LinearTransferMG " + sci(error_mg));
}

template <int dim>
void check_transfers(CheckReport& report, MeshKind mesh, int degree, BoundaryCondition bc, unsigned n_levels,
                     const std::string& name)
{
    GPE_Options options{};
    options.dimension = dim;
    options.degree    = degree;
    options.radius    = 1.0;
    options.bc        = bc;
    options.mesh_kind = mesh;

    const GrossPitaevskiiPackage<dim> coarse(options, n_levels);
    const GrossPitaevskiiPackage<dim> fine(options, n_levels + 1);
    const unsigned n_c = coarse.n_dofs();
    const unsigned n_f = fine.n_dofs();

    Mask free_c(n_c), constrained_f(n_f);
    for (unsigned i = 0; i < n_c; i++) {
        free_c[i] = !coarse.get_constraints().is_constrained(i);
    }
    for (unsigned i = 0; i < n_f; i++) {
        constrained_f[i] = fine.get_constraints().is_constrained(i);
    }

    const fe::LinearTransfer<dim>   transfer(coarse.get_dofs(), fine.get_dofs(), coarse.get_constraints(),
                                             fine.get_constraints());
    const fe::LinearTransferMG<dim> transfer_mg(coarse.get_dofs(), fine.get_dofs(), coarse.get_constraints(),
                                                fine.get_constraints());

    const auto P     = matrix_of(transfer,    &LinearTransferBase::to_fine_mesh,   n_c, n_f);
    const auto R     = matrix_of(transfer,    &LinearTransferBase::to_coarse_mesh, n_f, n_c);
    const auto P_mg  = matrix_of(transfer_mg, &LinearTransferBase::to_fine_mesh,   n_c, n_f);
    const auto R_mg  = matrix_of(transfer_mg, &LinearTransferBase::to_coarse_mesh, n_f, n_c);
    const auto T_mg  = matrix_of(transfer_mg, &LinearTransferBase::Tfine,          n_f, n_c);
    const auto P_ref = interpolation_matrix(coarse, fine);

    check_both(report, error_interpolation(P, P_ref, free_c, constrained_f),
               error_interpolation(P_mg, P_ref, free_c, constrained_f),
               name + ": P is the interpolation of the coarse basis");

    if (coarse.get_constraints().n_constraints() == 0) {
        check_both(report, error_row_sums(P), error_row_sums(P_mg), name + ": rows of P sum to 1");
    }

    const unsigned n_bad = n_rows_not_injection(R, free_c), n_bad_mg = n_rows_not_injection(R_mg, free_c);
    report.check(n_bad == 0 && n_bad_mg == 0, name + ": R is injection",
                 "rows of another form: LinearTransfer " + std::to_string(n_bad) + ", LinearTransferMG "
                     + std::to_string(n_bad_mg));

    check_both(report, error_left_inverse(R, P, free_c), error_left_inverse(R_mg, P_mg, free_c),
               name + ": R P = I on the free DoFs");

    const double error_T = max_abs(difference(T_mg, transpose(P_mg)), Mask(n_c, true), Mask(n_f, true));
    report.check(error_T <= tol, name + ": LinearTransferMG::Tfine is P^T", "max diff " + sci(error_T));

    // The quadrature of the runs, except for P2 with bubble (see the file comment)
    const Quadrature<dim> quadrature = (mesh == MeshKind::SIMPLEX && degree == 2)
        ? Quadrature<dim>(QGaussSimplex<dim>(4)) : Quadrature<dim>(coarse.get_quadrature());
    const auto M_c = mass_matrix(coarse, quadrature, coarse.get_constraints());
    const auto M_f = mass_matrix(fine, quadrature, fine.get_constraints());
    FullMatrix<double> G(n_c);  // P^T M_h P + D_H
    G.triple_product(M_f, P_mg, P_mg, true, false);
    for (unsigned j = 0; j < n_c; j++) {
        if (!free_c[j]) {
            G(j, j) += M_c(j, j);
        }
    }
    const double error_G = max_abs(difference(G, M_c), Mask(n_c, true), Mask(n_c, true));
    report.check(error_G <= tol, name + ": P^T M_h P = M_H - D_H", "max diff " + sci(error_G));
}

} // namespace


int main()
{
    std::cerr.setstate(std::ios::failbit);  // silence the mesh statistics of GrossPitaevskiiPackage
    MultithreadInfo::set_thread_limit(1);   // the matrices are built from many small calls, threads only add overhead

    return run_tests([](CheckReport& report) {
        for (const auto bc : {BoundaryCondition::NEUMANN, BoundaryCondition::DIRICHLET}) {
            const std::string b = bc == BoundaryCondition::NEUMANN ? " Neumann" : " Dirichlet";
            // Coarse meshes: 3 levels are 4 x 4 squares, 2 levels are 2 x 2 x 2 cubes or 32 triangles
            check_transfers<2>(report, MeshKind::QUADRILATERAL, 1, bc, 3, "Q1 2D" + b);
            check_transfers<2>(report, MeshKind::QUADRILATERAL, 2, bc, 3, "Q2 2D" + b);
            check_transfers<3>(report, MeshKind::QUADRILATERAL, 1, bc, 2, "Q1 3D" + b);
            check_transfers<3>(report, MeshKind::QUADRILATERAL, 2, bc, 2, "Q2 3D" + b);
            check_transfers<2>(report, MeshKind::SIMPLEX, 1, bc, 2, "P1 2D" + b);
            if (bc == BoundaryCondition::NEUMANN) {  // see the file comment
                check_transfers<2>(report, MeshKind::SIMPLEX, 2, bc, 2, "P2-bubble 2D" + b);
            }
        }
    });
}
