#ifndef RMO_GPE_KERNELS_H
#define RMO_GPE_KERNELS_H

#include <rmo/lac.h>
#include <rmo/gpe/manifold.h>
#include <rmo/gpe/metric.h>

/**
 * @file
 * @brief Numerical kernels of the Gross-Pitaevskii oracles: eigenvalue residuals, Riemannian gradients on the
 * unit-mass sphere, and value, directional derivative and gradient of the coarse models. The M-norms of the
 * residuals, which the solvers report and stop on, are in residual.h.
 *
 * Arguments: the state `x` (coarse models: the variable `zeta`), the mass matrix `M`, the operator
 * \f$ A = A(x) \f$ and the inverse operators of \f$ M \f$ and \f$ A \f$ (any types with `vmult`), and the result.
 *
 * Coarse models: \f$ \Psi(\zeta) = E(\zeta) - \langle w, R_\phi^{-1}(\zeta) \rangle_G \f$ with the base point
 * \f$ \phi \f$ (`phi`), the correction \f$ w \f$, the inverse retraction \f$ R_\phi^{-1} \f$ of
 * ellipsoid::retract_inv_by_norm(), and the metric \f$ G \f$ of the correction term. The kernels take
 * \f$ G w \f$ (`Gw`): the model depends on \f$ w \f$ only through \f$ (G w)^\top v \f$ for \f$ v \f$ in the tangent
 * space at \f$ \phi \f$, so a multiple of \f$ M \phi \f$ added to `Gw` changes nothing. `coarse_mass_*` and
 * `coarse_frobenius_*` are the gradients of the coarse oracles with the M- and the F-metric model.
 *
 * Shared by the oracles (oracle.h, oracle_coarse.h), the iterations (iteration.h) and the tests.
 */
namespace rmo::gpe::kernels
{

// -------------------------------------------------------------------------
// Eigenvalue residuals
// -------------------------------------------------------------------------
/**
 * @brief Residual of the tilted Gross-Pitaevskii eigenvalue problem.
 *
 * \f[ r = A x - g - \lambda M x, \qquad \lambda = \frac{x^\top (A x - g)}{x^\top M x} \f]
 *
 * The tilt @p g is the linear term of a coarse model, see coarse_eigen_residual().
 *
 * @param A The state-dependent total linear operator (\f$A_x\f$).
 * @param M The mass matrix (\f$M\f$).
 * @param x The current state vector.
 * @param g The linear (tilt) term.
 */
template <typename MatrixType>
Vector<double> eigen_residual(const MatrixType& A, const MatrixType& M, const Vector<double>& x,
                              const Vector<double>& g)
{
    Vector<double> Mx(x.size());
    M.vmult(Mx, x);
    const double mass = x * Mx;

    Vector<double> Ax(x.size());
    A.vmult(Ax, x);
    const double lambda = (x * Ax - x * g) / mass;  // (tilted) Rayleigh quotient

    Vector<double> r(Ax);
    r.add(-1.0, g);
    r.add(-lambda, Mx);

    return r;
}

/**
 * @brief Residual of the Gross-Pitaevskii eigenvalue problem, \f$ r = A x - \lambda M x \f$ with the
 * Rayleigh quotient \f$ \lambda = x^\top A x / x^\top M x \f$.
 */
template <typename MatrixType>
Vector<double> eigen_residual(const MatrixType& A, const MatrixType& M, const Vector<double>& x)
{
    Vector<double> Mx(x.size());
    M.vmult(Mx, x);
    const double mass = x * Mx;

    Vector<double> Ax(x.size());
    A.vmult(Ax, x);
    const double lambda = x * Ax / mass;  // Rayleigh quotient

    Vector<double> r(Ax);
    r.add(-lambda, Mx);

    return r;
}

/**
 * @brief Residual of the coarse model \f$ E(\zeta) - \langle w, R_\phi^{-1}(\zeta) \rangle_G \f$: eigen_residual()
 * with the tilt \f$ g = \mathrm{D}R_\phi^{-1}(\zeta)^\top G w \f$ (ellipsoid::retract_inv_diff_by_norm_transpose()),
 * the Euclidean gradient of the correction term.
 *
 * @param Gw The correction \f$ w \f$ with the metric \f$ G \f$ of the correction term applied.
 */
template <typename MatrixType>
Vector<double> coarse_eigen_residual(const MatrixType& A, const MatrixType& M, const Vector<double>& zeta,
                                     const Vector<double>& phi, const Vector<double>& Gw)
{
    Vector<double> grad_tilt(zeta.size());
    ellipsoid::retract_inv_diff_by_norm_transpose(M, phi, zeta, Gw, grad_tilt);

    return eigen_residual(A, M, zeta, grad_tilt);
}


// -------------------------------------------------------------------------
// Riemannian gradients (fine level)
// -------------------------------------------------------------------------
/**
 * @brief Energy-adaptive Riemannian gradient
 * \f$ \grad_A E(x) = x - \frac{x^\top M x}{x^\top M A^{-1} M x} A^{-1} M x \f$, with one solve on the residual
 * \f$ r = A x - \lambda M x \f$ of eigen_residual(): for \f$ u = A^{-1} r \f$ and
 * \f$ c = x^\top M u / x^\top M x \f$,
 * \f[ \grad_A E(x) = \frac{u - c \, x}{1 - c} . \f]
 *
 * This uses \f$ A^{-1} M x = (x - u) / \lambda \f$. The right-hand side \f$ r \f$ vanishes at the critical points,
 * so a relative tolerance of @p A_inv bounds the error relative to the gradient; a solve with \f$ M x \f$ would
 * need a tolerance that follows \f$ r \f$. For the exact \f$ u \f$, \f$ c = -r^\top A^{-1} r / (\lambda x^\top M x)
 * \le 0 \f$. The result satisfies \f$ x^\top M \, \mathrm{output} = 0 \f$ for every \f$ u \f$.
 */
template <typename MatrixType, typename InverseMatrixType>
void grad_energy_adaptive(const InverseMatrixType& A_inv, const MatrixType& A, const MatrixType& M,
                          const Vector<double>& x, Vector<double>& output)
{
    const Vector<double> r = eigen_residual(A, M, x);
    A_inv.vmult(output, r);

    Vector<double> Mx(x.size());
    M.vmult(Mx, x);
    const double c = (Mx * output) / (Mx * x);

    output.add(-c, x);
    output /= (1.0 - c);
}

/** @brief Riemannian gradient in the M-metric, \f$ \grad_M E(x) = M^{-1} \big( A x - (x^\top A x) M x \big) \f$. */
template <typename MatrixType, typename InverseMatrixType>
void grad_mass(const InverseMatrixType& Minv, const MatrixType& A, const MatrixType& M,
               const Vector<double>& x, Vector<double>& output)
{
    Vector<double> Ax(x.size());
    A.vmult(Ax, x);

    Vector<double> Mx(x.size());
    M.vmult(Mx, x);

    Ax.add(-(x * Ax), Mx);
    Minv.vmult(output, Ax);
}


/** @brief Riemannian gradient in the F-metric, \f$ \grad_F E(x) = A x - \frac{x^\top M A x}{x^\top M^2 x} M x \f$. */
template <typename MatrixType>
void grad_frobenius(const MatrixType& A, const MatrixType& M,
                    const Vector<double>& x, Vector<double>& output)
{
    const unsigned int n_dofs = x.size();

    Vector<double> Ax(n_dofs);
    A.vmult(Ax, x);

    Vector<double> Mx(n_dofs);
    M.vmult(Mx, x);

    const double Mx_sq = Mx * Mx; // x^T M^2 x
    const double num = Mx * Ax; // x^T M A x

    output = Ax;
    output.add(-num / Mx_sq, Mx);
}


// -------------------------------------------------------------------------
// Coarse models
// -------------------------------------------------------------------------
/** @brief \f$ \Psi(\zeta) = E(\zeta) - (G w)^\top R_\phi^{-1}(\zeta) \f$; @p energy is \f$ E(\zeta) \f$, evaluated by the caller. */
template <typename MatrixType>
double coarse_value(const Vector<double>& zeta, const Vector<double>& phi, const Vector<double>& Gw,
                    const MatrixType& M, const double energy)
{
    // We use a temporary vector since invRet modifies the argument in-place
    Vector<double> inv_ret(zeta);
    ellipsoid::retract_inv_by_norm(M, inv_ret, phi);

    return energy - Gw * inv_ret;
}

/**
 * @brief Euclidean derivative of the coarse model, \f$ \mathrm{dst}^\top z = \mathrm{D}\Psi(\zeta)[z] \f$ for all
 * \f$ z \f$: \f$ \mathrm{dst} = A \zeta - \mathrm{D}R_\phi^{-1}(\zeta)^\top G w \f$, with \f$ A = A(\zeta) \f$.
 */
template <typename MatrixTypeM, typename MatrixTypeA>
void coarse_differential(const MatrixTypeM& M, const MatrixTypeA& A, const Vector<double>& zeta,
                         const Vector<double>& phi, const Vector<double>& Gw, Vector<double>& dst)
{
    A.vmult(dst, zeta);

    Vector<double> grad_tilt(zeta.size());
    ellipsoid::retract_inv_diff_by_norm_transpose(M, phi, zeta, Gw, grad_tilt);
    dst.add(-1.0, grad_tilt);
}

// TODO: output directional derivative and riemannian gradient separately ("metric-free" line search)
/**
 * @brief Riemannian gradient of the coarse model in the M-metric, \f$ M^{-1} r \f$ with the residual \f$ r \f$ of
 * coarse_eigen_residual().
 *
 * One solve with \f$ r \f$, which vanishes at the critical points of the coarse model: a relative tolerance of
 * @p M_inv bounds the error relative to the gradient. A solve with \f$ A \zeta - (\zeta^\top A \zeta) M \zeta \f$
 * and the correction term subtracted afterwards would not: that right-hand side does not vanish.
 */
template <typename MatrixType, typename InverseMatrixType>
void coarse_mass_grad(const MatrixType& M,
                      const InverseMatrixType& M_inv,
                      const MatrixType& A,
                      const Vector<double>& zeta,
                      const Vector<double>& phi,
                      const Vector<double>& Gw,
                      Vector<double>& dst)
{
    const Vector<double> r = coarse_eigen_residual(A, M, zeta, phi, Gw);
    M_inv.vmult(dst, r);
}

// TODO: output directional derivative and riemannian gradient separately ("metric-free" line search)
//       tag- or class-based metric selection
/**
 * @brief Riemannian gradient of the coarse model in the energy-adaptive metric, \f$ \Pi_A(A^{-1} r) \f$ with the
 * residual \f$ r \f$ of coarse_eigen_residual() and the \f$ A \f$-orthogonal projection \f$ \Pi_A \f$ onto
 * \f$ T_\zeta \mathcal{S} \f$ (metric::energy::project_onto_tangent_space()).
 *
 * Equal to \f$ \Pi_A(\zeta - A^{-1} \mathrm{D}R_\phi^{-1}(\zeta)^\top G w) \f$: \f$ A^{-1} r \f$ differs from
 * \f$ \zeta - A^{-1} \mathrm{D}R_\phi^{-1}(\zeta)^\top G w \f$ by a multiple of \f$ A^{-1} M \zeta \f$, which
 * \f$ \Pi_A \f$ removes. Both solves then have errors relative to the gradient: \f$ r \f$ vanishes at the critical
 * points of the coarse model, and the error of \f$ A^{-1} M \zeta \f$ enters with the factor
 * \f$ \zeta^\top M A^{-1} r \f$.
 */
template <typename MatrixType, typename InverseMatrixType>
void coarse_mass_grad_energy_adaptive(const MatrixType& M, const InverseMatrixType& A_inv, const MatrixType& A,
                                      const Vector<double>& zeta,
                                      const Vector<double>& phi,
                                      const Vector<double>& Gw,
                                      Vector<double>& dst)
{
    const Vector<double> r = coarse_eigen_residual(A, M, zeta, phi, Gw);
    Vector<double> Ainv_r(zeta.size());
    A_inv.vmult(Ainv_r, r);

    metric::energy::project_onto_tangent_space(A_inv, zeta, M, Ainv_r, dst);
}

// Frobenius gradient of the Frobenius coarse model
// TODO: output directional derivative and riemannian gradient separately ("metric-free" line search)
/** @brief Riemannian gradient of the coarse model in the F-metric; for the F-metric model \f$ G w = w \f$. */
template <typename MatrixType>
void coarse_frobenius_grad(const MatrixType& M, const MatrixType& A,
                           const Vector<double>& zeta, const Vector<double>& phi,
                           const Vector<double>& Gw,
                           Vector<double>& dst)
{
    // phi represents \psi_k, zeta represents \zeta

    // 1. Gradient of the tilt: (1 / \beta) (w_{k,e} - (\zeta^\top w_{k,e} / \beta) M_H \psi_k),
    //    with \beta = \psi_k^\top M_H \zeta
    Vector<double> grad_tilt(zeta.size());
    ellipsoid::retract_inv_diff_by_norm_transpose(M, phi, zeta, Gw, grad_tilt);

    // 2. Compute A_\zeta \zeta
    Vector<double> Azeta(zeta.size());
    A.vmult(Azeta, zeta);

    // 3. Assemble the pre-projection vector: u = A_\zeta \zeta - grad_tilt
    Vector<double> u(Azeta);
    u.add(-1.0, grad_tilt);

    // 4. Project onto the tangent space using the Frobenius metric
    metric::frobenius::project_onto_tangent_space(zeta, M, u, dst);
}

// Energy-adaptive gradient of the Frobenius coarse model
/**
 * @brief Riemannian gradient of the coarse model in the energy-adaptive metric, from its gradient in the F-metric
 * (coarse_frobenius_grad()).
 */
template <typename MatrixType, typename InverseMatrixType>
void coarse_frobenius_grad_energy_adaptive(const MatrixType& M,
                                           const InverseMatrixType& A_inv,
                                           const MatrixType& A,
                                           const Vector<double>& zeta,
                                           const Vector<double>& phi,
                                           const Vector<double>& Gw,
                                           Vector<double>& dst)
{
    // 1. Compute the coarse gradient in the Frobenius metric: \grad_{\rm e} q_k^{\rm GP}(\zeta)
    Vector<double> grad_e(zeta.size());
    coarse_frobenius_grad(M, A, zeta, phi, Gw, grad_e);

    // 2. Apply the inverse operator: v = A_\zeta^{-1}(\grad_{\rm e} q_k^{\rm GP}(\zeta))
    Vector<double> v(zeta.size());
    A_inv.vmult(v, grad_e);

    // 3. Compute M_H \zeta
    Vector<double> Mzeta(zeta.size());
    M.vmult(Mzeta, zeta);

    // 4. Compute A_\zeta^{-1} M_H \zeta
    Vector<double> Ainv_Mzeta(zeta.size());
    A_inv.vmult(Ainv_Mzeta, Mzeta);

    // 5. Compute Numerator: \zeta^\top M_H A_\zeta^{-1}(\grad_{\rm e} q_k^{\rm GP}(\zeta))
    // By grouping, this is equivalent to the dot product of (M_H \zeta) and v
    const double num = Mzeta * v;

    // 6. Compute Denominator: \zeta^\top M_H A_\zeta^{-1} M_H \zeta
    // By grouping, this is equivalent to the dot product of (M_H \zeta) and (A_\zeta^{-1} M_H \zeta)
    const double denom = Mzeta * Ainv_Mzeta;
    AssertThrow(denom > ZERO_ROUNDOFF, dealii::ExcInternalError("zeta^T M_H A^{-1} M_H zeta <= 0"));

    // 7. Assemble the final formulation
    dst = v;
    dst.add(-num / denom, Ainv_Mzeta);
}

} // namespace rmo::gpe::kernels

#endif //RMO_GPE_KERNELS_H
