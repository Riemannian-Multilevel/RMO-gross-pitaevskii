#ifndef RMO_GPE_RESIDUAL_H
#define RMO_GPE_RESIDUAL_H

#include <rmo/lac.h>
#include <rmo/gpe/gpe.h>
#include <rmo/gpe/manifold.h>

#include <rmo/ropt/metric.h>
#include <rmo/ropt/oracle_coarse.h>
#include <rmo/ropt/residual.h>

/**
 * @file
 * @brief Eigenvalue residuals of the Gross-Pitaevskii problem (GrossPitaevskiiResidual) and of its tilted
 * coarse models (GrossPitaevskiiCoarseResidual), measured in the M-norm. The solvers report them, stop on
 * them, and pass them to OracleBase::gradient() for the inner tolerance.
 */
namespace rmo::gpe
{

namespace kernels
{

/**
 * @brief Residual of the tilted Gross-Pitaevskii eigenvalue problem.
 *
 * \f[ r = A x - g - \lambda M x, \qquad \lambda = \frac{x^\top (A x - g)}{x^\top M x} \f]
 *
 * The tilt @p g is the linear term of a coarse model, see GrossPitaevskiiCoarseResidual.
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
 * @brief Residual of the coarse model \f$ E(x) - \langle w, R_y^{-1}(x) \rangle_G \f$: eigen_residual() with the
 * tilt \f$ g = \mathrm{D}R_y^{-1}(x)^\top G w \f$ (ellipsoid::retract_inv_diff_by_norm_transpose()), the Euclidean
 * gradient of the correction term.
 *
 * @param metric The metric \f$ G \f$ of the correction term.
 */
template <typename MatrixType>
Vector<double> coarse_eigen_residual(const MatrixType& A, const MatrixType& M, const MetricBase& metric,
                                     const Vector<double>& y, const Vector<double>& w, const Vector<double>& x)
{
    Vector<double> Gw(x.size());
    metric.apply(Gw, w);

    Vector<double> grad_tilt(x.size());
    ellipsoid::retract_inv_diff_by_norm_transpose(M, y, x, Gw, grad_tilt);

    return eigen_residual(A, M, x, grad_tilt);
}

} // namespace kernels


/** @brief M-norm of kernels::eigen_residual() with the operators \f$ A(x) \f$ and \f$ M \f$ of the functional. */
template <typename System>
class GrossPitaevskiiResidual : public ResidualBase
{
public:
    using Functional = GrossPitaevskiiFunctional<System>;
    using Operator   = typename Functional::Operator;

    explicit GrossPitaevskiiResidual(const Functional& func)
        : m_func(func)
        , m_metric(func.get_M(), MetricKind::MASS)
    {}

    [[nodiscard]] double residual(const Vector<double>& x) const override
    {
        return m_metric.norm(residual_vector(x));
    }

    [[nodiscard]] unsigned n_dofs() const override { return m_func.n_dofs(); }

private:
    Vector<double> residual_vector(const Vector<double>& x) const
    {
        return kernels::eigen_residual(m_func.get_A(), m_func.get_M(), x);
    }

    const Functional& m_func;

    OperatorMetric<Operator> m_metric; // M-metric
};


/**
 * @brief M-norm of the residual of the tilted coarse problem, kernels::coarse_eigen_residual() with the state
 * \f$ (y, w) \f$ and the metric \f$ G \f$ of the coarse model.
 */
template <typename System>
class GrossPitaevskiiCoarseResidual : public ResidualBase
{
public:
    using Functional = GrossPitaevskiiFunctional<System>;
    using Operator   = typename Functional::Operator;

    // model: coarse model, providing the state (y, w) and the metric of the coarse correction term <w,L(z)>
    // func:  functional of the coarse level, with the operators M, A of the (uncorrected) objective E_GP
    GrossPitaevskiiCoarseResidual(const CoarseOracleBase& model, const Functional& func)
        : m_model(model)
        , m_func(func)
        , m_metric(func.get_M(), MetricKind::MASS)
    {}

    [[nodiscard]] double residual(const Vector<double>& x) const override
    {
        return m_metric.norm(residual_vector(x));
    }

    [[nodiscard]] unsigned n_dofs() const override { return m_func.n_dofs(); }

private:
    Vector<double> residual_vector(const Vector<double>& x) const
    {
        const auto& state = m_model.get_state();
        const Operator& M = m_func.get_M();
        const Operator& A = m_func.get_A();

        return kernels::coarse_eigen_residual(A, M, m_model.metric(), state.y, state.w, x);
    }

    const CoarseOracleBase& m_model;
    const Functional& m_func;

    OperatorMetric<Operator> m_metric; // M-metric
};

} // namespace rmo::gpe

#endif //RMO_GPE_RESIDUAL_H
