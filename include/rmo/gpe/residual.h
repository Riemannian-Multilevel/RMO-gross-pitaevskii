#ifndef RMO_GPE_RESIDUAL_H
#define RMO_GPE_RESIDUAL_H

#include <rmo/lac.h>
#include <rmo/gpe/gpe.h>
#include <rmo/gpe/kernels.h>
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

        Vector<double> Gw(state.w.size());
        m_model.metric().apply(Gw, state.w);

        return kernels::coarse_eigen_residual(A, M, state.y, Gw, x);
    }

    const CoarseOracleBase& m_model;
    const Functional& m_func;

    OperatorMetric<Operator> m_metric; // M-metric
};

} // namespace rmo::gpe

#endif //RMO_GPE_RESIDUAL_H
