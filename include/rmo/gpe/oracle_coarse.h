//
// Created by Ferdinand Vanmaele on 12.05.26.
//

#ifndef RMO_GPE_ORACLE_COARSE_H
#define RMO_GPE_ORACLE_COARSE_H

#include <rmo/gpe/oracle.h>
#include <rmo/gpe/residual.h>
#include <rmo/gpe/manifold.h>
#include <rmo/gpe/metric.h>

#include <rmo/ropt/oracle_coarse.h>

/**
 * @file
 * @brief Coarse oracles of the coarse models \f$ \Psi(\zeta) = E_c(\zeta) - \langle w, R_y^{-1}(\zeta) \rangle_G \f$
 * (see kernels.h), built on a CoarseOracleBase.
 *
 * The CoarseOracleBase defines the correction \f$ w = \grad E_c(y) - \mathcal{R} \grad E_f(x) \f$ through its coarse
 * and fine tilt oracles, whose metric \f$ G \f$ (M or F) is the inner product of the model. It does not compute
 * \f$ w \f$: it stores a vector `Gw` with \f$ \mathrm{Gw}^\top v = \langle w, v \rangle_G \f$ for \f$ v \f$ in the
 * tangent space at \f$ y \f$, i.e. \f$ G w \f$ up to a multiple of \f$ M y \f$ (see ropt/oracle_coarse.h). The fine
 * tilt oracle is a level oracle, or a coarse oracle in a recursive cycle.
 *
 * Given `Gw`, value, derivative and gradients of the model do not depend on \f$ G \f$. The coarse oracles are named,
 * like the level oracles of oracle.h, by the metric of their Riemannian gradient:
 * - CoarseMassOracle: gradient in the M-metric;
 * - CoarseFrobeniusOracle: gradient in the F-metric;
 * - CoarseEnergyOracle: gradient in the energy-adaptive metric.
 * In a cycle, the coarse oracle that builds the model of the next coarser level (the tilt oracle) has the metric of
 * the model: CoarseMassOracle for the M-metric model, CoarseFrobeniusOracle for the F-metric model.
 */
namespace rmo::gpe
{

/** @brief Shared part of the coarse oracles: value and Euclidean derivative of the coarse model of @p model. */
template <typename System>
class GrossPitaevskiiCoarseOracle : public OracleBase
{
public:
    using GPOracle = GrossPitaevskiiOracle<System>;
    using Operator = typename GPOracle::Operator;

    explicit GrossPitaevskiiCoarseOracle(CoarseOracleBase& model)
        : m_model(model)
          // Assume CoarseOracleBase<> was constructed from GrossPitaevskiiOracle<>
          , gp_coarse(dynamic_cast<GPOracle&>(model.coarse()))
          , M_coarse(gp_coarse.get_M())
          , A_coarse(gp_coarse.get_A())
    {}

    // Update for _evaluation_ of the coarse model
    // Distinguish from Base::update_model(x), which updates the coarse parameters w_k
    void update(const Vector<double>& x) override
    {
        gp_coarse.update(x);
    }

    [[nodiscard]] double value(const Vector<double>& x) const override
    {
        const auto& coarse_step = m_model.get_state();

        return kernels::coarse_value(x, coarse_step.y, coarse_step.Gw, M_coarse, gp_coarse.value(x));
    }

    void differential(const Vector<double>& x, Vector<double>& output) const override
    {
        const auto& coarse_step = m_model.get_state();

        kernels::coarse_differential(M_coarse, A_coarse, x, coarse_step.y, coarse_step.Gw, output);
    }

    [[nodiscard]] unsigned n_dofs() const override
    {
        return gp_coarse.n_dofs();
    }

    const Operator& get_M() const { return M_coarse; }
    const Operator& get_A() const { return A_coarse; }

protected:
    // TODO: the coarse model is const, but we require a non-const reference for updating the state of the coarse oracle
    // Note: if Base::update_model(x) is called, this will be reflected in the coarse oracles
    // TODO: wrap Base::update_model to simplify the calling interface?
    CoarseOracleBase& m_model;

    // TODO: dynamic_cast to const? (M, A const methods)
    GPOracle& gp_coarse;
    const Operator &M_coarse, &A_coarse;
};


/** @brief Coarse model, Riemannian gradient in the M-metric: one solve with \f$ M \f$. */
template <typename System>
class CoarseMassOracle : public GrossPitaevskiiCoarseOracle<System>
{
public:
    using Base     = GrossPitaevskiiCoarseOracle<System>;
    using Operator = typename Base::Operator;
    using InverseM = typename Base::GPOracle::InverseM;

    const char* id() const override { return "CM"; }
    static constexpr auto metric_t = MetricKind::MASS;

    explicit CoarseMassOracle(CoarseOracleBase& model)
        : Base(model)
          , M_inv_coarse(this->gp_coarse.get_M_inv())
          , m_metric(this->M_coarse, metric_t)
    {}

    /** @brief See kernels::coarse_grad_mass(). */
    GradInfo gradient(const Vector<double>& x, Vector<double>& output) const override
    {
        dealii::Timer timer;
        GradInfo info{};

        const unsigned long steps = M_inv_coarse.n_steps();
        timer.start();
        const auto& coarse_step = this->m_model.get_state();

        kernels::coarse_grad_mass(this->M_coarse, M_inv_coarse, this->A_coarse, x, coarse_step.y, coarse_step.Gw,
                                  output);
        timer.stop();

        info.num_iter = M_inv_coarse.n_steps() - steps;
        info.elapsed_time = timer.cpu_time();

        return info;
    }

    [[nodiscard]] const MetricBase& metric() const override { return m_metric; }

private:
    InverseM& M_inv_coarse;

    OperatorMetric<Operator> m_metric;
};


/** @brief Coarse model, Riemannian gradient in the F-metric: no inner solve. */
template <typename System>
class CoarseFrobeniusOracle : public GrossPitaevskiiCoarseOracle<System>
{
public:
    using Base = GrossPitaevskiiCoarseOracle<System>;

    const char* id() const override { return "CF"; }
    static constexpr auto metric_t = MetricKind::FROBENIUS;

    explicit CoarseFrobeniusOracle(CoarseOracleBase& model)
        : Base(model)
    {}

    /** @brief See kernels::coarse_grad_frobenius(). */
    GradInfo gradient(const Vector<double>& x, Vector<double>& output) const override
    {
        dealii::Timer timer;
        GradInfo info{};

        timer.start();
        const auto& coarse_step = this->m_model.get_state();

        kernels::coarse_grad_frobenius(this->M_coarse, this->A_coarse, x, coarse_step.y, coarse_step.Gw, output);
        timer.stop();
        info.elapsed_time = timer.cpu_time();

        return info;
    }

    [[nodiscard]] const MetricBase& metric() const override { return m_metric; }

private:
    EuclideanMetric m_metric;
};


/** @brief Coarse model, Riemannian gradient in the energy-adaptive metric: two solves with \f$ A(\zeta) \f$. */
template <typename System>
class CoarseEnergyOracle : public GrossPitaevskiiCoarseOracle<System>
{
public:
    using Base     = GrossPitaevskiiCoarseOracle<System>;
    using Operator = typename Base::Operator;
    using InverseA = typename Base::GPOracle::InverseA;

    const char* id() const override { return "CA"; }
    static constexpr auto metric_t = MetricKind::ENERGY_ADAPTIVE;

    explicit CoarseEnergyOracle(CoarseOracleBase& model)
        : Base(model)
          , A_inv_coarse(this->gp_coarse.get_A_inv())
          , m_metric(this->A_coarse, metric_t)
    {}

    /** @brief See kernels::coarse_grad_energy_adaptive(). */
    GradInfo gradient(const Vector<double>& x, Vector<double>& output) const override
    {
        dealii::Timer timer;
        GradInfo info{};

        const unsigned long steps = A_inv_coarse.n_steps();
        timer.start();
        const auto& coarse_step = this->m_model.get_state();

        kernels::coarse_grad_energy_adaptive(this->M_coarse, A_inv_coarse, this->A_coarse, x, coarse_step.y,
                                             coarse_step.Gw, output);
        timer.stop();

        info.num_iter = A_inv_coarse.n_steps() - steps;
        info.elapsed_time = timer.cpu_time();

        return info;
    }

    [[nodiscard]] const MetricBase& metric() const override { return m_metric; }

private:
    InverseA& A_inv_coarse;

    OperatorMetric<Operator> m_metric;
};

} // namespace rmo::gpe

#endif //RMO_GPE_ORACLE_COARSE_H
