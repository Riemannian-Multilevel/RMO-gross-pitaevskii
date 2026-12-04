#ifndef RMO_GPE_ORACLE_H
#define RMO_GPE_ORACLE_H

#include <rmo/gpe/gpe.h>
#include <rmo/gpe/kernels.h>
#include <rmo/gpe/metric.h>
#include <rmo/gpe/residual.h>

#include <rmo/ropt/oracle.h>

#include <deal.II/base/timer.h>

/**
 * @file
 * @brief Oracles of the Gross-Pitaevskii energy on the unit-mass sphere, one per metric of the Riemannian gradient:
 * MassOracle (\f$ M \f$), EnergyOracle (energy-adaptive, \f$ A(x) \f$) and FrobeniusOracle (Euclidean, the
 * F-metric).
 *
 * The oracles evaluate a GrossPitaevskiiFunctional at the state of its last update(), compute gradients with the
 * kernels of kernels.h, and own the residual of their problem (get_residual()). The inner solves of the gradients
 * use the tolerances of the inverses of the functional, relative to their right-hand sides.
 */
namespace rmo::gpe
{

/** @brief Shared part of the oracles of a @p System (GrossPitaevskiiSystem). */
template <typename System>
class GrossPitaevskiiOracle : public OracleBase
{
public:
    static constexpr int dimension = System::dimension;
    static constexpr auto metric_t = MetricKind::NONE;

    using Functional = GrossPitaevskiiFunctional<System>;
    using Operator   = typename Functional::Operator;
    using InverseM   = typename Functional::InverseM;
    using InverseA   = typename Functional::InverseA;

    explicit GrossPitaevskiiOracle(Functional& func)
        : m_func(func)
          , m_res(func)
    {}

    ~GrossPitaevskiiOracle() override = default;

    // Function evaluation
    void update(const Vector<double>& x) override
    {
        m_func.update(x);
    }

    [[nodiscard]] double value(const Vector<double>& x) const override
    {
        return m_func.value(x);
    }

    //! \f$ A(x) x \f$
    void differential(const Vector<double>& x, Vector<double>& output) const override
    {
        m_func.gradient(x, output);
    }

    [[nodiscard]] unsigned n_dofs() const override
    {
        return m_func.n_dofs();
    }

    // Shared accessors
    const Functional& get_functional() const { return m_func; }
    const GrossPitaevskiiResidual<System>& get_residual() const { return m_res; }
    const Operator& get_M() const { return m_func.get_M(); }
    const Operator& get_A() const { return m_func.get_A(); }
    const SparseMatrix<double>& get_A0() const { return m_func.get_A0(); }

    // Oracle getters must remain const so they can be called inside gradient(...) const
    InverseM& get_M_inv() const { return m_func.get_M_inv(); }
    InverseA& get_A_inv() const { return m_func.get_A_inv(); }

protected:
    Functional& m_func;

    const GrossPitaevskiiResidual<System> m_res;
};


/** @brief Riemannian gradient in the M-metric: one solve with \f$ M \f$. */
template <typename System>
class MassOracle : public GrossPitaevskiiOracle<System>
{
public:
    using Base       = GrossPitaevskiiOracle<System>;
    using Functional = typename Base::Functional;
    using Operator   = typename Base::Operator;
    using InverseM   = typename Base::InverseM;

    const char* id() const override { return "M"; }
    static constexpr auto metric_t = MetricKind::MASS;

    explicit MassOracle(Functional& func)
        : Base(func)
          , m_metric(func.get_M(), metric_t)
    {}

    /* @brief Computes the Riemannian gradient in the M-metric. */
    GradInfo gradient(const Vector<double>& x, Vector<double>& output) const override
    {
        dealii::Timer timer;
        GradInfo info{};
        InverseM& M_inv = this->get_M_inv();


        const unsigned long steps = M_inv.n_steps();
        timer.start();
        kernels::grad_mass(M_inv, this->get_A(), this->get_M(), x, output);

        info.num_iter = M_inv.n_steps() - steps;
        info.tolerance = M_inv.control().tolerance();
        info.elapsed_time = timer.cpu_time();

        timer.stop();
        return info;
    }

    [[nodiscard]] const MetricBase& metric() const override { return m_metric; }

private:
    OperatorMetric<Operator> m_metric;
};


/** @brief Riemannian gradient in the energy-adaptive metric: one solve with \f$ A(x) \f$. */
template <typename System>
class EnergyOracle : public GrossPitaevskiiOracle<System>
{
public:
    using Base       = GrossPitaevskiiOracle<System>;
    using Functional = typename Base::Functional;
    using Operator   = typename Base::Operator;
    using InverseA   = typename Base::InverseA;

    const char* id() const override { return "A"; }
    static constexpr auto metric_t = MetricKind::ENERGY_ADAPTIVE;

    explicit EnergyOracle(Functional& func)
        : Base(func)
          , m_metric(func.get_A(), metric_t)
    {}

    /** @brief \f$ \grad_A E(x) \f$, see kernels::grad_energy_adaptive(). */
    GradInfo gradient(const Vector<double>& x, Vector<double>& output) const override
    {
        dealii::Timer timer;
        GradInfo info{};
        InverseA& A_inv = this->get_A_inv();


        const unsigned long steps = A_inv.n_steps();
        timer.start();
        kernels::grad_energy_adaptive(A_inv, this->get_A(), this->get_M(), x, output);

        info.num_iter = A_inv.n_steps() - steps;
        info.tolerance = A_inv.control().tolerance();
        info.elapsed_time = timer.cpu_time();

        timer.stop();
        return info;
    }

    [[nodiscard]] const MetricBase& metric() const override { return m_metric; }

private:
    OperatorMetric<Operator> m_metric;
};


/** @brief Riemannian gradient in the F-metric: no inner solve. */
template <typename System>
class FrobeniusOracle : public GrossPitaevskiiOracle<System>
{
public:
    using Base       = GrossPitaevskiiOracle<System>;
    using Functional = typename Base::Functional;

    const char* id() const override { return "F"; }
    static constexpr auto metric_t = MetricKind::FROBENIUS;

    explicit FrobeniusOracle(Functional& func)
        : Base(func)
    {}

    /** @brief \f$ \grad_F E(x) \f$, see kernels::grad_frobenius(). */
    GradInfo gradient(const Vector<double>& x, Vector<double>& output) const override
    {
        dealii::Timer timer;
        GradInfo info{};

        timer.start();
        kernels::grad_frobenius(this->get_A(), this->get_M(), x, output);
        timer.stop();

        // F-gradient evaluation does not involve a linear solver.
        info.elapsed_time = timer.cpu_time();
        return info;
    }

    [[nodiscard]] const MetricBase& metric() const override { return m_metric; }

private:
    EuclideanMetric m_metric;
};

} // namespace rmo::gpe

#endif //RMO_GPE_ORACLE_H
