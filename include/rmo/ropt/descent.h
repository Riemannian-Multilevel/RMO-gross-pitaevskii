#ifndef RMO_ROPT_DESCENT_H
#define RMO_ROPT_DESCENT_H

#include <rmo/ropt/manifold.h>
#include <rmo/ropt/metric.h>
#include <rmo/ropt/oracle.h>
#include <rmo/lac.h>
#include <rmo/option_types.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>

/**
 * @file
 * @brief Steps along a descent direction on a manifold (LineSearchBase): Armijo backtracking (armijo_line_search())
 * from a fixed initial step or from the Barzilai-Borwein step, or a fixed step without line search.
 */

namespace rmo
{

/**
 * @brief Armijo backtracking line search for @p oracle along the descent direction @p eta at @p x.
 *
 * Starting from @p alpha_0 and reducing by ls.beta, accepts the first step size \f$ \alpha \f$ with
 * \f$ f(R_x(\alpha \eta)) \le f(x) + \sigma \alpha \langle \grad f(x), \eta \rangle_x \f$ (up to rounding). On
 * acceptance, @p x and the oracle are at the new point. @p fx is \f$ f(x) \f$ and @p dir_deriv is
 * \f$ \langle \grad f(x), \eta \rangle_x \f$.
 *
 * @return The accepted step size, or 0 if no step was accepted before the step size fell below ls.min or within
 * ls.max_iter trials; then @p x and the oracle are unchanged.
 */
// TODO: the oracle state (e.g. M_phiphi) is reassembled for every trial point and restored after a failed search,
//       since it is not copied
template <typename VectorType, typename OracleType>
double armijo_line_search(OracleType& oracle,
                          const ManifoldBase& manifold,
                          VectorType& x,
                          const VectorType& eta,
                          const double fx,
                          const double dir_deriv,
                          const DescentOptions::LineSearchOptions& ls,
                          const double alpha_0)
{
    if (dir_deriv >= 0) {
        std::cerr << "warning: not a descent direction (" << dir_deriv
                  << std::setprecision(12) << "), no step" << std::endl;
        return 0.0;
    }
    double alpha = alpha_0;
    Vector<double> x_trial(x);

    // Avoid numerical issues when close to the solution
    // See Gill, Practical Optimization, 8.5.1.2 (factor 10-100) and
    // 8.5.1.3 (standard lower bound on error |fl(f(x) - f(x)| < \eps_A)
    const double eps = std::numeric_limits<double>::epsilon();
    const double noise_tol = 10.0 * eps * (1.0 + std::abs(fx));
    unsigned int ls_iter = 0;

    for (; ls_iter < ls.max_iter; ++ls_iter) {
        // Compute tentative step alpha*eta_x and retract
        VectorType step(eta);
        step *= alpha;
        manifold.retract(step, x, x_trial);

        // Evaluate function at the new point
        // TODO: this requires a new assembly of A_x - use matrix-free evaluation
        oracle.update(x_trial);
        double fx_new = oracle.value(x_trial);

        // Armijo condition:
        //   f(Ret_x(alpha * eta)) <= f(x) + sigma * alpha * <grad, eta>_x
        if (fx_new <= fx + ls.sigma * alpha * dir_deriv + noise_tol) {
            x = x_trial;    // step accepted, write x
            return alpha;
        }

        // No sufficient decrease down to the smallest step size: reject, as for max_iter below
        if (alpha < ls.min) {
            oracle.update(x);   // step discarded, restore original state
            return 0.0;
        }

        // Backtrack
        alpha *= ls.beta;
    }
    std::cerr << "Warning: Armijo line search hit max iterations ("
              << ls.max_iter << ")." << std::endl;
    if (ls_iter > 0) {
        oracle.update(x);   // step discarded, restore original state
    }
    // No step accepted: x and the oracle state are unchanged. Returning 0 (not ls.min) lets callers
    // detect the stalled search, see cycle_smooth() and GradientDescent::cycle().
    return 0.0;
}


/**
 * @brief Step along a descent direction on a manifold: a line search, or a fixed step.
 *
 * An implementation may keep a history of its searches (BarzilaiBorweinLineSearch). The caller calls clear() between
 * two searches that must not be related, e.g. with another step in between (a coarse correction) or for a new
 * functional; a sequence of steps whose history must not mix with other steps (the gradient steps of a level, not its
 * coarse corrections) needs its own object.
 */
class LineSearchBase
{
public:
    virtual ~LineSearchBase() = default;

    //! Step from @p x along the descent direction @p eta of @p oracle, with @p dir_deriv
    //! \f$ = \langle \grad f(x), \eta \rangle_x \f$. If a step is taken, @p x and the oracle are at the new point.
    //! @return The step size, or 0 if no step was taken (then @p x and the oracle are unchanged).
    virtual double search(OracleBase& oracle, const ManifoldBase& manifold, Vector<double>& x,
                          const Vector<double>& eta, double dir_deriv) = 0;

    //! Forgets the previous searches: the next search does not continue from them
    virtual void clear() {}
};


//! The fixed step size, without line search
class FixedStep final : public LineSearchBase
{
public:
    explicit FixedStep(const double step_size) : m_step_size(step_size) {}

    double search(OracleBase& oracle, const ManifoldBase& manifold, Vector<double>& x,
                  const Vector<double>& eta, double /*dir_deriv*/) override
    {
        manifold.retract(eta, x, m_step_size);
        oracle.update(x);
        return m_step_size;
    }

private:
    double m_step_size;
};


//! armijo_line_search() from ls.alpha
class ArmijoLineSearch final : public LineSearchBase
{
public:
    explicit ArmijoLineSearch(const DescentOptions::LineSearchOptions& ls) : m_ls(ls) {}

    double search(OracleBase& oracle, const ManifoldBase& manifold, Vector<double>& x,
                  const Vector<double>& eta, const double dir_deriv) override
    {
        return armijo_line_search(oracle, manifold, x, eta, oracle.value(x), dir_deriv, m_ls, m_ls.alpha);
    }

private:
    DescentOptions::LineSearchOptions m_ls;
};


/**
 * @brief armijo_line_search() from the BB1 step \f$ \langle s, s \rangle / \langle s, y \rangle \f$ in the metric of
 * the oracle, for the negative gradient \f$ \eta = -g \f$ as descent direction.
 *
 * \f$ s = x_k - x_j \f$ and \f$ y = g_k - g_j \f$ are the differences to the previous search \f$ j \f$ (ambient, no
 * vector transport); after a step in between (e.g. a coarse correction) they would span both steps, so the caller
 * calls clear(). Without a previous search (the first, or the first after clear()) or for
 * \f$ \langle s, y \rangle \le 0 \f$, the search starts from the last accepted step size (ls.alpha before the first),
 * which clear() keeps. The initial step is safeguarded to [1e-10, 1e10].
 */
class BarzilaiBorweinLineSearch final : public LineSearchBase
{
public:
    explicit BarzilaiBorweinLineSearch(const DescentOptions::LineSearchOptions& ls) : m_ls(ls) {}

    double search(OracleBase& oracle, const ManifoldBase& manifold, Vector<double>& x,
                  const Vector<double>& eta, const double dir_deriv) override
    {
        double alpha = m_step > 0 ? m_step : m_ls.alpha;
        if (m_x.size() == x.size()) {
            m_x.sadd(-1.0, 1.0, x);       // s = x_k - x_j
            m_eta.sadd(1.0, -1.0, eta);   // y = g_k - g_j = eta_j - eta_k
            const double sy = oracle.metric().inner(m_x, m_eta);
            if (sy > 0) {
                alpha = oracle.metric().inner(m_x, m_x) / sy;
            }
        }
        alpha = std::clamp(alpha, 1e-10, 1e10);

        m_x   = x;
        m_eta = eta;
        const double step = armijo_line_search(oracle, manifold, x, eta, oracle.value(x), dir_deriv, m_ls, alpha);
        if (step > 0) {
            m_step = step;
        }
        return step;
    }

    void clear() override
    {
        m_x.reinit(0);
        m_eta.reinit(0);
    }

private:
    DescentOptions::LineSearchOptions m_ls;
    Vector<double> m_x, m_eta;   // start point and direction of the previous search (empty: none)
    double m_step = 0.0;         // last accepted step size (0: none yet)
};


//! Line search with @p options and the initial step @p rule: armijo_line_search() with options.ls from ls.alpha
//! (ARMIJO) or from the BB step (BB), or the fixed options.step_size without line search (ARMIJO only)
inline std::shared_ptr<LineSearchBase> make_line_search(const DescentOptions& options, const StepRule rule)
{
    if (!options.line_search) {
        if (rule != StepRule::ARMIJO) {
            throw std::invalid_argument("the Barzilai-Borwein step needs a line search");
        }
        return std::make_shared<FixedStep>(options.step_size);
    }
    if (rule == StepRule::BB) {
        return std::make_shared<BarzilaiBorweinLineSearch>(options.ls);
    }
    return std::make_shared<ArmijoLineSearch>(options.ls);
}


} // namespace rmo

#endif //RMO_ROPT_DESCENT_H
