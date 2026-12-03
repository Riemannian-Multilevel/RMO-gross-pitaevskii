//
// Created by Ferdinand Vanmaele on 08.04.26.
//
// TODO: move to fas.h
#ifndef RMO_ROPT_SOLVER_H
#define RMO_ROPT_SOLVER_H

#include <boost/describe.hpp>

#include <algorithm>
#include <iostream>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <deal.II/base/timer.h>
#include <deal.II/numerics/data_postprocessor.h>

#include <rmo/ropt/observer.h>
#include <rmo/ropt/oracle.h>
#include <rmo/ropt/residual.h>
#include <rmo/ropt/descent.h>
#include <rmo/ropt/timing.h>


/**
 * @file
 * @brief Single-level Riemannian gradient descent (GradientDescent) with its descent step (cycle_smooth()) and
 * evaluation (cycle_eval()), and the record CycleInfo that all solvers report per iterate.
 */
namespace rmo
{

// NONE:  default value for unitialized values
// STEP:  an outcome was produced, with or without fulfilling conditions
// ERROR: a specified condition was not fulfilled
enum class CycleStatus {
    NONE,
    STEP,
    ERROR
};

// Coarse correction of an iterate
// NONE:       no coarse step was attempted
// TAKEN:      the step came from a coarse correction
// NO_DESCENT: the coarse direction is no descent direction; replaced by a gradient step
// STALLED:    the line search found no step size along the coarse direction; replaced by a gradient step
enum class CoarseStep {
    NONE,
    TAKEN,
    NO_DESCENT,
    STALLED
};

//! Table cell of a coarse step marker (found by the table observers through ADL)
inline std::string_view table_cell(CoarseStep s)
{
    switch (s) {
        case CoarseStep::TAKEN:      return "*";
        case CoarseStep::NO_DESCENT: return "-";   // both reasons for a discarded coarse direction
        case CoarseStep::STALLED:    return "-";
        default:                     return "";
    }
}

// Result of the coarse condition ||R g||_H >= kappa ||g||_h, ||g||_h > eps of FullApproximationScheme
// NONE:        not evaluated
// HOLDS:       fulfilled; the coarser level is entered
// FAILS_KAPPA: ||R g||_H < kappa ||g||_h
// FAILS_EPS:   ||g||_h <= eps; the condition is not evaluated again in this cycle. Takes precedence over
//              FAILS_KAPPA
enum class CoarseCondition {
    NONE,
    HOLDS,
    FAILS_KAPPA,
    FAILS_EPS
};

//! Table cell of the result of the coarse condition (found by the table observers through ADL)
inline std::string_view table_cell(CoarseCondition c)
{
    switch (c) {
        case CoarseCondition::HOLDS:       return "ok";
        case CoarseCondition::FAILS_KAPPA: return "<kappa";
        case CoarseCondition::FAILS_EPS:   return "<eps";
        default:                           return "";
    }
}

//! One evaluated iterate of a (multilevel) descent method. The described fields are reported by
//! every solver; unset optional fields are not reported.
struct CycleInfo
{
    unsigned iter      = 0;
    unsigned level     = 0;
    CoarseStep coarse  = CoarseStep::NONE;
    unsigned lac_iter  = 0;
    double   residual  = 0.0;
    double   energy    = 0.0;
    double   step      = 0.0;
    double   min_value = 0.0;
    double   elapsed   = 0.0;

    //! Algorithmic outcome, generic
    CycleStatus status = CycleStatus::NONE;

    //! Coarse condition before this step: its norms (set only where it is evaluated) and its result
    std::optional<double> grad_norm       = std::nullopt;
    std::optional<double> grad_restr_norm = std::nullopt;
    CoarseCondition       cond            = CoarseCondition::NONE;
};

// The coarse condition first: column order of the tables
BOOST_DESCRIBE_STRUCT(CycleInfo, (),
    (grad_norm, grad_restr_norm, cond, iter, level, coarse, lac_iter, residual, energy, step, min_value, elapsed));



//! Solver run by cycle() on an initial guess @p x, which it overwrites with the result.
class SolverBase : public ObservableSolver<CycleInfo>
{
public:
    virtual ~SolverBase() = default;

    // Both FAS and GradientDescent must implement this interface.
    // Note: 'x' must be non-const so the solver can mutate the initial guess
    virtual void cycle(Vector<double>& x, std::ostream& os) = 0;
    virtual void cycle(Vector<double>& x) = 0;
};


//! One descent step along @p eta from @p x: Armijo line search or fixed step size (options_gd.line_search). Updates
//! @p x and the oracle to the new point, and returns the step size and the elapsed time.
template <typename Oracle>
CycleInfo cycle_smooth(Oracle& O_fine, const ManifoldBase& manifold,
                       Vector<double>& x, const Vector<double>& eta,
                       double dir_deriv,
                       const dealii::Timer& timer,
                       DescentOptions options_gd)
{
    double step_size = options_gd.step_size;
    auto status = CycleStatus::STEP;

    // Update point (fixed step or line search)
    if (options_gd.line_search) {
        double Ex = O_fine.value(x);

        // Runs O_fine.update(x)
        step_size = armijo_line_search(O_fine, manifold, x, eta, Ex, dir_deriv, options_gd);

        if (step_size == 0.0) {
            std::cerr << "  -> Step rejected by line search." << std::endl;
            status = CycleStatus::ERROR;
        }
    }
    else {
        manifold.retract(eta, x, options_gd.step_size);   // update y
        O_fine.update(x);
    }

    return {.step = step_size, .elapsed = timer.cpu_time(), .status = status};
}


// Evaluates and reports the residual (of R) and the energy (of O) at the iterate y
// Cycle status (STEP or ERROR, rejected step size, is not stored)
template <typename Oracle>
std::pair<double,double>
cycle_eval(const Oracle& O, const ResidualBase& R, const Vector<double>& y,
           IterationObserver<CycleInfo>* observer, CycleInfo info)
{
    const double residual = R.residual(y);
    const double energy   = O.value(y);
    const auto min_element = std::ranges::min_element(y);

    info.residual  = residual;
    info.energy    = energy;
    info.min_value = *min_element;

    if (observer != nullptr) {
        observer->add(info);
    }
    return std::make_pair(residual, energy);
}


//! Riemannian gradient descent on one level; stops when the residual is below options_gd.tol_residual.
class GradientDescent : public SolverBase
{
public:
    // O_fine: oracle used for computing gradient descent steps on the fine level
    // R_fine: residual of the fine problem (stopping criterion; its value is passed to O_fine.gradient()),
    //         e.g. the residual owned by the oracle
    GradientDescent(OracleBase& O_fine, const ResidualBase& R_fine, const ManifoldBase& manifold,
                    DescentOptions options_gd)
        : O_fine(O_fine)
        , R_fine(R_fine)
        , manifold(manifold)
        , options_gd(options_gd)
    {
        // A residual of another problem (e.g. another level) has another dimension
        AssertDimension(R_fine.n_dofs(), O_fine.n_dofs());
    }

    // R_fine and manifold are stored by reference: reject temporaries, which would dangle after construction
    GradientDescent(OracleBase&, const ResidualBase&&, const ManifoldBase&, DescentOptions) = delete;
    GradientDescent(OracleBase&, const ResidualBase&, const ManifoldBase&&, DescentOptions) = delete;

    void cycle(Vector<double>& x) override
    {
        const auto t_total = m_timing.scope(0, LevelTiming::total);
        timer.restart();
        if (m_observer != nullptr) {
            m_observer->begin_level(0);
        }

        // x is updated in-place
        O_fine.update(x);
        Vector<double> x_grad(x.size());
        Vector<double> dk(x.size());

        // Evaluate starting value
        CycleInfo info;
        info.level  = 0;
        info.coarse = CoarseStep::NONE;
        info.iter   = 0;

        // Residual at x, passed to the next gradient (inner tolerance)
        double residual = m_timing.timed(0, LevelTiming::eval, [&] {
            return cycle_eval(O_fine, R_fine, x, m_observer, info);
        }).first;
        x_hist.clear();
        if (m_keep_history) {
            x_hist.emplace_back(x);
        }

        if (residual < options_gd.tol_residual) {
            return;
        }

        // Execute gradient descent iterations
        for (unsigned i = 1; i <= options_gd.max_iter; i++) {
            // Update gradient
            AssertResidualAt(R_fine, x, residual);

            auto info_grad = m_timing.timed(0, LevelTiming::gradient, [&] {
                return O_fine.gradient(x, x_grad, residual);
            });
            dk  = x_grad;
            dk *= -1.0;

            // Avoid sign issues by evaluating DF(x)[d] = <g, d>_x for Riemannian gradient g and tangent d
            const double dir_deriv = O_fine.metric().inner(x_grad, dk);

            // Evaluate directional derivative in A-norm
            // -> runs OracleBase::update()
            CycleInfo info = m_timing.timed(0, LevelTiming::step, [&] {
                return cycle_smooth(O_fine, manifold, x, dk, dir_deriv, timer, options_gd);
            });
            info.iter      = i;
            info.coarse    = CoarseStep::NONE;
            info.lac_iter  = info_grad.num_iter;
            info.level     = 0;

            residual = m_timing.timed(0, LevelTiming::eval, [&] {
                return cycle_eval(O_fine, R_fine, x, m_observer, info);
            }).first;
            if (m_keep_history) {
                x_hist.emplace_back(x);
            }

            if (residual < options_gd.tol_residual) {
                // trick so that convergence_table is updated for last step
                // n iterations + starting solution -> n+1 table entries
                break;
            }

            // Avoid a stalling line search where the solution x does not change
            // XXX: this checks a generic CycleStatus::ERROR, but the message assumes options_gd.line_search
            // is enabled (stalled line search)
            if (info.status == CycleStatus::ERROR) {
                std::cerr << "  -> no progress possible (line search stalled), stopping early" << std::endl;
                break;
            }
        }
        timer.stop();
    }

    void cycle(Vector<double>& x, std::ostream& os) override
    {
        cycle(x);
        if (m_observer != nullptr) {
            m_observer->end_level(0, os);
        }
    }

    //! Iterates, kept only if keep_history(true) (default): one vector per iteration
    const auto& history() const { return x_hist; }
    void keep_history(bool keep) { m_keep_history = keep; }

    //! CPU time per section, on level 0
    const LevelTiming& timing() const { return m_timing; }

private:
    dealii::Timer timer;
    LevelTiming   m_timing;

    OracleBase& O_fine;
    const ResidualBase& R_fine;
    const ManifoldBase& manifold;
    DescentOptions options_gd;

    bool m_keep_history = true;
    std::vector<Vector<double>> x_hist;
};

} // namespace rmo

#endif //RMO_ROPT_SOLVER_H
