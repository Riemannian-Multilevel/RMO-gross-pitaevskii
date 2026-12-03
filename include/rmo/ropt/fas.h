//
// Created by Ferdinand Vanmaele on 27.05.26.
//

#ifndef RMO_ROPT_FAS_H
#define RMO_ROPT_FAS_H

#include <deal.II/numerics/data_postprocessor.h>
#include <deal.II/base/mg_level_object.h>

#include <rmo/ropt/observer.h>
#include <rmo/ropt/oracle.h>
#include <rmo/ropt/oracle_coarse.h>

#include <rmo/ropt/transport.h>
#include <rmo/ropt/solver.h>

#include <functional>
#include <memory>
#include <optional>
#include <utility>

/**
 * @file
 * @brief FullApproximationScheme: multilevel Riemannian optimization on a hierarchy of manifolds, with a coarse
 * condition deciding when to take a coarse correction.
 */
namespace rmo
{
using dealii::MGLevelObject;

// Metric on one level for the coarse condition ||R g||_{l-1} >= kappa ||g||_l of FullApproximationScheme;
// nullptr: metric of the tilt oracle on that level.
// Non-owning: an OperatorMetric refers to the operator of the level functional and must not outlive it.
// This metric is independent of the metric used for evaluating the DE(x)[v] = <grad_x, v>_x in a line search.

using LevelMetric = std::shared_ptr<const MetricBase>;


/**
 * @brief Multilevel Riemannian optimization: descent on each level, with coarse corrections from coarse models
 * whose oracles are created on the fly in cycle() (the oracle types are template arguments of cycle(), so that
 * the transfers given to the constructor are independent of the metric of the coarse models).
 */
template <typename Functional>
class FullApproximationScheme : public ObservableSolver<CycleInfo>
{
public:
    // Components are sorted in ascending level of discretization (from coarse to fine)
    // cond_metric_mg[l]: metric on level l for the coarse condition, see LevelMetric
    // TODO: dependency injection
    FullApproximationScheme(MGLevelObject<std::shared_ptr<ManifoldBase>>          manifold_mg,
                            MGLevelObject<std::shared_ptr<ManifoldTransferBase>>  point_transfer_mg,
                            MGLevelObject<std::shared_ptr<VectorTransportBase>>   vector_transport_mg,
                            MGLevelObject<std::shared_ptr<Functional>>            objective_mg,
                            const std::vector<unsigned> &level_indices,
                            MGLevelObject<DescentOptions>  options_descent_mg,
                            MGLevelObject<SolverOptions>   options_solver_mg,
                            FAS_Options options_fas,
                            std::optional<MGLevelObject<LevelMetric>> cond_metric_mg = std::nullopt)
        : level_indices(level_indices)
        , m_manifold_mg         (std::move(manifold_mg))
        , m_point_transfer_mg   (std::move(point_transfer_mg))
        , m_vector_transport_mg (std::move(vector_transport_mg))
    // m_manifold_mg is initialized before m_cond_metric_mg, so its level bounds size the default
        , m_cond_metric_mg      (cond_metric_mg ? std::move(*cond_metric_mg)
                                                : MGLevelObject<LevelMetric>(m_manifold_mg.min_level(),
                                                                             m_manifold_mg.max_level()))
        , m_objective_mg        (std::move(objective_mg))
        , options_descent_mg    (std::move(options_descent_mg))
        , options_solver_mg     (std::move(options_solver_mg))
        , options_fas(options_fas)
    {
        // Check that level indices are strictly ascending
        Assert(std::ranges::adjacent_find(level_indices, std::greater_equal<unsigned>()) == level_indices.end(),
            dealii::ExcInternalError("level indices not sorted in strictly ascending order"));

        // Check that MG objects are of the same size
        min_level = m_manifold_mg.min_level();
        max_level = m_manifold_mg.max_level();
        AssertDimension(m_point_transfer_mg.min_level(),   min_level);
        AssertDimension(m_point_transfer_mg.max_level(),   max_level);
        AssertDimension(m_vector_transport_mg.min_level(), min_level);
        AssertDimension(m_vector_transport_mg.max_level(), max_level);
        AssertDimension(m_objective_mg.min_level(),        min_level);
        AssertDimension(m_objective_mg.max_level(),        max_level);
        AssertDimension(m_cond_metric_mg.min_level(),      min_level);
        AssertDimension(m_cond_metric_mg.max_level(),      max_level);

        // Check that level indices are contained within MGLevelObject
        AssertIndexRange(min_level, level_indices.front()+1);  // open range
        AssertIndexRange(max_level, level_indices.back() +1);

    }

    // TiltOracleType:       The oracle used to evaluate the coarse objective and build 'w' (e.g. MassOracle)
    // TiltCoarseModelType:  The coarse oracle used for building 'w' (e.g. MassCoarseOracle)
    // CoarseModelType:      The coarse descent model for gradients (e.g. MassCoarseOracleEnergyAdaptive)
    // CoarseResidualType:   The residual of the coarse model (e.g. GrossPitaevskiiCoarseResidual)
    // OracleBase&:          The oracle used to evaluate the level objective
    // ResidualBase&:        The residual of the level problem, e.g. the residual owned by O_level
    //                       (reported; stopping criterion on the finest level; value passed to O_level.gradient())
    // TODO: report the iterate history through the observer as well (x_hist)
    template <typename TiltOracleType, CoarseOracle TiltCoarseOracleType, CoarseOracle CoarseModelType,
              typename CoarseResidualType>
        requires TiltOracle<TiltOracleType, Functional> && CoarseResidual<CoarseResidualType, Functional>
    void cycle(OracleBase& O_level, OracleBase& T_level, const ResidualBase& R_level, Vector<double>& x,
               unsigned level_idx)
    {
        AssertIndexRange(level_idx, level_indices.size());
        unsigned level = level_indices.at(level_idx);
        // A residual of another problem (e.g. another level) has another dimension
        AssertDimension(R_level.n_dofs(), O_level.n_dofs());
        std::cerr << "level: " << level << std::endl;
        //AssertIndexRange(level - min_level, max_level - min_level + 1);

        // CPU time of this cycle, including the cycles on the coarser levels
        const auto t_total = m_timing.scope(level, LevelTiming::total);

        // Clear and start the clock on finest level
        if (level_idx == level_indices.size() - 1) {
            timer.restart();
        }
        // Clear table for (W-)cycle
        if (m_observer != nullptr) {
            m_observer->begin_level(level);
        }

        // Fine descent direction (level)
        // Can be in a different metric than state.x_grad (e.g. grad_M for w_k in mass coarse model,
        // grad_A for fine gradient.)
        Vector<double> x_grad(x.size());
        // Coarse descent direction (level-1 -> level)
        Vector<double> dk(x.size());

        // Update the level oracle on the initial guess.
        // Invariant: O_level and T_level evaluate the same functional (m_objective_mg[level]),
        // so this update is visible to T_level as well.
        O_level.update(x);

        // Solve on coarsest level
        if (level_idx == 0) {
            // Evaluate starting value
            CycleInfo info;
            info.iter      = 0;
            info.coarse    = CoarseStep::NONE;
            info.lac_iter  = 0;
            info.level     = level;
            info.step      = 0.0;   // no step taken yet
            info.elapsed   = timer.cpu_time();

            // Residual at x, passed to the next gradient (inner tolerance)
            double residual = m_timing.timed(level, LevelTiming::eval, [&] { return cycle_eval(O_level, R_level, x, m_observer, info); }).first;

            // Plot history of iterates if the coarsest level is the only level
            if (level_indices.size() == 1 && m_keep_history) {
                x_hist.emplace_back(x);
            }

            // Coarse condition is always false on coarsest level
            // -> gradient descent
            for (unsigned i = 1; i <= options_descent_mg[level].max_iter; i++) {
                AssertResidualAt(R_level, x, residual);

                auto info_grad = m_timing.timed(level, LevelTiming::gradient, [&] {
                    return O_level.gradient(x, x_grad, residual);
                });
                dk  = x_grad;
                dk *= -1.0;

                // Avoid sign issues by evaluating DF(x)[d] = <g, d>_x for Riemannian gradient g and tangent d
                const double dir_deriv = O_level.metric().inner(x_grad, dk);

                // Pass level manifold into cycle_smooth()
                // -> runs O_level.update(x)
                CycleInfo info = m_timing.timed(level, LevelTiming::step, [&] {
                    return cycle_smooth(O_level, *m_manifold_mg[level], x, dk, dir_deriv, timer,
                                        options_descent_mg[level]);
                });
                info.iter      = i;
                info.coarse    = CoarseStep::NONE;
                info.lac_iter  = info_grad.num_iter;
                info.level     = level;

                residual = m_timing.timed(level, LevelTiming::eval, [&] { return cycle_eval(O_level, R_level, x, m_observer, info); }).first;

                if (level_indices.size() == 1 && m_keep_history) {
                    x_hist.emplace_back(x);
                }

                // Avoid a stalling line search where the solution x does not change
                if (info.status == CycleStatus::ERROR) {
                    std::cerr << "  -> no progress possible (line search stalled), stopping early" << std::endl;
                    break;
                }

                // Residual check on coarsest level
                if (residual < options_descent_mg[level].tol_residual) {
                    break;
                }
            }

            if (level_indices.size() == 1) {
                timer.stop();
            }
            return;
        }

        // Reference coarse oracle for next level
        unsigned coarse_level_idx = level_idx - 1;
        unsigned coarse_level     = level_indices.at(coarse_level_idx);

        TiltOracleType T_coarse(*m_objective_mg[coarse_level], options_solver_mg[coarse_level]);

        // Define the coarse model (for levels min_level+1..max_level)
        // Required to evaluate the coarse condition
        // Note: CoarseOracleBase is problem-independent and only depends on the OracleBase interface
        // Recursive call (example)
        // - T_level:  MassCoarseOracle
        // - T_coarse: MassOracle
        // - O_level:  MassCoarseOracleEnergyAdaptive
        CoarseOracleBase qk_base(T_level, T_coarse, *m_manifold_mg[coarse_level],
            *m_point_transfer_mg[level], *m_vector_transport_mg[level]);
        // Evaluation of coarse model gradient  (-> descent direction, A-gradient)
        CoarseModelType qk(qk_base, options_solver_mg[coarse_level]);
        // Evaluation of coarse model objective (-> correction term w, M-gradient)
        TiltCoarseOracleType qk_m(qk_base, options_solver_mg[coarse_level]);
        // Residual of the coarse model (reported on the coarse level; value passed to qk.gradient())
        CoarseResidualType rk(qk_base, *m_objective_mg[coarse_level]);
        qk_base.set_timing(m_timing, level);

        // T_level.update(x) is implied by O_level.update(x) above (shared functional)

        bool check_coarse_cond = true;
        unsigned last_coarse_check = 0;

        // Evaluate starting value (finer levels)
        CycleInfo info;
        info.iter      = 0;
        info.coarse    = CoarseStep::NONE;
        info.lac_iter  = 0;
        info.level     = level;
        info.step      = 0.0;   // no step taken yet
        info.elapsed   = timer.cpu_time();

        // Residual at x, passed to the next fine-step gradient (inner tolerance)
        double residual = m_timing.timed(level, LevelTiming::eval, [&] { return cycle_eval(O_level, R_level, x, m_observer, info); }).first;

        // Plot history of iterates on finest level
        if (level_idx == level_indices.size() - 1) {
            if (m_keep_history) {
                x_hist.emplace_back(x);
            }

            // Residual check on finest level
            if (residual < options_descent_mg[level].tol_residual) {
                timer.stop();
                return;
            }
        }

        // Begin (W-)cycle
        for (unsigned i = 1; i <= options_descent_mg[level].max_iter; i++) {
            // Coarse condition before this step: norms and result, unset if it is not evaluated
            std::optional<double> cond_grad_norm;
            std::optional<double> cond_grad_restr_norm;
            CoarseCondition cond = CoarseCondition::NONE;
            // Marker of this step; NO_DESCENT or STALLED if a coarse direction is replaced by a gradient step
            CoarseStep coarse_step = CoarseStep::NONE;

            if (check_coarse_cond && (i == 1 || (i - last_coarse_check) > options_fas.coarse_every)) {
                // Update coarse model for current level estimate x
                // -> runs T_coarse.update(y) <-> m_objective_mg[level-1]->update(y)
                // TODO: fixed (absolute) tolerance for the model gradients, see CoarseOracleBase::update_model()
                // Compute coarse condition (in the configured norm, or the oracle's metric by default)
                const auto [norm_level, norm_coarse] = m_timing.timed(level, LevelTiming::model, [&] {
                    qk_base.update_model(x);
                    return std::pair(cond_norm(level,        T_level,  qk_base.get_state().x_grad),
                                     cond_norm(coarse_level, T_coarse, qk_base.get_state().x_grad_restr));
                });
                last_coarse_check = i;
                const auto& state = qk_base.get_state();

                cond_grad_norm       = norm_level;
                cond_grad_restr_norm = norm_coarse;

                if (norm_level <= options_fas.eps) {
                    check_coarse_cond = false;  // stop coarse condition evaluation once threshold was reached
                }

                // Different values of kappa for different levels?
                // The tests are negated, so that NaN norms fail the condition
                if (!(norm_level > options_fas.eps)) {
                    cond = CoarseCondition::FAILS_EPS;
                }
                else if (!(norm_coarse >= options_fas.kappa * norm_level)) {
                    cond = CoarseCondition::FAILS_KAPPA;
                }
                else {
                    cond = CoarseCondition::HOLDS;
                }

                if (cond == CoarseCondition::HOLDS) {
                    // Initialize coarse trial point as the restricted fine point
                    Vector<double> zk = state.y;

                    // Solve the coarse model q_k(zk)
                    // TODO: pass on ostream (-> callback strategy)
                    //       throw/catch exception when we do not have a descent direction on the fine level
                    this->template cycle<TiltOracleType, TiltCoarseOracleType, CoarseModelType, CoarseResidualType>(
                        qk, qk_m, rk, zk, coarse_level_idx, std::cerr);

                    // Coarse correction as a tangent vector at x
                    m_timing.timed(level, LevelTiming::transfer, [&] {
                        m_manifold_mg[coarse_level]->retract_inv(zk, state.y);
                        m_vector_transport_mg[level]->vector_prolongation(state.x, state.y, zk, dk);
                    });

                    // Fallback to gradient descent in case of ascend direction
                    // TODO: skip coarse steps for remainder of the cycle?
                    const double dir_deriv = T_level.metric().inner(state.x_grad, dk);

                    if (dir_deriv >= 0) {
                        std::cerr << "warning: not a descent direction (" << dir_deriv
                                  << std::setprecision(12) << ")" << std::endl;
                        std::cerr << "falling back to gradient step" << std::endl;

                        coarse_step = CoarseStep::NO_DESCENT;
                        goto fine_step;
                    }

                    // Pass fine_manifold into cycle_smooth
                    // -> runs O_level.update(x)
                    CycleInfo info = m_timing.timed(level, LevelTiming::step, [&] {
                        return cycle_smooth(O_level, *m_manifold_mg[level], x, dk, dir_deriv, timer,
                                            options_descent_mg[level]);
                    });

                    // Avoid a stalling line search where the solution x does not change.
                    // Instead of terminating the entire cycle when a coarse direction caused a stall (`break`),
                    // continue with a fine step on this level. No row is reported: x and the residual are
                    // unchanged, and the line search has restored the oracle at x.
                    if (info.status == CycleStatus::ERROR) {
                        std::cerr << "  -> no progress possible (line search stalled)" << std::endl;
                        std::cerr << "falling back to gradient step" << std::endl;

                        coarse_step = CoarseStep::STALLED;
                        goto fine_step;
                    }
                    info.iter      = i;
                    info.coarse    = CoarseStep::TAKEN;
                    info.lac_iter  = 0;
                    info.level     = level;
                    // coarse condition values
                    info.grad_norm       = cond_grad_norm;
                    info.grad_restr_norm = cond_grad_restr_norm;
                    info.cond            = cond;

                    residual = m_timing.timed(level, LevelTiming::eval, [&] { return cycle_eval(O_level, R_level, x, m_observer, info); }).first;

                    // Plot history of iterates on finest level
                    if (level_idx == level_indices.size() - 1 && m_keep_history) {
                        x_hist.emplace_back(x);
                    }

                    // Residual check, on every level
                    if (residual < options_descent_mg[level].tol_residual) {
                        break;
                    }
                }
                else {
                    goto fine_step;
                }
            }
            else {
fine_step:
                AssertResidualAt(R_level, x, residual);

                // Update gradient
                auto info_grad = m_timing.timed(level, LevelTiming::gradient, [&] {
                    return O_level.gradient(x, x_grad, residual);
                });
                dk  = x_grad;
                dk *= -1.0;

                // TODO: this can still be an ascend direction for coarser levels (numerical issues?)
                //       return early from the cycle in this case?
                const double dir_deriv = O_level.metric().inner(x_grad, dk);

                // Pass fine_manifold into cycle_smooth
                // -> runs O_fine.update(x)
                CycleInfo info = m_timing.timed(level, LevelTiming::step, [&] {
                    return cycle_smooth(O_level, *m_manifold_mg[level], x, dk, dir_deriv, timer,
                                        options_descent_mg[level]);
                });
                info.iter      = i;
                info.coarse    = coarse_step;
                info.lac_iter  = info_grad.num_iter;
                info.level     = level;
                // coarse condition values
                info.grad_norm       = cond_grad_norm;
                info.grad_restr_norm = cond_grad_restr_norm;
                info.cond            = cond;

                residual = m_timing.timed(level, LevelTiming::eval, [&] { return cycle_eval(O_level, R_level, x, m_observer, info); }).first;

                // Plot history of iterates
                if (level_idx == level_indices.size() - 1 && m_keep_history) {
                    x_hist.emplace_back(x);
                }

                // Residual check, on every level
                if (residual < options_descent_mg[level].tol_residual) {
                    break;
                }

                // Avoid a stalling line search where the solution x does not change
                if (info.status == CycleStatus::ERROR) {
                    std::cerr << "  -> no progress possible (line search stalled), stopping early" << std::endl;
                    break;
                }
            }
        }

        if (level_idx == level_indices.size() - 1) {
            timer.stop();
        }
    }

    template <typename TiltOracleType, CoarseOracle TiltCoarseOracleType, CoarseOracle CoarseModelType,
              typename CoarseResidualType>
        requires TiltOracle<TiltOracleType, Functional> && CoarseResidual<CoarseResidualType, Functional>
    void cycle(OracleBase& O_level, OracleBase& T_level, const ResidualBase& R_level, Vector<double>& x,
               unsigned level_idx, std::ostream& os)
    {
        cycle<TiltOracleType, TiltCoarseOracleType, CoarseModelType, CoarseResidualType>(
            O_level, T_level, R_level, x, level_idx);

        unsigned level = level_indices.at(level_idx);
        if (m_observer != nullptr) {
            m_observer->end_level(level, os);
        }
    }

    //! Iterates of the finest level, kept only if keep_history(true) (default): one vector per iteration
    const auto& history() const { return x_hist; }
    void keep_history(bool keep) { m_keep_history = keep; }

    //! CPU time per level and section, summed over all calls of cycle()
    const LevelTiming& timing() const { return m_timing; }

private:
    double cond_norm(unsigned level, const OracleBase& T, const Vector<double>& v) const
    {
        const LevelMetric& metric = m_cond_metric_mg[level];
        return metric ? metric->norm(v) : T.metric().norm(v);
    }

    mutable dealii::Timer timer;
    LevelTiming           m_timing;
    unsigned min_level, max_level;
    std::vector<unsigned> level_indices;

    MGLevelObject<std::shared_ptr<ManifoldBase>>          m_manifold_mg;
    MGLevelObject<std::shared_ptr<ManifoldTransferBase>>  m_point_transfer_mg;
    MGLevelObject<std::shared_ptr<VectorTransportBase>>   m_vector_transport_mg;
    MGLevelObject<LevelMetric>                            m_cond_metric_mg;
    MGLevelObject<std::shared_ptr<Functional>>            m_objective_mg;
    MGLevelObject<DescentOptions>                         options_descent_mg;
    MGLevelObject<SolverOptions>                          options_solver_mg;
    FAS_Options                                           options_fas;

    bool m_keep_history = true;
    std::vector<Vector<double>> x_hist;
};

} // namespace rmo

#endif //RMO_ROPT_FAS_H
