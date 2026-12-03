#ifndef RMO_ROPT_OBSERVER_STATS_H
#define RMO_ROPT_OBSERVER_STATS_H

#include <rmo/ropt/observer.h>
#include <rmo/ropt/solver.h>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <ostream>
#include <string>

/**
 * @file
 * @brief LevelStatistics: counts per level of the steps reported by a solver, written as one org-mode table.
 */
namespace rmo
{

/**
 * @brief Counts per level of the steps reported to it (add()) and of the cycles (begin_level()).
 *
 * Columns of write(), one row per level, finest level first:
 *  - visits:     cycles on the level
 *  - steps:      steps taken (rows with iter > 0); steps = gradient + coarse
 *  - gradient:   gradient steps, including those that replace a discarded coarse direction
 *  - coarse:     coarse steps taken
 *  - no_descent: coarse directions discarded since they are no descent direction
 *  - stalled:    coarse directions discarded since the line search found no step size
 *  - cond:       evaluations of the coarse condition; cond = coarse + no_descent + stalled + cond_kappa + cond_eps
 *  - cond_kappa: evaluations failing the test ||R g|| >= kappa ||g||
 *  - cond_eps:   evaluations failing the test ||g|| > eps
 *  - lac_iter:   linear solver iterations reported with the steps (gradients of the gradient steps)
 */
class LevelStatistics : public IterationObserver<CycleInfo>
{
public:
    void begin_level(unsigned level) override { ++m_counts[level].visits; }

    void add(const CycleInfo& info) override
    {
        Counts& c = m_counts[info.level];
        c.lac_iter += info.lac_iter;

        if (info.iter > 0) {
            ++c.steps;
            switch (info.coarse) {
                case CoarseStep::TAKEN:      ++c.coarse; break;
                case CoarseStep::NO_DESCENT: ++c.no_descent; ++c.gradient; break;
                case CoarseStep::STALLED:    ++c.stalled;    ++c.gradient; break;
                default:                     ++c.gradient; break;
            }
        }
        switch (info.cond) {
            case CoarseCondition::HOLDS:       ++c.cond; break;
            case CoarseCondition::FAILS_KAPPA: ++c.cond; ++c.cond_kappa; break;
            case CoarseCondition::FAILS_EPS:   ++c.cond; ++c.cond_eps; break;
            default: break;
        }
    }

    //! The counts as an org-mode table, finest level first
    void write(std::ostream& os) const
    {
        static constexpr std::array<const char*, 11> names = {
            "level", "visits", "steps", "gradient", "coarse", "no_descent", "stalled",
            "cond", "cond_kappa", "cond_eps", "lac_iter"};

        auto row = [&](auto&& cell) {
            std::string line = "|";
            for (size_t j = 0; j < names.size(); ++j) {
                line += fmt::format(" {:>{}} |", cell(j), std::max<size_t>(std::char_traits<char>::length(names[j]), 6));
            }
            os << line << '\n';
        };
        row([&](size_t j) { return std::string(names[j]); });

        for (const auto& [level, c] : m_counts) {
            const std::array<unsigned long, 11> values = {
                level, c.visits, c.steps, c.gradient, c.coarse, c.no_descent, c.stalled,
                c.cond, c.cond_kappa, c.cond_eps, c.lac_iter};
            row([&](size_t j) { return fmt::format("{}", values[j]); });
        }
        os << std::flush;
    }

private:
    struct Counts
    {
        unsigned long visits = 0, steps = 0, gradient = 0, coarse = 0, no_descent = 0, stalled = 0;
        unsigned long cond = 0, cond_kappa = 0, cond_eps = 0, lac_iter = 0;
    };
    std::map<unsigned, Counts, std::greater<>> m_counts;   ///< Finest level first
};

} // namespace rmo

#endif //RMO_ROPT_OBSERVER_STATS_H
