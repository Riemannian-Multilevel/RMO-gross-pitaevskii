#ifndef RMO_ROPT_TIMING_H
#define RMO_ROPT_TIMING_H

#include <deal.II/base/timer.h>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <functional>
#include <iostream>
#include <iterator>
#include <ostream>
#include <set>
#include <string>
#include <utility>

/**
 * @file
 * @brief LevelTiming: CPU time per level and section of a solver, measured with dealii::TimerOutput.
 */
namespace rmo
{

/**
 * @brief CPU time per level and section, summed over all cycles on a level.
 *
 * Sections, entered by the solvers with scope() or timed():
 *  - total:        cycles on the level, including the cycles on the coarser levels
 *  - gradient:     gradients of the gradient steps
 *  - step:         line search, or retraction and oracle update
 *  - eval:         residual and energy reported in the table
 *  - model:        update of the coarse model (restriction, coarse assembly, gradients) and condition norms
 *  - model_fine:   part of model: gradient on this level in the metric of the coarse model
 *  - model_coarse: part of model: gradient on the coarser level
 *  - transfer:     inverse retraction and prolongation of the coarse correction
 *
 * write() adds two columns: exclusive = total - total of the next coarser level, and
 * other = exclusive - (gradient + step + eval + model + transfer), e.g. the oracles set up and updated at the
 * start of a cycle.
 */
class LevelTiming
{
public:
    enum Section { total, gradient, step, eval, model, model_fine, model_coarse, transfer, n_sections };

    LevelTiming()
        : m_timer(std::cerr, dealii::TimerOutput::never, dealii::TimerOutput::cpu_times)
    {}

    //! Enters @p section on @p level until the returned object is destroyed
    [[nodiscard]] dealii::TimerOutput::Scope scope(unsigned level, Section section)
    {
        m_levels.insert(level);
        return dealii::TimerOutput::Scope(m_timer, name(level, section));
    }

    //! Runs @p f in @p section on @p level, and returns its result
    template <typename F>
    decltype(auto) timed(unsigned level, Section section, F&& f)
    {
        const auto t = scope(level, section);
        return std::forward<F>(f)();
    }

    //! The CPU times [s] as an org-mode table, finest level first
    void write(std::ostream& os) const
    {
        static constexpr std::array<const char*, 11> columns = {
            "level", "total", "exclusive", "gradient", "step", "eval", "model", "model_fine", "model_coarse",
            "transfer", "other"};

        const auto cpu = m_timer.get_summary_data(dealii::TimerOutput::total_cpu_time);
        auto time = [&](unsigned level, Section section) {
            const auto it = cpu.find(name(level, section));
            return it != cpu.end() ? it->second : 0.0;
        };

        auto row = [&](auto&& cell) {
            std::string line = "|";
            for (size_t j = 0; j < columns.size(); ++j) {
                line += fmt::format(" {:>{}} |", cell(j), std::max<size_t>(std::char_traits<char>::length(columns[j]), 10));
            }
            os << line << '\n';
        };
        row([&](size_t j) { return std::string(columns[j]); });

        for (auto it = m_levels.begin(); it != m_levels.end(); ++it) {
            const unsigned level = *it;
            const auto coarser  = std::next(it);
            const double total_time = time(level, total);
            const double exclusive  = total_time - (coarser != m_levels.end() ? time(*coarser, total) : 0.0);
            const double other = exclusive - time(level, gradient) - time(level, step) - time(level, eval)
                               - time(level, model) - time(level, transfer);

            const std::array<double, 10> values = {
                total_time, exclusive, time(level, gradient), time(level, step), time(level, eval),
                time(level, model), time(level, model_fine), time(level, model_coarse), time(level, transfer), other};
            row([&](size_t j) { return j == 0 ? fmt::format("{}", level) : fmt::format("{:.3e}", values[j - 1]); });
        }
        os << std::flush;
    }

private:
    static std::string name(unsigned level, Section section)
    {
        static constexpr std::array<const char*, n_sections> names = {
            "total", "gradient", "step", "eval", "model", "model_fine", "model_coarse", "transfer"};
        return fmt::format("{} {}", level, names[section]);
    }

    dealii::TimerOutput m_timer;                     ///< One section per level and Section
    std::set<unsigned, std::greater<>> m_levels;     ///< Levels with a section, finest first
};

} // namespace rmo

#endif //RMO_ROPT_TIMING_H
