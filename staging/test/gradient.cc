/**
 * @file
 * @brief Checks of the Riemannian gradient kernels: the energy in the energy-adaptive, M- and F-metric, and the
 * M- and the F-metric coarse model in the energy-adaptive, M- and F-metric.
 *
 * Each trial draws a point \f$ x \f$ on the sphere \f$ x^\top M x = 1 \f$ and a tangent vector \f$ v \f$ at
 * \f$ x \f$ (\f$ x^\top M v = 0 \f$) of norm 1 in the metric \f$ \langle \cdot, \cdot \rangle_x \f$ of the gradient
 * \f$ g \f$. The reference is the Euclidean derivative \f$ d \f$ of the objective \f$ f \f$
 * (GradientProblem::differential()): \f$ d^\top z = \mathrm{D}f(x)[z] \f$ for all \f$ z \f$. The checks:
 *
 * 1. \f$ d \f$ against a central difference of \f$ f \f$ along \f$ u = v + x \f$, which is not tangent.
 * 2. \f$ g \f$ is tangent: \f$ x^\top M g = 0 \f$.
 * 3. \f$ g \f$ represents \f$ d \f$ on the tangent space: \f$ \langle g, z \rangle_x = d^\top z \f$ for all tangent
 *    \f$ z \f$. Checks 2 and 3 together determine \f$ g \f$.
 * 4. The eigenvalue residual \f$ r \f$ represents \f$ d \f$ on the tangent space, and \f$ x^\top r = 0 \f$.
 * 5. \f$ \langle g, v \rangle_x \f$ against a central difference of \f$ f \f$ along \f$ v \f$.
 * 6. Taylor test: the error \f$ |f(R_x(t v)) - f(x) - t \langle g, v \rangle_x| \f$ is \f$ O(t^2) \f$ if
 *    \f$ \langle g, v \rangle_x = \mathrm{D}f(x)[v] \f$, and of order \f$ t \f$ for small \f$ t \f$ otherwise. Its
 *    slope in log-log scale (taylor_slope()) must exceed \f$ 2 - \f$ `--slope-tol`.
 *
 * Checks 5 and 6 compare \f$ g \f$ with \f$ f \f$ without \f$ d \f$, but along the tangent \f$ v \f$ only: they do
 * not see the normal part of \f$ g \f$, which check 2 covers.
 *
 * The coarse models are also checked to be independent of a multiple of \f$ M \phi \f$ in the correction
 * \f$ G w \f$.
 *
 * The Taylor errors are written to `checkgradient_<problem>_<dim>d_<trial>.dat` (columns \f$ t \f$, error; without
 * `_<trial>` for a single trial).
 */
#include "check.h"
#include "finite_difference.h"
#include "gradient_problems.h"

#include <rmo/gpe/model.h>
#include <rmo/option.h>
#include <rmo/util/util.h>

#include <deal.II/base/convergence_table.h>

#include <fmt/format.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

using namespace rmo;
using namespace rmo::gpe;
using namespace rmo::gpe::test;
using namespace rmo::test;

namespace
{

struct Config
{
    GPE_Options gpe{};
    unsigned    level     = 0;    ///< mesh levels: level - 1 global refinements of the coarse mesh
    unsigned    n_trials  = 0;    ///< random points per problem
    double      slope_tol = 0.0;  ///< the Taylor check fails for slopes below 2 - slope_tol; 0 disables it
};

//! Configuration from the command line, or nothing for --help.
std::optional<Config> parse_options(int argc, char* argv[])
{
    po::options_description all("Checks of the Riemannian gradients");
    all.add(gpe_cli_options());
    all.add_options()
        ("help", "print this message")
        ("level", po::value<unsigned>()->default_value(8),
            "mesh levels (level - 1 global refinements), at least 1")
        ("trials", po::value<unsigned>()->default_value(50), "random points per problem, at least 1")
        ("slope-tol", po::value<double>()->default_value(0.5),
            "the Taylor check fails for slopes below 2 - slope-tol; in [0.1, 0.9], or 0 to only report the slopes");

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, all), vm);
    po::notify(vm);
    if (vm.count("help")) {
        std::cout << all << std::endl;
        return std::nullopt;
    }

    Config config;
    apply_gpe_options(vm, config.gpe);
    // The points are random, and the solves use solver_options()
    reject_given(vm, {"initial", "initial-arg", "tol-inner-a"});

    config.level     = vm["level"].as<unsigned>();
    config.n_trials  = vm["trials"].as<unsigned>();
    config.slope_tol = vm["slope-tol"].as<double>();
    if (config.level == 0) {
        throw std::invalid_argument("--level must be at least 1");
    }
    if (config.n_trials == 0) {
        throw std::invalid_argument("--trials must be at least 1");
    }
    // A correct gradient gives slopes near 2 or above, a wrong one near 1 (taylor_slope())
    if (config.slope_tol != 0.0 && !(config.slope_tol >= 0.1 && config.slope_tol <= 0.9)) {
        throw std::invalid_argument("--slope-tol must be 0 or lie in [0.1, 0.9]");
    }
    return config;
}

//! Not on the command line: the checks need inner solves far more accurate than their bounds.
SolverOptions solver_options()
{
    SolverOptions options{};
    options.solver    = SolverMethod::CG;
    options.max_inner = 2000;
    options.precond   = Precondition::NONE;
    options.tol_inner = 1e-12;
    return options;
}

/*
 * Bounds of the checks. Checks 2 to 4 and the shift invariance are identities. They compare vectors to which M or G
 * has been applied, so they see the residual of the inner solves (relative 1e-12, solver_options()), not their error,
 * which grows with the condition number of A.
 *
 * Checks 1 and 5 compare with a central difference with the step h = 1e-5 |x| / |z| along z. Near eps^(1/3), it
 * balances round-off (about 2e-11 relative to |d| |z|) and truncation (h^2 / 6 times the third derivative). Correct
 * code stays below 1e-10 over the dimensions, degrees, potentials and --beta up to 1e4.
 *
 * IDENTITY_TOL leaves a factor 100 over the solve tolerance, FD_TOL a factor 10 over the measured differences.
 */
constexpr double IDENTITY_TOL = 1e-10;
constexpr double FD_TOL       = 1e-9;

//! Step of the central differences along @p z at @p x, see FD_TOL.
double fd_step(const Vector<double>& x, const Vector<double>& z)
{
    return 1e-5 * x.l2_norm() / z.l2_norm();
}

/**
 * @brief \f$ \|P z\| \f$ for the Euclidean orthogonal projection \f$ P \f$ onto the tangent space at @p x
 * (metric::frobenius::project_onto_tangent_space()): the largest \f$ |z^\top v| \f$ over tangent \f$ v \f$ with
 * \f$ \|v\| = 1 \f$.
 */
template <typename MatrixType>
double tangent_norm(const Vector<double>& x, const MatrixType& M, const Vector<double>& z)
{
    Vector<double> P_z(z.size());
    metric::frobenius::project_onto_tangent_space(x, M, z, P_z);
    return P_z.l2_norm();
}

//! @p n values from \f$ 10^{a} \f$ to \f$ 10^{b} \f$, equally spaced in log scale.
std::vector<double> logspace(double a, double b, unsigned n)
{
    std::vector<double> values;
    for (unsigned i = 0; i < n; ++i) {
        values.push_back(std::pow(10.0, a + i * (b - a) / (n - 1)));
    }
    return values;
}

//! @brief Slope of the most linear piece of the curve (x, y): fits a line by least squares to each window of
//! @p window_len consecutive points, and returns the slope of the window with the smallest residual.
double linear_piece_slope(const std::vector<double>& x, const std::vector<double>& y, unsigned window_len = 10)
{
    AssertDimension(x.size(), y.size());
    AssertThrow(x.size() > window_len, dealii::ExcMessage("not enough points to identify a linear piece"));

    double best_residual = std::numeric_limits<double>::infinity();
    double best_slope    = std::numeric_limits<double>::quiet_NaN();

    for (unsigned i = 0; i + window_len <= x.size(); i++) {
        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        for (unsigned k = i; k < i + window_len; k++) {
            sx += x[k];  sy += y[k];  sxx += x[k]*x[k];  sxy += x[k]*y[k];
        }
        const double n   = window_len;
        const double den = n*sxx - sx*sx;
        if (std::abs(den) < 1e-300) {
            continue;
        }
        const double slope     = (n*sxy - sx*sy) / den;
        const double intercept = (sy - slope*sx) / n;

        double residual = 0.0;
        for (unsigned k = i; k < i + window_len; k++) {
            const double e = y[k] - (slope*x[k] + intercept);
            residual += e*e;
        }
        if (residual < best_residual) {
            best_residual = residual;
            best_slope    = slope;
        }
    }
    return best_slope;
}

/**
 * @brief Slope of the Taylor error in log-log scale: linear_piece_slope() of the points with a nonzero error, NaN if
 * an error is NaN.
 *
 * The fit takes the straightest window, wherever it lies. For a correct gradient the error is
 * \f$ |a_2 t^2 + a_3 t^3 + \dots| \f$: the window usually lies where the \f$ t^2 \f$ term dominates (slope 2), but it
 * can lie at large \f$ t \f$ past a zero of the error, where the \f$ t^3 \f$ term dominates (slope near 3). A wrong
 * \f$ \langle g, v \rangle_x \f$ adds the term \f$ t (\mathrm{D}f(x)[v] - \langle g, v \rangle_x) \f$, which dominates
 * at small \f$ t \f$ (slope 1) if it exceeds the round-off there; a relative error below about 1e-5 does not show.
 */
double taylor_slope(const std::vector<double>& t, const std::vector<double>& error)
{
    std::vector<double> log_t, log_error;
    for (unsigned i = 0; i < t.size(); i++) {
        if (std::isnan(error[i])) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (error[i] > 0.0) {  // exact cancellation would give log(0)
            log_t.push_back(std::log10(t[i]));
            log_error.push_back(std::log10(error[i]));
        }
    }
    return linear_piece_slope(log_t, log_error);
}

//! Results of one trial; see the file documentation for the checks 1 to 6.
struct TrialResult
{
    double grad_v;           ///< <g, v>_x
    double fd_v;             ///< Df(x)[v] by a central difference
    double differential_err; ///< check 1: |d^T u - Df(x)[u]| / (|d| |u|), Df(x)[u] by a central difference
    double tangency_err;     ///< check 2: |x^T M g| / (|x| |M g|)
    double gradient_err;     ///< check 3: |P (G g - d)| / |P d|, see tangent_norm()
    double residual_err;     ///< check 4: |r - (d - (x^T d) M x)| / |d - (x^T d) M x|
    double fd_v_err;         ///< check 5: |fd_v - grad_v| / (|d| |v|)
    double slope;            ///< check 6: slope of the Taylor error, see taylor_slope()
    std::vector<double> t, taylor_error;
};

/** @brief One trial of the gradient check: a random point and tangent vector, and the quantities of TrialResult. */
template <int dim>
class GradientCheck
{
public:
    GradientCheck(ConstrainedSphere<dim>& sphere, GradientProblem& problem, DistributionBase<double>& dist)
        : sphere(sphere), problem(problem), dist(dist)
    {}

    TrialResult trial()
    {
        const unsigned n = sphere.n_dofs();
        const auto& M = sphere.functional().get_M();
        TrialResult result{};
        problem.sample_parameters(dist);

        Vector<double> x(n);
        problem.random_point(x, dist);
        sphere.make_admissible(x);
        sphere.update(x);

        // Tangent vector with |v|_x = 1. Hanging-node constraints would move v off the tangent space, so project
        // after distribute().
        Vector<double> v_ambient(n), v(n);
        problem.random_tangent_vector(x, v_ambient, dist);
        sphere.distribute(v_ambient);
        problem.project(x, v_ambient, v);
        v /= problem.metric().norm(v);

        const double fx = problem.value(x);
        const Vector<double> d = problem.differential(x);
        Vector<double> g(n), Gg(n), Mg(n);
        problem.gradient(x, g);
        problem.metric().apply(Gg, g);
        M.vmult(Mg, g);
        result.grad_v = problem.metric().inner(g, v);

        // Check 2: cosine of the angle between x and M g
        result.tangency_err = std::abs(x * Mg) / (x.l2_norm() * Mg.l2_norm());

        // Check 3: e = G g - d must be a multiple of M x, which tangent_norm() removes. One random tangent z would
        // not do: |e^T z| / (|e| |z|) is about 1 / sqrt(n) for every e. The reference is d, not the residual, from
        // which the kernels compute g.
        Vector<double> e(Gg);
        e -= d;
        result.gradient_err = tangent_norm(x, M, e) / tangent_norm(x, M, d);

        // Check 4: r - d is a multiple c M x, and x^T r = 0 fixes c = x^T d: r = d - (x^T d) M x, the transpose of
        // the M-orthogonal projection applied to d.
        Vector<double> r_expected(n);
        metric::mass::project_onto_tangent_space_transpose(x, M, d, r_expected);
        Vector<double> r = problem.residual(x);
        r -= r_expected;
        result.residual_err = r.l2_norm() / r_expected.l2_norm();

        // Checks 5 and 1: central differences along v and along u = v + x, which leaves the sphere. value() updates
        // the operators to each point, so they come after the checks at x.
        const auto f = [this](const Vector<double>& z) { return value(z); };
        result.fd_v     = central_difference(f, x, v, fd_step(x, v));
        result.fd_v_err = std::abs(result.fd_v - result.grad_v) / (d.l2_norm() * v.l2_norm());

        Vector<double> u(v);
        u += x;
        const double fd_u = central_difference(f, x, u, fd_step(x, u));
        result.differential_err = std::abs(d * u - fd_u) / (d.l2_norm() * u.l2_norm());

        // Check 6
        result.t = logspace(-8, 0, 100);
        Vector<double> tv(n), x_t(n);
        for (const double t : result.t) {
            tv.equ(t, v);
            sphere.retract(x, tv, x_t);
            result.taylor_error.push_back(std::abs(value(x_t) - fx - t * result.grad_v));
        }
        result.slope = taylor_slope(result.t, result.taylor_error);
        return result;
    }

private:
    //! Value at @p z, after updating the operators to @p z.
    double value(const Vector<double>& z)
    {
        sphere.update(z);
        return problem.value(z);
    }

    ConstrainedSphere<dim>& sphere;
    GradientProblem& problem;
    DistributionBase<double>& dist;  // of the random points and tangent vectors
};

/** @brief Table of the trials, and the Taylor error of each trial in `<prefix>_<trial>.dat` (`<prefix>.dat` for one). */
class TrialLog
{
public:
    TrialLog(std::string prefix, unsigned n_trials) : prefix(std::move(prefix)), n_trials(n_trials) {}

    void add(unsigned trial, const TrialResult& result)
    {
        table.add_value("<grad, v>", result.grad_v);
        table.add_value("fd_v", result.fd_v);
        table.add_value("slope", result.slope);

        std::ofstream out(n_trials > 1 ? fmt::format("{}_{:03}.dat", prefix, trial) : prefix + ".dat");
        for (unsigned i = 0; i < result.t.size(); i++) {
            out << result.t[i] << "\t" << result.taylor_error[i] << "\n";
        }
    }

    void write_table(std::ostream& os)
    {
        for (const auto* column : {"<grad, v>", "fd_v"}) {
            table.set_precision(column, 10);
            table.set_scientific(column, true);
        }
        table.set_precision("slope", 4);
        table.write_text(os, dealii::TableHandler::TextOutputFormat::table_with_headers);
    }

private:
    const std::string prefix;
    const unsigned n_trials;
    dealii::ConvergenceTable table;
};

template <int dim>
void check_problem(CheckReport& report, ConstrainedSphere<dim>& sphere, GradientProblem&& problem,
                   const std::string& name, const Config& config)
{
    // Own engine per problem: its trials do not depend on the draws of other problems
    Engine engine(config.gpe.seed);
    NormalDistribution normal(engine);
    GradientCheck<dim> check(sphere, problem, normal);
    TrialLog log(fmt::format("checkgradient_{}_{}d", name, dim), config.n_trials);
    double slope_min =  std::numeric_limits<double>::infinity();
    double slope_max = -std::numeric_limits<double>::infinity();
    double max_differential = 0.0, max_tangency = 0.0, max_gradient = 0.0, max_residual = 0.0, max_fd_v = 0.0;

    for (unsigned trial = 0; trial < config.n_trials; trial++) {
        const TrialResult result = check.trial();
        log.add(trial, result);
        slope_min        = min_or_nan(slope_min, result.slope);
        slope_max        = max_or_nan(slope_max, result.slope);
        max_differential = max_or_nan(max_differential, result.differential_err);
        max_tangency     = max_or_nan(max_tangency, result.tangency_err);
        max_gradient     = max_or_nan(max_gradient, result.gradient_err);
        max_residual     = max_or_nan(max_residual, result.residual_err);
        max_fd_v         = max_or_nan(max_fd_v, result.fd_v_err);
    }
    std::cout << "\n" << name << "\n";
    log.write_table(std::cout);

    report.check(max_differential < FD_TOL, name + ": differential matches the difference quotient",
                 "max |d^T u - fd| / (|d| |u|) " + sci(max_differential));
    report.check(max_tangency < IDENTITY_TOL, name + ": gradient is tangent",
                 "max |x^T M g| / (|x| |M g|) " + sci(max_tangency));
    report.check(max_gradient < IDENTITY_TOL, name + ": <g, z>_x = d^T z for tangent z",
                 "max |P (G g - d)| / |P d| " + sci(max_gradient));
    report.check(max_residual < IDENTITY_TOL, name + ": residual is d - (x^T d) M x",
                 "max |r - (d - (x^T d) M x)| / |d - (x^T d) M x| " + sci(max_residual));
    report.check(max_fd_v < FD_TOL, name + ": <g, v>_x matches the difference quotient",
                 "max |<g, v>_x - fd| / (|d| |v|) " + sci(max_fd_v));

    // Only slopes below 2 - slope_tol fail: a wrong <g, v>_x gives slope 1, a correct one 2 or near 3
    // (taylor_slope()). Over 200 seeds of the ctest, correct code gave at least 1.96, defects at most 1.0.
    const std::string detail = fmt::format("slope in [{:.4f}, {:.4f}]", slope_min, slope_max);
    if (config.slope_tol > 0.0) {
        report.check(slope_min > 2.0 - config.slope_tol, name + ": Taylor error is O(t^2)", detail);
    } else {
        report.info(name + ": Taylor error", detail);
    }
}

/**
 * @brief The coarse models depend on \f$ G w \f$ only through its action on the tangent space at \f$ \phi \f$:
 * value, gradient and residual must not change when a multiple of \f$ M \phi \f$ is added. The change of the gradient
 * is measured as in check 3, by its action on tangent vectors, so that the bound does not depend on the condition
 * number of \f$ A \f$.
 */
template <int dim, template <int> class Model, template <int> class Metric>
void check_shift_invariance(CheckReport& report, ConstrainedSphere<dim>& sphere,
                            CoarseProblem<dim, Model, Metric>&& problem, const std::string& name,
                            const Config& config)
{
    Engine engine(config.gpe.seed);
    NormalDistribution normal(engine);
    const unsigned n = sphere.n_dofs();
    const auto& M = sphere.functional().get_M();
    double max_value = 0.0, max_grad = 0.0, max_res = 0.0;

    for (unsigned trial = 0; trial < config.n_trials; trial++) {
        problem.sample_parameters(normal);

        Vector<double> x(n);
        problem.random_point(x, normal);
        sphere.make_admissible(x);
        sphere.update(x);

        const double value = problem.value(x);
        Vector<double> grad(n), G_grad(n);
        problem.gradient(x, grad);
        problem.metric().apply(G_grad, grad);
        const Vector<double> res = problem.residual(x);

        problem.shift_correction(10.0);

        Vector<double> grad_shifted(n), G_change(n);
        problem.gradient(x, grad_shifted);
        grad_shifted -= grad;
        problem.metric().apply(G_change, grad_shifted);
        Vector<double> res_shifted = problem.residual(x);
        res_shifted -= res;

        max_value = max_or_nan(max_value, std::abs(problem.value(x) - value) / std::abs(value));
        max_grad  = max_or_nan(max_grad, tangent_norm(x, M, G_change) / tangent_norm(x, M, G_grad));
        max_res   = max_or_nan(max_res, res_shifted.l2_norm() / res.l2_norm());
    }
    const std::string prefix = name + ": with a multiple of M phi in G w, ";
    report.check(max_value < IDENTITY_TOL, prefix + "the same value",
                 "max relative change " + sci(max_value));
    report.check(max_grad < IDENTITY_TOL, prefix + "the same gradient",
                 "max |P G (g' - g)| / |P G g| " + sci(max_grad));
    report.check(max_res < IDENTITY_TOL, prefix + "the same residual",
                 "max relative change " + sci(max_res));
}

} // namespace


int main(int argc, char* argv[])
{
    std::optional<Config> config;
    try {
        config = parse_options(argc, argv);
    }
    catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    if (!config) {
        return 0;
    }

    return run_tests([&](CheckReport& report) {
        with_dimension(config->gpe.dimension, [&]<typename T0>(T0) {
            constexpr int dim = T0::value;
            auto builder = std::visit([&](auto&& V) {
                return ModelBuilder<GrossPitaevskiiSystem<dim>>(V, config->gpe, config->level);
            }, potential::get_potential<dim>(config->gpe.potential, config->gpe.potential_expr));
            ConstrainedSphere<dim> sphere(builder.get_system(), config->gpe.beta, solver_options());
            // With 1 unconstrained degree of freedom, the sphere has no tangent vectors. With 2, the tangent
            // vectors at x lie in the plane of x and phi, and the Taylor test of a coarse model can reach a point
            // M-orthogonal to phi, where R_phi^{-1} is not defined.
            if (sphere.n_unconstrained() < 3) {
                throw std::invalid_argument(fmt::format(
                    "--level {}: {} unconstrained degree(s) of freedom, the test needs at least 3",
                    config->level, sphere.n_unconstrained()));
            }

            // Fixed vector for the corrections of the coarse models
            Vector<double> w(sphere.n_dofs());
            w = 1.0;
            sphere.distribute(w);

            check_problem(report, sphere, FineProblem<dim, EnergyAdaptive>(sphere), "energy", *config);
            check_problem(report, sphere, FineProblem<dim, Mass>(sphere), "mass", *config);
            check_problem(report, sphere, FineProblem<dim, Frobenius>(sphere), "frobenius", *config);
            check_problem(report, sphere, CoarseProblem<dim, MassModel, Mass>(sphere, w), "coarse_mass", *config);
            check_problem(report, sphere, CoarseProblem<dim, FrobeniusModel, Frobenius>(sphere, w),
                          "coarse_frobenius", *config);
            check_problem(report, sphere, CoarseProblem<dim, MassModel, EnergyAdaptive>(sphere, w),
                          "coarse_mass_energy", *config);
            check_problem(report, sphere, CoarseProblem<dim, FrobeniusModel, EnergyAdaptive>(sphere, w),
                          "coarse_frobenius_energy", *config);
            // Gradients in the metric of the other model: the coarse oracles do not depend on the model metric
            check_problem(report, sphere, CoarseProblem<dim, MassModel, Frobenius>(sphere, w),
                          "coarse_mass_frobenius", *config);
            check_problem(report, sphere, CoarseProblem<dim, FrobeniusModel, Mass>(sphere, w),
                          "coarse_frobenius_mass", *config);

            check_shift_invariance(report, sphere, CoarseProblem<dim, MassModel, Mass>(sphere, w),
                                   "coarse_mass", *config);
            check_shift_invariance(report, sphere, CoarseProblem<dim, FrobeniusModel, Frobenius>(sphere, w),
                                   "coarse_frobenius", *config);
            check_shift_invariance(report, sphere, CoarseProblem<dim, MassModel, EnergyAdaptive>(sphere, w),
                                   "coarse_mass_energy", *config);
            check_shift_invariance(report, sphere, CoarseProblem<dim, FrobeniusModel, EnergyAdaptive>(sphere, w),
                                   "coarse_frobenius_energy", *config);
        });
    });
}
