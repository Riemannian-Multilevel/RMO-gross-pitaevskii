/**
 * @file
 * @brief The gradient kernels with an inner solve tolerate a tolerance relative to the right-hand side of the solve:
 * where the gradient is small against the terms it is computed from, its error stays of the size of the tolerance
 * relative to the gradient.
 *
 * Each kernel is evaluated with solves of the relative tolerance \f$ \varepsilon \f$ and compared with solves of the
 * tolerance \f$ 10^{-13} \f$, in the metric \f$ G \f$ of the gradient:
 * \f[ \| g_\varepsilon - g \|_G \le C \varepsilon \| g \|_G . \f]
 *
 * - Energy (grad_mass(), grad_energy_adaptive()): at the result \f$ x \f$ of a gradient descent, whose eigenvalue
 *   residual is checked to be below `--tol-residual`.
 * - Coarse models (coarse_mass_grad(), coarse_mass_grad_energy_adaptive(),
 *   coarse_frobenius_grad_energy_adaptive()): at \f$ \zeta = \phi \f$ for a random \f$ \phi \f$, with the correction
 *   \f$ G w = (1 - \delta) r \f$ for the eigenvalue residual \f$ r \f$ of the energy at \f$ \phi \f$. The residual
 *   of the coarse model at \f$ \phi \f$ is then \f$ \delta r \f$ (`--delta`).
 *
 * A kernel that solves with a right-hand side that does not vanish and subtracts afterwards fails this check: its
 * error is \f$ \varepsilon \f$ relative to that right-hand side. The energy-adaptive gradient in the form
 * \f$ x - A^{-1} M x / (x^\top M A^{-1} M x) \f$ is checked to fail it, so that the check tells the two apart.
 */
#include "check.h"

#include <rmo/gpe/kernels.h>
#include <rmo/gpe/manifold.h>
#include <rmo/gpe/metric.h>
#include <rmo/gpe/model.h>
#include <rmo/gpe/oracle.h>
#include <rmo/option.h>
#include <rmo/ropt/solver.h>
#include <rmo/util/random.h>
#include <rmo/util/util.h>

#include <fmt/format.h>

#include <cmath>
#include <iostream>
#include <optional>
#include <string>

using namespace rmo;
using namespace rmo::gpe;
using namespace rmo::test;

namespace
{

struct Config
{
    GPE_Options    gpe{};
    DescentOptions descent{};
    unsigned       level  = 0;    ///< mesh levels
    double         delta  = 0.0;  ///< residual of the coarse model relative to that of the energy
    double         factor = 0.0;  ///< C in the bound C eps on the relative error of a gradient
};

//! Configuration from the command line, or nothing for --help.
std::optional<Config> parse_options(int argc, char* argv[])
{
    po::options_description all("Gradient kernels with solves of a relative tolerance");
    all.add(gpe_cli_options());
    all.add(descent_cli_options());
    all.add_options()
        ("help", "print this message")
        ("level", po::value<unsigned>()->default_value(6), "mesh levels")
        ("delta", po::value<double>()->default_value(1e-8),
            "residual of the coarse model at its base point, relative to that of the energy")
        ("factor", po::value<double>()->default_value(10.0),
            "bound on the relative error of a gradient, in multiples of the tolerance of the solve");

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, all), vm);
    po::notify(vm);
    if (vm.count("help")) {
        std::cout << all << std::endl;
        return std::nullopt;
    }

    Config config;
    apply_gpe_options(vm, config.gpe);
    apply_descent_options(vm, config.descent);
    config.level  = vm["level"].as<unsigned>();
    config.delta  = vm["delta"].as<double>();
    config.factor = vm["factor"].as<double>();
    return config;
}

//! Reference solves: far more accurate than the tolerances that are checked.
SolverOptions reference_options()
{
    SolverOptions options{};
    options.solver    = SolverMethod::CG;
    options.max_inner = 5000;
    options.precond   = Precondition::NONE;
    options.tol_inner = 1e-13;
    return options;
}

//! @p inv with the tolerance @p eps relative to the right-hand side.
template <typename Inverse>
struct RelativeInverse
{
    const Inverse& inv;
    double eps;

    void vmult(Vector<double>& dst, const Vector<double>& rhs) const { inv.vmult(dst, rhs, AbsTol{eps * rhs.l2_norm()}); }
};

//! \f$ \| g_\varepsilon - g \|_G / \| g \|_G \f$ for the operator @p G
template <typename Operator>
double relative_error(const Operator& G, const Vector<double>& g_eps, const Vector<double>& g)
{
    const auto norm = [&](const Vector<double>& v) {
        Vector<double> Gv(v.size());
        G.vmult(Gv, v);
        return std::sqrt(v * Gv);
    };
    Vector<double> diff(g_eps);
    diff -= g;
    return norm(diff) / norm(g);
}

template <int dim>
void check_kernels(CheckReport& report, const Config& config)
{
    using System     = GrossPitaevskiiSystem<dim>;
    using Functional = GrossPitaevskiiFunctional<System>;

    ModelBuilder<System> builder(potential::Square<dim>(), config.gpe, config.level);
    Functional func(builder.get_system(), config.gpe.beta, reference_options(), reference_options());
    const auto& M     = func.get_M();
    const auto& A     = func.get_A();
    const auto& M_inv = func.get_M_inv();
    const auto& A_inv = func.get_A_inv();
    const unsigned n  = func.n_dofs();

    const auto check = [&](const std::string& name, const double eps, const double error) {
        report.check(error < config.factor * eps, fmt::format("{}, eps = {:.0e}", name, eps),
                     "relative error " + sci(error));
    };

    // ---- Energy, at a point with a small eigenvalue residual
    Vector<double> x(n);
    x = 1.0;
    builder.distribute(x);
    ellipsoid::retract_by_norm(M, x);
    {
        const UnitMassSphere<typename Functional::Operator> manifold(M);
        EnergyOracle<System> oracle(func);
        GradientDescent solver(oracle, oracle.get_residual(), manifold, config.descent);
        solver.cycle(x);
        const double residual = oracle.get_residual().residual(x);
        report.check(residual <= config.descent.tol_residual, "gradient descent reaches --tol-residual",
                     "eigenvalue residual " + sci(residual));
    }
    func.update(x);

    Vector<double> g(n), g_eps(n);
    for (const double eps : {1e-2, 1e-4}) {
        kernels::grad_mass(M_inv, A, M, x, g);
        kernels::grad_mass(RelativeInverse{M_inv, eps}, A, M, x, g_eps);
        check("grad_mass", eps, relative_error(M, g_eps, g));

        kernels::grad_energy_adaptive(A_inv, A, M, x, g);
        kernels::grad_energy_adaptive(RelativeInverse{A_inv, eps}, A, M, x, g_eps);
        check("grad_energy_adaptive", eps, relative_error(A, g_eps, g));

        // For comparison: the same gradient from a solve with M x
        Vector<double> Mx(n), s(n);
        M.vmult(Mx, x);
        RelativeInverse{A_inv, eps}.vmult(s, Mx);
        g_eps = x;
        g_eps.add(-(x * Mx) / (Mx * s), s);
        const double error_Mx = relative_error(A, g_eps, g);
        report.check(error_Mx >= config.factor * eps,
                     fmt::format("x - A^-1 M x / (x^T M A^-1 M x) fails the bound, eps = {:.0e}", eps),
                     "relative error " + sci(error_Mx));
    }

    // ---- Coarse models, at their base point: the residual of the model is delta times that of the energy
    Engine engine(config.gpe.seed);
    NormalDistribution normal(engine);
    Vector<double> phi(n);
    normal.fill(phi);
    builder.distribute(phi);
    ellipsoid::retract_by_norm(M, phi);
    func.update(phi);

    Vector<double> Gw = kernels::eigen_residual(A, M, phi);
    Gw *= 1.0 - config.delta;

    for (const double eps : {1e-2, 1e-4}) {
        kernels::coarse_mass_grad(M, M_inv, A, phi, phi, Gw, g);
        kernels::coarse_mass_grad(M, RelativeInverse{M_inv, eps}, A, phi, phi, Gw, g_eps);
        check("coarse_mass_grad", eps, relative_error(M, g_eps, g));

        kernels::coarse_mass_grad_energy_adaptive(M, A_inv, A, phi, phi, Gw, g);
        kernels::coarse_mass_grad_energy_adaptive(M, RelativeInverse{A_inv, eps}, A, phi, phi, Gw, g_eps);
        check("coarse_mass_grad_energy_adaptive", eps, relative_error(A, g_eps, g));

        kernels::coarse_frobenius_grad_energy_adaptive(M, A_inv, A, phi, phi, Gw, g);
        kernels::coarse_frobenius_grad_energy_adaptive(M, RelativeInverse{A_inv, eps}, A, phi, phi, Gw, g_eps);
        check("coarse_frobenius_grad_energy_adaptive", eps, relative_error(A, g_eps, g));
    }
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
            check_kernels<T0::value>(report, *config);
        });
    });
}
