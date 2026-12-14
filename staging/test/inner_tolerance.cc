/**
 * @file
 * @brief The gradient kernels with an inner solve have an error of the size of the solve tolerance, relative to the
 * gradient.
 *
 * Each kernel computes a Riemannian gradient \f$ g \f$ from one solve whose right-hand side is an eigenvalue residual
 * \f$ r \f$, which vanishes at the critical points. With solves of the relative tolerance \f$ \varepsilon \f$
 * (PreconditionInverse with `SolverOptions::tol_inner`, as in the oracles) it gives \f$ g_\varepsilon \f$, with
 * \f$ 10^{-13} \f$ the reference \f$ g \f$. The check is
 * \f[ \| g_\varepsilon - g \| \le C \varepsilon \| g \| \f]
 * in the norm of the metric of the gradient: the M-norm for grad_mass() and coarse_grad_mass(), the A-norm for
 * grad_energy_adaptive() and coarse_grad_energy_adaptive().
 *
 * C (`--factor`, default 10) is at most the square root of the condition number of M for the M-kernels, about 3 for
 * Q1 in 2D on every mesh, and of A (up to the factors of the projection) for the energy-adaptive kernels, which grows
 * like \f$ 1/h \f$. Measured for the energy-adaptive kernels in 2D: 2.36 at `--level 9`, 5.14 at level 11. Raise
 * `--factor` on finer meshes.
 *
 * Points of evaluation:
 * - energy kernels: the result \f$ x \f$ of a gradient descent from `--initial`, checked to reach `--tol-residual`;
 * - coarse kernels: \f$ \zeta = \phi \f$ for a random \f$ \phi \f$, with a correction \f$ G w \f$ for which the
 *   residual of the coarse model is about \f$ \delta \|r\|_2 \f$ (`--delta`, checked) and not parallel to
 *   \f$ r \f$.
 *
 * The coarse kernels are also checked from below, \f$ \| g_\varepsilon - g \| \ge \varepsilon \| g \| / 1000 \f$,
 * which fails a kernel whose solve ignores its tolerance. The energy kernels are not: at the result of the descent,
 * \f$ r \f$ is smooth and CG with M stops far below its tolerance. On coarse meshes CG can return the exact
 * solution, so `--level` must be at least 4 (1D: 6).
 *
 * Comparison: the energy-adaptive gradient in the form \f$ x - A^{-1} M x / (x^\top M A^{-1} M x) \f$ solves with
 * \f$ M x \f$, which does not vanish at the critical points. Its error relative to \f$ g \f$ is about
 * \f$ \varepsilon \|\lambda M x\|_2 / \|r\|_2 \f$ for the Rayleigh quotient \f$ \lambda \f$, and the test checks
 * that it is at least \f$ T \varepsilon \f$ (\f$ T = 100 \f$, `comparison_factor`), so that the bound tells the two
 * forms apart. This applies where \f$ \|r\|_2 \le \|\lambda M x\|_2 / (1000 T) \f$ and the solve with \f$ M x \f$
 * stopped at a relative residual of at least \f$ \varepsilon / 100 \f$.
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
#include <stdexcept>
#include <string>
#include <variant>

using namespace rmo;
using namespace rmo::gpe;
using namespace rmo::test;

namespace
{

//! T: the comparison checks that the form with a solve with M x has a relative error of at least T eps
constexpr double comparison_factor = 100.0;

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
        ("level", po::value<unsigned>()->default_value(6), "mesh levels, at least 4 (--dimension 1: 6)")
        ("delta", po::value<double>()->default_value(1e-8),
            "residual of the coarse model at its base point, relative to that of the energy, at least 1e-12")
        ("factor", po::value<double>()->default_value(10.0),
            "bound C on the relative error of a gradient, in multiples of the tolerance of the solve, in [10, 100)");

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, all), vm);
    po::notify(vm);
    if (vm.count("help")) {
        std::cout << all << std::endl;
        return std::nullopt;
    }
    // The test sets the tolerances of its solves itself and has no coarse levels
    reject_given(vm, {"tol-inner-a", "max-coarse-iter", "tol-coarse-residual", "coarse-step-size",
                      "coarse-line-search"});

    Config config;
    apply_gpe_options(vm, config.gpe);
    apply_descent_options(vm, config.descent);
    config.level  = vm["level"].as<unsigned>();
    config.delta  = vm["delta"].as<double>();
    config.factor = vm["factor"].as<double>();

    if (config.level < (config.gpe.dimension == 1 ? 6u : 4u)) {
        throw std::invalid_argument("--level must be at least 4 (--dimension 1: 6): on coarser meshes CG can solve "
                                    "exactly, which fails the lower bound");
    }
    if (!(config.delta >= 1e-12)) {
        throw std::invalid_argument("--delta must be at least 1e-12: below, rounding dominates");
    }
    if (!(config.factor >= 10 && config.factor < comparison_factor)) {
        throw std::invalid_argument("--factor must lie in [10, 100): the comparison checks for errors of at least "
                                    "100 eps");
    }
    return config;
}

//! CG without preconditioner, with the relative tolerance @p tol.
SolverOptions cg_options(const double tol)
{
    SolverOptions options{};
    options.solver    = SolverMethod::CG;
    options.max_inner = 5000;
    options.precond   = Precondition::NONE;
    options.tol_inner = tol;
    return options;
}

//! \f$ \| g_\varepsilon - g \| / \| g \| \f$ in the norm \f$ \sqrt{v^\top B v} \f$ of @p B (M or A)
template <typename Operator>
double relative_error(const Operator& B, const Vector<double>& g_eps, const Vector<double>& g)
{
    const auto norm = [&](const Vector<double>& v) {
        Vector<double> Bv(v.size());
        B.vmult(Bv, v);
        return std::sqrt(v * Bv);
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
    using Inverse    = typename Functional::InverseA;

    auto builder = std::visit([&](auto&& V) { return ModelBuilder<System>(V, config.gpe, config.level); },
                              potential::get_potential<dim>(config.gpe.potential, config.gpe.potential_expr));
    Functional func(builder.get_system(), config.gpe.beta, cg_options(1e-13), cg_options(1e-13));
    const auto& M     = func.get_M();
    const auto& A     = func.get_A();
    const auto& M_inv = func.get_M_inv();
    const auto& A_inv = func.get_A_inv();
    const unsigned n  = func.n_dofs();

    // The relative error lies in [lower, C eps]; lower = 0 checks only the upper bound
    const auto check = [&](const std::string& name, const double eps, const double error, const double lower) {
        report.check(error >= lower && error <= config.factor * eps, fmt::format("{}, eps = {:.0e}", name, eps),
                     fmt::format("relative error {} in [{}, C eps = {}]", sci(error), sci(lower),
                                 sci(config.factor * eps)));
    };

    // ---- Energy, at the result of a gradient descent
    Vector<double> x = builder.initial_value();
    builder.distribute(x);
    ellipsoid::retract_by_norm(M, x);
    {
        const UnitMassSphere<typename Functional::Operator> manifold(M);
        EnergyOracle<System> oracle(func);
        GradientDescent solver(oracle, oracle.get_residual(), manifold, config.descent);
        solver.keep_history(false);
        solver.cycle(x);
    }
    func.update(x);

    const Vector<double> r = kernels::eigen_residual(A, M, x);
    Vector<double> Mr(n), Mx(n), Ax(n);
    M.vmult(Mr, r);
    report.check(std::sqrt(r * Mr) <= config.descent.tol_residual, "gradient descent reaches --tol-residual",
                 "sqrt(r^T M r) = " + sci(std::sqrt(r * Mr)));

    // r = A x - lambda M x relative to lambda M x, for the Rayleigh quotient lambda
    M.vmult(Mx, x);
    A.vmult(Ax, x);
    const double lambda         = (x * Ax) / (x * Mx);
    const double residual_ratio = r.l2_norm() / (lambda * Mx.l2_norm());

    Vector<double> g(n), g_eps(n), s(n), As(n);
    for (const double eps : {1e-2, 1e-4}) {
        const Inverse M_inv_eps(M, cg_options(eps));
        const Inverse A_inv_eps(A, cg_options(eps));

        kernels::grad_mass(M_inv, A, M, x, g);
        kernels::grad_mass(M_inv_eps, A, M, x, g_eps);
        check("grad_mass", eps, relative_error(M, g_eps, g), 0.0);

        kernels::grad_energy_adaptive(A_inv, A, M, x, g);
        kernels::grad_energy_adaptive(A_inv_eps, A, M, x, g_eps);
        check("grad_energy_adaptive", eps, relative_error(A, g_eps, g), 0.0);

        // The comparison: the same gradient from a solve with M x
        A_inv_eps.vmult(s, Mx);
        A.vmult(As, s);
        As -= Mx;
        const double solve_residual = As.l2_norm() / Mx.l2_norm();
        g_eps = x;
        g_eps.add(-(x * Mx) / (Mx * s), s);
        const double error_Mx = relative_error(A, g_eps, g);

        // Applicable where r is small against lambda M x and the solve with M x stopped near eps (file comment)
        const std::string name = fmt::format("x - A^-1 M x / (x^T M A^-1 M x): relative error >= T eps, eps = {:.0e}",
                                             eps);
        const std::string detail = fmt::format("relative error {}, |r|_2 / |lambda M x|_2 = {}, relative residual "
                                               "of the solve {}", sci(error_Mx), sci(residual_ratio),
                                               sci(solve_residual));
        if (residual_ratio <= 1 / (1000 * comparison_factor) && solve_residual >= eps / 100) {
            report.check(error_Mx >= comparison_factor * eps, name, detail);
        }
        else {
            report.info(name, "not applicable: " + detail);
        }
    }

    // ---- Coarse models, at their base point phi
    Engine engine(config.gpe.seed);
    NormalDistribution normal(engine);
    Vector<double> phi(n), z(n);
    normal.fill(phi);
    builder.distribute(phi);
    ellipsoid::retract_by_norm(M, phi);
    func.update(phi);

    // Gw = r - delta |r|_2 z / |z|_2 for the residual r of the energy at phi and a random z with the constraints of
    // phi. The residual of the coarse model at phi is then delta |r|_2 (z - (phi^T z) M phi) / |z|_2, about
    // delta |r|_2. With Gw = (1 - delta) r it would be delta r, and a kernel that solves with r and with (1 - delta) r
    // and subtracts would pass: CG returns (1 - delta) times its result for r.
    normal.fill(z);
    builder.distribute(z);
    const Vector<double> r_phi = kernels::eigen_residual(A, M, phi);
    Vector<double> Gw(r_phi);
    Gw.add(-config.delta * r_phi.l2_norm() / z.l2_norm(), z);

    const Vector<double> r_coarse = kernels::coarse_eigen_residual(A, M, phi, phi, Gw);
    report.check(r_coarse.l2_norm() <= 2 * config.delta * r_phi.l2_norm(),
                 "residual of the coarse model at phi is at most 2 delta |r|_2",
                 "|r_coarse|_2 / (delta |r|_2) = " + sci(r_coarse.l2_norm() / (config.delta * r_phi.l2_norm())));

    for (const double eps : {1e-2, 1e-4}) {
        const Inverse M_inv_eps(M, cg_options(eps));
        const Inverse A_inv_eps(A, cg_options(eps));

        kernels::coarse_grad_mass(M, M_inv, A, phi, phi, Gw, g);
        kernels::coarse_grad_mass(M, M_inv_eps, A, phi, phi, Gw, g_eps);
        check("coarse_grad_mass", eps, relative_error(M, g_eps, g), eps / 1000);

        kernels::coarse_grad_energy_adaptive(M, A_inv, A, phi, phi, Gw, g);
        kernels::coarse_grad_energy_adaptive(M, A_inv_eps, A, phi, phi, Gw, g_eps);
        check("coarse_grad_energy_adaptive", eps, relative_error(A, g_eps, g), eps / 1000);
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
