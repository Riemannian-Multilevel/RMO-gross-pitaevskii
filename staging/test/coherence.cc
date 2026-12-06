/**
 * @file
 * @brief First-order coherence of the coarse models, on two levels.
 *
 * After CoarseOracleBase::update_model() at a fine point \f$ x \f$, the coarse model \f$ q \f$ satisfies at the
 * restricted point \f$ y \f$
 * \f[ \mathrm{D}q(y)[v] = \langle \mathcal{R} \grad f_h(x), v \rangle_G \quad \text{for all tangent } v \text{ at } y, \f]
 * with the restricted gradient \f$ \mathcal{R} \grad f_h(x) \f$ (CoarseState::x_grad_restr) and the metric \f$ G \f$
 * of the model. For the M-metric and the F-metric model and several transports, at random points \f$ x \f$:
 *
 * - the Euclidean derivative of the coarse oracle (OracleBase::differential()) is checked with random tangent
 *   vectors \f$ v \f$;
 * - its Riemannian gradient in the metric of the model must be the restricted gradient;
 * - its Riemannian gradient in the energy-adaptive metric must satisfy
 *   \f$ \langle \grad_A q(y), v \rangle_A = \langle \mathcal{R} \grad f_h(x), v \rangle_G \f$.
 *
 * All checks run with the inner tolerance 1e-12 and with 1e-2 (relative to the right-hand side, for the solves with
 * M and with A). The first holds to round-off for every tolerance, since the correction needs no solve for
 * \f$ \grad f_H(y) \f$; the gradients have errors of the size of the tolerance.
 */
#include "check.h"

#include <rmo/fe/interpolate.h>
#include <rmo/gpe/manifold.h>
#include <rmo/gpe/metric.h>
#include <rmo/gpe/model.h>
#include <rmo/gpe/oracle_coarse.h>
#include <rmo/gpe/transport.h>
#include <rmo/option.h>
#include <rmo/util/random.h>
#include <rmo/util/util.h>

#include <fmt/format.h>

#include <algorithm>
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
    GPE_Options gpe{};
    unsigned    level    = 0;  ///< mesh levels of the fine problem; the coarse problem has one less
    unsigned    n_trials = 0;  ///< random fine points per model and transport
};

//! Configuration from the command line, or nothing for --help.
std::optional<Config> parse_options(int argc, char* argv[])
{
    po::options_description all("First-order coherence of the coarse models");
    all.add(gpe_cli_options());
    all.add_options()
        ("help", "print this message")
        ("level", po::value<unsigned>()->default_value(6), "mesh levels of the fine problem")
        ("trials", po::value<unsigned>()->default_value(5), "random fine points per model and transport");

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, all), vm);
    po::notify(vm);
    if (vm.count("help")) {
        std::cout << all << std::endl;
        return std::nullopt;
    }

    Config config;
    apply_gpe_options(vm, config.gpe);
    config.level    = vm["level"].as<unsigned>();
    config.n_trials = vm["trials"].as<unsigned>();
    return config;
}

//! Not on the command line: the checks compare with the tolerance @p tol of the inner solves.
SolverOptions solver_options(const double tol)
{
    SolverOptions options{};
    options.solver    = SolverMethod::CG;
    options.max_inner = 2000;
    options.precond   = Precondition::NONE;
    options.tol_inner = tol;
    return options;
}

/**
 * @brief Coherence of the coarse model of the tilt oracles @p Tilt (metric \f$ G \f$) with the transport
 * @p vector_transport: @p Coarse has the gradient in the metric \f$ G \f$, @p CoarseA in the energy-adaptive metric.
 * @p tol is the inner tolerance of the functionals.
 */
template <int dim, template <typename> class Tilt, template <typename> class Coarse, template <typename> class CoarseA>
void check_coherence(CheckReport& report, const std::string& name, const Config& config, const double tol,
                     ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_f,
                     ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_c,
                     GrossPitaevskiiFunctional<GrossPitaevskiiSystem<dim>>& func_f,
                     GrossPitaevskiiFunctional<GrossPitaevskiiSystem<dim>>& func_c,
                     const ManifoldBase& manifold_c, const ManifoldTransferBase& point_transfer,
                     const VectorTransportBase& vector_transport)
{
    using System = GrossPitaevskiiSystem<dim>;
    Tilt<System> T_fine(func_f), T_coarse(func_c);
    CoarseOracleBase model(T_fine, T_coarse, manifold_c, point_transfer, vector_transport);
    Coarse<System>  q(model);
    CoarseA<System> q_A(model);

    // Own engine per check: its trials do not depend on the draws of other checks
    Engine engine(config.gpe.seed);
    NormalDistribution normal(engine);
    const unsigned n_f = func_f.n_dofs();
    const unsigned n_c = func_c.n_dofs();
    double max_differential = 0.0, max_grad = 0.0, max_grad_A = 0.0;

    for (unsigned trial = 0; trial < config.n_trials; trial++) {
        // Random fine point on the sphere, with the constraints
        Vector<double> x(n_f);
        normal.fill(x);
        builder_f.distribute(x);
        ellipsoid::retract_by_norm(func_f.get_M(), x);

        T_fine.update(x);
        model.update_model(x);  // updates the coarse functional to y

        const CoarseState& state = model.get_state();
        const MetricBase&  G     = model.metric();

        // Random tangent vector at y, with the constraints
        Vector<double> v_ambient(n_c), v(n_c);
        normal.fill(v_ambient);
        builder_c.distribute(v_ambient);
        metric::mass::project_onto_tangent_space(state.y, func_c.get_M(), v_ambient, v);

        const double expected = G.inner(state.x_grad_restr, v);

        Vector<double> d(n_c);
        q.differential(state.y, d);
        const double scale = d.l2_norm() * v.l2_norm();
        max_differential = std::max(max_differential, std::abs(d * v - expected) / scale);

        Vector<double> g(n_c);
        q.gradient(state.y, g);
        g -= state.x_grad_restr;
        max_grad = std::max(max_grad, G.norm(g) / G.norm(state.x_grad_restr));

        Vector<double> g_A(n_c);
        q_A.gradient(state.y, g_A);
        max_grad_A = std::max(max_grad_A, std::abs(q_A.metric().inner(g_A, v) - expected) / scale);
    }

    // The differential involves no solve; the gradients have errors of the size of the inner tolerance
    const double grad_tol = std::max(1e-8, 10 * tol);
    report.check(max_differential < 1e-12, name + ": Dq(y)[v] = <R grad f(x), v>_G",
                 "max |d^T v - <R grad, v>| / (|d| |v|) " + sci(max_differential));
    report.check(max_grad < grad_tol, name + ": grad q(y) = R grad f(x)",
                 "max |grad q(y) - R grad| / |R grad| " + sci(max_grad));
    report.check(max_grad_A < grad_tol, name + ": <grad_A q(y), v>_A = <R grad f(x), v>_G",
                 "max difference / (|d| |v|) " + sci(max_grad_A));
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
            using System     = GrossPitaevskiiSystem<dim>;
            using Functional = GrossPitaevskiiFunctional<System>;
            using Operator   = typename Functional::Operator;
            using InverseM   = typename Functional::InverseM;

            ModelBuilder<System> builder_c(potential::Square<dim>(), config->gpe, config->level - 1);
            ModelBuilder<System> builder_f(potential::Square<dim>(), config->gpe, config->level);

            // Inner tolerance 1e-12, then 1e-2, for the solves with M and with A
            for (const double tol : {1e-12, 1e-2}) {
                const std::string prefix = fmt::format("tol {:.0e}, ", tol);
                Functional func_c(builder_c.get_system(), config->gpe.beta, solver_options(tol), solver_options(tol));
                Functional func_f(builder_f.get_system(), config->gpe.beta, solver_options(tol), solver_options(tol));

                const Operator& M_c = func_c.get_M();
                const Operator& M_f = func_f.get_M();
                const InverseM& M_inv_c = func_c.get_M_inv();
                const UnitMassSphere<Operator> manifold_c(M_c);

                const fe::LinearTransferMG<dim> transfer(
                    builder_c.get_package().get_dofs(), builder_f.get_package().get_dofs(),
                    builder_c.get_package().get_constraints(), builder_f.get_package().get_constraints());
                const ManifoldTransfer<Operator> point_transfer(transfer, M_c, M_f);

                const MassProjectionTransport<Operator> mass_projection(transfer, M_c, M_f);
                const DifferentialTransport<Operator> differential(point_transfer, M_c, M_f);
                const AdjointRestrictionTransport<Operator, InverseM> adjoint_restriction(transfer, M_c, M_f, M_inv_c);
                const AdjointDifferentialTransport<Operator, InverseM> adjoint_differential(
                    transfer, point_transfer, M_c, M_f, M_inv_c);
                const FrobeniusProjectionTransport<Operator> frobenius_projection(transfer, M_c, M_f);
                const FrobeniusAdjointDifferentialTransport<Operator> frobenius_adjoint_differential(
                    transfer, point_transfer, M_c, M_f);

                const auto mass = [&](const std::string& name, const VectorTransportBase& vector_transport) {
                    check_coherence<dim, MassOracle, MassCoarseOracle, MassCoarseOracleEnergyAdaptive>(
                        report, prefix + "mass, " + name, *config, tol, builder_f, builder_c, func_f, func_c, manifold_c, point_transfer,
                        vector_transport);
                };
                const auto frobenius = [&](const std::string& name, const VectorTransportBase& vector_transport) {
                    check_coherence<dim, FrobeniusOracle, FrobeniusCoarseOracle, FrobeniusCoarseOracleEnergyAdaptive>(
                        report, prefix + "frobenius, " + name, *config, tol, builder_f, builder_c, func_f, func_c, manifold_c,
                        point_transfer, vector_transport);
                };

                mass("mass", mass_projection);
                mass("differential", differential);
                mass("adjoint_restriction", adjoint_restriction);
                mass("adjoint_differential", adjoint_differential);
                frobenius("frobenius", frobenius_projection);
                frobenius("adjoint_differential_frobenius", frobenius_adjoint_differential);
            }
        });
    });
}
