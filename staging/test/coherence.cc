/**
 * @file
 * @brief First-order coherence of the coarse models, on two levels.
 *
 * After CoarseOracleBase::update_model() at a fine point \f$ x \f$, the coarse model \f$ q \f$ satisfies at the
 * restricted point \f$ y \f$
 * \f[ \mathrm{D}q(y)[v] = \langle \mathcal{R} \grad f_h(x), v \rangle_G \quad \text{for all tangent } v \text{ at } y, \f]
 * with the restricted gradient \f$ \mathcal{R} \grad f_h(x) \f$ (CoarseState::x_grad_restr) and the metric \f$ G \f$
 * of the model. For the M-metric and the F-metric model and several transports, at random points \f$ x \f$, the
 * checks at \f$ y \f$ are:
 *
 * - the Euclidean derivative \f$ d \f$ of the coarse oracle (OracleBase::differential()) satisfies the identity;
 * - the Riemannian gradient in \f$ G \f$ is the restricted gradient, and the one in the energy-adaptive metric
 *   satisfies \f$ \langle \grad_A q(y), v \rangle_A = \langle \mathcal{R} \grad f_h(x), v \rangle_G \f$;
 * - \f$ q(y) = f_H(y) \f$, since the inverse retraction at \f$ y \f$ is 0.
 *
 * At \f$ y \f$ the point of evaluation and the base point of the model coincide, so an oracle that confuses them
 * passes these. The checks at the trial point \f$ z = R_y(u) \f$, for a random tangent \f$ u \f$ at \f$ y \f$ with
 * \f$ \|u\|_M = 1 \f$, are:
 *
 * - both Riemannian gradients represent \f$ d \f$ on the tangent space at \f$ z \f$, and are tangent;
 * - \f$ d \f$ matches a central difference of \f$ q \f$: the identities hold for any matrix \f$ A \f$, so they cannot
 *   see an oracle that keeps \f$ A(y) \f$ at \f$ z \f$;
 * - \f$ q(z) = f_H(z) - (G w)^\top u \f$, since \f$ R_y^{-1}(z) = u \f$.
 *
 * An identity \f$ e^\top v = e_\mathrm{ref}^\top v \f$ for all tangent \f$ v \f$ is checked as tangent_error(): one
 * random \f$ v \f$ would see only a fraction of about \f$ 1 / \sqrt{n} \f$ of the error.
 *
 * The checks run with the inner tolerances 1e-12 and 1e-2 (relative, for the solves with M and with A). The derivative
 * and the value at \f$ y \f$ involve no solve and hold to round-off; the gradients have errors of the size of the
 * tolerance.
 */
#include "check.h"
#include "finite_difference.h"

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

    if (config.level < 2) {
        throw std::invalid_argument("--level must be at least 2: the coarse problem has one level less");
    }
    if (config.n_trials == 0) {
        throw std::invalid_argument("--trials must be at least 1");
    }
    // The test uses the square potential, random points and its own inner tolerances
    reject_given(vm, {"potential", "potential-expr", "initial", "initial-arg", "tol-inner-a"});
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

//! Random point on the sphere \f$ z^\top M z = 1 \f$ of @p M, with the constraints of @p builder.
template <int dim, typename MatrixType>
Vector<double> random_point(ModelBuilder<GrossPitaevskiiSystem<dim>>& builder, const MatrixType& M,
                            DistributionBase<double>& dist)
{
    Vector<double> z(M.m());
    dist.fill(z);
    builder.distribute(z);
    ellipsoid::retract_by_norm(M, z);
    return z;
}

//! Random tangent vector at @p z on the sphere of @p M, with the constraints of @p builder.
template <int dim, typename MatrixType>
Vector<double> random_tangent(ModelBuilder<GrossPitaevskiiSystem<dim>>& builder, const MatrixType& M,
                              const Vector<double>& z, DistributionBase<double>& dist)
{
    Vector<double> v_ambient(z.size()), v(z.size());
    dist.fill(v_ambient);
    builder.distribute(v_ambient);
    metric::mass::project_onto_tangent_space(z, M, v_ambient, v);
    return v;
}

/**
 * @brief \f$ \|P (e - e_\mathrm{ref})\| / \|P e_\mathrm{ref}\| \f$ for the Euclidean orthogonal projection \f$ P \f$
 * onto the tangent space at @p z (metric::frobenius::project_onto_tangent_space()). \f$ \|P (e - e_\mathrm{ref})\| \f$
 * is the largest \f$ |(e - e_\mathrm{ref})^\top v| \f$ over tangent \f$ v \f$ with \f$ \|v\| = 1 \f$.
 */
template <typename MatrixType>
double tangent_error(const Vector<double>& z, const MatrixType& M, Vector<double> e, const Vector<double>& e_ref)
{
    Vector<double> P_e(z.size()), P_ref(z.size());
    e -= e_ref;
    metric::frobenius::project_onto_tangent_space(z, M, e, P_e);
    metric::frobenius::project_onto_tangent_space(z, M, e_ref, P_ref);
    return P_e.l2_norm() / P_ref.l2_norm();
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
    const unsigned n_c = func_c.n_dofs();
    const auto&    M_c = func_c.get_M();
    double max_differential = 0.0, max_grad = 0.0, max_grad_A = 0.0, max_value = 0.0;
    double max_grad_z = 0.0, max_grad_A_z = 0.0, max_normal_z = 0.0, max_value_z = 0.0, max_fd_z = 0.0;

    for (unsigned trial = 0; trial < config.n_trials; trial++) {
        const Vector<double> x = random_point<dim>(builder_f, func_f.get_M(), normal);

        T_fine.update(x);
        model.update_model(x);  // updates the coarse functional to y, then computes the correction Gw there

        const CoarseState& state = model.get_state();
        const MetricBase&  G     = model.metric();

        // The previous trial left the coarse functional at its point z. If update_model() did not update it to y,
        // Gw was computed at z, and after this update the checks at y see the difference.
        q.update(state.y);

        Vector<double> GRg(n_c);
        G.apply(GRg, state.x_grad_restr);

        Vector<double> d(n_c);
        q.differential(state.y, d);
        max_differential = max_or_nan(max_differential, tangent_error(state.y, M_c, d, GRg));

        Vector<double> g(n_c);
        q.gradient(state.y, g);
        g -= state.x_grad_restr;
        max_grad = max_or_nan(max_grad, G.norm(g) / G.norm(state.x_grad_restr));

        Vector<double> g_A(n_c), A_g_A(n_c);
        q_A.gradient(state.y, g_A);
        q_A.metric().apply(A_g_A, g_A);
        max_grad_A = max_or_nan(max_grad_A, tangent_error(state.y, M_c, A_g_A, GRg));

        // q(y) - f_H(y) = -Gw^T R_y^{-1}(y), with R_y^{-1}(y) = 0 up to round-off in y^T M y
        const double value_diff = q.value(state.y) - model.coarse().value(state.y);
        max_value = max_or_nan(max_value, std::abs(value_diff) / (state.Gw.l2_norm() * state.y.l2_norm()));

        // Trial point z = R_y(u), u tangent at y with ||u||_M = 1
        Vector<double> u = random_tangent<dim>(builder_c, M_c, state.y, normal), Mu(n_c);
        M_c.vmult(Mu, u);
        u /= std::sqrt(u * Mu);

        Vector<double> z(state.y);
        ellipsoid::retract_by_norm(M_c, u, z);
        q.update(z);  // A(z) for q and q_A (both evaluate the coarse tilt oracle); the model keeps y and Gw

        const double f_H_z = model.coarse().value(z), Gw_u = state.Gw * u;
        const double value_z_diff = q.value(z) - (f_H_z - Gw_u);
        max_value_z = max_or_nan(max_value_z, std::abs(value_z_diff) / (std::abs(f_H_z) + std::abs(Gw_u)));

        Vector<double> d_z(n_c);
        q.differential(z, d_z);
        const auto check_gradient_at_z = [&](const OracleBase& oracle, double& max_error) {
            Vector<double> g_z(n_c), Gg_z(n_c), Mg_z(n_c);
            oracle.gradient(z, g_z);
            oracle.metric().apply(Gg_z, g_z);
            M_c.vmult(Mg_z, g_z);
            max_error    = max_or_nan(max_error, tangent_error(z, M_c, Gg_z, d_z));
            max_normal_z = max_or_nan(max_normal_z, std::abs(z * Mg_z) / std::sqrt(g_z * Mg_z));
        };
        check_gradient_at_z(q, max_grad_z);
        check_gradient_at_z(q_A, max_grad_A_z);

        // Central difference along a random w with |w| = |z|; q.value() uses the quartic term of the last update
        Vector<double> w(n_c);
        normal.fill(w);
        builder_c.distribute(w);
        w *= z.l2_norm() / w.l2_norm();
        const double fd = central_difference([&](const Vector<double>& p) { q.update(p); return q.value(p); }, z, w,
                                             1e-4);
        max_fd_z = max_or_nan(max_fd_z, std::abs(fd - d_z * w) / (d_z.l2_norm() * w.l2_norm()));
    }

    // The differential and the value involve no solve; the gradients have errors of the size of the inner tolerance
    const double grad_tol = std::max(1e-10, 10 * tol);
    report.check(max_differential < 1e-12, name + ": Dq(y)[v] = <R grad f(x), v>_G for tangent v",
                 "max |P (d - G R grad)| / |P G R grad| " + sci(max_differential));
    report.check(max_value < 1e-12, name + ": q(y) = f_H(y)",
                 "max |q(y) - f_H(y)| / (|Gw| |y|) " + sci(max_value));
    report.check(max_grad < grad_tol, name + ": grad q(y) = R grad f(x)",
                 "max |grad q(y) - R grad| / |R grad| " + sci(max_grad));
    report.check(max_grad_A < grad_tol, name + ": <grad_A q(y), v>_A = <R grad f(x), v>_G for tangent v",
                 "max |P (A grad_A q(y) - G R grad)| / |P G R grad| " + sci(max_grad_A));
    report.check(max_grad_z < grad_tol, name + ": <grad q(z), v>_G = Dq(z)[v] for tangent v",
                 "max |P (G grad q(z) - d)| / |P d| " + sci(max_grad_z));
    report.check(max_grad_A_z < grad_tol, name + ": <grad_A q(z), v>_A = Dq(z)[v] for tangent v",
                 "max |P (A grad_A q(z) - d)| / |P d| " + sci(max_grad_A_z));
    // coarse_grad_mass() is M^-1 r without a projection: tangent up to the solve error
    report.check(max_normal_z < grad_tol, name + ": grad q(z) and grad_A q(z) in T_z S_H",
                 "max |z^T M g| / |g|_M " + sci(max_normal_z));
    report.check(max_fd_z < 1e-6, name + ": Dq(z)[w] = central difference of q",
                 "max |fd - d^T w| / (|d| |w|) " + sci(max_fd_z));
    report.check(max_value_z < 1e-12, name + ": q(z) = f_H(z) - Gw^T u",
                 "max |q(z) - f_H(z) + Gw^T u| / (|f_H(z)| + |Gw^T u|) " + sci(max_value_z));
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

            // The tangent space at a coarse point has one dimension less than the free degrees of freedom
            const unsigned n_free_c = builder_c.n_dofs() - builder_c.get_package().get_constraints().n_constraints();
            if (n_free_c < 2) {
                throw std::invalid_argument(fmt::format("the coarse problem (--level {}) has {} free degree(s) of "
                                                        "freedom: no tangent vectors", config->level - 1, n_free_c));
            }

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

                const ProjectionTransport<MetricKind::MASS, Operator> mass_projection(transfer, M_c, M_f);
                const DifferentialTransport<MetricKind::MASS, Operator> differential(point_transfer, M_c, M_f);
                const AdjointRestrictionTransport<Operator, InverseM> adjoint_restriction(transfer, M_c, M_f, M_inv_c);
                const AdjointDifferentialTransport<Operator, InverseM> adjoint_differential(
                    transfer, point_transfer, M_c, M_f, M_inv_c);
                const FrobeniusProjectionTransport<Operator> frobenius_projection(transfer, M_c, M_f);
                const FrobeniusAdjointDifferentialTransport<Operator> frobenius_adjoint_differential(
                    transfer, point_transfer, M_c, M_f);

                const auto mass = [&](const std::string& name, const VectorTransportBase& vector_transport) {
                    check_coherence<dim, MassOracle, CoarseMassOracle, CoarseEnergyOracle>(
                        report, prefix + "mass, " + name, *config, tol, builder_f, builder_c, func_f, func_c,
                        manifold_c, point_transfer, vector_transport);
                };
                const auto frobenius = [&](const std::string& name, const VectorTransportBase& vector_transport) {
                    check_coherence<dim, FrobeniusOracle, CoarseFrobeniusOracle, CoarseEnergyOracle>(
                        report, prefix + "frobenius, " + name, *config, tol, builder_f, builder_c, func_f, func_c,
                        manifold_c, point_transfer, vector_transport);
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
