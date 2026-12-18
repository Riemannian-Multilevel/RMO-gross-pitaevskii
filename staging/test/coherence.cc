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
 *
 * The checks above see the transport only through \f$ \mathcal{R} \grad f_h(x) \f$. For each transport, at random
 * points \f$ x \f$, \f$ y \f$, with tangent \f$ v \f$ at \f$ y \f$ and \f$ u \f$ at \f$ x \f$ (check_transport()):
 *
 * - \f$ \mathcal{P} v \f$ is tangent at \f$ x \f$ and \f$ \mathcal{R} u \f$ is tangent at \f$ y \f$;
 * - for ProjectionTransport and DifferentialTransport, \f$ \mathcal{R} \mathcal{P} v = v \f$ at \f$ x = p(y) \f$, and
 *   the projections are those of the metric \f$ K \f$ (check_projection_metric()).
 *
 * For MassAdjointTransport and FrobeniusAdjointTransport, whose restriction is the adjoint of the prolongation in the
 * metric \f$ G \f$:
 *
 * - metric independence (inner tolerance 1e-12): the M-metric and the F-metric model with the same prolongation
 *   have the same correction on the tangent space at \f$ y \f$, \f$ (G w)_M^\top v = (G w)_F^\top v \f$, so the
 *   models coincide;
 * - adjointness, \f$ \langle \mathcal{R} u, v \rangle_G = \langle u, \mathcal{P} v \rangle_G \f$ for random tangent
 *   \f$ u \f$ at \f$ x \f$ and \f$ v \f$ at \f$ y \f$, for both transports, both metrics \f$ G \f$ and both
 *   maps \f$ L \f$. With the consistent mass matrices of nested meshes, \f$ (I_H^h)^\top M_h I_H^h = M_H \f$, so
 *   \f$ \mathrm{D}p(y) v = I_H^h v \f$ for unit \f$ y \f$ and tangent \f$ v \f$, and Versions III and V coincide.
 *   Adjointness is therefore checked with the lumped coarse mass matrix, for which the identity fails, at a coarse
 *   point \f$ y \f$ independent of \f$ x \f$, where Versions III and V differ (check_adjointness()).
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

#include <deal.II/lac/diagonal_matrix.h>

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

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

/**
 * @brief The M-metric model with @p transport_M and the F-metric model with @p transport_F, restrictions adjoint
 * to the same prolongation, have the same correction on the tangent space at the restricted point.
 */
template <int dim>
void check_metric_independence(CheckReport& report, const std::string& name, const Config& config,
                               ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_f,
                               ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_c,
                               GrossPitaevskiiFunctional<GrossPitaevskiiSystem<dim>>& func_f,
                               GrossPitaevskiiFunctional<GrossPitaevskiiSystem<dim>>& func_c,
                               const ManifoldBase& manifold_c, const ManifoldTransferBase& point_transfer,
                               const VectorTransportBase& transport_M, const VectorTransportBase& transport_F)
{
    using System = GrossPitaevskiiSystem<dim>;
    MassOracle<System>      T_fine_M(func_f), T_coarse_M(func_c);
    FrobeniusOracle<System> T_fine_F(func_f), T_coarse_F(func_c);
    CoarseOracleBase model_M(T_fine_M, T_coarse_M, manifold_c, point_transfer, transport_M);
    CoarseOracleBase model_F(T_fine_F, T_coarse_F, manifold_c, point_transfer, transport_F);

    Engine engine(config.gpe.seed);
    NormalDistribution normal(engine);
    double max_diff = 0.0;

    for (unsigned trial = 0; trial < config.n_trials; trial++) {
        const Vector<double> x = random_point<dim>(builder_f, func_f.get_M(), normal);
        T_fine_M.update(x);  // the functional shared by all oracles of the level
        model_M.update_model(x);
        model_F.update_model(x);

        const Vector<double>& Gw_M = model_M.get_state().Gw;
        const Vector<double>& Gw_F = model_F.get_state().Gw;
        const Vector<double> v = random_tangent<dim>(builder_c, func_c.get_M(), model_M.get_state().y, normal);

        max_diff = max_or_nan(max_diff, std::abs(Gw_M * v - Gw_F * v) / (Gw_M.l2_norm() * v.l2_norm()));
    }
    report.check(max_diff < 1e-8, name + ": same correction for the M- and the F-metric model",
                 "max |(Gw_M - Gw_F)^T v| / (|Gw_M| |v|) " + sci(max_diff));
}

/**
 * @brief Tangency of \f$ \mathcal{P} v \f$ and \f$ \mathcal{R} u \f$ for @p transport, at random points \f$ x \f$,
 * \f$ y \f$ of the fine and the coarse sphere, with random tangent \f$ v \f$ at \f$ y \f$ and \f$ u \f$ at \f$ x \f$.
 * If @p left_inverse, also \f$ \mathcal{R} \mathcal{P} v = v \f$ at \f$ x = p(y) \f$.
 *
 * The points are independent, as in the coarse model, where \f$ p(r(x)) \neq x \f$: at \f$ x = p(y) \f$,
 * \f$ I_H^h v \f$ is tangent already, and a prolongation without projection would pass.
 *
 * \f$ \mathcal{R} \mathcal{P} v = v \f$ holds on nested meshes, where \f$ I_h^H I_H^h = I \f$:
 * - ProjectionTransport<M>: \f$ \Pi^M_x I_H^h v = I_H^h v - c\, x \f$ with \f$ x = I_H^h y / n \f$ and
 *   \f$ c = x^\top M_h I_H^h v \f$. The injection gives \f$ v - (c / n)\, y \f$, and \f$ \Pi^M_y \f$ removes the
 *   multiple of \f$ y \f$.
 * - ProjectionTransport<F>: \f$ \Pi^F_x \f$ removes a multiple of \f$ M_h x \f$ instead, which the injection does not
 *   map to a multiple of \f$ M_H y \f$. So \f$ \mathcal{R} \mathcal{P} v = v \f$ needs \f$ c = 0 \f$, that is
 *   \f$ (I_H^h)^\top M_h I_H^h = M_H \f$. The mass matrices of FE_SimplexP_Bubbles (simplex meshes, degree > 1) are
 *   under-integrated and violate it by the quadrature error, so it is not checked there (@p left_inverse false).
 * - DifferentialTransport: \f$ r(p(z)) = z / \|z\|_{M_H} \f$ for every coarse \f$ z \f$. Its differential at
 *   \f$ y \f$ is \f$ \mathrm{D}r(x)\, \mathrm{D}p(y)[v] = v - (y^\top M_H v)\, y = v \f$, and
 *   \f$ \mathrm{D}p(y)[v] \f$ is tangent at \f$ p(y) \f$, so both projections leave their argument unchanged.
 * Restricting with \f$ (I_H^h)^\top \f$ instead of the injection breaks all three.
 */
template <int dim, typename MatrixType>
void check_transport(CheckReport& report, const std::string& name, const Config& config,
                     ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_f,
                     ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_c,
                     const MatrixType& M_f, const MatrixType& M_c, const ManifoldTransferBase& point_transfer,
                     const VectorTransportBase& transport, const bool left_inverse)
{
    const OperatorMetric<MatrixType> mass_f(M_f, MetricKind::MASS), mass_c(M_c, MetricKind::MASS);

    Engine engine(config.gpe.seed);
    NormalDistribution normal(engine);
    double max_normal_P = 0.0, max_normal_R = 0.0, max_RP = 0.0;

    for (unsigned trial = 0; trial < config.n_trials; trial++) {
        const Vector<double> x = random_point<dim>(builder_f, M_f, normal);
        const Vector<double> y = random_point<dim>(builder_c, M_c, normal);
        const Vector<double> u = random_tangent<dim>(builder_f, M_f, x, normal);
        const Vector<double> v = random_tangent<dim>(builder_c, M_c, y, normal);

        // x^T M_h x = 1 and y^T M_H y = 1: the normal components relative to the M-norm
        Vector<double> Pv(x.size()), Ru(y.size());
        transport.vector_prolongation(x, y, v, Pv);
        transport.vector_restriction(y, x, u, Ru);
        max_normal_P = max_or_nan(max_normal_P, std::abs(mass_f.inner(x, Pv)) / mass_f.norm(Pv));
        max_normal_R = max_or_nan(max_normal_R, std::abs(mass_c.inner(y, Ru)) / mass_c.norm(Ru));

        Vector<double> x_py(x.size()), Pv_py(x.size()), RPv(y.size());
        point_transfer.prolongation(y, x_py);
        transport.vector_prolongation(x_py, y, v, Pv_py);
        transport.vector_restriction(y, x_py, Pv_py, RPv);
        RPv -= v;
        max_RP = max_or_nan(max_RP, mass_c.norm(RPv) / mass_c.norm(v));
    }
    report.check(max_normal_P < 1e-12, name + ": P v in T_x S_h",
                 "max |x^T M_h P v| / |P v|_M " + sci(max_normal_P));
    report.check(max_normal_R < 1e-12, name + ": R u in T_y S_H",
                 "max |y^T M_H R u| / |R u|_M " + sci(max_normal_R));
    if (left_inverse) {
        report.check(max_RP < 1e-12, name + ": R P v = v at x = p(y)", "max |R P v - v|_M / |v|_M " + sci(max_RP));
    }
}

/**
 * @brief The projections of ProjectionTransport<K> and DifferentialTransport<K> are those of the metric @p K: at
 * random points \f$ x \f$, \f$ y \f$, \f$ \mathcal{P} v \f$ differs from the unprojected @p unprojected_P
 * (\f$ I_H^h v \f$ or \f$ \mathrm{D}p(y)[v] \f$) by a multiple of the K-normal at \f$ x \f$, and \f$ \mathcal{R} u \f$
 * from @p unprojected_R (\f$ I_h^H u \f$ or \f$ \mathrm{D}r(x)[u] \f$) by a multiple of the K-normal at \f$ y \f$.
 * The K-normal at \f$ z \f$ is \f$ z \f$ for \f$ K = M \f$ and \f$ M z \f$ for \f$ K = F \f$. The checks of
 * check_transport() hold for the projection of either metric.
 */
template <int dim, typename MatrixType, typename Prolongation, typename Restriction>
void check_projection_metric(CheckReport& report, const std::string& name, const Config& config, const MetricKind K,
                             ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_f,
                             ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_c,
                             const MatrixType& M_f, const MatrixType& M_c, const VectorTransportBase& transport,
                             const Prolongation& unprojected_P, const Restriction& unprojected_R)
{
    // |d - (n^T d / n^T n) n| / |d| for the K-normal n at z
    const auto off_normal = [K](const MatrixType& M, const Vector<double>& z, Vector<double> d) {
        Vector<double> n(z);
        if (K == MetricKind::FROBENIUS) {
            M.vmult(n, z);
        }
        const double norm_d = d.l2_norm();
        d.add(-(n * d) / (n * n), n);
        return d.l2_norm() / norm_d;
    };

    Engine engine(config.gpe.seed);
    NormalDistribution normal(engine);
    double max_P = 0.0, max_R = 0.0;

    for (unsigned trial = 0; trial < config.n_trials; trial++) {
        const Vector<double> x = random_point<dim>(builder_f, M_f, normal);
        const Vector<double> y = random_point<dim>(builder_c, M_c, normal);
        const Vector<double> u = random_tangent<dim>(builder_f, M_f, x, normal);
        const Vector<double> v = random_tangent<dim>(builder_c, M_c, y, normal);

        Vector<double> Pv(x.size()), Lv(x.size()), Ru(y.size()), Lu(y.size());
        transport.vector_prolongation(x, y, v, Pv);
        unprojected_P(y, v, Lv);
        Pv -= Lv;
        max_P = max_or_nan(max_P, off_normal(M_f, x, Pv));

        transport.vector_restriction(y, x, u, Ru);
        unprojected_R(x, u, Lu);
        Ru -= Lu;
        max_R = max_or_nan(max_R, off_normal(M_c, y, Ru));
    }
    report.check(max_P < 1e-10, name + ": P v minus the unprojected vector is a multiple of the K-normal at x",
                 "max |d - (n^T d / n^T n) n| / |d| " + sci(max_P));
    report.check(max_R < 1e-10, name + ": R u minus the unprojected vector is a multiple of the K-normal at y",
                 "max |d - (n^T d / n^T n) n| / |d| " + sci(max_R));
}

//! Lumped mass matrix: the row sums of @p M on the diagonal, so that \f$ (I_H^h)^\top M_h I_H^h \neq M_H \f$.
//! Uses the sparsity pattern of @p M, which must outlive the result.
SparseMatrix<double> lumped(const SparseMatrix<double>& M)
{
    Vector<double> ones(M.m()), row_sums(M.m());
    ones = 1.0;
    M.vmult(row_sums, ones);

    SparseMatrix<double> L(M.get_sparsity_pattern());
    for (unsigned i = 0; i < M.m(); i++) {
        L.set(i, i, row_sums[i]);
    }
    return L;
}

//! Exact inverse of the diagonal matrix @p D
dealii::DiagonalMatrix<Vector<double>> diagonal_inverse(const SparseMatrix<double>& D)
{
    Vector<double> inv_diagonal(D.m());
    for (unsigned i = 0; i < D.m(); i++) {
        inv_diagonal[i] = 1.0 / D.diag_element(i);
    }
    return dealii::DiagonalMatrix<Vector<double>>(inv_diagonal);
}

//! The adjoint transports with the lumped coarse mass matrix
template <MetricKind G, Prolongation L>
using LumpedMassAdjoint = MassAdjointTransport<G, L, SparseMatrix<double>, dealii::DiagonalMatrix<Vector<double>>>;
template <MetricKind G, Prolongation L>
using LumpedFrobeniusAdjoint =
    FrobeniusAdjointTransport<G, L, SparseMatrix<double>, dealii::DiagonalMatrix<Vector<double>>>;

/**
 * @brief The adjoint transports with the lumped coarse mass matrix, at random points \f$ x \f$, \f$ y \f$ of the
 * fine and the coarse sphere (\f$ y \neq r(x) \f$): adjointness for both transports, both metrics \f$ G \f$ and both
 * maps \f$ L \f$, \f$ \mathcal{P} v \in T_x \mathcal{S}_h \f$, \f$ \mathcal{R} u \in T_y \mathcal{S}_H \f$, and the
 * restrictions of Versions III and V differ.
 */
template <int dim>
void check_adjointness(CheckReport& report, const Config& config,
                       ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_f,
                       ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_c)
{
    using Matrix = SparseMatrix<double>;
    const Matrix& M_f = builder_f.get_system().get_M();
    const Matrix  M_c = lumped(builder_c.get_system().get_M());
    const auto M_inv_c = diagonal_inverse(M_c);

    const fe::LinearTransferMG<dim> transfer(
        builder_c.get_package().get_dofs(), builder_f.get_package().get_dofs(),
        builder_c.get_package().get_constraints(), builder_f.get_package().get_constraints());
    const ManifoldTransfer<Matrix> point_transfer(transfer, M_c, M_f);

    // Points x, y and tangent vectors u at x, v at y
    struct Trial
    {
        Vector<double> x, y, u, v;
    };
    Engine engine(config.gpe.seed);
    NormalDistribution normal(engine);
    std::vector<Trial> trials(config.n_trials);
    for (Trial& t : trials) {
        t.x = random_point<dim>(builder_f, M_f, normal);
        t.y = random_point<dim>(builder_c, M_c, normal);
        t.u = random_tangent<dim>(builder_f, M_f, t.x, normal);
        t.v = random_tangent<dim>(builder_c, M_c, t.y, normal);
    }

    // <R u, v>_G = <u, P v>_G, in the metric G of the adjoint
    const OperatorMetric<Matrix> mass_f(M_f, MetricKind::MASS), mass_c(M_c, MetricKind::MASS);
    const EuclideanMetric euclidean;
    const auto adjoint = [&](const std::string& name, const MetricKind G, const VectorTransportBase& transport) {
        const MetricBase& G_f = G == MetricKind::MASS ? static_cast<const MetricBase&>(mass_f) : euclidean;
        const MetricBase& G_c = G == MetricKind::MASS ? static_cast<const MetricBase&>(mass_c) : euclidean;
        double max_defect = 0.0, max_normal_P = 0.0, max_normal_R = 0.0;
        for (const Trial& t : trials) {
            Vector<double> Ru(t.y.size()), Pv(t.x.size());
            transport.vector_restriction(t.y, t.x, t.u, Ru);
            transport.vector_prolongation(t.x, t.y, t.v, Pv);
            const double defect = std::abs(G_c.inner(Ru, t.v) - G_f.inner(t.u, Pv)) / (G_f.norm(t.u) * G_f.norm(Pv));
            max_defect = max_or_nan(max_defect, defect);
            // x^T M_h x = 1 and y^T M_H y = 1: the normal components relative to the M-norm
            max_normal_P = max_or_nan(max_normal_P, std::abs(mass_f.inner(t.x, Pv)) / mass_f.norm(Pv));
            max_normal_R = max_or_nan(max_normal_R, std::abs(mass_c.inner(t.y, Ru)) / mass_c.norm(Ru));
        }
        report.check(max_defect < 1e-12, "lumped M_H, " + name + ": <R u, v>_G = <u, P v>_G",
                     "max defect / (|u|_G |P v|_G) " + sci(max_defect));
        report.check(max_normal_P < 1e-12, "lumped M_H, " + name + ": P v in T_x S_h",
                     "max |x^T M_h P v| / |P v|_M " + sci(max_normal_P));
        report.check(max_normal_R < 1e-12, "lumped M_H, " + name + ": R u in T_y S_H",
                     "max |y^T M_H R u| / |R u|_M " + sci(max_normal_R));
    };
    constexpr auto M  = MetricKind::MASS;
    constexpr auto F  = MetricKind::FROBENIUS;
    constexpr auto Dp = Prolongation::DIFFERENTIAL;
    constexpr auto Ih = Prolongation::LINEAR;
    adjoint("mass, adjoint_differential", M, LumpedMassAdjoint<M, Dp>(transfer, point_transfer, M_c, M_f, M_inv_c));
    adjoint("mass, adjoint_restriction", M, LumpedMassAdjoint<M, Ih>(transfer, point_transfer, M_c, M_f, M_inv_c));
    adjoint("frobenius, adjoint_differential_frobenius", F,
            LumpedFrobeniusAdjoint<F, Dp>(transfer, point_transfer, M_c, M_f, M_inv_c));
    adjoint("frobenius, adjoint_restriction_frobenius", F,
            LumpedFrobeniusAdjoint<F, Ih>(transfer, point_transfer, M_c, M_f, M_inv_c));
    adjoint("frobenius, adjoint_differential", F,
            LumpedMassAdjoint<F, Dp>(transfer, point_transfer, M_c, M_f, M_inv_c));
    adjoint("frobenius, adjoint_restriction", F,
            LumpedMassAdjoint<F, Ih>(transfer, point_transfer, M_c, M_f, M_inv_c));
    adjoint("mass, adjoint_differential_frobenius", M,
            LumpedFrobeniusAdjoint<M, Dp>(transfer, point_transfer, M_c, M_f, M_inv_c));
    adjoint("mass, adjoint_restriction_frobenius", M,
            LumpedFrobeniusAdjoint<M, Ih>(transfer, point_transfer, M_c, M_f, M_inv_c));

    // Versions III and V differ, so that the checks see the terms of Dp(y)
    const LumpedMassAdjoint<M, Dp> version_III(transfer, point_transfer, M_c, M_f, M_inv_c);
    const LumpedMassAdjoint<M, Ih> version_V(transfer, point_transfer, M_c, M_f, M_inv_c);
    double min_III_V = std::numeric_limits<double>::infinity();
    for (const Trial& t : trials) {
        Vector<double> R_III(t.y.size()), R_V(t.y.size());
        version_III.vector_restriction(t.y, t.x, t.u, R_III);
        version_V.vector_restriction(t.y, t.x, t.u, R_V);
        R_III -= R_V;
        min_III_V = min_or_nan(min_III_V, R_III.l2_norm() / R_V.l2_norm());
    }
    report.check(min_III_V > 1e-3, "lumped M_H: the restrictions of Versions III and V differ",
                 "min |R_III u - R_V u| / |R_V u| " + sci(min_III_V));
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
            constexpr double tol_tight = 1e-12;
            for (const double tol : {tol_tight, 1e-2}) {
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

                constexpr auto M  = MetricKind::MASS;
                constexpr auto F  = MetricKind::FROBENIUS;
                constexpr auto Dp = Prolongation::DIFFERENTIAL;
                constexpr auto Ih = Prolongation::LINEAR;

                const ProjectionTransport<M, Operator> projection(transfer, M_c, M_f);
                const DifferentialTransport<M, Operator> differential(point_transfer, M_c, M_f);
                const MassAdjointTransport<M, Ih, Operator, InverseM> adjoint_restriction(
                    transfer, point_transfer, M_c, M_f, M_inv_c);
                const MassAdjointTransport<M, Dp, Operator, InverseM> adjoint_differential(
                    transfer, point_transfer, M_c, M_f, M_inv_c);
                const ProjectionTransport<F, Operator> projection_frobenius(transfer, M_c, M_f);
                const DifferentialTransport<F, Operator> differential_frobenius(point_transfer, M_c, M_f);
                const FrobeniusAdjointTransport<F, Ih, Operator, InverseM> adjoint_restriction_frobenius(
                    transfer, point_transfer, M_c, M_f, M_inv_c);
                const FrobeniusAdjointTransport<F, Dp, Operator, InverseM> adjoint_differential_frobenius(
                    transfer, point_transfer, M_c, M_f, M_inv_c);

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

                mass("mass", projection);
                mass("differential", differential);
                mass("differential_frobenius", differential_frobenius);
                mass("projection_frobenius", projection_frobenius);
                mass("adjoint_restriction", adjoint_restriction);
                mass("adjoint_differential", adjoint_differential);
                // The transports that restrict by injection do not suit the F-gradient; the coherence holds for any
                // restriction
                frobenius("mass", projection);
                frobenius("differential", differential);
                frobenius("projection_frobenius", projection_frobenius);
                frobenius("differential_frobenius", differential_frobenius);
                frobenius("adjoint_restriction_frobenius", adjoint_restriction_frobenius);
                frobenius("adjoint_differential_frobenius", adjoint_differential_frobenius);

                // The adjoint transports with the other --metric: G is not the metric of the projection of the
                // prolongation
                const MassAdjointTransport<F, Dp, Operator, InverseM> adjoint_differential_in_F(
                    transfer, point_transfer, M_c, M_f, M_inv_c);
                const FrobeniusAdjointTransport<M, Dp, Operator, InverseM> adjoint_differential_frobenius_in_M(
                    transfer, point_transfer, M_c, M_f, M_inv_c);
                const MassAdjointTransport<F, Ih, Operator, InverseM> adjoint_restriction_in_F(
                    transfer, point_transfer, M_c, M_f, M_inv_c);
                const FrobeniusAdjointTransport<M, Ih, Operator, InverseM> adjoint_restriction_frobenius_in_M(
                    transfer, point_transfer, M_c, M_f, M_inv_c);

                mass("adjoint_differential_frobenius", adjoint_differential_frobenius_in_M);
                mass("adjoint_restriction_frobenius", adjoint_restriction_frobenius_in_M);
                frobenius("adjoint_differential", adjoint_differential_in_F);
                frobenius("adjoint_restriction", adjoint_restriction_in_F);

                // The checks below do not depend on the tolerance (no solve, or one followed by a projection), or
                // hold only up to it (metric independence): with the tight tolerance only
                if (tol != tol_tight) {
                    continue;
                }
                const auto transport = [&](const std::string& name, const VectorTransportBase& vector_transport,
                                           const bool left_inverse) {
                    check_transport<dim>(report, name, *config, builder_f, builder_c, M_f, M_c, point_transfer,
                                         vector_transport, left_inverse);
                };
                transport("mass", projection, true);
                transport("differential", differential, true);
                // R P v = v needs (I_H^h)^T M_h I_H^h = M_H (see check_transport()): not with FE_SimplexP_Bubbles, the
                // element of simplex meshes with degree > 1
                transport("projection_frobenius", projection_frobenius,
                          !(config->gpe.mesh_kind == MeshKind::SIMPLEX && config->gpe.degree > 1));
                transport("differential_frobenius", differential_frobenius, true);
                transport("mass, adjoint_restriction", adjoint_restriction, false);
                transport("mass, adjoint_differential", adjoint_differential, false);
                transport("frobenius, adjoint_restriction_frobenius", adjoint_restriction_frobenius, false);
                transport("frobenius, adjoint_differential_frobenius", adjoint_differential_frobenius, false);
                transport("frobenius, adjoint_differential", adjoint_differential_in_F, false);
                transport("mass, adjoint_differential_frobenius", adjoint_differential_frobenius_in_M, false);
                transport("frobenius, adjoint_restriction", adjoint_restriction_in_F, false);
                transport("mass, adjoint_restriction_frobenius", adjoint_restriction_frobenius_in_M, false);

                // The metric of the projections of the transports that restrict by injection
                const auto I_fine = [&](const Vector<double>&, const Vector<double>& v, Vector<double>& dst) {
                    transfer.to_fine_mesh(v, dst);
                };
                const auto I_coarse = [&](const Vector<double>&, const Vector<double>& u, Vector<double>& dst) {
                    transfer.to_coarse_mesh(u, dst);
                };
                const auto Dp_y = [&](const Vector<double>& y, const Vector<double>& v, Vector<double>& dst) {
                    point_transfer.diff_prolongation(y, v, dst);
                };
                const auto Dr_x = [&](const Vector<double>& x, const Vector<double>& u, Vector<double>& dst) {
                    point_transfer.diff_restriction(x, u, dst);
                };
                const auto projection_metric = [&](const std::string& name, const MetricKind K,
                                                   const VectorTransportBase& vector_transport,
                                                   const auto& unprojected_P, const auto& unprojected_R) {
                    check_projection_metric<dim>(report, name, *config, K, builder_f, builder_c, M_f, M_c,
                                                 vector_transport, unprojected_P, unprojected_R);
                };
                projection_metric("mass", M, projection, I_fine, I_coarse);
                projection_metric("projection_frobenius", F, projection_frobenius, I_fine, I_coarse);
                projection_metric("differential", M, differential, Dp_y, Dr_x);
                projection_metric("differential_frobenius", F, differential_frobenius, Dp_y, Dr_x);

                // The same --transport with --metric mass and frobenius: the models coincide
                const auto independent = [&](const std::string& name, const VectorTransportBase& transport_M,
                                             const VectorTransportBase& transport_F) {
                    check_metric_independence<dim>(report, prefix + name, *config, builder_f, builder_c, func_f, func_c,
                                                   manifold_c, point_transfer, transport_M, transport_F);
                };
                independent("adjoint_differential", adjoint_differential, adjoint_differential_in_F);
                independent("adjoint_differential_frobenius", adjoint_differential_frobenius_in_M,
                            adjoint_differential_frobenius);
                independent("adjoint_restriction", adjoint_restriction, adjoint_restriction_in_F);
                independent("adjoint_restriction_frobenius", adjoint_restriction_frobenius_in_M,
                            adjoint_restriction_frobenius);
            }

            check_adjointness<dim>(report, *config, builder_f, builder_c);
        });
    });
}
