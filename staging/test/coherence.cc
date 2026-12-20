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
 * tolerance. The checks of the transports below run with 1e-12 only; check_adjointness() needs no solve.
 *
 * The checks above see the transport only through \f$ \mathcal{R} \grad f_h(x) \f$. For each transport, at random
 * points \f$ x \f$, \f$ y \f$, with tangent \f$ v \f$ at \f$ y \f$ and \f$ u \f$ at \f$ x \f$ (check_transport()):
 *
 * - \f$ \mathcal{P} v \f$ is tangent at \f$ x \f$ and \f$ \mathcal{R} u \f$ is tangent at \f$ y \f$;
 * - for ProjectionTransport, \f$ \mathcal{R} \mathcal{P} v = v \f$ at \f$ x = p(y) \f$ (for \f$ K = F \f$, not for
 *   FE_SimplexP_Bubbles), and the projections are those of the metric \f$ K \f$ (check_projection_metric()).
 *
 * For MassAdjointTransport and FrobeniusAdjointTransport, whose restriction is the adjoint of the prolongation in the
 * metric \f$ G \f$:
 *
 * - metric independence: the M-metric and the F-metric model with the same prolongation have the same correction on
 *   the tangent space at \f$ y \f$, \f$ (G w)_M^\top v = (G w)_F^\top v \f$ (gpe/transport.h;
 *   check_metric_independence());
 * - Version III: \f$ \mathcal{P} \f$ and \f$ \mathcal{R} \f$ equal their formulas with \f$ \mathrm{D}p(y) \f$, where
 *   \f$ (I_H^h)^\top M_h I_H^h = M_H \f$, so not for FE_SimplexP_Bubbles (check_version_III());
 * - adjointness \f$ \langle \mathcal{R} u, v \rangle_G = \langle u, \mathcal{P} v \rangle_G \f$, with the lumped
 *   coarse mass matrix (check_adjointness()).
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

/**
 * @brief The M-metric model with @p transport_M and the F-metric model with @p transport_F, restrictions adjoint
 * to the same prolongation, have the same correction on the tangent space at the restricted point.
 */
template <int dim>
void check_metric_independence(CheckReport& report, const std::string& name, const Config& config,
                               ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_f,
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

        max_diff = max_or_nan(max_diff, tangent_error(model_M.get_state().y, func_c.get_M(), model_F.get_state().Gw,
                                                      model_M.get_state().Gw));
    }
    report.check(max_diff < 1e-8, name + ": same correction for the M- and the F-metric model",
                 "max |P (Gw_F - Gw_M)| / |P Gw_M| " + sci(max_diff));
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
 *   map to a multiple of \f$ M_H y \f$. So \f$ \mathcal{R} \mathcal{P} v = v \f$ needs \f$ c = 0 \f$, which holds if
 *   \f$ (I_H^h)^\top M_h I_H^h = M_H \f$.
 * Restricting with \f$ (I_H^h)^\top \f$ instead of the injection breaks both.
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

        if (left_inverse) {
            Vector<double> x_py(x.size()), Pv_py(x.size()), RPv(y.size());
            point_transfer.prolongation(y, x_py);
            transport.vector_prolongation(x_py, y, v, Pv_py);
            transport.vector_restriction(y, x_py, Pv_py, RPv);
            RPv -= v;
            max_RP = max_or_nan(max_RP, mass_c.norm(RPv) / mass_c.norm(v));
        }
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
 * @brief The projections of ProjectionTransport<K> are those of the metric @p K: at random points \f$ x \f$,
 * \f$ y \f$, \f$ \mathcal{P} v \f$ differs from the unprojected \f$ I_H^h v \f$ (@p transfer) by a multiple of the
 * K-normal at \f$ x \f$, and \f$ \mathcal{R} u \f$ from the unprojected \f$ I_h^H u \f$ by a multiple of the
 * K-normal at \f$ y \f$.
 * The K-normal at \f$ z \f$ is \f$ z \f$ for \f$ K = M \f$ and \f$ M z \f$ for \f$ K = F \f$. The checks of
 * check_transport() hold for the projection of either metric.
 */
template <int dim, typename MatrixType>
void check_projection_metric(CheckReport& report, const std::string& name, const Config& config, const MetricKind K,
                             ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_f,
                             ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_c,
                             const MatrixType& M_f, const MatrixType& M_c, const LinearTransferBase& transfer,
                             const VectorTransportBase& transport)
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
        transfer.to_fine_mesh(v, Lv);
        Pv -= Lv;
        max_P = max_or_nan(max_P, off_normal(M_f, x, Pv));

        transport.vector_restriction(y, x, u, Ru);
        transfer.to_coarse_mesh(u, Lu);
        Ru -= Lu;
        max_R = max_or_nan(max_R, off_normal(M_c, y, Ru));
    }
    report.check(max_P < 1e-10, name + ": P v minus the unprojected vector is a multiple of the K-normal at x",
                 "max |d - (n^T d / n^T n) n| / |d| " + sci(max_P));
    report.check(max_R < 1e-10, name + ": R u minus the unprojected vector is a multiple of the K-normal at y",
                 "max |d - (n^T d / n^T n) n| / |d| " + sci(max_R));
}

/**
 * @brief The adjoint transport @p transport, whose prolongation projects in the metric @p K and whose restriction is
 * the adjoint in the metric @p G, is Version III: at random points \f$ x \f$, \f$ y \f$, with tangent \f$ v \f$ at
 * \f$ y \f$ and \f$ u \f$ at \f$ x \f$,
 * \f[ \mathcal{P} v = \Pi^K_x \mathrm{D}p(y)[v], \qquad
 *     \mathcal{R} u = \Pi^G_y G_H^{-1} \mathrm{D}p(y)^\top (\Pi^K_x)^\top G_h u . \f]
 * The transport computes both with \f$ I_H^h \f$ in place of \f$ \mathrm{D}p(y) \f$, which needs
 * \f$ (I_H^h)^\top M_h I_H^h = M_H \f$ (gpe/transport.h). For \f$ G = M \f$ the two restrictions differ by the errors
 * of two solves with \f$ M_H \f$.
 */
template <int dim, MetricKind K, MetricKind G, typename MatrixType, typename InverseMatrixType>
void check_version_III(CheckReport& report, const std::string& name, const Config& config,
                       ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_f,
                       ModelBuilder<GrossPitaevskiiSystem<dim>>& builder_c,
                       const MatrixType& M_f, const MatrixType& M_c, const InverseMatrixType& M_inv_c,
                       const ManifoldTransferBase& point_transfer, const VectorTransportBase& transport)
{
    const OperatorMetric<MatrixType> mass_f(M_f, MetricKind::MASS), mass_c(M_c, MetricKind::MASS);

    Engine engine(config.gpe.seed);
    NormalDistribution normal(engine);
    double max_P = 0.0, max_R = 0.0;

    for (unsigned trial = 0; trial < config.n_trials; trial++) {
        const Vector<double> x = random_point<dim>(builder_f, M_f, normal);
        const Vector<double> y = random_point<dim>(builder_c, M_c, normal);
        const Vector<double> u = random_tangent<dim>(builder_f, M_f, x, normal);
        const Vector<double> v = random_tangent<dim>(builder_c, M_c, y, normal);

        // Pi^K_x Dp(y)[v]
        Vector<double> Pv(x.size()), Dp_v(x.size()), P_ref(x.size());
        transport.vector_prolongation(x, y, v, Pv);
        point_transfer.diff_prolongation(y, v, Dp_v);
        gpe::detail::project<K>(x, M_f, Dp_v, P_ref);
        Pv -= P_ref;
        max_P = max_or_nan(max_P, mass_f.norm(Pv) / mass_f.norm(P_ref));

        // Pi^G_y G_H^{-1} Dp(y)^T (Pi^K_x)^T G_h u
        Vector<double> G_u(x.size()), b(x.size()), w(y.size()), Ru(y.size()), R_ref(y.size());
        if constexpr (G == MetricKind::MASS) {
            M_f.vmult(G_u, u);
        }
        else {
            G_u = u;
        }
        if constexpr (K == MetricKind::MASS) {
            metric::mass::project_onto_tangent_space_transpose(x, M_f, G_u, b);
        }
        else {
            metric::frobenius::project_onto_tangent_space_transpose(x, M_f, G_u, b);
        }
        point_transfer.diff_prolongation_transpose(y, b, w);
        gpe::detail::tangent_representative<G>(y, M_c, M_inv_c, w, R_ref);
        transport.vector_restriction(y, x, u, Ru);
        Ru -= R_ref;
        max_R = max_or_nan(max_R, mass_c.norm(Ru) / mass_c.norm(R_ref));
    }
    report.check(max_P < 1e-12, name + ": P v = Pi^K_x Dp(y)[v] (Version III)",
                 "max |P v - Pi^K_x Dp(y)[v]|_M / |Pi^K_x Dp(y)[v]|_M " + sci(max_P));
    report.check(max_R < 1e-10, name + ": R u is the adjoint written with Dp(y)^T (Version III)",
                 "max |R u - R_III u|_M / |R_III u|_M " + sci(max_R));
}

//! Lumped mass matrix: the row sums of @p M on the diagonal. Uses the sparsity pattern of @p M, which must outlive
//! the result.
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
template <MetricKind G>
using LumpedMassAdjoint = MassAdjointTransport<G, SparseMatrix<double>, dealii::DiagonalMatrix<Vector<double>>>;
template <MetricKind G>
using LumpedFrobeniusAdjoint =
    FrobeniusAdjointTransport<G, SparseMatrix<double>, dealii::DiagonalMatrix<Vector<double>>>;

/**
 * @brief The adjoint transports with the lumped coarse mass matrix, at random points \f$ x \f$, \f$ y \f$ of the
 * fine and the coarse sphere (\f$ y \neq r(x) \f$): adjointness for both transports and both metrics \f$ G \f$,
 * \f$ \mathcal{P} v \in T_x \mathcal{S}_h \f$ and \f$ \mathcal{R} u \in T_y \mathcal{S}_H \f$.
 *
 * The lumped matrix has an exact inverse, so there is no solve error. It violates
 * \f$ (I_H^h)^\top M_h I_H^h = M_H \f$, which the adjointness does not need.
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
    const ManifoldTransfer<Matrix> point_transfer(transfer, M_c, M_f);  // for check_transport(), without R P v = v

    // The metric G of the adjoint
    const OperatorMetric<Matrix> mass_f(M_f, MetricKind::MASS), mass_c(M_c, MetricKind::MASS);
    const EuclideanMetric euclidean;
    const auto adjoint = [&](const std::string& name, const MetricKind G, const VectorTransportBase& transport) {
        const MetricBase& G_f = G == MetricKind::MASS ? static_cast<const MetricBase&>(mass_f) : euclidean;
        const MetricBase& G_c = G == MetricKind::MASS ? static_cast<const MetricBase&>(mass_c) : euclidean;

        Engine engine(config.gpe.seed);
        NormalDistribution normal(engine);
        double max_defect = 0.0;
        for (unsigned trial = 0; trial < config.n_trials; trial++) {
            const Vector<double> x = random_point<dim>(builder_f, M_f, normal);
            const Vector<double> y = random_point<dim>(builder_c, M_c, normal);
            const Vector<double> u = random_tangent<dim>(builder_f, M_f, x, normal);
            const Vector<double> v = random_tangent<dim>(builder_c, M_c, y, normal);

            Vector<double> Ru(y.size()), Pv(x.size());
            transport.vector_restriction(y, x, u, Ru);
            transport.vector_prolongation(x, y, v, Pv);
            const double defect = std::abs(G_c.inner(Ru, v) - G_f.inner(u, Pv)) / (G_f.norm(u) * G_f.norm(Pv));
            max_defect = max_or_nan(max_defect, defect);
        }
        report.check(max_defect < 1e-12, "lumped M_H, " + name + ": <R u, v>_G = <u, P v>_G",
                     "max defect / (|u|_G |P v|_G) " + sci(max_defect));
        check_transport<dim>(report, "lumped M_H, " + name, config, builder_f, builder_c, M_f, M_c, point_transfer,
                             transport, false);
    };
    constexpr auto M = MetricKind::MASS;
    constexpr auto F = MetricKind::FROBENIUS;
    adjoint("mass, mass_adjoint", M, LumpedMassAdjoint<M>(transfer, M_c, M_f, M_inv_c));
    adjoint("frobenius, frobenius_adjoint", F, LumpedFrobeniusAdjoint<F>(transfer, M_c, M_f, M_inv_c));
    adjoint("frobenius, mass_adjoint", F, LumpedMassAdjoint<F>(transfer, M_c, M_f, M_inv_c));
    adjoint("mass, frobenius_adjoint", M, LumpedFrobeniusAdjoint<M>(transfer, M_c, M_f, M_inv_c));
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

                constexpr auto M = MetricKind::MASS;
                constexpr auto F = MetricKind::FROBENIUS;

                const ProjectionTransport<M, Operator> projection(transfer, M_c, M_f);
                const MassAdjointTransport<M, Operator, InverseM> mass_adjoint(transfer, M_c, M_f, M_inv_c);
                const ProjectionTransport<F, Operator> frobenius_projection(transfer, M_c, M_f);
                const FrobeniusAdjointTransport<F, Operator, InverseM> frobenius_adjoint(transfer, M_c, M_f, M_inv_c);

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
                mass("frobenius_projection", frobenius_projection);
                mass("mass_adjoint", mass_adjoint);
                // Coherence holds for any restriction, also for those that do not suit the F-gradient
                // (ProjectionTransport)
                frobenius("mass", projection);
                frobenius("frobenius_projection", frobenius_projection);
                frobenius("frobenius_adjoint", frobenius_adjoint);

                // The adjoint transports with the other --metric: G is not the metric of the projection of the
                // prolongation
                const MassAdjointTransport<F, Operator, InverseM> mass_adjoint_in_F(transfer, M_c, M_f, M_inv_c);
                const FrobeniusAdjointTransport<M, Operator, InverseM> frobenius_adjoint_in_M(transfer, M_c, M_f,
                                                                                               M_inv_c);

                mass("frobenius_adjoint", frobenius_adjoint_in_M);
                frobenius("mass_adjoint", mass_adjoint_in_F);

                // The checks below do not depend on the tolerance (no solve, or one followed by a projection), or
                // hold only up to it (metric independence, Version III for G = M): with the tight tolerance only
                if (tol != tol_tight) {
                    continue;
                }
                const auto transport = [&](const std::string& name, const VectorTransportBase& vector_transport,
                                           const bool left_inverse) {
                    check_transport<dim>(report, name, *config, builder_f, builder_c, M_f, M_c, point_transfer,
                                         vector_transport, left_inverse);
                };
                // (I_H^h)^T M_h I_H^h = M_H: not for FE_SimplexP_Bubbles, the element of simplex meshes with
                // degree > 1 (gpe/transport.h)
                const bool galerkin = !(config->gpe.mesh_kind == MeshKind::SIMPLEX && config->gpe.degree > 1);

                transport("mass", projection, true);
                // R P v = v needs the identity (see check_transport())
                transport("frobenius_projection", frobenius_projection, galerkin);
                transport("mass, mass_adjoint", mass_adjoint, false);
                transport("frobenius, frobenius_adjoint", frobenius_adjoint, false);
                transport("frobenius, mass_adjoint", mass_adjoint_in_F, false);
                transport("mass, frobenius_adjoint", frobenius_adjoint_in_M, false);

                check_projection_metric<dim>(report, "mass", *config, M, builder_f, builder_c, M_f, M_c, transfer,
                                             projection);
                check_projection_metric<dim>(report, "frobenius_projection", *config, F, builder_f, builder_c, M_f, M_c,
                                             transfer, frobenius_projection);

                // The adjoint transports are Version III; this needs the identity
                if (galerkin) {
                    check_version_III<dim, M, M>(report, "mass, mass_adjoint", *config, builder_f, builder_c, M_f, M_c,
                                                 M_inv_c, point_transfer, mass_adjoint);
                    check_version_III<dim, F, F>(report, "frobenius, frobenius_adjoint", *config, builder_f,
                                                 builder_c, M_f, M_c, M_inv_c, point_transfer, frobenius_adjoint);
                    check_version_III<dim, M, F>(report, "frobenius, mass_adjoint", *config, builder_f, builder_c, M_f,
                                                 M_c, M_inv_c, point_transfer, mass_adjoint_in_F);
                    check_version_III<dim, F, M>(report, "mass, frobenius_adjoint", *config, builder_f, builder_c,
                                                 M_f, M_c, M_inv_c, point_transfer, frobenius_adjoint_in_M);
                }

                // The same --transport with --metric mass and frobenius: the models coincide
                const auto independent = [&](const std::string& name, const VectorTransportBase& transport_M,
                                             const VectorTransportBase& transport_F) {
                    check_metric_independence<dim>(report, prefix + name, *config, builder_f, func_f, func_c,
                                                   manifold_c, point_transfer, transport_M, transport_F);
                };
                independent("mass_adjoint", mass_adjoint, mass_adjoint_in_F);
                independent("frobenius_adjoint", frobenius_adjoint_in_M, frobenius_adjoint);
            }

            check_adjointness<dim>(report, *config, builder_f, builder_c);
        });
    });
}
