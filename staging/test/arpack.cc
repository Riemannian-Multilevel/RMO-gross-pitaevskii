/**
 * @file
 * @brief Checks the minimizer of the linear problem (\f$ \beta = 0 \f$) against an ARPACK eigenvalue solve, and the
 * smallest eigenvalue against the ground state of the harmonic potential.
 *
 * For \f$ \beta = 0 \f$, the energy is \f$ E(x) = \frac12 x^\top A_0 x \f$ on \f$ x^\top M x = 1 \f$. Its minimizer is
 * the eigenvector of \f$ A_0 u = \lambda M u \f$ for the smallest eigenvalue \f$ \lambda_1 \f$, and the minimal
 * energy is \f$ \lambda_1 / 2 \f$. The test minimizes \f$ E \f$ by Riemannian gradient descent, computes the smallest
 * eigenvalues \f$ \lambda_1 \le \lambda_2 \le \dots \f$ with ARPACK, and checks that
 * - the descent reached --tol-residual;
 * - \f$ 2 E(x) \f$ equals \f$ \lambda_1 \f$ up to a bound quadratic in the residual of \f$ x \f$;
 * - for the potential \f$ |x|^2 \f$, \f$ \lambda_1 \f$ is close to the dimension \f$ d \f$, the smallest eigenvalue
 *   of \f$ -\Delta + |x|^2 \f$ (check_harmonic_ground_state()).
 *
 * The first two checks use the same matrices \f$ A_0 \f$ and \f$ M \f$ on both sides; only the third detects errors
 * in their assembly. Without ARPACK in deal.II, the test is skipped.
 */
#include "check.h"

#include <rmo/gpe/manifold.h>
#include <rmo/gpe/model.h>
#include <rmo/gpe/oracle.h>

#include <rmo/ropt/observer_table.h>
#include <rmo/ropt/solver.h>

#include <rmo/option.h>
#include <rmo/util/random.h>
#include <rmo/util/util.h>

#include <deal.II/base/config.h>

#ifdef DEAL_II_WITH_ARPACK
#  include <deal.II/lac/arpack_solver.h>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

using namespace rmo;
using namespace rmo::gpe;
using namespace rmo::test;
using namespace dealii;

#ifdef DEAL_II_WITH_ARPACK
namespace
{

//! ARPACK accepts a Ritz value when its error estimate is below tol_arpack times its magnitude.
constexpr double tol_arpack = 1e-12;

//! Absolute tolerance of the solves with \f$ A_0 \f$ inside ARPACK, so that their errors stay below tol_arpack.
constexpr double tol_solve_A0 = 1e-13;

struct Config
{
    GPE_Options    gpe{};
    SolverOptions  solver{};
    DescentOptions descent{};
    unsigned       level   = 0;    ///< number of mesh levels, i.e. level - 1 global refinements
    unsigned       n_eigen = 0;    ///< number of eigenvalues computed by ARPACK, at least 2
};

//! Configuration from the command line, or nothing for --help.
std::optional<Config> parse_options(int argc, char* argv[])
{
    po::options_description all("Verification of the linear case (beta = 0) against ARPACK");
    all.add(gpe_cli_options());
    all.add(descent_cli_options());
    all.add(inner_cli_options());
    all.add_options()
        ("help", "print this message")
        ("level", po::value<unsigned>()->default_value(6), "number of mesh levels (level - 1 global refinements)")
        ("n-eigen", po::value<unsigned>()->default_value(4), "number of eigenvalues computed by ARPACK, at least 2");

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
    apply_inner_options(vm, config.solver);
    config.level   = vm["level"].as<unsigned>();
    config.n_eigen = vm["n-eigen"].as<unsigned>();

    if (config.n_eigen < 2) {
        throw std::invalid_argument("--n-eigen must be at least 2: the bound of the energy uses lambda_2");
    }
    if (config.gpe.potential == Potential::ZERO && config.gpe.bc == BoundaryCondition::NEUMANN) {
        throw std::invalid_argument("--potential zero requires --boundary dirichlet: with neumann, A0 is singular");
    }
    // --beta has the default 100 (gpe_cli_options())
    if (!vm["beta"].defaulted() && config.gpe.beta != 0.0) {
        throw std::invalid_argument("--beta: the test requires beta = 0");
    }
    config.gpe.beta = 0.0;
    return config;
}

/**
 * @brief The @p n_eigen smallest eigenvalues of \f$ A_0 u = \lambda M u \f$ in increasing order, by ARPACK in
 * shift-invert mode with shift 0: the largest eigenvalues \f$ 1 / \lambda \f$ of \f$ A_0^{-1} M \f$. @p A_inv
 * applies \f$ A_0^{-1} \f$.
 *
 * The start vector is random (the default, all ones, has the symmetries of the problem, and ARPACK then misses
 * eigenvectors of other symmetry) and zero on the constrained DoFs. A_0 and M do not couple a constrained DoF to the
 * others, so its unit vector is an eigenvector with an artificial eigenvalue, which can lie below \f$ \lambda_1 \f$.
 * The Lanczos vectors stay zero there as long as ARPACK does not restart, i.e. while there are fewer of them than
 * unconstrained DoFs.
 */
template <int dim, typename Inverse>
std::vector<double> smallest_eigenvalues(const GrossPitaevskiiSystem<dim>& system, const Inverse& A_inv,
                                         unsigned n_eigen, unsigned seed)
{
    // ArpackSolver asserts more than 2 n_eigen + 1 Lanczos vectors (ARPACK itself needs more than n_eigen)
    const unsigned n_lanczos   = 2 * n_eigen + 2;
    const auto&    constraints = system.get_constraints();
    AssertThrow(n_lanczos < system.n_dofs() - constraints.n_constraints(),
                ExcMessage("ARPACK needs more unconstrained DoFs than " + std::to_string(n_lanczos)
                           + " Lanczos vectors; increase --level"));

    Vector<double> start(system.n_dofs());
    Engine engine(seed);
    NormalDistribution(engine).fill(start);
    constraints.set_zero(start);

    SolverControl control(system.n_dofs(), tol_arpack, false, false);
    ArpackSolver eigensolver(control,
                             ArpackSolver::AdditionalData(n_lanczos, ArpackSolver::largest_magnitude, true));
    eigensolver.set_initial_vector(start);

    std::vector<std::complex<double>> lambda(n_eigen);
    std::vector<Vector<double>> u(n_eigen, Vector<double>(system.n_dofs()));
    eigensolver.solve(system.get_A0(), system.get_M(), A_inv, lambda, u, n_eigen);

    std::vector<double> result;
    for (const auto& l : lambda) {
        result.push_back(l.real());
    }
    std::ranges::sort(result);
    return result;
}

/**
 * @brief Checks \f$ \lambda_1 \f$ against \f$ d \f$, the smallest eigenvalue of \f$ -\Delta + |x|^2 \f$ on
 * \f$ \mathbb{R}^d \f$ (eigenfunction \f$ e^{-|x|^2/2} \f$), which does not depend on the assembly.
 *
 * The domain \f$ [-R, R]^d \f$ changes it by order \f$ e^{-R^2} \f$, negligible for \f$ R \ge 5 \f$. For Q1 on cells
 * of size \f$ h = 2R / 2^{\mathrm{level} - 1} \f$, the discretization error is \f$ d h^2 / 16 \f$ to leading order
 * (\f$ d \f$ times the 1D error, since the matrices are Kronecker sums of the 1D ones); the other elements have
 * smaller errors. The check allows \f$ d h^2 / 12 \f$, and only where this is at most \f$ d / 10 \f$: a factor 2 in
 * the stiffness, mass or potential term changes \f$ \lambda_1 \f$ by at least 29 %.
 */
template <int dim>
void check_harmonic_ground_state(CheckReport& report, const Config& config, double lambda_1)
{
    const std::string name =
        "lambda_1 approximates d = " + std::to_string(dim) + ", the smallest eigenvalue of -Laplace + |x|^2";
    const double h     = 2.0 * config.gpe.radius / std::pow(2.0, static_cast<int>(config.level) - 1);
    const double bound = dim * h * h / 12.0;

    if (config.gpe.potential != Potential::SQUARE) {
        report.info(name, "not applicable: the potential is not |x|^2");
    }
    else if (config.gpe.radius < 5.0) {
        report.info(name, "not applicable: --radius below 5 cuts off the ground state");
    }
    else if (h * h / 12.0 > 0.1) {
        report.info(name, "not applicable: the mesh is too coarse, h = " + sci(h));
    }
    else {
        report.check(std::abs(lambda_1 - dim) <= bound, name,
                     "|lambda_1 - d| " + sci(std::abs(lambda_1 - dim)) + ", bound d h^2/12 = " + sci(bound));
    }
}

template <int dim>
void check_linear_minimizer(CheckReport& report, const Config& config)
{
    auto builder = std::visit([&](auto&& V) {
        return ModelBuilder<GrossPitaevskiiSystem<dim>>(V, config.gpe, config.level);
    }, potential::get_potential<dim>(config.gpe.potential, config.gpe.potential_expr));
    const auto& system = builder.get_system();
    auto objective     = builder.get_eval(0.0, config.solver);

    // Minimize E on the unit mass sphere, starting from --initial
    Vector<double> x = builder.initial_value();
    builder.distribute(x);
    ellipsoid::retract_by_norm(objective.get_M(), x);

    const UnitMassSphere<OperatorType> manifold(objective.get_M());
    EnergyOracle<GrossPitaevskiiSystem<dim>> oracle(objective);
    GradientDescent solver(oracle, oracle.get_residual(), manifold, config.descent);
    ConvergenceTableObserver<CycleInfo> observer;
    solver.set_observer(observer);
    solver.cycle(x, std::cout);

    // For beta = 0, A = A0, so A_inv applies A0^{-1}
    const std::vector<double> lambda = smallest_eigenvalues<dim>(
        system, with_tol(objective.get_A_inv(), AbsTol{tol_solve_A0}), config.n_eigen, config.gpe.seed);

    std::string eigenvalues;
    for (double l : lambda) {
        eigenvalues += (eigenvalues.empty() ? "" : ", ") + std::to_string(l);
    }
    report.info("dim " + std::to_string(dim) + ", " + std::to_string(system.n_dofs()) + " DoFs, eigenvalues (ARPACK)",
                eigenvalues);

    const double residual = oracle.get_residual().residual(x);
    report.check(residual < config.descent.tol_residual, "the descent reached --tol-residual",
                 "residual " + sci(residual) + ", tol " + sci(config.descent.tol_residual));

    // mu = 2 E(x) = x^T A0 x is the Rayleigh quotient of x (x^T M x = 1). For the residual r = A0 x - mu M x and
    // eps^2 = r^T M^{-1} r, the Kato-Temple inequality gives mu - a <= eps^2 / (b - mu) for eigenvalues a <= mu < b
    // with none in between. With a = lambda_k, b = lambda_{k+1}:
    // mu - lambda_1 <= (lambda_k - lambda_1) + eps^2 / (lambda_{k+1} - mu), where k > 1 covers nearly equal
    // eigenvalues at or below mu (several wells). The bound adds the accuracy delta of ARPACK.
    const std::string name = "2 E(x) equals lambda_1 up to the Kato-Temple bound of the residual";
    const double mu    = 2.0 * objective.value(x);
    const double delta = tol_arpack * std::abs(lambda[0]);
    const Vector<double> r = kernels::eigen_residual(objective.get_A(), objective.get_M(), x);
    Vector<double> Minv_r(r.size());
    objective.get_M_inv().vmult(Minv_r, r);

    // lambda_{k+1}: the first eigenvalue above max(mu, lambda_1) + delta, so next > lambda.begin()
    const auto next = std::ranges::upper_bound(lambda, std::max(mu, lambda[0]) + delta);
    if (next == lambda.end()) {
        report.check(false, name, "2 E(x) - lambda_1 = " + sci(mu - lambda[0]) + ", no computed eigenvalue above "
                                  "2 E(x): x is no ground state, or --n-eigen is too small");
    }
    else {
        const double bound = (*(next - 1) - lambda[0]) + (r * Minv_r) / (*next - mu) + delta;
        report.check(std::abs(mu - lambda[0]) <= bound, name,
                     "|2 E(x) - lambda_1| " + sci(std::abs(mu - lambda[0])) + ", bound " + sci(bound));
    }

    check_harmonic_ground_state<dim>(report, config, lambda[0]);
}

} // namespace
#endif // DEAL_II_WITH_ARPACK


int main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[])
{
#ifndef DEAL_II_WITH_ARPACK
    std::cerr << "deal.II was built without ARPACK (DEAL_II_WITH_ARPACK undefined); skipping.\n";
    return skip_code;
#else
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
            check_linear_minimizer<T0::value>(report, *config);
        });
    });
#endif
}
