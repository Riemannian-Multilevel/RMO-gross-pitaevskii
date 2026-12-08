#include <rmo/lac.h>
#include <rmo/fe/interpolate.h>

#include <rmo/ropt/fas.h>
#include <rmo/ropt/observer_table.h>

#include <rmo/gpe/model.h>
#include <rmo/gpe/oracle_coarse.h>
#include <rmo/gpe/manifold.h>
#include <rmo/gpe/transport.h>

#include <rmo/option.h>
#include <rmo/util/serialize.h>
#include <rmo/util/util.h>

#include <fmt/format.h>

#include <type_traits>

using namespace dealii;
using namespace rmo;
using namespace rmo::gpe;

// -------------------------------------------------------------------------
// Transfer Setup Helper
// -------------------------------------------------------------------------
template <int dim, typename Operator, typename InverseM>
static auto build_transfers(const DoFHandler<dim>& dofs_c, const DoFHandler<dim>& dofs_f,
                            const AffineConstraints<double>& constr_c, const AffineConstraints<double>& constr_f,
                            const Operator& M_c, const Operator& M_f, const InverseM& M_inv_c,
                            const CoarseModelOptions& options_cm)
{
    std::shared_ptr<LinearTransferBase> transfer = std::make_shared<fe::LinearTransferMG<dim>>(
        dofs_c, dofs_f, constr_c, constr_f);

    std::shared_ptr<ManifoldTransferBase> point_transfer = std::make_shared<ManifoldTransfer<Operator>>(
        *transfer, M_c, M_f);
    std::shared_ptr<VectorTransportBase> vector_transport;

    // TODO: include other operators
    if (options_cm.transport_t == Transport::FROBENIUS) {
        vector_transport = std::make_shared<FrobeniusProjectionTransport<Operator>>(*transfer, M_c, M_f);
    }
    else if (options_cm.transport_t == Transport::MASS) {
        vector_transport = std::make_shared<MassProjectionTransport<Operator>>(*transfer, M_c, M_f);
    }
    else if (options_cm.transport_t == Transport::DIFFERENTIAL) {
        vector_transport = std::make_shared<DifferentialTransport<Operator>>(*point_transfer, M_c, M_f);
    }
    else if (options_cm.transport_t == Transport::ADJOINT_RESTRICTION) {
        vector_transport = std::make_shared<AdjointRestrictionTransport<Operator, InverseM>>(*transfer, M_c, M_f, M_inv_c);
    }
    else if (options_cm.transport_t == Transport::ADJOINT_DIFFERENTIAL) {
        vector_transport = std::make_shared<AdjointDifferentialTransport<Operator, InverseM>>(*transfer, *point_transfer, M_c, M_f, M_inv_c);
    }
    else if (options_cm.transport_t == Transport::ADJOINT_RESTRICTION_FROBENIUS) {
        vector_transport = std::make_shared<FrobeniusAdjointRestrictionTransport<Operator>>(*transfer, M_c, M_f);
    }
    else if (options_cm.transport_t == Transport::ADJOINT_DIFFERENTIAL_FROBENIUS) {
        vector_transport = std::make_shared<FrobeniusAdjointDifferentialTransport<Operator>>(*transfer, *point_transfer, M_c, M_f);
    }
    else if (options_cm.transport_t == Transport::DIFFERENTIAL_FROBENIUS) {
        vector_transport = std::make_shared<FrobeniusDifferentialTransport<Operator>>(*point_transfer, M_c, M_f);
    }
    else {
        std::abort();
    }

    return std::make_tuple(transfer, point_transfer, vector_transport);
}


// Metric for the coarse condition on one level, chosen by CoarseModelOptions::ccond_t
template <typename System>
static LevelMetric
build_cond_metric(const GrossPitaevskiiFunctional<System>& objective, MetricKind ccond_t)
{
    using OpMetric = OperatorMetric<typename GrossPitaevskiiFunctional<System>::Operator>;

    switch (ccond_t) {
        case MetricKind::MASS:
            return std::make_shared<OpMetric>(objective.get_M(), ccond_t);
        case MetricKind::ENERGY_ADAPTIVE:  // A(x) at the state the level functional was last updated to
            return std::make_shared<OpMetric>(objective.get_A(), ccond_t);
        case MetricKind::FROBENIUS:
            return std::make_shared<EuclideanMetric>();
        case MetricKind::NONE:             // use the metric of the coarse model (oracle metric)
            return nullptr;
        default:
            throw std::invalid_argument("unsupported metric for coarse condition");
    }
}


// Reference problem using Riemannian gradient descent
template <typename System>
class SingleLevelExperiment
{
public:
    static constexpr int dim = System::dimension;
    using Functional = GrossPitaevskiiFunctional<System>;
    using Operator   = typename Functional::Operator;

    template <typename Potential>
    SingleLevelExperiment(Potential&& V, unsigned level,
                          GPE_Options options,
                          SolverOptions options_slv,
                          DescentOptions options_gd)
        : builder(std::make_unique<ModelBuilder<System>>(V, options, level))
        , options_gd(options_gd)
    {
        // 1. Build Physics and Manifold for the single level
        objective = std::make_shared<Functional>(
            builder->get_system(), options.beta, options_slv, with_tol_inner(options_slv, options.tol_inner_A)
        );
        manifold = std::make_shared<UnitMassSphere<Operator>>(
            objective->get_M()
        );
    }

    unsigned n_dofs() const { return builder->n_dofs(); }
    void distribute(Vector<double>& x) const { builder->distribute(x); }
    Vector<double> initial_value() const { return builder->initial_value(); }

    void run(Vector<double>& x0, MetricKind metric_t, bool keep_history, bool simple_table, std::ostream& os)
    {
        std::unique_ptr<GrossPitaevskiiOracle<System>> oracle;

        // 2. Instantiate the corresponding descent oracle
        if (metric_t == MetricKind::FROBENIUS) {
            oracle = std::make_unique<FrobeniusOracle<System>>(*objective);
        }
        else if (metric_t == MetricKind::MASS) {
            oracle = std::make_unique<MassOracle<System>>(*objective);
        }
        else if (metric_t == MetricKind::ENERGY_ADAPTIVE) {
            oracle = std::make_unique<EnergyOracle<System>>(*objective);
        }
        else {
            std::abort();
        }

        // 3. Execute the single-level gradient descent cycle
        line_search = make_line_search(options_gd, options_gd.step_rule);
        solver = std::make_unique<GradientDescent>(*oracle, oracle->get_residual(), *manifold, *line_search,
                                                   options_gd);
        observer = make_table_observer<CycleInfo>(simple_table, os);
        solver->set_observer(*observer);
        solver->keep_history(keep_history);
        solver->cycle(x0, os);
    }

    const auto& history() const { return solver->history(); }
    const typename System::MassMatrix& get_M() const { return builder->get_system().get_M(); }
    const auto& get_package() { return builder->get_package(); }

private:
    std::unique_ptr<ModelBuilder<System>>      builder;
    std::shared_ptr<Functional>                     objective;
    std::shared_ptr<ManifoldBase>                   manifold;

    DescentOptions options_gd;

    std::unique_ptr<IterationObserver<CycleInfo>> observer;
    std::shared_ptr<LineSearchBase> line_search;   // used by solver: declared (destroyed) before (after) it
    std::unique_ptr<GradientDescent> solver;
};


template <typename System>
class MultiLevelExperiment
{
public:
    static constexpr int dim = System::dimension;
    using Functional = GrossPitaevskiiFunctional<System>;
    using Operator   = typename Functional::Operator;
    using InverseM   = typename Functional::InverseM;

    // Phases (independent where possible)
    // 1. Set up fine elements mesh (-> GPE_Options) and corresponding manifold (-> SolverOptions)
    // 2. Configure descent options (iterations, coarse residual tolerance -> DescentOptions)
    // 3. Build vector transport operators (-> CoarseModelOptions)
    // The phases are ordered: the constructor (1), then transfers() (3), then run() (2).
    template <typename Potential>
    MultiLevelExperiment(Potential&& V, const std::vector<unsigned> &levels,
                         GPE_Options options, SolverOptions options_slv)
    // The level vector approach assumes that
    // A. not every level may be populated in the multilevel hierarchy
    // B. the exact level is required, since meshes are defined by number of refinements
    // C. levels are processed from fine (N) to coarse (n), N > n refinements
        : m_levels(levels)
    {
        std::ranges::sort(m_levels, std::ranges::less{});
        min_level = m_levels.front();
        max_level = m_levels.back();

        AssertThrow(std::ranges::adjacent_find(m_levels) == m_levels.end(),
            dealii::ExcMessage("level indices are not unique"));

        // Set number of levels for multilevel objects
        {
            builders_mg        .resize(min_level, max_level);
            objective_mg       .resize(min_level, max_level);
            cond_metric_mg     .resize(min_level, max_level);
            manifold_mg        .resize(min_level, max_level);
            transfer_mg        .resize(min_level, max_level);
            point_transfer_mg  .resize(min_level, max_level);
            vector_transport_mg.resize(min_level, max_level);
            options_descent_mg .resize(min_level, max_level);
        }

        // Set up mesh and manifolds for all levels
        for (auto l: m_levels) {
            builders_mg[l] = std::make_unique<ModelBuilder<System>>(V, options, l);

            // Use shared_ptr to safely store objects with reference members
            // (default copy assignment operator for MGLevelObject)
            objective_mg[l] = std::make_shared<Functional>(
                builders_mg[l]->get_system(), options.beta, options_slv,
                with_tol_inner(options_slv, options.tol_inner_A)
            );
            manifold_mg[l] = std::make_shared<UnitMassSphere<Operator>>(
                objective_mg[l]->get_M()
            );
        }
    }

    void transfers(CoarseModelOptions options_cm) {
        // Build operators bridging each consecutive level
        for (unsigned i = 1; i < m_levels.size(); i++) {  // assumes (strictly) ascending sort order on levels()

            unsigned l   = m_levels.at(i);
            unsigned l_c = m_levels.at(i - 1);  // next coarsest level
            Assert(l > min_level, dealii::ExcMessage("min_level found in position > 0"));

            const auto& dofs_c= builders_mg[l_c]->get_package().get_dofs();
            const auto& constr_c = builders_mg[l_c]->get_package().get_constraints();
            const Operator& M_c = objective_mg[l_c]->get_M();
            InverseM& M_inv_c = objective_mg[l_c]->get_M_inv();

            const auto& dofs_f = builders_mg[l]->get_package().get_dofs();
            const auto& constr_f = builders_mg[l]->get_package().get_constraints();
            const Operator& M_f = objective_mg[l]->get_M();

            auto [t, pt, vt] = build_transfers(
                dofs_c, dofs_f, constr_c, constr_f, M_c, M_f, M_inv_c, options_cm);

            transfer_mg[l]         = t;
            point_transfer_mg[l]   = pt;
            vector_transport_mg[l] = vt;
        }

        // Metric for the coarse condition on each level
        for (auto l: m_levels) {
            cond_metric_mg[l] = build_cond_metric(*objective_mg[l], options_cm.ccond_t);
        }
        has_transfers = true;
    }

    void run(Vector<double>& x0, MetricKind metric_t, MetricKind grad_t, FAS_Options options_fas,
             DescentOptions options_gd, DescentOptions options_gd_coarse,
             bool keep_history, bool simple_table, std::ostream& os)
    {
        if (!has_transfers) {
            throw dealii::ExcNotInitialized();
        }

        // Set descent options and line searches for each level: the step rule for the gradient steps, Armijo from
        // ls.alpha for the coarse corrections
        MGLevelObject<LevelLineSearch> line_search_mg(min_level, max_level);
        for (auto l: m_levels) {
            options_descent_mg[l] = (l == max_level) ? options_gd : options_gd_coarse;
            const DescentOptions& options = options_descent_mg[l];
            line_search_mg[l] = {make_line_search(options, options.step_rule),
                                 make_line_search(options, StepRule::ARMIJO)};
        }

        fas_solver = std::make_unique<FullApproximationScheme<Functional>>(
            manifold_mg, point_transfer_mg, vector_transport_mg, objective_mg, m_levels,
            options_descent_mg, line_search_mg, options_fas, cond_metric_mg
        );

        observer = make_table_observer<CycleInfo>(simple_table, os, min_level, max_level);
        fas_solver->set_observer(*observer);
        fas_solver->keep_history(keep_history);

        // Execute the cycle on the finest level
        EnergyOracle<System> O_fine(*objective_mg[max_level]);

        // Tilt oracles in the metric of the coarse model; the descent on coarse levels with the gradient in the
        // metric grad_t (type tags: std::type_identity)
        auto run_cycle = [&]<typename TiltOracleType, typename TiltCoarseOracleType>(
            TiltOracleType& T_fine, std::type_identity<TiltCoarseOracleType>)
        {
            auto with_model = [&]<typename CoarseModelType>(std::type_identity<CoarseModelType>) {
                fas_solver->template cycle<TiltOracleType, TiltCoarseOracleType, CoarseModelType,
                                           GrossPitaevskiiCoarseResidual<System>>(
                    O_fine, T_fine, O_fine.get_residual(), x0, m_levels.size() - 1, os
                );
            };
            switch (grad_t) {
                case MetricKind::ENERGY_ADAPTIVE: with_model(std::type_identity<CoarseEnergyOracle<System>>{});    break;
                case MetricKind::MASS:            with_model(std::type_identity<CoarseMassOracle<System>>{});      break;
                case MetricKind::FROBENIUS:       with_model(std::type_identity<CoarseFrobeniusOracle<System>>{}); break;
                default: throw std::invalid_argument("unsupported gradient metric for coarse levels");
            }
        };

        if (metric_t == MetricKind::FROBENIUS) {
            FrobeniusOracle<System> T_fine(*objective_mg[max_level]);
            run_cycle(T_fine, std::type_identity<CoarseFrobeniusOracle<System>>{});
        }
        else if (metric_t == MetricKind::MASS) {
            MassOracle<System> T_fine(*objective_mg[max_level]);
            run_cycle(T_fine, std::type_identity<CoarseMassOracle<System>>{});
        }
        else if (metric_t == MetricKind::ENERGY_ADAPTIVE) {
            throw std::invalid_argument("metric not supported for coarse model");
        }
        else {
            std::abort();
        }
    }

    unsigned n_dofs() const { return builders_mg[max_level]->n_dofs(); }
    unsigned n_level_min() const { return min_level; }
    unsigned n_level_max() const { return max_level; }

    void distribute(Vector<double>& x) const { builders_mg[max_level]->distribute(x); }
    Vector<double> initial_value() const { return builders_mg[max_level]->initial_value(); }

    const auto& history() const {
        Assert(fas_solver, dealii::ExcNotInitialized());
        return fas_solver->history();
    }
    const typename System::MassMatrix& get_M(int level) const { return builders_mg[level]->get_system().get_M(); }
    const typename System::MassMatrix& get_M() const { return builders_mg[max_level]->get_system().get_M(); }
    const auto& get_package(int level) { return builders_mg[level]->get_package(); }
    const auto& get_package() { return builders_mg[max_level]->get_package(); }

private:
    std::vector<unsigned> m_levels;
    unsigned min_level, max_level;
    MGLevelObject<std::unique_ptr<ModelBuilder<System>>> builders_mg;

    MGLevelObject<std::shared_ptr<Functional>> objective_mg;
    MGLevelObject<LevelMetric> cond_metric_mg;
    MGLevelObject<std::shared_ptr<ManifoldBase>>                   manifold_mg;
    MGLevelObject<std::shared_ptr<LinearTransferBase>>             transfer_mg;
    MGLevelObject<std::shared_ptr<ManifoldTransferBase>>           point_transfer_mg;
    MGLevelObject<std::shared_ptr<VectorTransportBase>>            vector_transport_mg;
    MGLevelObject<DescentOptions>                                  options_descent_mg;

    std::unique_ptr<IterationObserver<CycleInfo>>                  observer;

    std::unique_ptr<FullApproximationScheme<Functional>> fas_solver;
    bool has_transfers = false;
};


// -------------------------------------------------------------------------
// Main
// -------------------------------------------------------------------------
// Writes <basename>_coords.bin and one <basename>_iter<k>.bin per iterate (see plot/plot_solution.py)
template <int dim, typename History>
static void output_bin(const History& history, const GrossPitaevskiiPackage<dim>& package, const std::string& basename)
{
    write_support_points(package.get_dofs(), package.get_mapping(), basename + "_coords.bin");

    unsigned iter = 0;
    for (const auto& x : history) {
        write_solution(x, fmt::format("{}_iter{}.bin", basename, iter++));
    }
}


// Option groups of this program
struct ProgramOptions
{
    GPE_Options        gpe;
    DescentOptions     descent;
    DescentOptions     descent_coarse;
    SolverOptions      solver;
    MG_Options         mg;
    FAS_Options        fas;
    CoarseModelOptions coarse_model;
    OutputOptions      output;
};


// Single- or multilevel experiment
template <typename System>
static void run_experiment(const ProgramOptions& opts)
{
    constexpr int dim = System::dimension;
    const unsigned n_levels = opts.mg.n_levels;
    auto potential_v = potential::get_potential<dim>(opts.gpe.potential, opts.gpe.potential_expr);
    const bool keep_history = opts.output.output_bin || opts.output.output_vtk;  // iterates only for the output

    if (opts.coarse_model.metric_t == MetricKind::NONE || opts.mg.v_levels.size() == 1) {
        // Run standard single-level Riemannian gradient descent on the finest level
        auto context = std::visit([&](auto&& arg) {
            return SingleLevelExperiment<System>(arg, n_levels, opts.gpe, opts.solver, opts.descent);
        }, potential_v);

        Vector<double> x0 = context.initial_value();
        context.distribute(x0);

        // Starting value on the sphere
        ellipsoid::retract_by_norm(context.get_M(), x0);

        context.run(x0, MetricKind::ENERGY_ADAPTIVE, keep_history, opts.output.simple_table, std::cout);

        if (opts.output.output_bin) {
            const std::string basename = opts.output.bin_filename.empty()
                ? fmt::format("solution_{}d_sl_b{}_lvl{}", dim, opts.gpe.beta, opts.mg.v_levels.size())
                : opts.output.bin_filename;
            output_bin(context.history(), context.get_package(), basename);
        }
        if (opts.output.output_vtk) {
            const std::string name = opts.output.vtk_filename.empty() ? fmt::format("solution_{}d_sl", dim) : opts.output.vtk_filename;
            output_vtk(context.history(), context.get_package().get_dofs(), fmt::format("{}_lvl{}", name, n_levels),
                       opts.output.output_every);
        }
    }
    else {
        auto context = std::visit([&](auto&& arg) {
            return MultiLevelExperiment<System>(arg, opts.mg.v_levels, opts.gpe, opts.solver);
        }, potential_v);

        context.transfers(opts.coarse_model);

        Vector<double> x0 = context.initial_value();
        context.distribute(x0);

        // Starting value on the sphere
        ellipsoid::retract_by_norm(context.get_M(), x0);

        context.run(x0, opts.coarse_model.metric_t, opts.coarse_model.grad_t, opts.fas, opts.descent,
                    opts.descent_coarse, keep_history, opts.output.simple_table, std::cout);

        if (opts.output.output_bin) {
            // TODO: Additional ML parameters in the default name?  (map for short names, e.g. OPTICAL_LATTICE -> ol)
            const std::string basename = opts.output.bin_filename.empty()
                ? fmt::format("solution_{}d_ml_b{}_lvl{}", dim, opts.gpe.beta, opts.mg.v_levels.size())
                : opts.output.bin_filename;
            output_bin(context.history(), context.get_package(), basename);
        }
        if (opts.output.output_vtk) {
            const std::string name = opts.output.vtk_filename.empty() ? fmt::format("solution_{}d_ml", dim) : opts.output.vtk_filename;
            output_vtk(context.history(), context.get_package().get_dofs(), fmt::format("{}_lvl{}", name, context.n_level_max()),
                       opts.output.output_every);
        }
    }
}


int main(int argc, char* argv[])
{
    try {
        ProgramOptions opts{};
        po::options_description all("Allowed options");
        all.add_options()("help", "produce help message");
        all.add(gpe_cli_options());
        all.add(descent_cli_options());
        all.add(mg_cli_options());
        all.add(inner_cli_options());
        all.add(fas_cli_options());
        all.add(coarse_model_cli_options());
        all.add(output_cli_options());

        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, all), vm);
        po::notify(vm);

        if (vm.contains("help")) {
            std::cout << all << "\n";
            return 0;
        }

        apply_gpe_options(vm, opts.gpe);
        apply_descent_options(vm, opts.descent);
        opts.descent_coarse = opts.descent;
        apply_coarse_descent_options(vm, opts.descent_coarse);

        apply_mg_options(vm, opts.mg);
        apply_inner_options(vm, opts.solver);
        apply_fas_options(vm, opts.fas);
        apply_coarse_model_options(vm, opts.coarse_model);
        apply_output_options(vm, opts.output);

        with_dimension(opts.gpe.dimension, [&]<typename T0>(T0)
        {
            run_experiment<GrossPitaevskiiSystem<T0::value>>(opts);
        });
    }
    catch (std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    catch (...) {
        std::cerr << "Exception of unknown type!\n";
        return 1;
    }
}
