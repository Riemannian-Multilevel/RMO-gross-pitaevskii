//
// Created by Ferdinand Vanmaele on 12.01.26.
//

#ifndef RMO_OPTION_TYPES_H
#define RMO_OPTION_TYPES_H

#include <optional>
#include <string>
#include <vector>

/**
 * @file
 * @brief Option types of the solvers and the Gross-Pitaevskii problem: enums and option structs, filled from the
 * command line by option.h.
 */
namespace rmo
{

// TODO: consistent naming of classes
// Every ordering should be compatible to (geometric) multigrid
enum class Ordering
{
    DEFAULT,
    RANDOM,
    CUTHILL_MCKEE,
    KING,
    MIN_DEG
};

enum class BoundaryCondition
{
    NEUMANN,
    DIRICHLET
};

enum class MeshKind
{
    QUADRILATERAL,
    SIMPLEX
};

enum class SolverMethod
{
    GMRES,
    MINRES,
    CG
};

enum class Precondition
{
    NONE,
    DIAGONAL,
    SPARSE_ILU,
    AMG
};

// TODO: Merge CoarseMetric + SmoothKind -> MetricKind
//       -> use two instances for smoother metric and coarse metric
enum class MetricKind
{
    NONE,   // Galerkin condition not fulfilled
    FROBENIUS,
    MASS,
    ENERGY_ADAPTIVE
};

// ----- Option structures
struct DescentOptions
{
    double tol_lambda;          // tolerance for rayleigh quotients
    double tol_residual;        // tolerance for M-residual
    double step_size;           // fixed step-size used in iteration steps
    unsigned int max_iter;      // maximum GD iterations
    bool line_search;           // determine step-size by line search

    struct LineSearchOptions
    {
        unsigned int max_iter;    // maximum line search iterations
        double alpha;             // starting step-size for backtracking
        double beta;              // reduction factor for backtracking
        double sigma;             // factor for sufficient decrease
        double min;               // minimum step-size taken
    } ls;
};

// Options of one inner solver. A problem can give one of its systems another tolerance, see with_tol_inner()
struct SolverOptions
{
    unsigned int max_inner;     // maximum sparse solver iterations
    double tol_inner;           // relative tolerance for inner solver
    SolverMethod solver;        // method for solving sparse linear equations
    Precondition precond;       // preconditioner for solving sparse linear equations
};

//! @p options with the relative tolerance @p tol_inner, for the inner solver of one system
inline SolverOptions with_tol_inner(SolverOptions options, const double tol_inner)
{
    options.tol_inner = tol_inner;
    return options;
}

struct MG_Options
{
    //bool multilevel;
    unsigned int n_levels;      // number of levels for global refinement
    //unsigned int min_level;     // minimum level for multilevel algorithms
    //unsigned int max_level;     // maximum level for multilevel algorithms
    std::vector<unsigned> v_levels;
};

// Parameters of the FAS cycle itself, which is problem-independent;
// choice of oracles and transfer operators is problem-specific, see e.g. gpe::CoarseModelOptions
struct FAS_Options
{
    double kappa;           // weight for ratio of restricted and coarse gradient
    double eps;             // minimum norm of restricted gradient
    // Minimum number of fine steps between two coarse steps; the first step of a cycle may be a coarse
    // step. 0 allows coarse steps in succession; the convergence proof (no two consecutive coarse steps)
    // then no longer applies.
    unsigned coarse_every;
    bool coarse_energy_adaptive;  // solve coarse model with energy-adaptive gradient descent
};

// Output of solutions, independent of the problem
struct OutputOptions
{
    bool output_bin;              // write all iterates in binary format
    std::string bin_filename;     // base name of binary files (empty: default name)
    bool output_vtk;              // write solutions in VTK format
    std::string vtk_filename;     // base name of VTK files (empty: default name)
    unsigned output_every;        // also write every k-th and the final iterate as a VTK series (0: final iterate only)
    bool simple_table;            // write the iterates as rows of one table as they are computed (SimpleTableObserver)
};




// ---------- Gross-Pitaevskii problem ----------
namespace gpe
{

enum class Potential
{
    ZERO,
    CONSTANT,
    SQUARE,
    OPTICAL_LATTICE,
    EXPRESSION      // muparser expression, see GPE_Options::potential_expr
};

// Starting value of the iteration, see ModelBuilder::initial_value()
enum class InitialValue
{
    CONSTANT,   // x = value (default 1)
    COSINE,     // cosine bump of radius r (default: domain radius), see CosineBump
    RANDOM      // uniform in [0.5, 1.5]
};

struct GPE_Options
{
    int dimension;          // dimension of domain
    int degree;             // degree of shape functions
    double radius;          // radius of the cube (square, line) domain
    double beta;            // factor for the non-linear term in GPE
    Ordering order;         // ordering for degrees of freedom
    BoundaryCondition bc;   // problem boundary conditions (dirichlet or neumann)
    MeshKind mesh_kind;     // subdivide the grid into simplices or quadrilaterals
    Potential potential;    // used potential V for matrix M_V
    std::string potential_expr;  // expression for Potential::EXPRESSION, in the coordinates x[,y[,z]]
    InitialValue initial;   // type of starting point
    std::optional<double> initial_arg;  // value (CONSTANT) or radius (COSINE); empty: default
    unsigned seed;          // seed of the random engines, e.g. of initial_value()
    double tol_inner_A;     // tolerance of the solves with A(x), relative to the right-hand side; the other
                            // solves use SolverOptions::tol_inner
};

// Values of --transport (gpe/transport.h). _FROBENIUS: the prolongation projects in the F-metric, otherwise in the
// M-metric. <G, L>: prolongation with the map L (Dp = Dp(y), Version III; I = I_H^h, Version V), restriction its
// adjoint in the metric G of the coarse model, --metric. The others restrict by injection, which suits the M-gradient
// but not the F-gradient (ProjectionTransport).
enum class Transport
{
    FROBENIUS,                      // same as ADJOINT_RESTRICTION_FROBENIUS
    MASS,                           // ProjectionTransport<M>, Version IV
    DIFFERENTIAL,                   // DifferentialTransport<M>: prolongation of Version III, restriction Pi^M Dr(x)
    ADJOINT_RESTRICTION,            // MassAdjointTransport<G, I>; G = M: Version V
    ADJOINT_DIFFERENTIAL,           // MassAdjointTransport<G, Dp>; G = M: Version III
    ADJOINT_RESTRICTION_FROBENIUS,  // FrobeniusAdjointTransport<G, I>; G = F: Version V in the F-metric
    ADJOINT_DIFFERENTIAL_FROBENIUS, // FrobeniusAdjointTransport<G, Dp>; G = F: Version III in the F-metric
    DIFFERENTIAL_FROBENIUS,         // DifferentialTransport<F>
    PROJECTION_FROBENIUS,           // ProjectionTransport<F>; with the F-metric model: Version IV in the F-metric
};


// Selection of the multilevel components for the GP problem (main_coarse.cc)
// TODO: MetricKind is still defined in rmo (used by MetricBase::kind)
struct CoarseModelOptions
{
    MetricKind metric_t;    // type of coarse oracle (shift metric, gradient metric); NONE: single-level
    MetricKind smooth_t;    // type of fine oracle (gradient descent on fine level)
    Transport transport_t;  // type of vector transport
};

} // namespace gpe

} // namespace rmo

#endif //RMO_OPTION_TYPES_H
