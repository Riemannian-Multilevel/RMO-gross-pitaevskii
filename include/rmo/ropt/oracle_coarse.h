#ifndef RMO_ROPT_ORACLE_COARSE_H
#define RMO_ROPT_ORACLE_COARSE_H

#include <rmo/ropt/oracle.h>
#include <rmo/ropt/residual.h>
#include <rmo/ropt/manifold.h>
#include <rmo/ropt/transport.h>

#include <deal.II/base/timer.h>

#include <concepts>

/**
 * @file
 * @brief CoarseOracleBase: the problem-independent part of the coarse models of FullApproximationScheme, and the
 * concepts of the coarse oracles and coarse residuals.
 */
namespace rmo
{

//! Points, gradients and correction of the current coarse model, see CoarseOracleBase::update_model().
// TODO: keep track of fine vector for consistency
struct CoarseState
{
    Vector<double> x;             // fine point
    Vector<double> y;             // restricted point (base point for coarse model)
    Vector<double> x_grad;        // fine gradient
    Vector<double> x_grad_restr;  // restricted gradient
    Vector<double> Gw;            // correction: Gw^T v = <w, v>_G for v in the tangent space at y (G symmetric)

    CoarseState(unsigned n_fine, unsigned n_coarse)
        : x(n_fine)
        , y(n_coarse)
        , x_grad(n_fine)
        , x_grad_restr(n_coarse)
        , Gw(n_coarse)
    {}
};


/**
 * @brief Problem-independent part of the coarse model: from a fine and a coarse tilt oracle (with the same
 * metric \f$ G \f$) and the transfers, update_model() computes the restricted point \f$ y = r(x) \f$ and the
 * correction \f$ w = \grad f_H(y) - \mathcal{R} \grad f_h(x) \f$ of the coarse oracles. The coarse models depend
 * on \f$ w \f$ only through \f$ \langle w, v \rangle_G \f$ for \f$ v \f$ in the tangent space at \f$ y \f$, so
 * the state stores a vector CoarseState::Gw with \f$ \mathrm{Gw}^\top v = (G w)^\top v \f$ for tangent \f$ v \f$.
 *
 * \f$ G \grad f_H(y) \f$ is not computed: by the definition of the Riemannian gradient,
 * \f$ \langle \grad f_H(y), v \rangle_G = \mathrm{D}f_H(y)[v] \f$ for tangent \f$ v \f$, so the Euclidean derivative
 * (OracleBase::differential()) takes its place in CoarseState::Gw. A solve for \f$ \grad f_H(y) \f$ would need
 * an error that vanishes with \f$ \mathcal{R} \grad f_h(x) \f$, while its right-hand side, the coarse residual
 * at \f$ y \f$, does not vanish.
 */
class CoarseOracleBase
{
public:
    CoarseOracleBase(OracleBase &T_fine,
                     OracleBase &T_coarse,
                     const ManifoldBase &coarse_manifold,
                     const ManifoldTransferBase &point_transfer,
                     const VectorTransportBase  &vector_transport)
    // Problem evaluation
        : T_fine(T_fine), T_coarse(T_coarse)
        , coarse_manifold(coarse_manifold)
        , n_fine(T_fine.n_dofs())
        , n_coarse(T_coarse.n_dofs())

    // Grid transfer
        , point_transfer(point_transfer)
        , vector_transport(vector_transport)

    // Coarse parameter initialization
        , m_state(n_fine, n_coarse)
    {
        AssertThrow(T_fine.metric().kind() == T_coarse.metric().kind(),
            dealii::ExcInternalError("non-corresponding metrics for coarse and fine oracle types"));
    }

    // Compute parameters for coarse model
    // Note that unlike the coarse models - which take a coarse vector as argument - this takes a fine vector.
    // The model is given by y and G w, built from the Euclidean derivative of the coarse objective at y and the
    // restricted fine gradient (see the class comment).

    void update_model(const Vector<double>& x_fine)
    {
        AssertDimension(x_fine.size(), n_fine);
        m_state.x = x_fine;
        // TODO: Underlying state of T_fine assumed to match x (OracleBase::update -> GrossPitaevskiiSystem::update)

        // Compute base point for coarse model
#ifdef CPU_TIME
        std::cerr << "[" << timer.cpu_time() << "] coarse: point transfer\n";
#endif
        point_transfer.restriction(m_state.x, m_state.y);
        AssertDimension(m_state.y.size(), n_coarse);

#ifdef CPU_TIME
        std::cerr << "[" << timer.cpu_time() << "] coarse: assemble matrix\n";
#endif
        T_coarse.update(m_state.y);

        // Compute fine (F or M)-gradient
#ifdef CPU_TIME
        std::cerr << "[" << timer.cpu_time() << "] coarse: " << T_fine.id() << "-fine gradient\n";
#endif
        // inner solves with the tolerances of the functional's inverses, relative to the right-hand side
        T_fine.gradient(m_state.x, m_state.x_grad);

        AssertDimension(m_state.x_grad.size(), n_fine);

        // Compute restricted (F or M)-gradient
#ifdef CPU_TIME
        std::cerr << "[" << timer.cpu_time() << "] coarse: M-vector restriction\n";
#endif
        vector_transport.vector_restriction(m_state.y, m_state.x, m_state.x_grad, m_state.x_grad_restr);
        AssertDimension(m_state.x_grad_restr.size(), n_coarse);

        // Compute correction term: Gw^T v = Df_H(y)[v] - <R grad f_h(x), v>_G for v in the tangent space at y
#ifdef CPU_TIME
        std::cerr << "[" << timer.cpu_time() << "] coarse: " << T_coarse.id() << "-coarse differential\n";
#endif
        T_coarse.differential(m_state.y, m_state.Gw);
        AssertDimension(m_state.Gw.size(), n_coarse);

        // A state-dependent G (e.g. A(y)) refers to the point of the last update: T_coarse.update(y) above
        Vector<double> G_x_grad_restr(n_coarse);
        T_coarse.metric().apply(G_x_grad_restr, m_state.x_grad_restr);
        m_state.Gw.add(-1.0, G_x_grad_restr);
    }

    //! Metric of the coarse model, i.e. of the coarse tilt oracle
    const MetricBase& metric() const { return T_coarse.metric(); }

    void set_timer(const dealii::Timer& timer_new) const { timer = timer_new; }
    const CoarseState& get_state() const { return m_state; }

    const OracleBase& fine() const { return T_fine; }  // fine tilt oracle
    OracleBase& fine() { return T_fine; }

    const OracleBase& coarse() const { return T_coarse; }  // coarse tilt oracle
    OracleBase& coarse() { return T_coarse; }

    const ManifoldBase& manifold() const { return coarse_manifold; }


protected:
    // Coarse and fine level evaluation for correction vector w
    OracleBase &T_fine, &T_coarse;
    const ManifoldBase &coarse_manifold;
    unsigned n_fine, n_coarse;

    // Operators for transferring solutions and gradients
    const ManifoldTransferBase &point_transfer;
    const VectorTransportBase  &vector_transport;

    // Coarse model parameters
    CoarseState m_state;

    // Benchmarking
    mutable dealii::Timer timer;
};


// Contract for the coarse oracles handed to FullApproximationScheme::cycle():
// an OracleBase built on top of the problem-independent CoarseOracleBase.
template <typename T>
concept CoarseOracle = std::derived_from<T, OracleBase>
                    && std::constructible_from<T, CoarseOracleBase&>;

// Contract for the residual of a coarse model, built by FullApproximationScheme::cycle() from the coarse
// model and the functional of the coarse level
template <typename T, typename Functional>
concept CoarseResidual = std::derived_from<T, ResidualBase>
                      && std::constructible_from<T, const CoarseOracleBase&, const Functional&>;

} // namespace rmo

#endif //RMO_ROPT_ORACLE_COARSE_H
