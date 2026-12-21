#ifndef RMO_GPE_TRANSPORT_H
#define RMO_GPE_TRANSPORT_H

#include <rmo/gpe/manifold.h>
#include <rmo/gpe/metric.h>

#include <rmo/ropt/transport.h>
#include <rmo/option_types.h>

/**
 * @file
 * @brief Transfers between the fine and coarse unit-mass spheres \f$ \mathcal{S}_h \f$, \f$ \mathcal{S}_H \f$: the point
 * maps of ManifoldTransfer and the vector transports implementing VectorTransportBase.
 *
 * Notation: \f$ x \in \mathcal{S}_h \f$ is the fine and \f$ y \in \mathcal{S}_H \f$ the coarse point (arguments
 * `x_fine`, `y_coarse`); \f$ I_H^h \f$ and \f$ I_h^H \f$ are the prolongation and restriction of the
 * LinearTransferBase, \f$ \Pi^M \f$ and \f$ \Pi^F \f$ the \f$ M \f$- and F-orthogonal projections onto the tangent
 * space at the subscripted point (metric::mass::project_onto_tangent_space(),
 * metric::frobenius::project_onto_tangent_space()). The Versions are those of the paper, section
 * "Gross--Pitaevskii problem", "Vector transfer operators", where \f$ x \f$ is \f$ \phi \f$, \f$ y \f$ is
 * \f$ \psi \f$, the F-metric is the Euclidean metric \f$ e \f$, and \f$ \mathcal{P} \f$, \f$ \mathcal{R} \f$ are
 * \f$ P^\phi_\psi \f$, \f$ R^\psi_\phi \f$.
 *
 * A vector transport maps a tangent vector \f$ v \f$ at \f$ y \f$ to \f$ \mathcal{P} v \f$ at \f$ x \f$
 * (vector_prolongation()) and a tangent vector \f$ u \f$ at \f$ x \f$ to \f$ \mathcal{R} u \f$ at \f$ y \f$
 * (vector_restriction()):
 * - ProjectionTransport<K>, Version IV: \f$ \mathcal{P} v = \Pi^K_x I_H^h v \f$,
 *   \f$ \mathcal{R} u = \Pi^K_y I_h^H u \f$;
 * - MassAdjointTransport<G> (\f$ K = M \f$) and FrobeniusAdjointTransport<G> (\f$ K = F \f$), Version V:
 *   \f$ \mathcal{P} v = \Pi^K_x I_H^h v \f$, and \f$ \mathcal{R} \f$ the adjoint of \f$ \mathcal{P} \f$ in the
 *   metric \f$ G \f$ of the coarse model,
 *   \f[ \mathcal{R} u = \Pi^G_y \, G_H^{-1} (I_H^h)^\top (\Pi^K_x)^\top G_h u \f]
 *   with \f$ G_h \f$, \f$ G_H \f$ = \f$ M_h \f$, \f$ M_H \f$ or the identity. For \f$ K = G \f$ and tangent
 *   \f$ u \f$, \f$ (\Pi^K_x)^\top G_h u = G_h u \f$, so the code leaves out \f$ (\Pi^K_x)^\top \f$.
 *   \f$ \mathcal{R} u \f$ is tangent up to round-off. For \f$ G = M \f$, \f$ \mathcal{R} \f$ is the adjoint only up
 *   to the solve with \f$ M_H \f$; for \f$ K = G = M \f$, also up to the solve with \f$ M_h \f$ that makes the
 *   M-gradient \f$ u \f$ tangent.
 *
 * Where \f$ (I_H^h)^\top M_h I_H^h = M_H \f$ on coarse vectors that vanish at the constrained DoFs, the adjoint
 * transports are also Version III, which has \f$ \mathrm{D}p(y)[v] \f$ (ManifoldTransfer::diff_prolongation()) in
 * place of \f$ I_H^h v \f$. For such a unit \f$ y \f$ and tangent \f$ v \f$,
 * \f$ \|I_H^h y\|_{M_h}^2 = y^\top M_H y = 1 \f$ and \f$ (I_H^h y)^\top M_h I_H^h v = y^\top M_H v = 0 \f$, so
 * \f$ \mathrm{D}p(y)[v] = I_H^h v \f$. The consistent mass matrices of nested meshes satisfy the identity if the
 * quadrature is exact for products of two basis functions. The quadrature of the runs is, for FE_Q and P1
 * (staging/test/operator.cc), but not for FE_SimplexP_Bubbles (GrossPitaevskiiPackage).
 *
 * For the adjoint transports, the M- and the F-metric coarse model with the same \f$ \mathcal{P} \f$ coincide (the
 * paper's Proposition "Metric-independence of the coarse model").
 */
namespace rmo::gpe
{

namespace detail
{

//! @p v projected onto \f$ T_x \mathcal{S} \f$, orthogonally in the metric @p K (MetricKind::MASS or FROBENIUS):
//! metric::mass or metric::frobenius::project_onto_tangent_space()
template <MetricKind K, typename MatrixType>
void project(const Vector<double>& x, const MatrixType& M, const Vector<double>& v, Vector<double>& dst)
{
    static_assert(K == MetricKind::MASS || K == MetricKind::FROBENIUS, "projection in the M- or the F-metric");

    if constexpr (K == MetricKind::MASS) {
        metric::mass::project_onto_tangent_space(x, M, v, dst);
    }
    else {
        metric::frobenius::project_onto_tangent_space(x, M, v, dst);
    }
}

} // namespace detail


/** @brief Point maps \f$ r \f$, \f$ p \f$ between the spheres and their differentials (metric-independent). */
template <typename MatrixType>
class ManifoldTransfer : public ManifoldTransferBase
{
public:
    ManifoldTransfer(const LinearTransferBase& transfer,
                     const MatrixType& M_coarse,
                     const MatrixType& M_fine)
        : ManifoldTransferBase(transfer), M_coarse(M_coarse), M_fine(M_fine)
    {}

    /** @brief \f$ y = r(x) = I_h^H x / \|I_h^H x\|_{M_H} \f$ */
    void restriction(const Vector<double>& x_fine, Vector<double>& y_coarse) const override
    {
        transfer.to_coarse_mesh(x_fine, y_coarse);

        ellipsoid::retract_by_norm(M_coarse, y_coarse);
    }

    /** @brief \f$ x = p(y) = I_H^h y / \|I_H^h y\|_{M_h} \f$ */
    void prolongation(const Vector<double>& y_coarse, Vector<double>& x_fine) const override
    {
        transfer.to_fine_mesh(y_coarse, x_fine);

        ellipsoid::retract_by_norm(M_fine, x_fine);
    }

    /**
     * @brief Differential of \f$ r \f$ at @p x_fine in the direction \f$ v \in T_x \mathcal{S}_h \f$, with
     * \f$ \tilde x = I_h^H x \f$, \f$ v_H = I_h^H v \f$ and \f$ n = \|\tilde x\|_{M_H} \f$:
     * \f[ \mathrm{D}r(x)[v] = \frac{1}{n} \Big( v_H - \frac{\tilde x^\top M_H v_H}{n^2} \, \tilde x \Big) \f]
     */
    void diff_restriction(const Vector<double>& x_fine, const Vector<double>& v, Vector<double>& dst) const override
    {
        // Linear restriction of the base point: I_h^H x
        Vector<double> x_lin(transfer.n_coarse());
        transfer.to_coarse_mesh(x_fine, x_lin);

        // Norm of the linear point: ||x_lin||_{M_H}^2
        Vector<double> M_x_lin(transfer.n_coarse());
        M_coarse.vmult(M_x_lin, x_lin);
        const double n_H_sq = x_lin * M_x_lin;
        const double n_H = std::sqrt(n_H_sq);

        // Linear restriction of the tangent vector: I_h^H(v)
        Vector<double> v_H(transfer.n_coarse());
        transfer.to_coarse_mesh(v, v_H);

        // Inner product: (I_h^H x)^T M_H (I_h^H v)
        Vector<double> M_v_H(transfer.n_coarse());
        M_coarse.vmult(M_v_H, v_H);
        const double inner_prod = x_lin * M_v_H;

        // Final assembly
        dst = v_H;
        dst.add(-inner_prod / n_H_sq, x_lin);
        dst /= n_H;
    }

    /**
     * @brief Differential of \f$ p \f$ at @p y_coarse in the direction \f$ v \in T_y \mathcal{S}_H \f$, with
     * \f$ \tilde y = I_H^h y \f$, \f$ v_h = I_H^h v \f$ and \f$ n = \|\tilde y\|_{M_h} \f$:
     * \f[ \mathrm{D}p(y)[v] = \frac{1}{n} \Big( v_h - \frac{\tilde y^\top M_h v_h}{n^2} \, \tilde y \Big) \f]
     */
    void diff_prolongation(const Vector<double>& y_coarse, const Vector<double>& v, Vector<double>& dst) const override
    {
        // 1. Linear prolongation of the base point: I_H^h y
        Vector<double> y_lin(transfer.n_fine());
        transfer.to_fine_mesh(y_coarse, y_lin);

        // 2. Norm of the linear point: ||y_lin||_{M_h}^2
        Vector<double> M_y_lin(transfer.n_fine());
        M_fine.vmult(M_y_lin, y_lin);
        const double n_h_sq = y_lin * M_y_lin;
        const double n_h = std::sqrt(n_h_sq);

        // 3. Linear prolongation of the tangent vector: I_H^h(v)
        Vector<double> v_h(transfer.n_fine());
        transfer.to_fine_mesh(v, v_h);

        // 4. Inner product: (I_H^h y)^T M_h (I_H^h v)
        Vector<double> M_v_h(transfer.n_fine());
        M_fine.vmult(M_v_h, v_h);
        const double inner_prod = y_lin * M_v_h;

        // 5. Final assembly
        dst = v_h;
        dst.add(-inner_prod / n_h_sq, y_lin);
        dst /= n_h;
    }

    /**
     * @brief Transpose of diff_prolongation() at @p y_coarse, applied to a fine vector @p u.
     *
     * diff_prolongation() is the product \f$ \mathrm{D}p(y) = \frac{1}{n} \big( I - \frac{1}{n^2} \tilde y
     * \tilde y^\top M_h \big) I_H^h \f$. Transposing each factor and reversing their order gives
     * \f[ \mathrm{D}p(y)^\top u = \frac{1}{n} (I_H^h)^\top \Big( u - \frac{\tilde y^\top u}{n^2} \, M_h \tilde y
     * \Big) . \f]
     */
    void diff_prolongation_transpose(const Vector<double>& y_coarse, const Vector<double>& u,
                                     Vector<double>& dst) const override
    {
        // Linear prolongation of the base point, I_H^h y, and its squared norm ||I_H^h y||_{M_h}^2
        Vector<double> y_lin(transfer.n_fine()), M_y_lin(transfer.n_fine());
        transfer.to_fine_mesh(y_coarse, y_lin);
        M_fine.vmult(M_y_lin, y_lin);
        const double n_h_sq = y_lin * M_y_lin;

        Vector<double> u_h(u);
        u_h.add(-(y_lin * u) / n_h_sq, M_y_lin);
        transfer.Tfine(u_h, dst);
        dst /= std::sqrt(n_h_sq);
    }

private:
    const MatrixType& M_coarse;
    const MatrixType& M_fine;
};

/**
 * @brief Version IV: linear transfer and orthogonal projection in the metric @p K (MetricKind::MASS or FROBENIUS).
 *
 * The restriction injects at the coarse nodes. This suits the M-gradient, whose entries are the coefficients of a
 * function. It does not suit the F-gradient, an assembled residual whose entries scale with the support of the basis
 * functions: K = FROBENIUS with the F-metric model is for comparison only.
 */
template <MetricKind K, typename MatrixType>
class ProjectionTransport : public VectorTransportBase
{
public:
    ProjectionTransport(const LinearTransferBase& transfer, const MatrixType& M_coarse, const MatrixType& M_fine)
        : M_coarse(M_coarse), M_fine(M_fine), transfer(transfer)
    {}

    void vector_prolongation(const Vector<double>& x_fine,
                             [[maybe_unused]] const Vector<double>& y_coarse,
                             const Vector<double>& v_coarse,
                             Vector<double>& dst) const override
    {
        // Tangent vector interpolated to fine ambient space
        Vector<double> Iv(transfer.n_fine());
        transfer.to_fine_mesh(v_coarse, Iv);

        // K-orthogonal projection onto T_x S_h
        detail::project<K>(x_fine, M_fine, Iv, dst);
    }

    void vector_restriction(const Vector<double>& y_coarse,
                            [[maybe_unused]] const Vector<double>& x_fine,
                            const Vector<double>& v_fine,
                            Vector<double>& dst) const override
    {
        // Tangent vector restricted to coarse ambient space
        Vector<double> Iv(transfer.n_coarse());
        transfer.to_coarse_mesh(v_fine, Iv);

        // K-orthogonal projection onto T_y S_H
        detail::project<K>(y_coarse, M_coarse, Iv, dst);
    }

private:
    const MatrixType& M_coarse;
    const MatrixType& M_fine;

    const LinearTransferBase& transfer;
};


namespace detail
{

/**
 * @brief The tangent vector at \f$ y \f$ that represents the coarse functional @p w in the metric @p G, the last
 * step of the restriction of the adjoint transports: \f$ \Pi^G_y G_H^{-1} w \f$ with \f$ G_H = M_H \f$
 * (MetricKind::MASS, @p M_inv_coarse \f$ = M_H^{-1} \f$) or the identity (FROBENIUS).
 */
template <MetricKind G, typename MatrixType, typename InverseMatrixType>
void tangent_representative(const Vector<double>& y_coarse, const MatrixType& M_coarse,
                            const InverseMatrixType& M_inv_coarse, const Vector<double>& w, Vector<double>& dst)
{
    static_assert(G == MetricKind::MASS || G == MetricKind::FROBENIUS, "the M- or the F-metric");

    if constexpr (G == MetricKind::MASS) {
        Vector<double> M_inv_w(w.size());
        M_inv_coarse.vmult(M_inv_w, w);
        metric::mass::project_onto_tangent_space(y_coarse, M_coarse, M_inv_w, dst);
    }
    else {
        metric::frobenius::project_onto_tangent_space(y_coarse, M_coarse, w, dst);
    }
}

} // namespace detail


/**
 * @brief Adjoint transport whose prolongation projects in the M-metric, \f$ \mathcal{P} v = \Pi^M_x I_H^h v \f$
 * (Version V, see the file comment).
 *
 * The restriction of a tangent \f$ u \f$ (the file comment with \f$ K = M \f$):
 * - \f$ G = M \f$: \f$ \mathcal{R} u = \Pi^M_y M_H^{-1} (I_H^h)^\top M_h u \f$;
 * - \f$ G = F \f$: \f$ \mathcal{R} u = \Pi^F_y (I_H^h)^\top (I - M_h x x^\top) u \f$.
 *
 * @tparam G The metric of the adjoint, that of the coarse model: MetricKind::MASS or FROBENIUS.
 */
template <MetricKind G, typename MatrixType, typename InverseMatrixType>
class MassAdjointTransport : public VectorTransportBase
{
public:
    //! @p M_inv_coarse \f$ = M_H^{-1} \f$ is used for \f$ G = M \f$ only
    MassAdjointTransport(const LinearTransferBase& transfer, const MatrixType& M_coarse, const MatrixType& M_fine,
                         const InverseMatrixType& M_inv_coarse)
        : transfer(transfer), M_coarse(M_coarse), M_fine(M_fine), M_inv_coarse(M_inv_coarse)
    {}

    void vector_prolongation(const Vector<double>& x_fine, [[maybe_unused]] const Vector<double>& y_coarse,
                             const Vector<double>& v_coarse, Vector<double>& dst) const override
    {
        Vector<double> Iv(transfer.n_fine());
        transfer.to_fine_mesh(v_coarse, Iv);

        metric::mass::project_onto_tangent_space(x_fine, M_fine, Iv, dst);
    }

    void vector_restriction(const Vector<double>& y_coarse, const Vector<double>& x_fine,
                            const Vector<double>& v_fine, Vector<double>& dst) const override
    {
        // 1. (Pi^M_x)^T G_h v; for G = M and tangent v this is M_h v
        Vector<double> u(transfer.n_fine());

        if constexpr (G == MetricKind::MASS) {
            M_fine.vmult(u, v_fine);
        }
        else {
            metric::mass::project_onto_tangent_space_transpose(x_fine, M_fine, v_fine, u);
        }

        // 2. (I_H^h)^T u
        Vector<double> w(transfer.n_coarse());
        transfer.Tfine(u, w);

        // 3. Pi^G_y G_H^{-1} w
        detail::tangent_representative<G>(y_coarse, M_coarse, M_inv_coarse, w, dst);
    }

private:
    const LinearTransferBase& transfer;

    const MatrixType& M_coarse;
    const MatrixType& M_fine;
    const InverseMatrixType& M_inv_coarse;
};


/**
 * @brief Adjoint transport whose prolongation projects in the F-metric, \f$ \mathcal{P} v = \Pi^F_x I_H^h v \f$
 * (Version V, see the file comment).
 *
 * The restriction of a tangent \f$ u \f$ (the file comment with \f$ K = F \f$):
 * - \f$ G = M \f$: \f$ \mathcal{R} u = \Pi^M_y M_H^{-1} (I_H^h)^\top \Pi^F_x M_h u \f$;
 * - \f$ G = F \f$: \f$ \mathcal{R} u = \Pi^F_y (I_H^h)^\top u \f$.
 *
 * @tparam G As in MassAdjointTransport.
 */
template <MetricKind G, typename MatrixType, typename InverseMatrixType>
class FrobeniusAdjointTransport : public VectorTransportBase
{
public:
    //! @p M_inv_coarse \f$ = M_H^{-1} \f$ is used for \f$ G = M \f$ only
    FrobeniusAdjointTransport(const LinearTransferBase& transfer, const MatrixType& M_coarse,
                              const MatrixType& M_fine, const InverseMatrixType& M_inv_coarse)
        : transfer(transfer), M_coarse(M_coarse), M_fine(M_fine), M_inv_coarse(M_inv_coarse)
    {}

    void vector_prolongation(const Vector<double>& x_fine, [[maybe_unused]] const Vector<double>& y_coarse,
                             const Vector<double>& v_coarse, Vector<double>& dst) const override
    {
        Vector<double> Iv(transfer.n_fine());
        transfer.to_fine_mesh(v_coarse, Iv);

        metric::frobenius::project_onto_tangent_space(x_fine, M_fine, Iv, dst);
    }

    void vector_restriction(const Vector<double>& y_coarse, const Vector<double>& x_fine,
                            const Vector<double>& v_fine, Vector<double>& dst) const override
    {
        // 1. (Pi^F_x)^T G_h v; for G = F and tangent v this is v
        Vector<double> u(transfer.n_fine());

        if constexpr (G == MetricKind::MASS) {
            Vector<double> Mv(transfer.n_fine());
            M_fine.vmult(Mv, v_fine);
            metric::frobenius::project_onto_tangent_space_transpose(x_fine, M_fine, Mv, u);
        }
        else {
            u = v_fine;
        }

        // 2. (I_H^h)^T u
        Vector<double> w(transfer.n_coarse());
        transfer.Tfine(u, w);

        // 3. Pi^G_y G_H^{-1} w
        detail::tangent_representative<G>(y_coarse, M_coarse, M_inv_coarse, w, dst);
    }

private:
    const LinearTransferBase& transfer;

    const MatrixType& M_coarse;
    const MatrixType& M_fine;
    const InverseMatrixType& M_inv_coarse;
};

} // namespace rmo::gpe

#endif //RMO_GPE_TRANSPORT_H
