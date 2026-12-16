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
 * space at the subscripted point (detail::project()), and \f$ \tilde y = I_H^h y \f$, \f$ n = \|\tilde y\|_{M_h} \f$.
 * In the paper, \f$ x \f$ is \f$ \phi \f$, \f$ y \f$ is \f$ \psi \f$, the F-metric is the Euclidean metric
 * \f$ \langle a, b \rangle_e = a^\top b \f$, and \f$ \mathcal{P} \f$, \f$ \mathcal{R} \f$ are \f$ P^\phi_\psi \f$,
 * \f$ R^\psi_\phi \f$.
 *
 * A vector transport maps a tangent vector \f$ v \f$ at \f$ y \f$ to \f$ \mathcal{P} v \f$ at \f$ x \f$
 * (vector_prolongation()) and a tangent vector \f$ u \f$ at \f$ x \f$ to \f$ \mathcal{R} u \f$ at \f$ y \f$
 * (vector_restriction()):
 * - ProjectionTransport<K> (Version IV): \f$ \mathcal{P} v = \Pi^K_x I_H^h v \f$,
 *   \f$ \mathcal{R} u = \Pi^K_y I_h^H u \f$, with the projections in the metric @p K, MetricKind::MASS or FROBENIUS;
 * - DifferentialTransport<K> (not a Version of the paper): \f$ \mathcal{P} v = \Pi^K_x \mathrm{D}p(y)[v] \f$ as in
 *   Version III, \f$ \mathcal{R} u = \Pi^K_y \mathrm{D}r(x)[u] \f$;
 * - MassAdjointTransport<G, L> and FrobeniusAdjointTransport<G, L>: \f$ \mathcal{P} v = \Pi^M_x L v \f$ and
 *   \f$ \mathcal{P} v = \Pi^F_x L v \f$, with \f$ L = \mathrm{D}p(y) \f$ or \f$ L = I_H^h \f$ (Prolongation), and
 *   \f$ \mathcal{R} \f$ the adjoint of \f$ \mathcal{P} \f$ in the metric \f$ G \f$ of the coarse model.
 *
 * For ProjectionTransport and DifferentialTransport, \f$ \mathcal{R} \f$ is not the adjoint of \f$ \mathcal{P} \f$:
 * it restricts with \f$ I_h^H \f$ or \f$ \mathrm{D}r(x) \f$, independently of the prolongation.
 *
 * Restriction of the adjoint transports. For \f$ \mathcal{P} v = \Pi^K_x L v \f$ (\f$ K = M \f$ or \f$ F \f$) it is
 * \f[ \mathcal{R} u = \Pi^G_y \, G_H^{-1} L^\top (\Pi^K_x)^\top G_h u , \f]
 * with the matrices \f$ G_h \f$, \f$ G_H \f$ of \f$ G \f$ (\f$ M_h \f$, \f$ M_H \f$ or the identity),
 * \f$ (\Pi^M_x)^\top = I - M_h x x^\top \f$, \f$ (\Pi^F_x)^\top = \Pi^F_x \f$ and \f$ \mathrm{D}p(y)^\top \f$ from
 * ManifoldTransfer::diff_prolongation_transpose(). Reason: \f$ \langle u, \mathcal{P} v \rangle_G = c^\top v \f$ with
 * \f$ c = L^\top (\Pi^K_x)^\top G_h u \f$, and \f$ \langle \Pi^G_y G_H^{-1} c, v \rangle_G = c^\top v \f$ for tangent
 * \f$ v \f$.
 *
 * Two factors are the identity in exact arithmetic and are left out, as in the paper:
 * - \f$ (\Pi^K_x)^\top \f$ for \f$ K = G \f$ and tangent \f$ u \f$;
 * - \f$ \Pi^M_y \f$ for \f$ G = M \f$ and \f$ L = \mathrm{D}p(y) \f$: \f$ M_H^{-1} \mathrm{D}p(y)^\top b \f$ is
 *   tangent for every \f$ b \f$, since \f$ \mathrm{D}p(y)\, y = 0 \f$. \f$ \Pi^F_y \f$ stays for \f$ G = F \f$:
 *   \f$ \mathrm{D}p(y) M_H y \neq 0 \f$ in general.
 *
 * In computation the restriction is the adjoint, and \f$ \mathcal{R} u \f$ tangent, up to tolerances only:
 * \f$ u \f$ is tangent up to round-off (F-gradient) or up to the solve with \f$ M_h \f$ (M-gradient,
 * \f$ M_h^{-1} r \f$ without a projection), and \f$ M_H^{-1} \f$ is an iterative solve.
 *
 * For \f$ K = G \f$ these are Versions V (\f$ L = I_H^h \f$) and III (\f$ L = \mathrm{D}p(y) \f$) of the paper. With
 * \f$ \mathrm{D}p(y)^\top \f$ written out, Version III reads
 * - in the M-metric:
 *   \f$ \mathcal{R} u = \frac1n M_H^{-1} (I_H^h)^\top M_h \big( u - \frac{\tilde y^\top M_h u}{n^2} \tilde y \big) \f$;
 * - in the F-metric:
 *   \f$ \mathcal{R} u = \frac1n \Pi^F_y (I_H^h)^\top \big( u - \frac{\tilde y^\top u}{n^2} M_h \tilde y \big) \f$.
 *
 * With the same prolongation, the M- and the F-metric coarse model have the same correction on the tangent space at
 * \f$ y \f$: for both, \f$ \langle \mathcal{R} \grad f_h(x), v \rangle_G = \mathrm{D}f_h(x)[\mathcal{P} v] \f$. In
 * computation they differ by the errors of the solves with \f$ M_h \f$ and \f$ M_H \f$.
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
        // Linear prolongation of the base point, I_H^h y, and its norm ||I_H^h y||_{M_h}^2
        Vector<double> y_lin(transfer.n_fine()), M_y_lin(transfer.n_fine());
        transfer.to_fine_mesh(y_coarse, y_lin);
        M_fine.vmult(M_y_lin, y_lin);
        const double n_h_sq = y_lin * M_y_lin;

        // (I_H^h)^T (u - (y_lin^T u / n^2) M_h y_lin) / n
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
 * @brief Transport by linear transfer and orthogonal projection in the metric @p K (MetricKind::MASS or FROBENIUS).
 *
 * The restriction injects at the coarse nodes. That suits the M-gradient, the coefficients of a function, but not
 * the F-gradient, an assembled residual whose entries scale with the support of the basis functions. Version IV in
 * the F-metric, K = FROBENIUS with the F-metric model (--transport projection_frobenius), is there for comparison.
 * --transport frobenius is not this transport, but FrobeniusAdjointTransport with \f$ L = I_H^h \f$.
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


/**
 * @brief Transport by the differentials of the point maps and orthogonal projection in the metric @p K.
 *
 * \f$ \mathrm{D}r(x) \f$ restricts by injection, as ProjectionTransport (see there).
 */
template <MetricKind K, typename MatrixType>
class DifferentialTransport : public VectorTransportBase
{
public:
    DifferentialTransport(const ManifoldTransferBase& point_transfer, const MatrixType& M_coarse,
                          const MatrixType& M_fine)
        : M_coarse(M_coarse), M_fine(M_fine), point_transfer(point_transfer)
    {}

    void vector_prolongation(const Vector<double>& x_fine, const Vector<double>& y_coarse,
                             const Vector<double>& v_coarse, Vector<double>& dst) const override
    {
        // Differential Dp(y): T_y S_H -> T_p(y) S_h
        Vector<double> D_py(point_transfer.n_fine());
        point_transfer.diff_prolongation(y_coarse, v_coarse, D_py);

        // K-orthogonal projection onto T_x S_h
        detail::project<K>(x_fine, M_fine, D_py, dst);
    }

    void vector_restriction(const Vector<double>& y_coarse, const Vector<double>& x_fine,
                            const Vector<double>& v_fine, Vector<double>& dst) const override
    {
        // Differential Dr(x): T_x S_h -> T_r(x) S_H
        Vector<double> D_rx(point_transfer.n_coarse());
        point_transfer.diff_restriction(x_fine, v_fine, D_rx);

        // K-orthogonal projection onto T_y S_H
        detail::project<K>(y_coarse, M_coarse, D_rx, dst);
    }

private:
    const MatrixType& M_coarse;
    const MatrixType& M_fine;

    const ManifoldTransferBase& point_transfer;
};


//! The map \f$ L \f$ of the prolongation \f$ \mathcal{P} v = \Pi^K_x L v \f$ of the adjoint transports
enum class Prolongation
{
    DIFFERENTIAL,  // L = Dp(y), the differential of the point prolongation (Version III)
    LINEAR,        // L = I_H^h, the linear prolongation (Version V)
};


namespace detail
{

//! \f$ L v \f$ for a coarse vector @p v: \f$ \mathrm{D}p(y)[v] \f$ (Prolongation::DIFFERENTIAL) or \f$ I_H^h v \f$
//! (LINEAR)
template <Prolongation L>
void prolongate(const LinearTransferBase& transfer, const ManifoldTransferBase& point_transfer,
                const Vector<double>& y_coarse, const Vector<double>& v, Vector<double>& dst)
{
    if constexpr (L == Prolongation::DIFFERENTIAL) {
        point_transfer.diff_prolongation(y_coarse, v, dst);
    }
    else {
        transfer.to_fine_mesh(v, dst);
    }
}

//! The transpose of prolongate(): \f$ L^\top u \f$ for a fine vector @p u
template <Prolongation L>
void prolongate_transpose(const LinearTransferBase& transfer, const ManifoldTransferBase& point_transfer,
                          const Vector<double>& y_coarse, const Vector<double>& u, Vector<double>& dst)
{
    if constexpr (L == Prolongation::DIFFERENTIAL) {
        point_transfer.diff_prolongation_transpose(y_coarse, u, dst);
    }
    else {
        transfer.Tfine(u, dst);
    }
}

/**
 * @brief The tangent vector at \f$ y \f$ that represents the coarse functional @p w in the metric @p G, the last
 * step of the restriction of the adjoint transports: \f$ \Pi^G_y G_H^{-1} w \f$ with \f$ G_H = M_H \f$
 * (MetricKind::MASS, @p M_inv_coarse \f$ = M_H^{-1} \f$) or the identity (FROBENIUS). \f$ \Pi^M_y \f$ is left out
 * for @p L \f$ = \mathrm{D}p(y) \f$ (file comment).
 */
template <MetricKind G, Prolongation L, typename MatrixType, typename InverseMatrixType>
void tangent_representative(const Vector<double>& y_coarse, const MatrixType& M_coarse,
                            const InverseMatrixType& M_inv_coarse, const Vector<double>& w, Vector<double>& dst)
{
    static_assert(G == MetricKind::MASS || G == MetricKind::FROBENIUS, "the M- or the F-metric");

    if constexpr (G == MetricKind::MASS) {
        Vector<double> M_inv_w(w.size());
        M_inv_coarse.vmult(M_inv_w, w);

        if constexpr (L == Prolongation::DIFFERENTIAL) {
            dst = M_inv_w;
        }
        else {
            metric::mass::project_onto_tangent_space(y_coarse, M_coarse, M_inv_w, dst);
        }
    }
    else {
        metric::frobenius::project_onto_tangent_space(y_coarse, M_coarse, w, dst);
    }
}

} // namespace detail


/**
 * @brief Adjoint transport whose prolongation projects in the M-metric, \f$ \mathcal{P} v = \Pi^M_x L v \f$. @p G,
 * MetricKind::MASS or FROBENIUS, is the metric of the adjoint, that of the coarse model; @p L selects
 * \f$ L = \mathrm{D}p(y) \f$ or \f$ L = I_H^h \f$.
 *
 * The restriction of a tangent \f$ u \f$ (derivation in the file comment, with \f$ K = M \f$):
 * - \f$ G = M \f$: \f$ \mathcal{R} u = \Pi^M_y M_H^{-1} L^\top M_h u \f$ (Version V), without \f$ \Pi^M_y \f$ for
 *   \f$ L = \mathrm{D}p(y) \f$ (Version III);
 * - \f$ G = F \f$: \f$ \mathcal{R} u = \Pi^F_y L^\top (I - M_h x x^\top) u \f$.
 */
template <MetricKind G, Prolongation L, typename MatrixType, typename InverseMatrixType>
class MassAdjointTransport : public VectorTransportBase
{
public:
    //! @p M_inv_coarse \f$ = M_H^{-1} \f$ is used for \f$ G = M \f$ only
    MassAdjointTransport(const LinearTransferBase& transfer, const ManifoldTransferBase& point_transfer,
                         const MatrixType& M_coarse, const MatrixType& M_fine, const InverseMatrixType& M_inv_coarse)
        : transfer(transfer), point_transfer(point_transfer)
        , M_coarse(M_coarse), M_fine(M_fine), M_inv_coarse(M_inv_coarse)
    {}

    void vector_prolongation(const Vector<double>& x_fine, const Vector<double>& y_coarse,
                             const Vector<double>& v_coarse, Vector<double>& dst) const override
    {
        Vector<double> Lv(transfer.n_fine());
        detail::prolongate<L>(transfer, point_transfer, y_coarse, v_coarse, Lv);

        metric::mass::project_onto_tangent_space(x_fine, M_fine, Lv, dst);
    }

    void vector_restriction(const Vector<double>& y_coarse, const Vector<double>& x_fine,
                            const Vector<double>& v_fine, Vector<double>& dst) const override
    {
        // 1. (Pi^M_x)^T G_h v, for G = M and tangent v equal to M_h v
        Vector<double> u(transfer.n_fine());

        if constexpr (G == MetricKind::MASS) {
            M_fine.vmult(u, v_fine);
        }
        else {
            metric::mass::project_onto_tangent_space_transpose(x_fine, M_fine, v_fine, u);
        }

        // 2. L^T u
        Vector<double> w(transfer.n_coarse());
        detail::prolongate_transpose<L>(transfer, point_transfer, y_coarse, u, w);

        // 3. Pi^G_y G_H^{-1} w
        detail::tangent_representative<G, L>(y_coarse, M_coarse, M_inv_coarse, w, dst);
    }

private:
    const LinearTransferBase& transfer;
    const ManifoldTransferBase& point_transfer;

    const MatrixType& M_coarse;
    const MatrixType& M_fine;
    const InverseMatrixType& M_inv_coarse;
};


/**
 * @brief Adjoint transport whose prolongation projects in the F-metric, \f$ \mathcal{P} v = \Pi^F_x L v \f$. @p G and
 * @p L as in MassAdjointTransport.
 *
 * The restriction of a tangent \f$ u \f$ (derivation in the file comment, with \f$ K = F \f$):
 * - \f$ G = M \f$: \f$ \mathcal{R} u = \Pi^M_y M_H^{-1} L^\top \Pi^F_x M_h u \f$, without \f$ \Pi^M_y \f$ for
 *   \f$ L = \mathrm{D}p(y) \f$;
 * - \f$ G = F \f$: \f$ \mathcal{R} u = \Pi^F_y L^\top u \f$, Version V or III in the F-metric.
 */
template <MetricKind G, Prolongation L, typename MatrixType, typename InverseMatrixType>
class FrobeniusAdjointTransport : public VectorTransportBase
{
public:
    //! @p M_inv_coarse \f$ = M_H^{-1} \f$ is used for \f$ G = M \f$ only
    FrobeniusAdjointTransport(const LinearTransferBase& transfer, const ManifoldTransferBase& point_transfer,
                              const MatrixType& M_coarse, const MatrixType& M_fine,
                              const InverseMatrixType& M_inv_coarse)
        : transfer(transfer), point_transfer(point_transfer)
        , M_coarse(M_coarse), M_fine(M_fine), M_inv_coarse(M_inv_coarse)
    {}

    void vector_prolongation(const Vector<double>& x_fine, const Vector<double>& y_coarse,
                             const Vector<double>& v_coarse, Vector<double>& dst) const override
    {
        Vector<double> Lv(transfer.n_fine());
        detail::prolongate<L>(transfer, point_transfer, y_coarse, v_coarse, Lv);

        metric::frobenius::project_onto_tangent_space(x_fine, M_fine, Lv, dst);
    }

    void vector_restriction(const Vector<double>& y_coarse, const Vector<double>& x_fine,
                            const Vector<double>& v_fine, Vector<double>& dst) const override
    {
        // 1. (Pi^F_x)^T G_h v, for G = F and tangent v equal to v
        Vector<double> u(transfer.n_fine());

        if constexpr (G == MetricKind::MASS) {
            Vector<double> Mv(transfer.n_fine());
            M_fine.vmult(Mv, v_fine);
            metric::frobenius::project_onto_tangent_space_transpose(x_fine, M_fine, Mv, u);
        }
        else {
            u = v_fine;
        }

        // 2. L^T u
        Vector<double> w(transfer.n_coarse());
        detail::prolongate_transpose<L>(transfer, point_transfer, y_coarse, u, w);

        // 3. Pi^G_y G_H^{-1} w
        detail::tangent_representative<G, L>(y_coarse, M_coarse, M_inv_coarse, w, dst);
    }

private:
    const LinearTransferBase& transfer;
    const ManifoldTransferBase& point_transfer;

    const MatrixType& M_coarse;
    const MatrixType& M_fine;
    const InverseMatrixType& M_inv_coarse;
};

} // namespace rmo::gpe

#endif //RMO_GPE_TRANSPORT_H
