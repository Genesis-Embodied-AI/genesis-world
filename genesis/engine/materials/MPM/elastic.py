from typing import Literal

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.typing import PositiveFloat

from .base import MPM_MODEL, Base, func_diagonal, func_diagonal_matrix


class Elastic(Base):
    """
    The elastic material class for MPM.

    Parameters
    ----------
    E : float, optional
        Young's modulus. Default is 3e5.
    nu : float, optional
        Poisson ratio. Default is 0.2.
    rho : float, optional
        Density (kg/m^3). Default is 1000.
    model : str, optional
        Stress model ('corotation', 'neohooken'). Default is 'corotation'.
    """

    E: PositiveFloat = 3e5
    model: Literal["corotation", "neohooken"] = "corotation"

    @property
    def model_id(self) -> MPM_MODEL:
        return MPM_MODEL.COROTATED if self.model == "corotation" else MPM_MODEL.NEOHOOKEAN


@qd.func
def func_neohookean_stress(mu: float, lam: float, J: float, F: qd.types.matrix(3, 3)):
    """Return the Kirchhoff stress of the neo-Hookean model."""
    return mu * (F @ F.transpose()) + qd.Matrix.identity(gs.qd_float, 3) * (lam * qd.log(J) - mu)


# ------------------------------------------------------------------------------------
# --------------------------- implicit solver: isotropy ------------------------------
# ------------------------------------------------------------------------------------

# The energy densities of the implicit solver are isotropic, functions of the signed singular values sigma of the
# deformation gradient (see 'MPM_MODEL'). Each one returns the density psi, its gradient g and its Hessian A in sigma.
# The quantities of the pairs of principal axes come in the order (0, 1), (0, 2), (1, 2).


@qd.func
def func_product(v: qd.types.vector(3)):
    """Return the product of the components of a vector."""
    return v[0] * v[1] * v[2]


@qd.func
def func_cofactor(v: qd.types.vector(3)):
    """Return the product of the two other components of every component of a vector, the gradient of the product of all
    three."""
    return qd.Vector([v[1] * v[2], v[0] * v[2], v[0] * v[1]], dt=gs.qd_float)


@qd.func
def func_cofactor_jacobian(v: qd.types.vector(3)):
    """Return the Jacobian of 'func_cofactor', the third component off the diagonal and zero on it."""
    return qd.Matrix(
        [
            [0.0, v[2], v[1]],
            [v[2], 0.0, v[0]],
            [v[1], v[0], 0.0],
        ],
        dt=gs.qd_float,
    )


@qd.func
def func_compression_penalty(
    sigma: qd.types.vector(3), mu: float, lam: float, sigma_min: float, stiffness_ratio: float
):
    """Return the compression penalty below a singular-value floor, with its gradient and Hessian diagonal.

    The penalty acts below `sigma_min`, at a stiffness of `stiffness_ratio` times the Young's modulus. It keeps an
    elastic material from collapsing where its own energy grows too slowly under compression (Stomakhin et al. 2012).
    """
    young_modulus = gs.qd_float(0.0)
    if lam + mu > 0.0:
        young_modulus = mu * (3.0 * lam + 2.0 * mu) / (lam + mu)
    stiffness = stiffness_ratio * young_modulus
    deficit = qd.min(sigma - sigma_min, 0.0)
    return (
        0.5 * stiffness * deficit.norm_sqr(),
        stiffness * deficit,
        stiffness * (sigma < sigma_min).cast(gs.qd_float),
    )


@qd.func
def func_fixed_corotated_principal(
    sigma: qd.types.vector(3), mu: float, lam: float, compute_derivatives: qd.template() = True
):
    """Return the fixed corotated energy density, its gradient and its Hessian in the signed singular values."""
    J = func_product(sigma)
    psi = mu * (sigma - 1.0).norm_sqr() + 0.5 * lam * (J - 1.0) ** 2
    g = qd.Vector.zero(gs.qd_float, 3)
    A = qd.Matrix.zero(gs.qd_float, 3, 3)
    if qd.static(compute_derivatives):
        cofactor = func_cofactor(sigma)
        g = 2.0 * mu * (sigma - 1.0) + lam * (J - 1.0) * cofactor
        A = 2.0 * mu * qd.Matrix.identity(gs.qd_float, 3)
        A += lam * (cofactor.outer_product(cofactor) + (J - 1.0) * func_cofactor_jacobian(sigma))
    return psi, g, A


@qd.func
def func_stable_neohookean_principal(
    sigma: qd.types.vector(3), mu: float, lam: float, compute_derivatives: qd.template() = True
):
    """Return the Stable Neo-Hookean energy density (Smith et al. 2018, Eq. 14), its gradient and its Hessian in the
    signed singular values, zero at rest and defined for inverted states.
    """
    mu_s = 4.0 / 3.0 * mu
    lam_s = lam + 5.0 / 6.0 * mu
    alpha = gs.qd_float(1.0)
    if lam_s > 0.0:
        alpha = 1.0 + mu_s / lam_s - mu_s / (4.0 * lam_s)
    psi_rest = 0.5 * lam_s * (1.0 - alpha) ** 2 - 0.5 * mu_s * qd.log(4.0)
    J = func_product(sigma)
    sigma_norm_sq = sigma.norm_sqr()
    psi = (
        0.5 * mu_s * (sigma_norm_sq - 3.0)
        + 0.5 * lam_s * (J - alpha) ** 2
        - 0.5 * mu_s * qd.log(sigma_norm_sq + 1.0)
        - psi_rest
    )
    g = qd.Vector.zero(gs.qd_float, 3)
    A = qd.Matrix.zero(gs.qd_float, 3, 3)
    if qd.static(compute_derivatives):
        cofactor = func_cofactor(sigma)
        barrier = 1.0 / (sigma_norm_sq + 1.0)
        g = mu_s * (1.0 - barrier) * sigma + lam_s * (J - alpha) * cofactor
        A = mu_s * (1.0 - barrier) * qd.Matrix.identity(gs.qd_float, 3)
        A += 2.0 * mu_s * barrier**2 * sigma.outer_product(sigma)
        A += lam_s * (cofactor.outer_product(cofactor) + (J - alpha) * func_cofactor_jacobian(sigma))
    return psi, g, A


@qd.func
def func_isotropic_projected_modes(
    sigma: qd.types.vector(3), g: qd.types.vector(3), A: qd.types.matrix(3, 3), eps_pair: float, eps: float
):
    """Return the positive semi-definite (PSD) projection of an isotropic Hessian in principal axes.

    Each mode of the Hessian is clamped at zero: the eigenvalues of the 3x3 singular-value block, and the twist and
    flip eigenvalues of every pair of principal axes in the order (0, 1), (0, 2), (1, 2), whose half sum and half
    difference are returned as alpha and beta (see 'func_isotropic_pair_block').
    """
    sigma_first = qd.Vector([sigma[0], sigma[0], sigma[1]], dt=gs.qd_float)
    sigma_second = qd.Vector([sigma[1], sigma[2], sigma[2]], dt=gs.qd_float)
    g_first = qd.Vector([g[0], g[0], g[1]], dt=gs.qd_float)
    g_second = qd.Vector([g[1], g[2], g[2]], dt=gs.qd_float)
    A_first = qd.Vector([A[0, 0], A[0, 0], A[1, 1]], dt=gs.qd_float)
    A_pair = qd.Vector([A[0, 1], A[0, 2], A[1, 2]], dt=gs.qd_float)

    sigma_diff = sigma_first - sigma_second
    is_distinct = qd.abs(sigma_diff) > eps_pair
    flip = qd.select(
        is_distinct,
        (g_first - g_second) / qd.select(is_distinct, sigma_diff, 1.0),
        A_first - A_pair,
    )
    # Signed singular value decomposition guarantees sigma_0 >= sigma_1 >= |sigma_2|, so sigma_i + sigma_j >= 0;
    # clamping strictly positive prevents a rounding-negative sum from flipping a negative twist mode to +huge.
    sigma_sum = qd.max(sigma_first + sigma_second, eps_pair)
    twist = (g_first + g_second) / sigma_sum

    A_sym = 0.5 * (A + A.transpose())
    S_projected = gu.qd_project_psd(A_sym, max_rank=3, rank_tolerance=0.0, tolerance=eps, max_sweeps=8)
    twist = qd.max(twist, 0.0)
    flip = qd.max(flip, 0.0)
    return S_projected, 0.5 * (flip + twist), 0.5 * (flip - twist)


@qd.func
def func_isotropic_pair_block(
    r_a: qd.types.vector(3),
    r_b: qd.types.vector(3),
    S: qd.types.matrix(3, 3),
    alpha: qd.types.vector(3),
    beta: qd.types.vector(3),
):
    """Return the Hessian block of two nodes in the frame V of the singular value decomposition (SVD).

    `r_a` and `r_b` are the weight gradients of the two nodes times the start-of-substep deformation gradient, expressed
    in the frame V. The modes come from 'func_isotropic_projected_modes'.
    """
    p0 = r_a[0] * r_b[0]
    p1 = r_a[1] * r_b[1]
    p2 = r_a[2] * r_b[2]
    r01 = r_a[0] * r_b[1]
    r10 = r_a[1] * r_b[0]
    r02 = r_a[0] * r_b[2]
    r20 = r_a[2] * r_b[0]
    r12 = r_a[1] * r_b[2]
    r21 = r_a[2] * r_b[1]
    return qd.Matrix(
        [
            [
                S[0, 0] * p0 + alpha[0] * p1 + alpha[1] * p2,
                S[0, 1] * r01 + beta[0] * r10,
                S[0, 2] * r02 + beta[1] * r20,
            ],
            [
                S[1, 0] * r10 + beta[0] * r01,
                S[1, 1] * p1 + alpha[0] * p0 + alpha[2] * p2,
                S[1, 2] * r12 + beta[2] * r21,
            ],
            [
                S[2, 0] * r20 + beta[1] * r02,
                S[2, 1] * r21 + beta[2] * r12,
                S[2, 2] * p2 + alpha[1] * p0 + alpha[2] * p1,
            ],
        ],
        dt=gs.qd_float,
    )
