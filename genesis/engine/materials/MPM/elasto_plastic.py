from typing import Any

from pydantic import StrictBool

import quadrants as qd

import genesis as gs
from genesis.typing import NonNegativeFloat, PositiveFloat

from .base import MPM_MODEL, Base, func_diagonal_matrix


class ElastoPlastic(Base):
    """
    The elasto-plastic material class for MPM.

    Parameters
    ----------
    E : float, optional
        Young's modulus. Default is 1e6.
    nu : float, optional
        Poisson ratio. Default is 0.2.
    rho : float, optional
        Density (kg/m³). Default is 1000.
    yield_lower : float, optional
        Lower bound for the yield clamp (ignored if using von Mises). Default is 2.5e-2.
    yield_higher : float, optional
        Upper bound for the yield clamp (ignored if using von Mises). Default is 4.5e-3.
    use_von_mises : bool, optional
        Whether to use von Mises yield criterion, which requires a positive shear modulus. Default is True.
    von_mises_yield_stress : float, optional
        Stress (Pa) at which the material starts to flow under uniaxial tension or compression, as listed in material
        data sheets (ignored if not using von Mises). Default is 10000.
    """

    yield_lower: NonNegativeFloat = 2.5e-2
    yield_higher: NonNegativeFloat = 4.5e-3
    use_von_mises: StrictBool = True
    von_mises_yield_stress: PositiveFloat = 10000.0

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        # The von Mises criterion divides by the shear modulus
        if self.use_von_mises and self.mu <= 0.0:
            gs.raise_exception(f"The von Mises yield criterion requires a positive 'mu'. Got {self.mu}.")

    @property
    def model_id(self) -> MPM_MODEL:
        return MPM_MODEL.VON_MISES if self.use_von_mises else MPM_MODEL.YIELD_CLAMP


@qd.func
def func_von_mises_projection(
    sigma: qd.types.vector(3),
    mu: float,
    yield_stress: float,
    eps: float,
    compute_derivatives: qd.template() = False,
):
    """Return the singular values projected onto the von Mises yield surface, whether it yields, and optional Jacobian."""
    # Bound the singular values away from zero, where their logarithm diverges
    sigma_clamped = qd.max(sigma, 0.05)
    epsilon = qd.log(sigma_clamped)
    epsilon_hat = epsilon - epsilon.sum() / 3.0
    epsilon_hat_norm = epsilon_hat.norm(eps)
    # The yield stress is the one of a uniaxial test, whose deviatoric stress has a norm sqrt(2 / 3) as large
    radius = qd.sqrt(2.0 / 3.0) * yield_stress / (2.0 * mu)
    delta_gamma = epsilon_hat_norm - radius
    sigma_proj = sigma
    d_sigma_proj_d_sigma = qd.Matrix.identity(gs.qd_float, 3)
    is_yielding = delta_gamma > 0.0
    if is_yielding:
        sigma_proj = qd.exp(epsilon - (delta_gamma / epsilon_hat_norm) * epsilon_hat)
        if qd.static(compute_derivatives):
            ones = qd.Vector([1.0, 1.0, 1.0], dt=gs.qd_float)
            P_mean = ones.outer_product(ones) / 3.0
            P_dev = qd.Matrix.identity(gs.qd_float, 3) - P_mean
            u = epsilon_hat / epsilon_hat_norm
            d_eps_proj = P_mean + (radius / epsilon_hat_norm) * (P_dev - u.outer_product(u))
            d_eps_d_sigma = (sigma > 0.05).cast(gs.qd_float) / sigma_clamped
            d_sigma_proj_d_sigma = func_diagonal_matrix(sigma_proj) @ d_eps_proj @ func_diagonal_matrix(d_eps_d_sigma)
    return sigma_proj, is_yielding, d_sigma_proj_d_sigma


@qd.func
def func_yield_clamp(
    sigma: qd.types.vector(3),
    yield_lower: float,
    yield_higher: float,
    compute_derivatives: qd.template() = False,
):
    """Return the singular values clamped to the yield bounds and optional diagonal principal Jacobian."""
    lo = 1.0 - yield_lower
    hi = 1.0 + yield_higher
    sigma_proj = qd.min(qd.max(sigma, lo), hi)
    d_sigma_proj_d_sigma = qd.Matrix.zero(gs.qd_float, 3, 3)
    if qd.static(compute_derivatives):
        is_free = ((sigma > lo) & (sigma < hi)).cast(gs.qd_float)
        d_sigma_proj_d_sigma = func_diagonal_matrix(is_free)
    return sigma_proj, d_sigma_proj_d_sigma
