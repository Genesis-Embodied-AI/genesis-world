import math
from typing import ClassVar

import quadrants as qd

import genesis as gs
from genesis.constants import STRUCTURE
from genesis.typing import PositiveFloat

from ..base import SamplerType
from .base import MPM_MODEL, Base, func_diagonal_matrix


class Sand(Base):
    """
    The sand material class for MPM.

    Parameters
    ----------
    E : float, optional
        Young's modulus. Default is 1e6.
    nu : float, optional
        Poisson ratio. Default is 0.2.
    rho : float, optional
        Density (kg/m³). Default is 1000.
    sampler : str, optional
        Particle sampler. Default is 'random'.
    friction_angle : float, optional
        Friction angle in degrees, used to compute internal pressure-dependent plasticity. Default is 45.
    """

    structure: ClassVar[STRUCTURE] = STRUCTURE.AMORPHOUS
    _default_Jp: ClassVar[float] = 0.0

    # The Drucker-Prager criterion divides by the shear modulus
    mu: PositiveFloat | None = None
    sampler: SamplerType = "random"
    friction_angle: PositiveFloat = 45.0

    @property
    def model_id(self) -> MPM_MODEL:
        return MPM_MODEL.SAND

    @property
    def alpha(self) -> float:
        """The coefficient of the Drucker-Prager yield surface, derived from the friction angle."""
        sin_phi = math.sin(math.radians(self.friction_angle))
        return math.sqrt(2 / 3) * 2 * sin_phi / (3 - sin_phi)


@qd.func
def func_sand_projection(sigma: qd.types.vector(3), Jp: float, mu: float, lam: float, alpha: float, eps: float):
    """
    Return the singular values projected back onto the Drucker-Prager yield surface, and the new volume correction.

    The volume correction `Jp` is the logarithmic volume change that the sand has taken under tension, added to the
    trace of its log strain. It holds the trace under tension and resets to zero under compression.
    """
    epsilon = qd.log(qd.max(qd.abs(sigma), 1e-4))
    tr = epsilon.sum() + Jp
    epsilon_hat = epsilon - tr / 3.0
    epsilon_hat_norm = epsilon_hat.norm(eps)
    sigma_proj = qd.Vector([1.0, 1.0, 1.0], dt=gs.qd_float)
    Jp_proj = tr
    if tr < 0.0:
        Jp_proj = 0.0
        delta_gamma = epsilon_hat_norm + (3.0 * lam + 2.0 * mu) / (2.0 * mu) * tr * alpha
        sigma_proj = qd.exp(epsilon - qd.max(delta_gamma, 0.0) / epsilon_hat_norm * epsilon_hat)
    return sigma_proj, Jp_proj


@qd.func
def func_sand_stress(mu: float, lam: float, U: qd.types.matrix(3, 3), sigma: qd.types.vector(3)):
    """
    Return the Kirchhoff stress of the Hencky model of the sand.

    `U` and `sigma` are the left singular vectors and the singular values of the deformation gradient, which are the
    principal directions of the stress and the exponentials of the principal log strains.
    """
    epsilon = qd.log(sigma)
    return U @ func_diagonal_matrix(2.0 * mu * epsilon + lam * epsilon.sum()) @ U.transpose()
