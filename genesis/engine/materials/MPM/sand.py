import math
from typing import ClassVar

import quadrants as qd

import genesis as gs
from genesis.constants import STRUCTURE
from genesis.typing import PositiveFloat

from ..base import SamplerType
from .base import MPM_MODEL, Base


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
def func_sand_projection(mu: float, lam: float, alpha: float, S: qd.types.matrix(3, 3), Jp: float, eps: float):
    """
    Return the singular values projected back onto the Drucker-Prager yield surface, and the new volume correction.

    The volume correction `Jp` is the logarithmic volume change that the sand has taken under tension, added to the
    trace of its log strain. It holds the trace under tension and resets to zero under compression.
    """
    S_proj = qd.Matrix.zero(gs.qd_float, 3, 3)
    epsilon = qd.Vector.zero(gs.qd_float, 3)
    for i in qd.static(range(3)):
        epsilon[i] = qd.log(max(abs(S[i, i]), 1e-4))
        S_proj[i, i] = 1
    tr = epsilon.sum() + Jp
    epsilon_hat = epsilon - tr / 3
    epsilon_hat_norm = epsilon_hat.norm(eps)

    Jp_proj = gs.qd_float(0.0)
    if tr >= 0.0:
        Jp_proj = tr
    else:
        Jp_proj = 0.0
        delta_gamma = epsilon_hat_norm + (3 * lam + 2 * mu) / (2 * mu) * tr * alpha
        for i in qd.static(range(3)):
            S_proj[i, i] = qd.exp(epsilon[i] - max(0, delta_gamma) / epsilon_hat_norm * epsilon_hat[i])
    return S_proj, Jp_proj


@qd.func
def func_sand_stress(
    mu: float,
    lam: float,
    F: qd.types.matrix(3, 3),
    U: qd.types.matrix(3, 3),
    S: qd.types.matrix(3, 3),
    V: qd.types.matrix(3, 3),
):
    """Return the Kirchhoff stress of the Hencky model of the sand, from the singular values of its deformation."""
    log_S_sum = gs.qd_float(0.0)
    piola_principal = qd.Matrix.zero(gs.qd_float, 3, 3)
    for i in qd.static(range(3)):
        log_S_sum += qd.log(S[i, i])
        piola_principal[i, i] = 2.0 * mu * qd.log(S[i, i]) * (1 / S[i, i])
    for i in qd.static(range(3)):
        piola_principal[i, i] += lam * log_S_sum * (1 / S[i, i])
    return U @ piola_principal @ V.transpose() @ F.transpose()
