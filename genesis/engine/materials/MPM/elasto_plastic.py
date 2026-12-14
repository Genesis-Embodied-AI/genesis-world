from pydantic import StrictBool

import quadrants as qd

import genesis as gs
from genesis.typing import NonNegativeFloat, PositiveFloat

from .base import MPM_MODEL, Base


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
        Whether to use von Mises yield criterion. Default is True.
    von_mises_yield_stress : float, optional
        Yield stress for von Mises criterion. Default is 10000.
    """

    yield_lower: NonNegativeFloat = 2.5e-2
    yield_higher: NonNegativeFloat = 4.5e-3
    use_von_mises: StrictBool = True
    von_mises_yield_stress: PositiveFloat = 10000.0

    @property
    def model_id(self) -> MPM_MODEL:
        return MPM_MODEL.VON_MISES if self.use_von_mises else MPM_MODEL.YIELD_CLAMP


@qd.func
def func_von_mises_projection(
    mu: float,
    von_mises_yield_stress: float,
    F: qd.types.matrix(3, 3),
    U: qd.types.matrix(3, 3),
    S: qd.types.matrix(3, 3),
    V: qd.types.matrix(3, 3),
    eps: float,
):
    """Return the deformation gradient and its singular values once projected back onto the von Mises yield surface."""
    # The singular values are bounded away from zero, whose logarithm would be infinite
    S_proj = qd.max(S, 0.05)
    epsilon = qd.Vector([qd.log(S_proj[0, 0]), qd.log(S_proj[1, 1]), qd.log(S_proj[2, 2])])
    epsilon_hat = epsilon - (epsilon.sum() / 3)
    epsilon_hat_norm = epsilon_hat.norm(eps)
    delta_gamma = epsilon_hat_norm - von_mises_yield_stress / (2 * mu)

    F_proj = F
    if delta_gamma > 0:
        epsilon -= (delta_gamma / epsilon_hat_norm) * epsilon_hat
        S_proj = qd.Matrix.zero(gs.qd_float, 3, 3)
        for i in qd.static(range(3)):
            S_proj[i, i] = qd.exp(epsilon[i])
        F_proj = U @ S_proj @ V.transpose()
    return F_proj, S_proj


@qd.func
def func_yield_clamp(yield_lower: float, yield_higher: float, S: qd.types.matrix(3, 3)):
    """Return the singular values of the deformation gradient clamped to the yield bounds."""
    S_proj = qd.Matrix.zero(gs.qd_float, 3, 3)
    for i in qd.static(range(3)):
        S_proj[i, i] = min(max(S[i, i], 1 - yield_lower), 1 + yield_higher)
    return S_proj
