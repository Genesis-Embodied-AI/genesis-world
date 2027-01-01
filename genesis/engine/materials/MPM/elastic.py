from typing import Literal

import quadrants as qd

import genesis as gs
from genesis.typing import PositiveFloat

from .base import MPM_MODEL, Base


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
        Density (kg/m³). Default is 1000.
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
