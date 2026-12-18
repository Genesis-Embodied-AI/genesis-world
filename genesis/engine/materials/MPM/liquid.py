from typing import Any, ClassVar

from pydantic import StrictBool, model_validator

import quadrants as qd

import genesis as gs
from genesis.constants import STRUCTURE

from .base import MPM_MODEL, Base


class Liquid(Base):
    """
    The liquid material class for MPM.

    Parameters
    ----------
    E : float, optional
        Young's modulus. Default is 1e6.
    nu : float, optional
        Poisson ratio. Default is 0.2.
    rho : float, optional
        Density (kg/m³). Default is 1000.
    viscous : bool, optional
        Whether the liquid is viscous. Simply sets mu to zero when non-viscous. Default is False.
    """

    structure: ClassVar[STRUCTURE] = STRUCTURE.AMORPHOUS

    viscous: StrictBool = False

    @model_validator(mode="before")
    @classmethod
    def _zero_mu_if_inviscid(cls, data: dict[str, Any]) -> dict[str, Any]:
        if not data.get("viscous", False):
            data = {**data, "mu": 0.0}
        return data

    @property
    def model_id(self) -> MPM_MODEL:
        return MPM_MODEL.VISCOUS_LIQUID if self.viscous else MPM_MODEL.LIQUID


@qd.func
def func_liquid_projection(J: float):
    """Return the deformation gradient of a liquid, the isotropic dilation of the volume ratio, which keeps no shear."""
    return qd.Matrix.identity(gs.qd_float, 3) * qd.pow(J, 1.0 / 3.0)


@qd.func
def func_liquid_pressure(lam: float, J: float):
    """Return the Kirchhoff stress of an inviscid liquid, the pressure of its volume ratio."""
    return qd.Matrix.identity(gs.qd_float, 3) * lam * J * (J - 1)
