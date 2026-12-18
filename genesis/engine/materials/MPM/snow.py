from typing import ClassVar

from pydantic import StrictBool, model_validator

import quadrants as qd

import genesis as gs
from genesis.constants import STRUCTURE

from ..base import SamplerType
from .base import MPM_MODEL
from .elasto_plastic import ElastoPlastic


class Snow(ElastoPlastic):
    """
    The snow material class for MPM.

    Note
    ----
    Snow is a special type of ElastoPlastic that gets harder when compressed.
    It does not support von Mises yield criterion.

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
    yield_lower : float, optional
        Lower bound of yield condition. Default is 2.5e-2.
    yield_higher : float, optional
        Upper bound of yield condition. Default is 4.5e-3.
    """

    structure: ClassVar[STRUCTURE] = STRUCTURE.AMORPHOUS

    sampler: SamplerType = "random"
    use_von_mises: StrictBool = False

    @model_validator(mode="before")
    @classmethod
    def _enforce_no_von_mises(cls, data: dict) -> dict:
        if data.get("use_von_mises", False):
            gs.raise_exception("Snow does not support use_von_mises=True.")
        data["use_von_mises"] = False
        return data

    @property
    def model_id(self) -> MPM_MODEL:
        return MPM_MODEL.SNOW


@qd.func
def func_snow_plastic_volume_ratio(S: qd.types.matrix(3, 3), S_proj: qd.types.matrix(3, 3), Jp: float):
    """Return the plastic volume ratio of the snow, which takes the volume change that the yield clamp removes."""
    Jp_proj = Jp
    for i in qd.static(range(3)):
        Jp_proj *= S[i, i] / S_proj[i, i]
    return Jp_proj


@qd.func
def func_snow_hardening(Jp: float):
    """Return the factor of the Lame parameters of the snow, which hardens as its plastic volume ratio decreases."""
    return qd.exp(10 * (1.0 - Jp))
