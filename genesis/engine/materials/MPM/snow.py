from typing import Annotated, ClassVar

from pydantic import Field, StrictBool, model_validator

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.constants import STRUCTURE
from genesis.typing import NonNegativeFloat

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
        Lower bound of yield condition, below 1. Default is 2.5e-2.
    yield_higher : float, optional
        Upper bound of yield condition. Default is 4.5e-3.
    """

    structure: ClassVar[STRUCTURE] = STRUCTURE.AMORPHOUS

    sampler: SamplerType = "random"
    # The plastic volume ratio divides by the singular values clamped to '1 - yield_lower'
    yield_lower: Annotated[NonNegativeFloat, Field(lt=1.0)] = 2.5e-2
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
def func_snow_plastic_volume_ratio(
    sigma: qd.types.vector(3),
    sigma_proj: qd.types.vector(3),
    Jp: float,
    compute_derivatives: qd.template() = False,
):
    """Return the snow plastic volume ratio and optional partial derivatives with respect to `sigma` and `Jp`."""
    Jp_proj = Jp
    for i in qd.static(range(3)):
        # The ratio sigma / sigma_proj written as an increment, which is exactly zero while the clamp changes nothing.
        # The rounding error of the quotient would otherwise build up over the substeps in snow that never yields.
        Jp_proj = Jp_proj + Jp_proj * (sigma[i] - sigma_proj[i]) / sigma_proj[i]
    d_Jp_proj_d_sigma = qd.Vector.zero(gs.qd_float, 3)
    d_Jp_proj_d_Jp = gs.qd_float(1.0)
    if qd.static(compute_derivatives):
        ratio = sigma / sigma_proj
        d_Jp_proj_d_Jp = gu.qd_vec_product(ratio)
        d_Jp_proj_d_sigma = Jp * gu.qd_vec_cofactor(ratio) / sigma_proj
    return Jp_proj, d_Jp_proj_d_sigma, d_Jp_proj_d_Jp


@qd.func
def func_snow_hardening(Jp: float):
    """Return the factor of the Lame parameters of the snow, which hardens as its plastic volume ratio decreases."""
    return qd.exp(10.0 * (1.0 - Jp))
