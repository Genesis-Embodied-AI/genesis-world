from typing import Any, ClassVar

from pydantic import StrictBool, model_validator

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.constants import STRUCTURE

from .base import MPM_MODEL, Base
from .elastic import func_add_volumetric_principal, func_cofactor_matrix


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
        Density (kg/m^3). Default is 1000.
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
def _func_liquid_volume_energy(compression: float, lam: float):
    """Return `0.25 * lam * (J**2 - 1 - 2 * log(J))` for `J = 1 - compression`, using a Taylor series near `J = 1`."""
    J = 1.0 - compression
    psi = 0.25 * lam * (J**2 - 1.0 - 2.0 * qd.log(J))
    if compression < 0.01:
        series = gs.qd_float(0.0)
        for coeff in qd.static((1.0 / 8.0, 1.0 / 7.0, 1.0 / 6.0, 1.0 / 5.0, 1.0 / 4.0, 1.0 / 3.0, 1.0)):
            series = series * compression + coeff
        psi = 0.5 * lam * compression**2 * series
    return psi


@qd.func
def func_liquid_principal(
    sigma: qd.types.vector(3), mu: float, lam: float, band: float, compute_derivatives: qd.template() = True
):
    """Return the energy density of a liquid, its gradient and its Hessian in the signed singular values.

    The energy sums a viscous shear term of modulus `mu` and a one-sided compression volume term. Within `band` below
    the rest volume, the volume term rises as a quintic in compression meeting the full term in value and its first two
    derivatives at the edge of the band, fading stiffness smoothly from zero. For small compression `c = 1 - J < 0.01`,
    a Taylor expansion of `(1 - c)**2 - 1 - 2 * log(1 - c)` avoids catastrophic float32 cancellation.
    """
    J = gu.qd_vec_product(sigma)
    psi_volume = gs.qd_float(0.0)
    dpsi = gs.qd_float(0.0)
    d2psi = gs.qd_float(0.0)
    compression = 1.0 - J
    if compression >= band and compression > 0.0:
        psi_volume = _func_liquid_volume_energy(compression, lam)
        if qd.static(compute_derivatives):
            dpsi = -0.5 * lam * compression * (1.0 + J) / J
            d2psi = 0.5 * lam * (1.0 + 1.0 / J**2)
    elif compression > 0.0:
        J_band = 1.0 - band
        value = _func_liquid_volume_energy(band, lam)
        # The slope and the curvature of the full term in the compression at the edge of the band, scaled by the band
        slope = 0.5 * lam * band**2 * (1.0 + J_band) / J_band
        curvature = 0.5 * lam * (1.0 + 1.0 / J_band**2) * band**2
        c3 = 10.0 * value - 4.0 * slope + 0.5 * curvature
        c4 = 7.0 * slope - 15.0 * value - curvature
        c5 = 0.5 * curvature - 3.0 * slope + 6.0 * value
        t = compression / band
        psi_volume = t**3 * (c3 + t * (c4 + t * c5))
        if qd.static(compute_derivatives):
            dpsi = -(t**2) * (3.0 * c3 + t * (4.0 * c4 + t * 5.0 * c5)) / band
            d2psi = t * (6.0 * c3 + t * (12.0 * c4 + t * 20.0 * c5)) / band**2

    psi = mu * (sigma - 1.0).norm_sqr() + psi_volume
    g = qd.Vector.zero(gs.qd_float, 3)
    A = qd.Matrix.zero(gs.qd_float, 3, 3)
    if qd.static(compute_derivatives):
        g, A = func_add_volumetric_principal(
            sigma, dpsi, d2psi, 2.0 * mu * (sigma - 1.0), 2.0 * mu * qd.Matrix.identity(gs.qd_float, 3)
        )
    return psi, g, A


@qd.func
def func_liquid_return_map(F: qd.types.matrix(3, 3), J_min: float):
    """Return the deformation gradient of a liquid once it forgets its shape, with volume ratio clamped in range.

    The volume ratio stays between `J_min` and the rest volume, a liquid resisting compression alone.
    """
    return func_liquid_projection(qd.min(qd.max(F.determinant(), J_min), 1.0))


@qd.func
def func_liquid_return_map_grad(F: qd.types.matrix(3, 3), F_proj_grad: qd.types.matrix(3, 3), J_min: float):
    """Return the adjoint of the trial deformation gradient through 'func_liquid_return_map'."""
    det = F.determinant()
    F_grad = qd.Matrix.zero(gs.qd_float, 3, 3)
    if det > J_min and det < 1.0:
        J_grad = F_proj_grad.trace() / (3.0 * qd.pow(det, 2.0 / 3.0))
        F_grad = J_grad * func_cofactor_matrix(F)
    return F_grad
