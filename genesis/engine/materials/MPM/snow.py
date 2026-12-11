from typing import ClassVar

from pydantic import StrictBool, model_validator

import quadrants as qd

import genesis as gs
from genesis.constants import STRUCTURE

from ..base import SamplerType
from .elasto_plastic import ElastoPlastic


@qd.data_oriented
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

    @qd.func
    def update_F_S_Jp(self, J, F_tmp, U, S, V, Jp, eps):
        S_projected = qd.Matrix.zero(gs.qd_float, 3, 3)
        Jp_projected = Jp
        for i in qd.static(range(3)):
            S_projected[i, i] = min(max(S[i, i], 1 - self.yield_lower), 1 + self.yield_higher)
            Jp_projected *= S[i, i] / S_projected[i, i]
        F_projected = U @ S_projected @ V.transpose()
        return F_projected, S_projected, Jp_projected

    @qd.func
    def update_stress(self, U, S, V, F_tmp, F_new, J, Jp, actu, m_dir):
        # Hardening coefficient: material harder when compressed
        hardening = qd.exp(10 * (1.0 - Jp))
        mu_hardened, lam_hardened = self.mu * hardening, self.lam * hardening

        R = U @ V.transpose()
        stress = 2 * mu_hardened * (F_new - R) @ F_new.transpose() + qd.Matrix.identity(
            gs.qd_float, 3
        ) * lam_hardened * J * (J - 1)

        return stress
