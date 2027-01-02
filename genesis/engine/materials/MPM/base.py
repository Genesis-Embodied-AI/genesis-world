from enum import IntEnum, auto
from typing import TYPE_CHECKING, Annotated, ClassVar

from pydantic import Field, ValidationInfo, field_validator

import quadrants as qd

import genesis as gs
from genesis.constants import STRUCTURE
from genesis.typing import NonNegativeFloat, PositiveFloat, ValidFloat

from ..base import Material, SamplerType

if TYPE_CHECKING:
    from genesis.engine.entities.mpm_entity import MPMEntity


class MPM_MODEL(IntEnum):
    """The constitutive models of the material point method (MPM) materials, on which the kernels dispatch particles."""

    COROTATED = auto()
    NEOHOOKEAN = auto()
    VON_MISES = auto()
    YIELD_CLAMP = auto()
    LIQUID = auto()
    VISCOUS_LIQUID = auto()
    SAND = auto()
    SNOW = auto()


class Base(Material["MPMEntity"]):
    """
    Base class for material point method (MPM) materials.

    Note
    ----
    This class should *not* be instantiated directly.

    Parameters
    ----------
    E : float, optional
        Young's modulus. Default is 1e6.
    nu : float, optional
        Poisson ratio. Default is 0.2.
    rho : float, optional
        Density (kg/m^3). Default is 1000.
    lam : float, optional
        The first Lame's parameter. Default is None, computed from E and nu.
    mu : float, optional
        The second Lame's parameter, at least 0. Default is None, computed from E and nu.
    sampler : str, optional
        The default 'pbs' relaxes particles to uniform density inside the shape and caches the result after the slower
        first sampling. 'regular' fits a grid to the bounds, which can leave stair steps on the surface.
        'regular-min-volume' removes layers if needed to keep each cell at least one particle volume within the mesh
        tolerance. 'random' draws points uniformly, which can cause local density fluctuations.
    """

    structure: ClassVar[STRUCTURE] = STRUCTURE.TEARABLE

    # The plastic state of a particle at rest: a volume ratio, or its logarithm for the sand
    _default_Jp: ClassVar[float] = 1.0

    E: PositiveFloat = 1e6
    nu: Annotated[ValidFloat, Field(gt=-1.0, lt=0.5)] = 0.2
    rho: PositiveFloat = 1000.0
    lam: ValidFloat | None = None
    mu: NonNegativeFloat | None = None
    sampler: SamplerType = "pbs"

    # The Lame parameters left out derive from 'E' and 'nu', validated before them as they are declared first. Either
    # missing from 'info.data' failed its own validation, which pydantic reports.
    @field_validator("mu")
    @classmethod
    def _resolve_mu(cls, mu: float | None, info: ValidationInfo) -> float | None:
        if mu is None and info.data.keys() >= {"E", "nu"}:
            mu = info.data["E"] / (2.0 * (1.0 + info.data["nu"]))
        return mu

    @field_validator("lam")
    @classmethod
    def _resolve_lam(cls, lam: float | None, info: ValidationInfo) -> float | None:
        if lam is None and info.data.keys() >= {"E", "nu"}:
            E, nu = info.data["E"], info.data["nu"]
            lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return lam

    @property
    def model_id(self) -> MPM_MODEL:
        """The constitutive model of the material, on which the material point method (MPM) kernels dispatch."""
        raise NotImplementedError


@qd.func
def func_diagonal_matrix(v: qd.types.vector(3)):
    """Return the diagonal matrix whose diagonal entries are the components of a 3-vector."""
    return qd.Matrix(
        [
            [v[0], 0.0, 0.0],
            [0.0, v[1], 0.0],
            [0.0, 0.0, v[2]],
        ],
        dt=gs.qd_float,
    )


@qd.func
def func_diagonal(M: qd.types.matrix(3, 3)):
    """Return the diagonal of a matrix, the inverse of 'func_diagonal_matrix'."""
    return qd.Vector([M[0, 0], M[1, 1], M[2, 2]], dt=gs.qd_float)


@qd.func
def func_volumetric_stress(lam: float, J: float):
    """Return the Kirchhoff stress of the volume change alone, which the fixed corotated model and liquids share."""
    return qd.Matrix.identity(gs.qd_float, 3) * lam * J * (J - 1)


@qd.func
def func_corotated_stress(mu: float, lam: float, J: float, F: qd.types.matrix(3, 3), R: qd.types.matrix(3, 3)):
    """
    Return the Kirchhoff stress of the fixed corotated model.

    `R` is the rotation of the polar decomposition of the deformation gradient `F`.
    """
    return 2 * mu * (F - R) @ F.transpose() + func_volumetric_stress(lam, J)
