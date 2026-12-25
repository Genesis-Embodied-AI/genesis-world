from typing import TYPE_CHECKING, ClassVar

from genesis.constants import STRUCTURE
from genesis.typing import PositiveFloat, ValidFloat

from ..base import SamplerType
from .base import Base

if TYPE_CHECKING:
    from genesis.engine.entities.pbd_entity import PBDParticleEntity


class Liquid(Base["PBDParticleEntity"]):
    """
    Liquid material for position-based dynamics (PBD).

    Parameters
    ----------
    rho : float, optional
        The rest density of the fluid in kg/m^3. Default is 1000.0.
    sampler : str, optional
        The default 'pbs' relaxes particles to uniform density inside the shape and caches the result after the slower
        first sampling. 'regular' fits a grid to the bounds, which can leave stair steps on the surface.
        'regular-min-volume' removes layers if needed to keep each cell at least one particle volume within the mesh
        tolerance. 'random' draws points uniformly, which can cause local density fluctuations.
    density_relaxation : float, optional
        Relaxation factor for solving the density constraint. Default is 0.2.
    viscosity_relaxation : float, optional
        Relaxation factor used in the viscosity solver. Default is 0.01.
    """

    structure: ClassVar[STRUCTURE] = STRUCTURE.AMORPHOUS

    rho: PositiveFloat = 1000.0
    sampler: SamplerType = "pbs"
    density_relaxation: ValidFloat = 0.2
    viscosity_relaxation: ValidFloat = 0.01
