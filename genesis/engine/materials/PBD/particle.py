from typing import TYPE_CHECKING, ClassVar

from genesis.constants import STRUCTURE
from genesis.typing import PositiveFloat

from ..base import SamplerType
from .base import Base

if TYPE_CHECKING:
    from genesis.engine.entities.pbd_entity import PBDFreeParticleEntity


class Particle(Base["PBDFreeParticleEntity"]):
    """
    Particle-based entities with no inter-particle interaction.

    Note
    ----
    The position-based dynamics (PBD) solver applies only external forces to these particles, which is useful for
    animating particles.

    Parameters
    ----------
    rho : float, optional
        The rest density. Default is 1000.0.
    sampler : str, optional
        The default 'pbs' relaxes particles to uniform density inside the shape and caches the result after the slower
        first sampling. 'regular' fits a grid to the bounds, which can leave stair steps on the surface.
        'regular-min-volume' removes layers if needed to keep each cell at least one particle volume within the mesh
        tolerance. 'random' draws points uniformly, which can cause local density fluctuations.
    """

    structure: ClassVar[STRUCTURE] = STRUCTURE.AMORPHOUS

    rho: PositiveFloat = 1000.0
    sampler: SamplerType = "pbs"
