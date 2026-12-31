from typing import TYPE_CHECKING, ClassVar

from genesis.constants import STRUCTURE

from ..base import Material, SamplerType

if TYPE_CHECKING:
    from genesis.engine.entities.sph_entity import SPHEntity


class Base(Material["SPHEntity"]):
    """
    Base class for smoothed particle hydrodynamics (SPH) materials.

    Note
    ----
    This class should *not* be instantiated directly.

    Parameters
    ----------
    sampler : str, optional
        The default 'pbs' relaxes particles to uniform density inside the shape and caches the result after the slower
        first sampling. 'regular' fits a grid to the bounds, which can leave stair steps on the surface.
        'regular-min-volume' removes layers if needed to keep each cell at least one particle volume within the mesh
        tolerance. 'random' draws points uniformly, which can cause local density fluctuations.
    """

    structure: ClassVar[STRUCTURE] = STRUCTURE.AMORPHOUS

    sampler: SamplerType = "pbs"
