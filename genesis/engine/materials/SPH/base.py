from typing import TYPE_CHECKING, ClassVar

from genesis.constants import STRUCTURE

from ..base import Material, SamplerType

if TYPE_CHECKING:
    from genesis.engine.entities.sph_entity import SPHEntity


class Base(Material["SPHEntity"]):
    """
    The base class of SPH materials.

    Note
    ----
    This class should *not* be instantiated directly.

    Parameters
    ----------
    sampler : str, optional
        Particle sampler. Defaults to 'pbs', which relaxes the particles to a uniform density inside the shape, at the
        cost of a slower first sampling of each shape, cached afterwards. 'regular' fits a grid to the bounds. 'regular-min-volume'
        also keeps each cell at least one particle volume. 'random' draws particles uniformly.
    """

    structure: ClassVar[STRUCTURE] = STRUCTURE.AMORPHOUS

    sampler: SamplerType = "pbs"
