from genesis.typing import NonNegativeFloat, PositiveFloat

from ..base import SamplerType
from .base import Base


class Liquid(Base):
    """
    Liquid material for smoothed particle hydrodynamics (SPH).

    Parameters
    ----------
    rho : float, optional
        The rest density (kg/m^3). Default is 1000.0.
    bulk_modulus : float, optional
        Isentropic bulk modulus in Pa. The sound speed is sqrt(bulk_modulus / rho). For example, water at 2.19e9 Pa and
        1000 kg/m^3 gives about 1480 m/s. Resolving such small compressions can require a tighter density tolerance. By
        default (None), the solver uses a numerical sound speed of five particle diameters per substep. Set a modulus to
        keep the pressure law fixed when changing the timestep.
    mu : float, optional
        The kinematic viscosity of the liquid (m^2/s). Default is 0.005.
    slip_length : float, optional
        Navier slip length (m) at rigid surfaces. The default None gives free slip. Set 0 for a no-slip wall, or a
        positive length for partial slip. Shear depends on the liquid viscosity and transfers momentum to dynamic links.
        This condition applies to resolved layers of liquid in the legacy coupler. Isolated drops and the limits of the
        SPH domain retain free slip.
    surface_tension : float, optional
        The surface tension of the liquid (N/m), which pulls a curved free surface toward its center of curvature, so
        that droplets round up and jets break into drops. A higher value holds the liquid together more firmly, at the
        cost of a smaller stable time step for small droplets. 0 leaves the free surface unconstrained. Default is
        0.0728, the surface tension of water at 20 degrees Celsius.
    sampler : str, optional
        The default 'regular-min-volume' avoids initial compression by keeping each cell at least one particle volume
        within the mesh tolerance. 'regular' fits the grid to the bounds even if this compresses the liquid.
    """

    rho: PositiveFloat = 1000.0
    bulk_modulus: PositiveFloat | None = None
    mu: NonNegativeFloat = 0.005
    slip_length: NonNegativeFloat | None = None
    surface_tension: NonNegativeFloat = 0.0728
    sampler: SamplerType = "regular-min-volume"
