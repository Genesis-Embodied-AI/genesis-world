from typing import Literal

import quadrants as qd

from genesis.typing import PositiveFloat, PositiveInt

from .elastic import Elastic


class Muscle(Elastic):
    """
    The muscle material class for MPM.

    Parameters
    ----------
    E : float, optional
        Young's modulus. Default is 1e6.
    nu : float, optional
        Poisson ratio. Default is 0.2.
    rho : float, optional
        Density (kg/m³). Default is 1000.
    model : str, optional
        Stress model ('corotation', 'neohooken'). Default is 'neohooken'.
    n_groups : int, optional
        Number of muscle groups. Default is 1.
    """

    E: PositiveFloat = 1e6
    model: Literal["corotation", "neohooken"] = "neohooken"
    n_groups: PositiveInt = 1


@qd.func
def func_muscle_stress(stiffness: float, actu: float, F: qd.types.matrix(3, 3), muscle_direction: qd.types.vector(3)):
    """Return the active stress of the fibers of a muscle particle, which adds to the stress of its elastic model."""
    return stiffness * actu * F @ muscle_direction.outer_product(muscle_direction) @ F.transpose()
