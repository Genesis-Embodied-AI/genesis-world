from typing import Literal

import quadrants as qd

import genesis as gs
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
        Density (kg/m^3). Default is 1000.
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


@qd.func
def func_muscle_fiber_terms(
    F: qd.types.matrix(3, 3),
    actu: float,
    muscle_direction: qd.types.vector(3),
    stiffness: float,
    compute_derivatives: qd.template() = True,
):
    """Return the muscle fiber energy density, first Piola-Kirchhoff stress and curvature under the implicit solver.

    The fibers pull along `muscle_direction` with the active stiffness `stiffness` times the activation, the positive
    part of the actuation: a muscle contracts alone, and a negative activation would make the energy concave.
    """
    stiffness_active = stiffness * qd.max(actu, 0.0)
    F_fiber = F @ muscle_direction
    P_fiber = qd.Matrix.zero(gs.qd_float, 3, 3)
    if qd.static(compute_derivatives):
        P_fiber = stiffness_active * F_fiber.outer_product(muscle_direction)
    return 0.5 * stiffness_active * F_fiber.norm_sqr(), P_fiber, stiffness_active
