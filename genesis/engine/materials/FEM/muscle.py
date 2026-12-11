import quadrants as qd

from genesis.typing import PositiveInt

from .elastic import Elastic


class Muscle(Elastic):
    """
    The muscle material class for FEM.

    Parameters
    ----------
    E : float, optional
        Young's modulus, which controls stiffness. Default is 1e6.
    nu : float, optional
        Poisson ratio. Default is 0.2.
    rho : float, optional
        Material density (kg/m^3). Default is 1000.
    model : str, optional
        Constitutive model ('linear', 'stable_neohookean' or 'linear_corotated'). Default is 'linear'.
    n_groups : int, optional
        Number of muscle groups. Default is 1.
    friction_mu : float, optional
        Contact friction coefficient. Default is 0.1.
    contact_resistance : float | None, optional
        IPC contact resistance/stiffness override. Default is None.
    """

    n_groups: PositiveInt = 1

    @property
    def stiffness(self) -> float:
        """The stiffness of the fibers, the Young's modulus of the material."""
        return self.E


# The active stress of the fibers of a muscle adds to the stress of its elastic model. The explicit solver applies it
# along the fibers as they deform, while the implicit one applies it along their direction at the start of a substep,
# which leaves the energy quadratic in the positions at its end.


@qd.func
def func_muscle_fiber_dir(F: qd.types.matrix(3, 3), muscle_direction: qd.types.vector(3), FIBER_LENGTH_EPS: float):
    """
    Return the direction of the fibers of a muscle element once deformed.

    `muscle_direction` is the rest direction of the fibers. `FIBER_LENGTH_EPS` is added to the squared length of a fiber
    before taking its root, which keeps it positive.
    """
    fiber = F @ muscle_direction
    return fiber / fiber.norm(FIBER_LENGTH_EPS)


@qd.func
def func_muscle_stress(
    stiffness: float,
    actu: float,
    F: qd.types.matrix(3, 3),
    muscle_direction: qd.types.vector(3),
    FIBER_LENGTH_EPS: float,
):
    """Return the active stress of the fibers of a muscle element along their deformed direction."""
    fiber_length = (F @ muscle_direction).norm(FIBER_LENGTH_EPS)
    return stiffness * (actu / fiber_length) * F @ muscle_direction.outer_product(muscle_direction)


@qd.func
def func_muscle_fiber_stress(
    stiffness: float, actu: float, muscle_direction: qd.types.vector(3), fiber_dir: qd.types.vector(3)
):
    """
    Return the active stress of the fibers of a muscle element along their direction at the start of a substep.

    It adds to the gradient of the energy density, the energy density gaining its scalar product with the deformation
    gradient.
    """
    return stiffness * actu * fiber_dir.outer_product(muscle_direction)


@qd.func
def func_muscle_fiber_dir_grad(
    stiffness: float,
    actu: float,
    F_start: qd.types.matrix(3, 3),
    muscle_direction: qd.types.vector(3),
    gradient_grad: qd.types.matrix(3, 3),
    FIBER_LENGTH_EPS: float,
):
    """
    Return the adjoint of the deformation gradient at the start of a substep that the direction of the fibers carries.

    The direction enters the gradient of the energy density through the active stress stiffness * actu * fiber_dir
    muscle_direction^T, whose adjoint `gradient_grad` is.
    """
    fiber_dir_grad = stiffness * actu * gradient_grad @ muscle_direction
    fiber = F_start @ muscle_direction
    fiber_length = fiber.norm(FIBER_LENGTH_EPS)
    fiber_dir = fiber / fiber_length
    fiber_grad = (fiber_dir_grad - fiber_dir.dot(fiber_dir_grad) * fiber_dir) / fiber_length
    return fiber_grad.outer_product(muscle_direction)
