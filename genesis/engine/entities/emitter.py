from typing import TYPE_CHECKING

import genesis as gs
from genesis.repr_base import RBC
from genesis.utils.misc import BuildableMixin

if TYPE_CHECKING:
    from genesis.engine.entities.particle_entity import ParticleEntity


class Emitter(BuildableMixin, RBC):
    """
    A particle emitter for fluid or material simulation.

    The Emitter manages the generation of particles into the simulation domain, allowing directional or omnidirectional
    emissions with various droplet shapes. It supports resetting, shape-based emission, and spherical omni-emission.
    The solver of its entity carries out the emissions and keeps their progress.

    Parameters
    ----------
    entity : ParticleEntity
        The entity holding the particles the emitter releases.
    max_particles : int
        The maximum number of particles that this emitter can handle.
    idx : int
        The index of the emitter in the solver of its entity.
    """

    def __init__(self, entity: "ParticleEntity", max_particles: int, idx: int) -> None:
        self._uid = gs.UID()
        self._entity = entity
        self._max_particles = max_particles
        self._idx = idx

        gs.logger.info(
            f"Creating ~<{self.__repr_name__()}>~. id: ~~~<{self._uid}>~~~, max_particles: ~<{max_particles}>~, "
            f"entity: ~<{entity._repr_briefer()}>~."
        )

    # An emitter is built with its entity, whose built state guards the emission
    @property
    def _is_built(self) -> bool:
        return self._entity._is_built

    @gs.assert_built
    def reset(self, envs_idx=None):
        """
        Start emitting from the first particle again, dropping the emissions no step released yet.

        Parameters
        ----------
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to reset. If None, all environments are reset. Defaults to None.
        """
        self.solver.reset_emitters(self._idx, envs_idx)

    @gs.assert_built
    def emit(
        self,
        droplet_shape,
        droplet_size,
        droplet_length=None,
        pos=(0.5, 0.5, 1.0),
        direction=(0, 0, -1),
        theta=0.0,
        speed=1.0,
        p_size=None,
    ):
        """
        Emit particles in a specified shape and direction from a nozzle, at the start of the next step.

        An emission is an input of the simulation, as a control command is. The state of the scene and what the cameras
        and the viewer show are left as they are until the next `Scene.step`.

        Parameters
        ----------
        droplet_shape : str
            The shape of the emitted droplet. Options: "circle", "sphere", "square", "rectangle", "omni". An "omni"
            droplet is a spherical shell of particles moving radially outward, filled between 0.4 and 1.0 times its
            radius, and is emitted at every call whatever `droplet_length`, `direction` and `theta`.
        droplet_size : float or tuple
            Size of the droplet. A single float for symmetric shapes (the diameter for "circle", "sphere" and "omni"),
            or a tuple of (width, height) for rectangles.
        droplet_length : float, optional
            Length of the droplet in the emitting direction. If None, calculated from speed and simulation timing.
        pos : tuple of float
            World position of the nozzle from which the droplet is emitted.
        direction : tuple of float
            Direction vector of the emitted droplet.
        theta : float
            Rotation angle (in radians) around the droplet axis.
        speed : float
            Emission speed of the particles.
        p_size : float, optional
            Particle size used for filling the droplet. Defaults to the solver's particle size. It only sets the number
            of particles emitted, while the particles keep the size of the solver in simulation and rendering.

        Raises
        ------
        Exception
            If the shape is unsupported, the size, length or speed is invalid, or the emission would place particles
            outside the simulation boundary.
        """
        self.solver.emit_particles(
            self._idx, droplet_shape, droplet_size, droplet_length, pos, direction, theta, speed, p_size
        )

    @property
    def uid(self):
        """The unique identifier of the emitter."""
        return self._uid

    @property
    def entity(self):
        """The entity associated with the emitter."""
        return self._entity

    @property
    def max_particles(self):
        """The maximum number of particles this emitter can emit."""
        return self._max_particles

    @property
    def solver(self):
        """The solver used by the emitter's associated entity."""
        return self._entity.solver

    @gs.assert_built
    @property
    def next_particle(self):
        """The index of the next particle to be emitted, one per environment in a scene with parallel environments."""
        return self.solver.get_emitter_next_particle(self._idx)
