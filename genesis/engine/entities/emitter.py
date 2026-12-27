import numbers
from typing import NamedTuple

import numpy as np
import torch

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.particle as pu
from genesis.engine.entities.particle_entity import ParticleEntity, check_particles_inside_boundary
from genesis.engine.state_change import mutation_scope
from genesis.repr_base import RBC
from genesis.utils.misc import BuildableMixin, tensor_to_array


class Emission(NamedTuple):
    """The droplet a call to 'Emitter.emit' releases at the next step in some environments."""

    envs_idx: np.ndarray
    """The environments the droplet is released in."""
    particles_start: np.ndarray
    """The index in the entity of the first particle of the droplet, in each of these environments."""
    positions: np.ndarray
    """The position of each particle."""
    velocities: np.ndarray
    """The velocity of each particle, or a single one for all of them."""


class Emitter(BuildableMixin, RBC):
    """
    A particle emitter for fluid or material simulation.

    The Emitter manages the generation of particles into the simulation domain, allowing directional or omnidirectional
    emissions with various droplet shapes. It supports resetting, shape-based emission, and spherical omni-emission.

    Parameters
    ----------
    entity : ParticleEntity
        The entity holding the particles the emitter releases.
    max_particles : int
        The maximum number of particles that this emitter can handle.
    """

    def __init__(self, entity: "ParticleEntity", max_particles: int) -> None:
        self._uid = gs.UID()
        self._entity = entity
        self._max_particles = max_particles

        # The index of the next particle and the droplet length accumulated so far, in each environment. They differ
        # between environments reset at different times, and are sized by the reset that ends the build of the scene.
        self._next_particle = np.zeros((1,), dtype=gs.np_int)
        self._acc_droplet_len = np.zeros((1,))
        self._pending_emissions: list[Emission] = []

        gs.logger.info(
            f"Creating ~<{self.__repr_name__()}>~. id: ~~~<{self._uid}>~~~, max_particles: ~<{max_particles}>~, "
            f"entity: ~<{entity._repr_briefer()}>~."
        )

    # An emitter is built with its entity, whose built state guards the emission
    @property
    def _is_built(self) -> bool:
        return self._entity._is_built

    def reset(self, envs_idx=None):
        """
        Start emitting from the first particle again, dropping the emissions no step released yet.

        Parameters
        ----------
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to reset. If None, all environments are reset. Defaults to None.
        """
        if envs_idx is None:
            self._pending_emissions.clear()
            self._next_particle = np.zeros((self.solver.n_envs_,), dtype=gs.np_int)
            self._acc_droplet_len = np.zeros((self.solver.n_envs_,))
            return

        is_reset = np.zeros((self.solver.n_envs_,), dtype=np.bool_)
        is_reset[tensor_to_array(self.solver.sim.sanitize_envs_idx(envs_idx))] = True
        self._next_particle[is_reset] = 0
        self._acc_droplet_len[is_reset] = 0.0
        emissions = tuple(self._pending_emissions)
        self._pending_emissions.clear()
        for emission in emissions:
            is_kept = ~is_reset[emission.envs_idx]
            if is_kept.any():
                self._pending_emissions.append(
                    emission._replace(
                        envs_idx=emission.envs_idx[is_kept], particles_start=emission.particles_start[is_kept]
                    )
                )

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
            If the shape is unsupported, the size, length or speed is invalid, or the emission would place particles outside the
            simulation boundary.
        """
        assert self._entity is not None

        if droplet_shape in ["circle", "sphere", "square", "omni"]:
            assert isinstance(droplet_size, numbers.Real)
        elif droplet_shape == "rectangle":
            assert isinstance(droplet_size, (tuple, list)) and len(droplet_size) == 2
        else:
            gs.raise_exception(f"Unsupported nozzle shape: {droplet_shape}.")

        direction = np.asarray(direction, dtype=gs.np_float)
        if np.linalg.norm(direction) < gs.EPS:
            gs.raise_exception("Zero-length direction.")
        else:
            direction = gu.normalize(direction)

        if not np.isfinite(speed) or not (droplet_length is None or np.isfinite(droplet_length)):
            gs.raise_exception(
                f"The speed and the length of a droplet must be finite, got speed={speed} and "
                f"droplet_length={droplet_length}."
            )

        p_size = self._entity.particle_size if p_size is None else p_size

        acc_droplet_len = self._acc_droplet_len
        if droplet_shape == "omni":
            if not 0.0 < droplet_size < float("inf"):
                gs.raise_exception(f"The size of an omni droplet must be positive and finite, got {droplet_size}.")
            envs_droplet_len = np.zeros_like(acc_droplet_len)
            is_emitting = np.ones_like(acc_droplet_len, dtype=np.bool_)
        elif droplet_length is None:
            # Use the speed to determine the length of the droplet in the emitting direction. A droplet shorter than a
            # particle is held back, its length adding up to the next one.
            envs_droplet_len = speed * self._entity.solver.sim.dt + acc_droplet_len
            is_emitting = envs_droplet_len >= p_size
            acc_droplet_len = np.where(is_emitting, 0.0, envs_droplet_len)
        else:
            envs_droplet_len = np.full_like(acc_droplet_len, droplet_length)
            is_emitting = envs_droplet_len > 0.0

        # The environments whose droplets have the same length share the same particles
        envs_idx_emitting = np.flatnonzero(is_emitting)
        droplets_len, envs_droplet_idx = np.unique(envs_droplet_len[is_emitting], return_inverse=True)
        next_particle = self._next_particle.copy()
        emissions = []
        for i_droplet, droplet_len in enumerate(droplets_len):
            if droplet_shape == "omni":
                offsets = pu.shell_to_particles(
                    p_size=p_size,
                    outer_radius=droplet_size / 2,
                    inner_radius=0.2 * droplet_size,
                    sampler=self._entity.sampler,
                )
                positions = np.asarray(pos, dtype=gs.np_float) + offsets
                dists = np.linalg.norm(offsets, axis=1)
                positions[dists < gs.EPS] = gs.EPS
                vels = (speed / (dists[:, None] + gs.EPS)) * offsets
            else:
                if droplet_shape == "circle":
                    offsets = pu.cylinder_to_particles(
                        p_size=p_size,
                        radius=droplet_size / 2,
                        height=droplet_len,
                        sampler=self._entity.sampler,
                    )
                elif droplet_shape == "sphere":  # sphere droplet ignores droplet_length
                    offsets = pu.sphere_to_particles(
                        p_size=p_size,
                        radius=droplet_size / 2,
                        sampler=self._entity.sampler,
                    )
                else:
                    width, height = droplet_size if droplet_shape == "rectangle" else (droplet_size, droplet_size)
                    offsets = pu.box_to_particles(
                        p_size=p_size,
                        size=np.array([width, height, droplet_len]),
                        sampler=self._entity.sampler,
                    )

                positions = gu.transform_by_trans_R(
                    offsets.astype(gs.np_float, copy=False),
                    np.asarray(pos, dtype=gs.np_float),
                    gu.z_up_to_R(direction) @ gu.axis_angle_to_R(np.array([0.0, 0.0, 1.0], dtype=gs.np_float), theta),
                )
                vels = speed * direction

            check_particles_inside_boundary(positions, self.solver.boundary_lower, self.solver.boundary_upper)

            n_particles = len(positions)
            if n_particles > self._entity.n_particles:
                gs.raise_exception(
                    f"Number of particles to emit ({n_particles}) at the current step is larger than the maximum "
                    f"number of particles ({self._entity.n_particles})."
                )

            # The particles are recycled from the first one once an emission would run past the last one
            envs_idx = envs_idx_emitting[envs_droplet_idx == i_droplet]
            particles_start = next_particle[envs_idx]
            particles_start[particles_start + n_particles > self._entity.n_particles] = 0
            next_particle[envs_idx] = (particles_start + n_particles) % self._entity.n_particles
            emissions.append(Emission(envs_idx, particles_start, positions, vels))

        # The emitter moves on once every droplet is valid, so that a call that raises leaves it as it was
        self._acc_droplet_len = acc_droplet_len
        self._next_particle = next_particle
        self._pending_emissions += emissions

        gs.logger.debug(f"Emitting {[len(emission.positions) for emission in emissions]} particles.")

    def _release_particles(self) -> None:
        """Release the particles emitted since the last step, which the scene calls as a step starts."""
        if not self._pending_emissions:
            return
        # The refresh of the viewer at the end of the step shows the particles
        with mutation_scope(self._entity.solver, is_notifying=False):
            for envs_idx, particles_start, positions, velocities in self._pending_emissions:
                particles_idx = self._entity.particle_start + np.arange(len(positions), dtype=gs.np_int)
                # One row of indices per environment only where they differ, since a shared row costs less to write
                if (particles_start == particles_start[0]).all():
                    particles_idx = particles_start[0] + particles_idx
                else:
                    particles_idx = particles_start[:, None] + particles_idx
                particles_idx = torch.as_tensor(particles_idx, device=gs.device)
                if len(envs_idx) == self.solver.n_envs_:
                    envs_idx = None
                else:
                    envs_idx = torch.as_tensor(envs_idx, dtype=gs.tc_int, device=gs.device)
                self.solver._set_particles_pos(positions, particles_idx, envs_idx)
                self.solver.set_particles_vel(velocities, particles_idx, envs_idx)
                self.solver.set_particles_active(gs.ACTIVE, particles_idx, envs_idx)
        self._pending_emissions.clear()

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

    @property
    def next_particle(self):
        """The index of the next particle to be emitted, one per environment in a scene with parallel environments."""
        if self.solver.n_envs == 0:
            return int(self._next_particle[0])
        return torch.as_tensor(self._next_particle, device=gs.device).clone()
