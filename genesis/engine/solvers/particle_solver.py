import itertools
import numbers
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.particle as pu
from genesis.constants import STRUCTURE
from genesis.engine.entities.emitter import Emitter
from genesis.engine.entities.particle_entity import check_particles_inside_boundary
from genesis.engine.render_context import (
    ArrayRef,
    DynamicMesh,
    DynamicTextures,
    Lines,
    ParticlesPhysics,
    Points,
    ScopedRenderContext,
    SegmentationKeys,
    Shape,
    ShapeRoles,
    select_view_shapes,
)
from genesis.engine.state_change import StateChange, mutates
from genesis.engine.states import SystemCheckpoint
from genesis.options.solvers import MPMOptions, PBDOptions, SPHOptions
from genesis.typing import IndexType, UnitIntervalVec4Type
from genesis.utils.data import ENVS, Data, DataKind, Size, eoa, field
from genesis.utils.geom import (
    PARTICLES,
    SpatialHashGrid,
    func_count_distinct_cells,
    func_hash_cell_to_slot,
    func_hash_pos_to_cell,
    func_hash_wrap_cell,
)
from genesis.utils.misc import indices_to_mask, qd_to_torch, tensor_to_array

from .base_solver import GravityMixin, Solver, TimeBasedMixin, kernel_set_values

if TYPE_CHECKING:
    from genesis.engine.entities.particle_entity import ParticleEntity
    from genesis.engine.simulator import Simulator
    from genesis.options.surfaces import Surface


# The number of distances between visual vertices and particles computed at once when searching the supports of the
# visual vertices. Their difference vectors take 24 MiB in double precision, while chunks of this size still amortize
# the overhead of numpy per chunk.
VVERTS_DIST_SQ_MAX_SIZE = 2**20

# The distance, relative to the particle spacing, by which each support of the simplex of a visual vertex lies off the
# flat spanned by the previous ones. Supports lying closer to a flat, such as the particles of a single layer of the
# regular sampler, place a vertex off it only through weights inverting rounding noise, which amplify the motion of the
# particles without bound, or snap the vertex onto the flat otherwise. A quarter of the spacing sits well below the
# distance between two layers of particles, and well above rounding noise.
SUPPORTS_SPREAD_MIN = 0.25

# The visual vertices skinned on the particles, the particles supporting each of them, the entities whose visual mesh
# may tear, and the edges of their meshes.
VVERTS = Size("vverts")
VVERT_SUPPORTS = Size("vvert_supports")
SKINNED_ENTITIES = Size("skinned_entities")
SKINNED_EDGES = Size("skinned_edges")

# The stretch of an edge of a skinned visual mesh, relative to its rest length, past which the particles no longer
# follow the topology of the mesh, such as an elastic entity torn apart.
SKINNED_EDGE_STRETCH_MAX = 3.0


class ParticlesState(Data, kind=DataKind.STATE, shape=(PARTICLES, ENVS)):
    """Position and velocity of the particles of the SPH and PBD solvers, one value per particle and environment."""

    pos: qd.Tensor = field((float, 3), change=StateChange.GEOMETRY)
    vel: qd.Tensor = field((float, 3), change=StateChange.DYNAMICS)


class ParticlesInfo(Data, kind=DataKind.CONSTANT, shape=(PARTICLES,)):
    """Mass of the particles of the SPH and PBD solvers, one value per particle."""

    mass: qd.Tensor = field(float)


class SkinnedMeshes(Data):
    """The visual meshes skinned on the particles of a solver, each vertex the weighted sum of the positions of its
    support particles."""

    supports_idx: qd.Tensor = field((int, VVERT_SUPPORTS), shape=(VVERTS,), kind=DataKind.CONSTANT)
    supports_weight: qd.Tensor = field((float, VVERT_SUPPORTS), shape=(VVERTS,), kind=DataKind.CONSTANT)
    pos: qd.Tensor = field((float, 3), shape=(VVERTS, ENVS), kind=DataKind.DERIVED)
    STRETCH_MAX: qd.Tensor = field(float, shape=(), kind=DataKind.INFO)
    # The two vertices of each edge of the meshes of the tearable entities, its rest length, and its entity among them
    edges_vverts_idx: qd.Tensor = field((int, 2), shape=(SKINNED_EDGES,), kind=DataKind.CONSTANT)
    edges_length0: qd.Tensor = field(float, shape=(SKINNED_EDGES,), kind=DataKind.CONSTANT)
    edges_entity_idx: qd.Tensor = field(int, shape=(SKINNED_EDGES,), kind=DataKind.CONSTANT)
    # Whether the mesh of each tearable entity holds in each environment, cleared by the refresh it tears at, until a
    # reset of the scene.
    entities_is_intact: qd.Tensor = field(bool, shape=(SKINNED_ENTITIES, ENVS), kind=DataKind.STATE)


class Emission(NamedTuple):
    """The droplet an emitter releases at the next step in some environments."""

    emitter_idx: int
    """The index of the emitter."""
    envs_idx: np.ndarray
    """The environments the droplet is released in."""
    particles_start: np.ndarray
    """The index in the entity of the first particle of the droplet, in each of these environments."""
    positions: np.ndarray
    """The position of each particle."""
    velocities: np.ndarray
    """The velocity of each particle, or a single one for all of them."""


class ParticleSolver(GravityMixin, TimeBasedMixin, Solver):
    """Base class of the particle-based solvers, holding what they share: the accessors of the state of the particles.

    The accessors take global particle indices, given once for every environment or one row per environment (see
    '_sanitize_io_variables'), and the kernels of each solver read and write the state the particles hold between two
    steps. A solver assigns the arrays of the position, velocity and activity of its particles and the array of their
    mass at build time, which the accessors read and write.
    """

    items_args: ClassVar[tuple[str, ...]] = ("particles_idx",)

    def __init__(self, sim: "Simulator", options: MPMOptions | PBDOptions | SPHOptions) -> None:
        super().__init__(sim, options)

        self._particle_size = options.particle_size
        self._upper_bound = np.array(options.upper_bound)
        self._lower_bound = np.array(options.lower_bound)
        # The distance from the walls of the domain to the boundary confining the particles
        self.boundary_padding = 0.0

        # The totals over the entities added so far, which 'add_entity' keeps up to date
        self._n_particles = 0

        # The arrays of the particles the accessors read and write
        self._particles_pos: qd.Tensor | None = None
        self._particles_vel: qd.Tensor | None = None
        self._particles_is_active: qd.Tensor | None = None
        self._particles_mass: qd.Tensor | None = None

        # The index of the next particle of each emitter and the droplet length it accumulated so far, in each
        # environment, since they differ between environments reset at different times
        self._emitters: list[Emitter] = []
        self._emitters_next_particle: np.ndarray | None = None
        self._emitters_acc_droplet_len: np.ndarray | None = None
        self._pending_emissions: list[Emission] = []

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        # The deprecated backend reconstructing the surface of an entity maps onto the visual options of the solver
        legacy_recon_backends = {
            entity.surface.recon_backend for entity in self._entities if entity.surface.recon_backend is not None
        }
        if legacy_recon_backends:
            vis_options = self._options.vis
            if len(legacy_recon_backends) > 1 or (
                "recon_backend" in vis_options.model_fields_set and legacy_recon_backends != {vis_options.recon_backend}
            ):
                gs.raise_exception(
                    f"The entities of {type(self).__name__} reconstruct their surface with one backend, set by "
                    f"'vis.recon_backend' of its options ({vis_options.recon_backend!r}), got "
                    f"{sorted(legacy_recon_backends)} from the deprecated 'surface.recon_backend'."
                )
            (recon_backend,) = legacy_recon_backends
            vis_options = vis_options.model_copy(update=dict(recon_backend=recon_backend))
            self._options = self._options.model_copy(update=dict(vis=vis_options))
        super().build(n_envs)
        self._emitters_next_particle = np.zeros((len(self._emitters), self.n_envs_), dtype=gs.np_int)
        self._emitters_acc_droplet_len = np.zeros((len(self._emitters), self.n_envs_))

    @gs.assert_unbuilt
    def add_emitter(self, entity: "ParticleEntity", max_particles: int) -> Emitter:
        """Create an emitter releasing the particles of one of the entities of the solver."""
        emitter = Emitter(entity, max_particles, idx=len(self._emitters))
        self._emitters.append(emitter)
        return emitter

    @gs.assert_built
    def emit_particles(
        self,
        emitter_idx: int,
        droplet_shape: str,
        droplet_size: float | Sequence[float],
        droplet_length: float | None,
        pos: Sequence[float],
        direction: Sequence[float],
        theta: float,
        speed: float,
        p_size: float | None,
    ) -> None:
        """Queue the droplets an emitter releases as the next step starts (see 'Emitter.emit')."""
        entity = self._emitters[emitter_idx].entity

        if droplet_shape in ("circle", "sphere", "square", "omni"):
            if not isinstance(droplet_size, numbers.Real):
                gs.raise_exception(f"The size of a {droplet_shape} droplet must be a number, got {droplet_size}.")
        elif droplet_shape == "rectangle":
            if not isinstance(droplet_size, (tuple, list)) or len(droplet_size) != 2:
                gs.raise_exception(f"The size of a rectangle droplet must be (width, height), got {droplet_size}.")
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

        p_size = entity.particle_size if p_size is None else p_size

        acc_droplet_len = self._emitters_acc_droplet_len[emitter_idx]
        if droplet_shape == "omni":
            if not 0.0 < droplet_size < float("inf"):
                gs.raise_exception(f"The size of an omni droplet must be positive and finite, got {droplet_size}.")
            envs_droplet_len = np.zeros_like(acc_droplet_len)
            is_emitting = np.ones_like(acc_droplet_len, dtype=np.bool_)
        elif droplet_length is None:
            # Use the speed to determine the length of the droplet in the emitting direction. A droplet shorter than a
            # particle is held back, its length adding up to the next one.
            envs_droplet_len = speed * self._sim.dt + acc_droplet_len
            is_emitting = envs_droplet_len >= p_size
            acc_droplet_len = np.where(is_emitting, 0.0, envs_droplet_len)
        else:
            envs_droplet_len = np.full_like(acc_droplet_len, droplet_length)
            is_emitting = envs_droplet_len > 0.0

        # The environments whose droplets have the same length share the same particles
        envs_idx_emitting = np.flatnonzero(is_emitting)
        droplets_len, envs_droplet_idx = np.unique(envs_droplet_len[is_emitting], return_inverse=True)
        next_particle = self._emitters_next_particle[emitter_idx].copy()
        emissions = []
        for i_droplet, droplet_len in enumerate(droplets_len):
            if droplet_shape == "omni":
                offsets = pu.shell_to_particles(
                    p_size=p_size,
                    outer_radius=droplet_size / 2,
                    inner_radius=0.2 * droplet_size,
                    sampler=entity.sampler,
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
                        sampler=entity.sampler,
                    )
                elif droplet_shape == "sphere":  # sphere droplet ignores droplet_length
                    offsets = pu.sphere_to_particles(
                        p_size=p_size,
                        radius=droplet_size / 2,
                        sampler=entity.sampler,
                    )
                else:
                    width, height = droplet_size if droplet_shape == "rectangle" else (droplet_size, droplet_size)
                    offsets = pu.box_to_particles(
                        p_size=p_size,
                        size=np.array([width, height, droplet_len]),
                        sampler=entity.sampler,
                    )

                positions = gu.transform_by_trans_R(
                    offsets.astype(gs.np_float, copy=False),
                    np.asarray(pos, dtype=gs.np_float),
                    gu.z_up_to_R(direction) @ gu.axis_angle_to_R(np.array([0.0, 0.0, 1.0], dtype=gs.np_float), theta),
                )
                vels = speed * direction

            check_particles_inside_boundary(positions, self.boundary_lower, self.boundary_upper)

            n_particles = len(positions)
            if n_particles > entity.n_particles:
                gs.raise_exception(
                    f"Number of particles to emit ({n_particles}) at the current step is larger than the maximum "
                    f"number of particles ({entity.n_particles})."
                )

            # The particles are recycled from the first one once an emission would run past the last one
            envs_idx = envs_idx_emitting[envs_droplet_idx == i_droplet]
            particles_start = next_particle[envs_idx]
            particles_start[particles_start + n_particles > entity.n_particles] = 0
            next_particle[envs_idx] = (particles_start + n_particles) % entity.n_particles
            emissions.append(Emission(emitter_idx, envs_idx, particles_start, positions, vels))

        # The emitter moves on once every droplet is valid, so that a call that raises leaves it as it was
        self._emitters_acc_droplet_len[emitter_idx] = acc_droplet_len
        self._emitters_next_particle[emitter_idx] = next_particle
        self._pending_emissions += emissions

        gs.logger.debug(f"Emitting {[len(emission.positions) for emission in emissions]} particles.")

    @gs.assert_built
    def reset_emitters(self, emitters_idx: int | None = None, envs_idx: IndexType | None = None) -> None:
        """Restart one emitter in the given environments, all of them if None (see 'Emitter.reset')."""
        is_reset = np.zeros(self._emitters_next_particle.shape, dtype=np.bool_)
        envs_idx = tensor_to_array(self._sim.sanitize_envs_idx(envs_idx))
        is_reset[slice(None) if emitters_idx is None else emitters_idx, envs_idx] = True
        self._emitters_next_particle[is_reset] = 0
        self._emitters_acc_droplet_len[is_reset] = 0.0
        emissions = tuple(self._pending_emissions)
        self._pending_emissions.clear()
        for emission in emissions:
            is_kept = ~is_reset[emission.emitter_idx, emission.envs_idx]
            if is_kept.any():
                self._pending_emissions.append(
                    emission._replace(
                        envs_idx=emission.envs_idx[is_kept], particles_start=emission.particles_start[is_kept]
                    )
                )

    def get_emitter_next_particle(self, emitter_idx: int) -> int | torch.Tensor:
        """Get the index of the next particle an emitter releases, in each environment (see 'Emitter.next_particle')."""
        next_particle = self._emitters_next_particle[emitter_idx]
        if self.n_envs == 0:
            return int(next_particle[0])
        return torch.tensor(next_particle, device=gs.device)

    def substep_pre_coupling(self, i_substep: int) -> None:
        self.apply_emissions()

    def apply_emissions(self) -> None:
        """Release the particles emitted since the last step, which a substep does before it reads the particles."""
        for emission in self._pending_emissions:
            n_envs, n_particles = len(emission.envs_idx), len(emission.positions)
            particle_start = self._emitters[emission.emitter_idx].entity.particle_start
            particles_idx = particle_start + emission.particles_start[:, None] + np.arange(n_particles)
            particles_idx = torch.as_tensor(particles_idx, dtype=gs.tc_int, device=gs.device)
            envs_idx = torch.as_tensor(emission.envs_idx, dtype=gs.tc_int, device=gs.device)
            poss, vels = (
                torch.as_tensor(values, dtype=gs.tc_float, device=gs.device).expand(n_envs, n_particles, 3).contiguous()
                for values in (emission.positions, emission.velocities)
            )
            actives = torch.ones((n_envs, n_particles), dtype=gs.tc_bool, device=gs.device)
            kernel_set_particles_pos(particles_idx, envs_idx, poss, self._particles_pos, self._particles_vel)
            kernel_set_values(particles_idx, envs_idx, vels, self._particles_vel)
            kernel_set_values(particles_idx, envs_idx, actives, self._particles_is_active)
            self._reset_emitted_particles(particles_idx, envs_idx)
        self._pending_emissions.clear()

    def _reset_emitted_particles(self, particles_idx: torch.Tensor, envs_idx: torch.Tensor) -> None:
        """Reset the state of the particles just emitted beside their position, velocity and activity."""
        self._reset_particles(particles_idx, envs_idx, reset_deformation=True)

    def set_state(self, state: SystemCheckpoint, envs_idx: IndexType | None = None) -> None:
        """Write back the state 'get_state' returned, restarting the emitters (see 'Solver.set_state')."""
        super().set_state(state, envs_idx)
        if self._emitters:
            self.reset_emitters(envs_idx=envs_idx)

    @gs.assert_built
    @mutates
    def set_particles_pos(self, poss, particles_idx=None, envs_idx=None) -> None:
        """
        Set the position of some particles, at rest.

        Parameters
        ----------
        poss : array_like, shape ([M,] [N,] 3)
            Target position of each particle.
        particles_idx : None | int | array_like, shape ([M,] N), optional
            Global index of the particles. If None, all particles will be considered. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        poss, particles_idx, envs_idx = self._sanitize_io_variables(
            poss, particles_idx, self.n_particles, "particles_idx", envs_idx, (3,), batched_idx=True
        )
        kernel_set_particles_pos(particles_idx, envs_idx, poss, self._particles_pos, self._particles_vel)
        self._reset_particles(particles_idx, envs_idx, reset_deformation=True)
        # Overwriting the positions of the particles clears the errors their former state flagged
        self.clear_errno(envs_idx)

    def get_particles_pos(self, particles_idx=None, envs_idx=None, *, copy: bool | None = True) -> torch.Tensor:
        """Get the position of some particles, the same in every environment (see 'set_particles_pos')."""
        pos = self._read_data(self._particles_pos, envs_idx, particles_idx, copy=copy)
        return pos[0] if self.n_envs == 0 else pos

    @gs.assert_built
    @mutates
    def set_particles_vel(self, vels, particles_idx=None, envs_idx=None) -> None:
        """Set the velocity of some particles (see 'set_particles_pos')."""
        self._write_data(
            self._particles_vel, vels, particles_idx, self.n_particles, "particles_idx", envs_idx, element_shape=(3,)
        )
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()

    def get_particles_vel(self, particles_idx=None, envs_idx=None, *, copy: bool | None = True) -> torch.Tensor:
        """Get the velocity of some particles, the same in every environment (see 'set_particles_pos')."""
        vel = self._read_data(self._particles_vel, envs_idx, particles_idx, copy=copy)
        return vel[0] if self.n_envs == 0 else vel

    @gs.assert_built
    @mutates(differentiable=False)
    def set_particles_active(self, actives, particles_idx=None, envs_idx=None) -> None:
        """Set whether some particles take part in the simulation (see 'set_particles_pos')."""
        actives, particles_idx, envs_idx = self._sanitize_io_variables(
            actives, particles_idx, self.n_particles, "particles_idx", envs_idx, dtype=gs.tc_bool, batched_idx=True
        )
        kernel_set_values(particles_idx, envs_idx, actives, self._particles_is_active)
        self._reset_particles(particles_idx, envs_idx, reset_deformation=False)

    def get_particles_active(self, particles_idx=None, envs_idx=None, *, copy: bool | None = True) -> torch.Tensor:
        """Get whether some particles take part in the simulation (see 'set_particles_pos')."""
        is_active = self._read_data(self._particles_is_active, envs_idx, particles_idx, copy=copy)
        return is_active[0] if self.n_envs == 0 else is_active

    def get_particles_mass(self, particles_idx=None, envs_idx=None) -> torch.Tensor:
        """Get the mass of some particles (see 'set_particles_pos')."""
        # The particles store their mass multiplied by 'particle_mass_scale', the same in every environment
        masses = (qd_to_torch(self._particles_mass) / self.particle_mass_scale)[None].expand(self.n_envs_, -1)
        masses = masses[indices_to_mask(envs_idx, particles_idx, boolean_mask=False, pair_rows=True)]
        return masses[0] if self.n_envs == 0 else masses

    def _reset_particles(self, particles_idx: torch.Tensor, envs_idx: torch.Tensor, reset_deformation: bool) -> None:
        """
        Reset the state of the given particles beside their position and velocity, after they moved or changed activity.

        `reset_deformation` asks a deformable material to restart undeformed.
        """
        pass

    @property
    def is_active(self) -> bool:
        return self.n_particles > 0

    @property
    def particle_mass_scale(self) -> float:
        """The factor the particles store their mass multiplied by, for numerical robustness."""
        return 1.0

    @property
    def n_particles(self) -> int:
        return self._n_particles

    @property
    def particle_size(self) -> float:
        return self._particle_size

    @property
    def particle_radius(self) -> float:
        return self._particle_size / 2.0

    @property
    def upper_bound(self) -> np.ndarray:
        return self._upper_bound

    @property
    def lower_bound(self) -> np.ndarray:
        return self._lower_bound

    @property
    def boundary_lower(self) -> np.ndarray:
        """The lower corner of the boundary confining the particles, inside the domain by the padding."""
        return self._lower_bound + self.boundary_padding

    @property
    def boundary_upper(self) -> np.ndarray:
        """The upper corner of the boundary confining the particles, inside the domain by the padding."""
        return self._upper_bound - self.boundary_padding


class ParticleScopedRenderContext(ScopedRenderContext[ParticleSolver]):
    """The particles of a particle-based solver as drawn, the visual meshes they skin, and the surfaces reconstructed
    from the active particles of the entities drawn as such.

    The structure of the material of an entity decides how it is drawn (see 'Material.structure'): a deformable or
    tearable entity skins a visual mesh on its particles, an amorphous one is drawn as the surface reconstructed from
    them. A tearable entity whose skinned mesh tore is drawn as a reconstructed surface in that environment until the
    next reset.
    """

    debug_vis_modes = gs.entities.MPM._debug_vis_modes
    boundary_color: ClassVar[UnitIntervalVec4Type] = (0.0, 1.0, 1.0, 1.0)
    """The color of the marker of the boundary confining the particles."""

    def build(self) -> None:
        solver = self.owner
        self._skinned_entities = [entity for entity in solver.entities if entity.n_vverts > 0]
        # The first vertex of the visual mesh of each skinned entity among the skinned vertices, entity by entity
        entities_n_vverts = np.array([entity.n_vverts for entity in self._skinned_entities], dtype=gs.np_int)
        self._entities_vvert_start = dict(
            zip(self._skinned_entities, (np.cumsum(entities_n_vverts) - entities_n_vverts).tolist())
        )
        self.dynamic_textures = DynamicTextures(
            [(entity.vmesh, entity, entity) for entity in self._skinned_entities], solver.n_envs
        )
        self._tearable_entities = [
            entity for entity in self._skinned_entities if entity.material.structure == STRUCTURE.TEARABLE
        ]
        # The edges of the skinned meshes of the tearable entities, whose stretch is measured at each refresh
        edges_vverts_idx, edges_length0 = [], []
        for entity in self._tearable_entities:
            edges = entity.vmesh.trimesh.edges_unique
            edges_length = entity.vmesh.trimesh.edges_unique_length
            is_edge_kept = edges_length > gs.EPS
            edges_vverts_idx.append(edges[is_edge_kept] + self._entities_vvert_start[entity])
            edges_length0.append(edges_length[is_edge_kept])
        self._skinned = SkinnedMeshes(
            sizes=dict(
                vverts=int(entities_n_vverts.sum()),
                vvert_supports=solver.options.vis.n_support_neighbors,
                skinned_entities=len(self._tearable_entities),
                skinned_edges=sum(map(len, edges_length0)),
                envs=solver.n_envs_,
            ),
            values=dict(STRETCH_MAX=SKINNED_EDGE_STRETCH_MAX),
        )
        if self._tearable_entities:
            self._skinned.entities_is_intact.fill(True)
            self._skinned.edges_vverts_idx.from_numpy(np.concatenate(edges_vverts_idx, dtype=gs.np_int))
            self._skinned.edges_length0.from_numpy(np.concatenate(edges_length0, dtype=gs.np_float))
            self._skinned.edges_entity_idx.from_numpy(
                np.concatenate(
                    [
                        np.full(len(entity_edges_length0), i_t, dtype=gs.np_int)
                        for i_t, entity_edges_length0 in enumerate(edges_length0)
                    ]
                )
            )
        # The particles of each entity, and the surface its reconstructed surface is drawn with for an entity drawn as
        # such, None otherwise, made as the scoped context builds.
        self._entities_points: list[Points] = []
        # The particles standing for the surfaces reconstructed at the latest refresh (see 'update_shapes')
        self._surfaces_points: tuple[Points, ...] = ()
        # The edges of the box confining the particles
        self._boundary: tuple[Lines, ...] = ()
        self._boundary_t = torch.as_tensor(
            np.stack((solver.boundary_lower, solver.boundary_upper)), dtype=gs.tc_float, device=gs.device
        )
        self._entities_recon_surface: list[Surface | None] = []
        # The weights of a visual vertex are its barycentric coordinates in the simplex of its support particles, chosen
        # among its nearest particles at rest. The distances of the vertices to the particles are computed by chunks of
        # bounded memory, a chunk holding one vertex at least. Four supports span the space around the vertex, each one
        # being the nearest particle off the flat of the previous ones (see SUPPORTS_SPREAD_MIN), and the nearest other
        # particles complete them. A vertex whose entity holds no particle off that flat is placed at its projection
        # onto the flat.
        n_supports = solver.options.vis.n_support_neighbors
        spread_min = SUPPORTS_SPREAD_MIN * solver.particle_size
        for entity in self._skinned_entities:
            vverts, particles = entity.vmesh.verts.astype(gs.np_float, copy=False), entity.init_particles
            chunk_size = max(VVERTS_DIST_SQ_MAX_SIZE // len(particles), 1)
            supports_idx = np.empty((len(vverts), n_supports), dtype=gs.np_int)
            supports_offset_pinv = np.empty((len(vverts), n_supports - 1, 3), dtype=gs.np_float)
            for i_vv_start in range(0, len(vverts), chunk_size):
                chunk = slice(i_vv_start, i_vv_start + chunk_size)
                dist_sq = np.sum(np.square(vverts[chunk, None, :] - particles), axis=-1)
                vverts_idx = np.arange(len(dist_sq))
                simplex_idx = np.empty((len(dist_sq), 4), dtype=gs.np_int)
                simplex_dir = np.zeros((len(dist_sq), 3, 3), dtype=gs.np_float)
                is_simplex_dir_found = np.empty((len(dist_sq), 3), dtype=bool)
                simplex_idx[:, 0] = np.argmin(dist_sq, axis=1)
                # The offsets of the particles off the flat of the supports of the simplex chosen so far, and the
                # distances of the particles left to choose. When no particle lies off the flat, the next supports of
                # the simplex are the nearest particles left, and the flat keeps its directions.
                particles_offset = particles - particles[simplex_idx[:, 0], None]
                particles_dist_sq = dist_sq.copy()
                particles_dist_sq[vverts_idx, simplex_idx[:, 0]] = np.inf
                for i_dir in range(3):
                    particles_dist_sq_flat = np.sum(np.square(particles_offset), axis=-1)
                    is_off_flat = particles_dist_sq_flat >= spread_min**2
                    is_simplex_dir_found[:, i_dir] = is_off_flat.any(axis=1)
                    is_candidate = is_off_flat | ~is_simplex_dir_found[:, i_dir, None]
                    simplex_idx[:, i_dir + 1] = np.argmin(np.where(is_candidate, particles_dist_sq, np.inf), axis=1)
                    particles_dist_sq[vverts_idx, simplex_idx[:, i_dir + 1]] = np.inf
                    simplex_offset = particles_offset[vverts_idx, simplex_idx[:, i_dir + 1]]
                    simplex_dist = np.sqrt(particles_dist_sq_flat[vverts_idx, simplex_idx[:, i_dir + 1]])
                    simplex_dir[:, i_dir] = np.divide(
                        simplex_offset,
                        simplex_dist[:, None],
                        out=np.zeros_like(simplex_offset),
                        where=is_simplex_dir_found[:, i_dir, None],
                    )
                    particles_offset -= particles_offset @ simplex_dir[:, i_dir, :, None] * simplex_dir[:, i_dir, None]
                n_fill = n_supports - 4
                fill_idx = np.argpartition(particles_dist_sq, n_fill, axis=1)[:, :n_fill]
                fill_dist_sq = np.take_along_axis(particles_dist_sq, fill_idx, axis=1)
                fill_idx = np.take_along_axis(fill_idx, np.lexsort((fill_idx, fill_dist_sq)), axis=1)
                supports_idx[chunk] = np.concatenate((fill_idx, simplex_idx), axis=1)
                supports_pos = particles[supports_idx[chunk]]
                supports_offset = supports_pos[:, :-1].swapaxes(-2, -1) - supports_pos[:, -1, :, None]
                # The weights reproduce the projection of the vertex onto the flat of its simplex, the offsets of the
                # supports being restricted to the directions of that flat, as many as the simplex spans.
                simplex_n_dirs = is_simplex_dir_found.sum(axis=1)
                for n_dirs in range(4):
                    is_n_dirs = simplex_n_dirs == n_dirs
                    flat_dir = simplex_dir[is_n_dirs, :n_dirs]
                    flat_offset = flat_dir @ supports_offset[is_n_dirs]
                    supports_offset_pinv[chunk][is_n_dirs] = np.linalg.pinv(flat_offset) @ flat_dir
            kernel_add_vverts(
                self._entities_vvert_start[entity],
                entity.particle_start,
                supports_idx,
                vverts,
                particles,
                supports_offset_pinv,
                self._skinned,
            )

        gravity = tuple(np.atleast_2d(tensor_to_array(solver.get_gravity()))[0].tolist())
        lower_bound, upper_bound = tuple(solver.lower_bound.tolist()), tuple(solver.upper_bound.tolist())
        shapes: list[Shape] = []
        i_t = 0
        for entity in solver.entities:
            seg_keys = SegmentationKeys(entity.idx, entity.idx, entity.idx)
            surface = entity.surface if entity.n_vverts == 0 else entity.vmesh.surface
            # The deprecated 'vis_mode' of an entity shows its particles as the scene looks, and nothing else
            is_pinned = entity.surface.vis_mode is not None
            particles_slice = slice(entity.particle_start, entity.particle_start + entity.n_particles)
            points = Points(
                ArrayRef(solver._particles_pos, particles_slice),
                solver.particle_radius,
                surface=surface,
                seg_keys=seg_keys,
                vel=ArrayRef(solver._particles_vel, particles_slice),
                is_active=ArrayRef(solver._particles_is_active, particles_slice),
                physics=ParticlesPhysics(entity.material.rho, gravity, lower_bound, upper_bound),
                roles=ShapeRoles.of(entity.idx, is_looks=is_pinned, is_debug=True),
                _views=frozenset(("particle",)),
                # The particles are drawn with their velocities
                invalidated_by={solver: (StateChange.GEOMETRY, StateChange.DYNAMICS)},
            )
            self._entities_points.append(points)
            shapes.append(points)
            is_reconstructed = entity.material.structure == STRUCTURE.AMORPHOUS or isinstance(
                entity.morph, gs.morphs.Nowhere
            )
            is_torn_reconstructed = False
            if not is_reconstructed and entity.n_vverts > 0:
                # A visual mesh whose UVs do not map its vertices one to one is drawn without texture
                uvs = entity.vmesh.uvs
                if uvs is not None and len(uvs) != entity.n_vverts:
                    uvs = None
                is_tearable = entity.material.structure == STRUCTURE.TEARABLE
                vvert_start = self._entities_vvert_start[entity]
                shapes.append(
                    DynamicMesh(
                        entity.vmesh.faces,
                        surface,
                        ArrayRef(self._skinned.pos, slice(vvert_start, vvert_start + entity.n_vverts)),
                        uvs,
                        seg_keys,
                        particles=points,
                        is_active=ArrayRef(self._skinned.entities_is_intact, i_t) if is_tearable else None,
                        textures=self.dynamic_textures.get(entity.vmesh),
                        roles=ShapeRoles.of(entity.idx, is_looks=not is_pinned, is_debug=False),
                        invalidated_by={solver: (StateChange.GEOMETRY,)},
                    )
                )
                i_t += is_tearable
                is_torn_reconstructed = is_tearable
            # An amorphous entity is drawn as a reconstructed surface, and a tearable one in the environments it tore in
            recon_surface = None
            if (is_reconstructed or is_torn_reconstructed) and not is_pinned:
                recon_surface = surface.model_copy(update=dict(smooth=True))
            self._entities_recon_surface.append(recon_surface)
        if solver.options.vis.boundary:
            # The corner i of the box takes along each axis the upper bound where its bit of i is set, so that the
            # corners of an edge differ by one bit.
            corners = np.array(tuple(itertools.product(*zip(solver.boundary_lower, solver.boundary_upper))))
            edges_corners_idx = [(i, j) for i, j in itertools.combinations(range(8), 2) if (i ^ j).bit_count() == 1]
            edges_corners = torch.tensor(corners[np.array(edges_corners_idx)], dtype=gs.tc_float, device=gs.device)
            edges_corners = edges_corners.expand((solver.n_envs_, *edges_corners.shape))
            self._boundary = (
                Lines(edges_corners[..., 0, :], edges_corners[..., 1, :], radius=0.002, color=self.boundary_color),
            )
        self._shapes = tuple(shapes)

    def update_markers(self, envs_idx: torch.Tensor) -> tuple[Shape, ...]:
        return self._boundary

    def update_shapes(self, envs_idx: torch.Tensor | None, view: str) -> tuple[Shape, ...]:
        """Skin the visual meshes, detect their tears, and return the shapes of a representation.

        Particles stand for the reconstructed surfaces among them: those of every amorphous entity, and of each torn
        entity in the environments it tore in.
        """
        if envs_idx is not None:
            solver = self.owner
            if self._skinned_entities:
                kernel_update_skinned_vverts(envs_idx, solver._particles_pos, self._skinned)
            envs_is_intact = None
            if self._tearable_entities:
                kernel_update_skinned_tear(envs_idx, self._skinned)
                envs_is_intact = qd_to_torch(self._skinned.entities_is_intact, envs_idx, transpose=True)
            surfaces_points = []
            i_t = 0
            for entity, points, recon_surface in zip(
                solver.entities, self._entities_points, self._entities_recon_surface
            ):
                is_tearable = entity.n_vverts > 0 and entity.material.structure == STRUCTURE.TEARABLE
                if recon_surface is None:
                    i_t += is_tearable
                    continue
                envs_shown_idx = envs_idx
                if is_tearable:
                    envs_shown_idx = envs_idx[torch.logical_not(envs_is_intact[:, i_t])]
                    i_t += 1
                    if len(envs_shown_idx) == 0:
                        continue
                # The particles stand for the surface reconstructed from them, which draws the entity as it looks. They
                # view the arrays of the particles in every environment, and copy those of the environments showing
                # the surface otherwise.
                particles_slice = slice(entity.particle_start, entity.particle_start + entity.n_particles)
                arrays = [
                    ArrayRef(array, particles_slice)
                    for array in (solver._particles_pos, solver._particles_vel, solver._particles_is_active)
                ]
                if len(envs_shown_idx) < solver.n_envs_:
                    arrays = [array.view(is_per_env=True)[envs_shown_idx] for array in arrays]
                pos, vel, is_active = arrays
                surfaces_points.append(
                    points.fork(
                        uid=gs.UID(),
                        pos=pos,
                        surface=recon_surface,
                        vel=vel,
                        is_active=is_active,
                        envs_idx=None if len(envs_shown_idx) == solver.n_envs_ else envs_shown_idx,
                        roles=ShapeRoles.of(entity.idx, is_looks=True, is_debug=False),
                        _views=frozenset(),
                        is_surface=True,
                    )
                )
            self._surfaces_points = tuple(surfaces_points)
        return select_view_shapes((*self._shapes, *self._surfaces_points), view)

    def reconstruct(self, points: Points) -> tuple[DynamicMesh, ...]:
        solver = self.owner
        # The particles the boundary clamps onto one of its edges or corners crowd along a line or onto a single point,
        # all neighbours of each other, which makes the time and memory of a reconstruction grow with the square of
        # their number. They are left out, the particles resting against a single wall staying in.
        particles_n_clamped_axes = (
            torch.isclose(points.pos[..., None, :], self._boundary_t, rtol=gs.EPS, atol=gs.EPS).any(dim=-2).sum(dim=-1)
        )
        particles_is_kept = torch.logical_and(points.is_active, particles_n_clamped_axes < 2)
        # The particles kept in every environment are selected on the device. For surface_nets keep them on device and
        # copy only the reconstructed surface back to the host.
        envs_n_kept = tensor_to_array(particles_is_kept.sum(dim=-1))
        if solver.options.vis.recon_backend == "surface_nets":
            if (envs_n_kept == points.pos.shape[1]).all():
                particles_pos_envs = tuple(points.pos[i_b_] for i_b_ in range(points.pos.shape[0]))
            else:
                particles_pos_envs = torch.split(points.pos[particles_is_kept], envs_n_kept.tolist())
        else:
            particles_pos = tensor_to_array(points.pos[particles_is_kept])
            particles_pos_envs = np.split(particles_pos, np.cumsum(envs_n_kept)[:-1])
        meshes = []
        for i_b_, positions in enumerate(particles_pos_envs):
            vertices, faces, normals = pu._particles_to_mesh_arrays(
                positions=positions,
                radius=solver.particle_radius,
                backend=solver.options.vis.recon_backend,
            )
            env_idx = points.envs_idx[i_b_ : i_b_ + 1]
            # The surface is reconstructed on the host, where the renderers drawing it read its vertices, so that its
            # arrays, made anew at each refresh, take no device memory.
            meshes.append(
                DynamicMesh(
                    torch.from_numpy(faces),
                    points.surface,
                    torch.from_numpy(vertices[None]),
                    seg_keys=points.seg_keys,
                    roles=points.roles,
                    particles=points.fork(
                        uid=gs.UID(),
                        pos=points.pos[i_b_ : i_b_ + 1],
                        vel=points.vel[i_b_ : i_b_ + 1],
                        is_active=points.is_active[i_b_ : i_b_ + 1],
                        envs_idx=env_idx,
                    ),
                    envs_idx=env_idx,
                    normals=None if normals is None else torch.from_numpy(normals[None]),
                )
            )
        return tuple(meshes)

    def reset(self, envs_idx: IndexType | None = None) -> None:
        super().reset(envs_idx)
        if self._tearable_entities:
            envs_idx_sanitized = self._context._sanitize_envs_idx(envs_idx)
            kernel_reset_skinned_tear(envs_idx_sanitized, self._skinned)


@qd.kernel(fastcache=True)
def kernel_add_vverts(
    i_vv_start: int,
    i_p_start: int,
    supports_idx_local: qd.types.ndarray(),
    vverts: qd.types.ndarray(element_dim=1),
    particles: qd.types.ndarray(element_dim=1),
    supports_offset_pinv: qd.types.ndarray(element_dim=2),
    skinned: SkinnedMeshes,
):
    """
    Bind the given vverts to their supporting particles, whose positions skin them for rendering.

    The weights of a vvert are its barycentric coordinates in the simplex of its support particles,
    `supports_offset_pinv` mapping its offset from the last support to the others.
    """
    n_supports = supports_idx_local.shape[1]
    for i_vv_ in range(vverts.shape[0]):
        i_vv = i_vv_ + i_vv_start
        pos = vverts[i_vv_]
        offset_pinv = supports_offset_pinv[i_vv_]
        i_p_ = supports_idx_local[i_vv_, n_supports - 1]
        weights = offset_pinv @ (pos - particles[i_p_])
        for i_support in range(n_supports - 1):
            skinned.supports_weight[i_vv][i_support] = weights[i_support]
        skinned.supports_weight[i_vv][n_supports - 1] = 1.0 - weights.sum()
        for i_support in range(n_supports):
            skinned.supports_idx[i_vv][i_support] = supports_idx_local[i_vv_, i_support] + i_p_start


@qd.kernel(fastcache=True)
def kernel_set_particles_pos(
    particles_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    poss: qd.types.ndarray(),
    particles_pos: qd.Tensor,
    particles_vel: qd.Tensor,
):
    """Set the position of some particles, at rest."""
    for i_p_, i_b_ in qd.ndrange(particles_idx.shape[1], envs_idx.shape[0], axes=qd.static(eoa(particles_pos))):
        i_p = particles_idx[i_b_, i_p_]
        i_b = envs_idx[i_b_]
        # See 'kernel_set_values' in base_solver.py
        if i_p >= 0:
            particles_pos[i_p, i_b] = qd.Vector([poss[i_b_, i_p_, 0], poss[i_b_, i_p_, 1], poss[i_b_, i_p_, 2]])
            particles_vel[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.kernel(fastcache=True)
def kernel_update_skinned_vverts(envs_idx: qd.Tensor, particles_pos: qd.Tensor, skinned: SkinnedMeshes):
    """Write each visual vertex skinned on the particles, the weighted sum of the positions of its support particles, in
    the environments `envs_idx`."""
    for i_vv, i_b_ in qd.ndrange(skinned.supports_idx.shape[0], envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        vvert_pos = qd.Vector.zero(gs.qd_float, 3)
        for i_support in qd.static(range(skinned.supports_idx[i_vv].n)):
            i_p = skinned.supports_idx[i_vv][i_support]
            vvert_pos = vvert_pos + particles_pos[i_p, i_b] * skinned.supports_weight[i_vv][i_support]
        skinned.pos[i_vv, i_b] = vvert_pos


@qd.kernel(fastcache=True)
def kernel_update_skinned_tear(envs_idx: qd.Tensor, skinned: SkinnedMeshes):
    """Mark torn the tearable entities an edge of whose skinned visual mesh stretched past its limit, in the
    environments `envs_idx`."""
    for i_edge, i_b_ in qd.ndrange(skinned.edges_length0.shape[0], envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        i_vv1 = skinned.edges_vverts_idx[i_edge][0]
        i_vv2 = skinned.edges_vverts_idx[i_edge][1]
        edge_length = (skinned.pos[i_vv1, i_b] - skinned.pos[i_vv2, i_b]).norm()
        if edge_length > skinned.STRETCH_MAX[None] * skinned.edges_length0[i_edge]:
            i_e_ = skinned.edges_entity_idx[i_edge]
            skinned.entities_is_intact[i_e_, i_b] = False


@qd.func
def func_get_particles_momentum(
    i_b: int,
    pos: qd.types.vector(3),
    particles_is_moved: qd.Tensor,
    particles: ParticlesState,
    hash_grid: SpatialHashGrid,
    particles_info: ParticlesInfo,
    half_size: float,
    n_cells: int,
    is_reordered: qd.template(),
):
    """
    Return the total momentum and mass of the selected particles within a cube around a position.

    The cube is centered at `pos` with half side `half_size`. The particles are searched for among the cells of the hash
    grid of the solver, `n_cells` along each axis from the one holding the lowest corner of the cube.
    """
    base = func_hash_wrap_cell(func_hash_pos_to_cell(pos - half_size, hash_grid), hash_grid)
    momentum = qd.Vector.zero(gs.qd_float, 3)
    mass = gs.qd_float(0.0)
    n_cells_distinct = func_count_distinct_cells(n_cells, hash_grid)
    for offset in qd.grouped(qd.ndrange(n_cells_distinct[0], n_cells_distinct[1], n_cells_distinct[2])):
        i_s = func_hash_cell_to_slot(base + offset, hash_grid)
        i_p_start = hash_grid.slots_particle_start[i_s, i_b]
        for i_p_ in range(i_p_start, i_p_start + hash_grid.slots_n_particles[i_s, i_b]):
            i_p = hash_grid.particles_idx[i_p_, i_b]
            i_state = i_p_ if qd.static(is_reordered) else i_p
            if qd.abs(pos - particles.pos[i_state, i_b]).max() < half_size and particles_is_moved[i_state, i_b]:
                mass_i = particles_info.mass[i_p]
                momentum = momentum + mass_i * particles.vel[i_state, i_b]
                mass = mass + mass_i
    return momentum, mass


@qd.func
def func_add_particles_velocity(
    i_b: int,
    pos: qd.types.vector(3),
    dv: qd.types.vector(3),
    particles_is_moved: qd.Tensor,
    particles: ParticlesState,
    hash_grid: SpatialHashGrid,
    half_size: float,
    n_cells: int,
    is_reordered: qd.template(),
):
    """
    Add a velocity to the selected particles in the cube of func_get_particles_momentum.

    A common velocity change divides the impulse in proportion to each particle's mass.
    """
    base = func_hash_wrap_cell(func_hash_pos_to_cell(pos - half_size, hash_grid), hash_grid)
    n_cells_distinct = func_count_distinct_cells(n_cells, hash_grid)
    for offset in qd.grouped(qd.ndrange(n_cells_distinct[0], n_cells_distinct[1], n_cells_distinct[2])):
        i_s = func_hash_cell_to_slot(base + offset, hash_grid)
        i_p_start = hash_grid.slots_particle_start[i_s, i_b]
        for i_p_ in range(i_p_start, i_p_start + hash_grid.slots_n_particles[i_s, i_b]):
            i_p = hash_grid.particles_idx[i_p_, i_b]
            i_state = i_p_ if qd.static(is_reordered) else i_p
            if qd.abs(pos - particles.pos[i_state, i_b]).max() < half_size and particles_is_moved[i_state, i_b]:
                particles.vel[i_state, i_b] = particles.vel[i_state, i_b] + dv


@qd.kernel(fastcache=True)
def kernel_reset_skinned_tear(envs_idx: qd.types.ndarray(), skinned: SkinnedMeshes):
    for i_e_, i_b_ in qd.ndrange(skinned.entities_is_intact.shape[0], envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        skinned.entities_is_intact[i_e_, i_b] = True
