import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.boundaries import CubeBoundary, func_impose_cube_boundary
from genesis.engine.entities import PBD2DEntity, PBD3DEntity, PBDFreeParticleEntity, PBDParticleEntity
from genesis.engine.entities.pbd_entity import (
    PBDClothDescription,
    PBDElasticDescription,
    PBDEntityDescription,
    PBDTetEntity,
)
from genesis.engine.materials import PBD
from genesis.engine.render_context import CONSTRAINT_COLOR, ArrayRef, Points, ScopedRenderContext, Shape
from genesis.engine.state_change import StateChange, mutates
from genesis.options.solvers import PBDOptions
from genesis.options.surfaces import Surface
from genesis.utils.data import ENVS, Config, ConfigItem, Data, DataItem, DataKind, Size, eoa, field, iter_data
from genesis.utils.geom import (
    PARTICLES,
    SpatialHashGrid,
    func_count_distinct_cells,
    func_hash_cell_to_slot,
    func_hash_pos_to_cell,
    func_hash_sort_particles,
    func_hash_wrap_cell,
    hash_grid_sizes,
    qd_inv_transform_by_trans_quat,
    qd_transform_by_trans_quat,
)
from genesis.utils.misc import qd_to_torch

from .base_solver import SimulatorInfo, SimulatorState, Solver, func_get_time
from .particle_solver import ParticlesInfo, ParticlesState, ParticleScopedRenderContext, ParticleSolver
from .rigid.abd.forward_dynamics import func_vel_at_point
from .rigid.data import LinksState

if TYPE_CHECKING:
    from genesis.engine.simulator import Simulator


# The scale of the size of the markers of the fixed particles, larger than the particles to stand out of them
FIXED_PARTICLE_SIZE_SCALE = 1.5

EDGES = Size("edges")
INNER_EDGES = Size("inner_edges")
ELEMS = Size("elems")
# The arrays of the particles attached to rigid links, which a scene without rigid bodies leaves out
LINK_ATTACHMENTS = "link_attachments"


class PBDParticles(ParticlesState):
    """
    Runtime state of the position-based dynamics (PBD) particles, one value per particle and environment.

    `pos_prev` is the position at the start of the substep, `dpos` the correction of the position a constraint
    projection accumulates, and `lam` the Lagrange multiplier of the density constraint. A particle that is not free
    takes no correction, and follows what the user or a rigid link imposes.
    """

    # The positions the substep starts from, which it moves afterward
    pos_prev: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH)
    dpos: qd.Tensor = field((float, 3))
    lam: qd.Tensor = field(float)
    is_free: qd.Tensor = field(bool, change=StateChange.DYNAMICS)
    is_active: qd.Tensor = field(bool, change=StateChange.GEOMETRY)


class PBDParticlesInfo(ParticlesInfo):
    """
    Model parameters of the position-based dynamics (PBD) particles, one value per particle.

    `pos0` is the position at rest, `rho0` the rest density of a liquid, `mu_s` and `mu_k` the static and
    kinetic friction coefficients, and the relaxations scale the corrections of the density and viscosity constraints.
    """

    pos0: qd.Tensor = field((float, 3))
    rho0: qd.Tensor = field(float)
    material_type: qd.Tensor = field(int)
    mu_s: qd.Tensor = field(float)
    mu_k: qd.Tensor = field(float)
    air_resistance: qd.Tensor = field(float)
    density_relaxation: qd.Tensor = field(float)
    viscosity_relaxation: qd.Tensor = field(float)


class PBDEdgesInfo(Data, kind=DataKind.CONSTANT, shape=(EDGES,)):
    """The stretch constraints, one per edge between the two particles `particles_idx`."""

    len0: qd.Tensor = field(float)
    stretch_compliance: qd.Tensor = field(float)
    stretch_relaxation: qd.Tensor = field(float)
    particles_idx: qd.Tensor = field((int, 2))


class PBDInnerEdgesInfo(Data, kind=DataKind.CONSTANT, shape=(INNER_EDGES,)):
    """
    The bending constraints, one per inner edge.

    The edge joins the first two particles of `particles_idx`, its adjacent faces closing on the last two.
    """

    len0: qd.Tensor = field(float)
    bending_compliance: qd.Tensor = field(float)
    bending_relaxation: qd.Tensor = field(float)
    particles_idx: qd.Tensor = field((int, 4))


class PBDElemsInfo(Data, kind=DataKind.CONSTANT, shape=(ELEMS,)):
    """The volume constraints, one per tetrahedron of the four particles `particles_idx`."""

    vol0: qd.Tensor = field(float)
    volume_compliance: qd.Tensor = field(float)
    volume_relaxation: qd.Tensor = field(float)
    particles_idx: qd.Tensor = field((int, 4))


class PBDState(Data, kind=DataKind.STATE):
    """
    Runtime state of the position-based dynamics (PBD) solver.

    The constraints of the topology run on the particles, those of their neighborhood on the copy of the particles
    sorted by hash grid cell, `particles_reordered`, which the particles take back at the end of the substep. The
    particles animated by a rigid link follow the point `attach_local_pos` of the link `attach_link_idx`, -1 for none.
    """

    particles: PBDParticles
    particles_reordered: PBDParticles = field(kind=DataKind.SCRATCH)
    hash_grid: SpatialHashGrid
    # The error flags of each env, which no kernel of the solver raises (see 'ErrnoMixin.register_errors')
    errno: qd.Tensor = field(int, shape=(ENVS,))
    attach_link_idx: qd.Tensor = field(int, shape=(PARTICLES, ENVS), labels=LINK_ATTACHMENTS)
    attach_local_pos: qd.Tensor = field((float, 3), shape=(PARTICLES, ENVS), labels=LINK_ATTACHMENTS)


class PBDInfo(Data, kind=DataKind.CONSTANT):
    """
    Model parameters of the position-based dynamics (PBD) solver.

    The smoothing kernels of the density and viscosity constraints take the distances between particles divided by
    `dist_scale`, which gives them a support radius of one, and `POLY6_COEF` and `SPIKY_COEF` normalize them.
    `LAM_EPS` regularizes the Lagrange multiplier of the density constraint, `S_CORR_DELTA_Q` and `S_CORR_K` shape its
    artificial pressure, and `animate_inv_dt` is the inverse time step the particles attached to rigid links are
    animated with, clamped to avoid large jerks.
    """

    particles: PBDParticlesInfo
    edges: PBDEdgesInfo
    inner_edges: PBDInnerEdgesInfo
    elems: PBDElemsInfo
    boundary: CubeBoundary
    gravity: qd.Tensor = field((float, 3), shape=(ENVS,), kind=DataKind.INFO)
    substep_dt: qd.Tensor = field(float, shape=())
    substep_dt_sq: qd.Tensor = field(float, shape=())
    animate_inv_dt: qd.Tensor = field(float, shape=())
    particle_size: qd.Tensor = field(float, shape=())
    dist_scale: qd.Tensor = field(float, shape=())
    POLY6_COEF: qd.Tensor = field(float, shape=())
    SPIKY_COEF: qd.Tensor = field(float, shape=())
    LAM_EPS: qd.Tensor = field(float, shape=())
    S_CORR_DELTA_Q: qd.Tensor = field(float, shape=())
    S_CORR_K: qd.Tensor = field(float, shape=())
    EPS: qd.Tensor = field(float, shape=())


class PBDConfig(Config):
    """
    The iterations of the constraint projections of the position-based dynamics (PBD) solver.

    Its kernels unroll them.
    """

    n_stretch_iterations: int
    n_bending_iterations: int
    n_volume_iterations: int
    n_density_iterations: int
    n_viscosity_iterations: int


class PBDSolver(ParticleSolver, Solver[PBDOptions]):
    entity_spec_cls: ClassVar[type[gs.entities.Spec]] = gs.entities.PBD

    # Its whole state lives in the arrays 'data' yields (see 'CheckpointMixin')
    is_checkpointable = True

    class MATERIAL(gs.IntEnum):
        CLOTH = 0
        ELASTIC = 1
        LIQUID = 2
        # Particles following no physics
        PARTICLE = 3

    # ------------------------------------------------------------------------------------
    # --------------------------------- Initialization -----------------------------------
    # ------------------------------------------------------------------------------------

    def __init__(self, sim: "Simulator", options: PBDOptions) -> None:
        super().__init__(sim, options)

        self._max_stretch_solver_iterations = options.max_stretch_solver_iterations
        self._max_bending_solver_iterations = options.max_bending_solver_iterations
        self._max_volume_solver_iterations = options.max_volume_solver_iterations
        self._max_density_solver_iterations = options.max_density_solver_iterations
        self._max_viscosity_solver_iterations = options.max_viscosity_solver_iterations

        self._hash_grid_cell_size = options.hash_grid_cell_size
        self._hash_grid_res = options._hash_grid_res

        # The totals over the entities added so far, which 'add_entity' keeps up to date
        self._n_edges = 0
        self._n_inner_edges = 0
        self._n_elems = 0

        self.pbd_state: PBDState | None = None
        self.pbd_info: PBDInfo | None = None
        self.pbd_config: PBDConfig | None = None

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        is_unused = not self.is_active
        has_rigid = self._sim.rigid_solver.is_active
        sizes = dict(envs=self.n_envs_, particles=self._n_particles)
        self.pbd_state = PBDState(
            sizes=dict(sizes, **hash_grid_sizes(math.prod(self._hash_grid_res))),
            values=dict(hash_grid=dict(cell_size=self._hash_grid_cell_size, grid_res=self._hash_grid_res)),
            env_first=False,
            unused=True if is_unused else dict(link_attachments=not has_rigid),
        )
        if self.is_active and has_rigid:
            self.pbd_state.attach_link_idx.fill(-1)
            self.pbd_state.attach_local_pos.fill(0.0)
        self.register_errors(self.pbd_state.errno, {})
        info_values = {}
        if self.is_active:
            # The kernels of the density and viscosity constraints have a support radius of one once the distances are
            # divided by the scale.
            info_values = dict(
                boundary=dict(lower=self.boundary_lower, upper=self.boundary_upper, restitution=0.0),
                substep_dt=self.substep_dt,
                substep_dt_sq=self.substep_dt**2,
                animate_inv_dt=min(1.0 / self.substep_dt, 50.0),
                particle_size=self._particle_size,
                dist_scale=self.particle_radius / 0.4,
                POLY6_COEF=315.0 / (64 * math.pi),
                SPIKY_COEF=-45.0 / math.pi,
                LAM_EPS=100.0,
                S_CORR_DELTA_Q=0.3,
                S_CORR_K=0.0001,
                EPS=gs.EPS,
            )
        self.pbd_info = PBDInfo(
            sizes=dict(sizes, edges=self._n_edges, inner_edges=self._n_inner_edges, elems=self._n_elems),
            values=info_values,
            unused=is_unused,
        )
        self.pbd_config = PBDConfig(
            n_stretch_iterations=self._max_stretch_solver_iterations,
            n_bending_iterations=self._max_bending_solver_iterations,
            n_volume_iterations=self._max_volume_solver_iterations,
            n_density_iterations=self._max_density_solver_iterations,
            n_viscosity_iterations=self._max_viscosity_solver_iterations,
        )
        self._particles_pos = self.pbd_state.particles.pos
        self._particles_vel = self.pbd_state.particles.vel
        self._particles_is_active = self.pbd_state.particles.is_active
        self._particles_mass = self.pbd_info.particles.mass

        if self.is_active:
            for entity in self._entities:
                entity._add_to_solver()

        self._build_gravity(self.pbd_info.gravity)

        self._is_built = True
        self.changelog.register_arrays(self.data)

    def add_particles(
        self,
        particle_start: int,
        is_active: bool,
        material_type: int,
        mass: float,
        rho0: float,
        mu_s: float,
        mu_k: float,
        air_resistance: float,
        density_relaxation: float,
        viscosity_relaxation: float,
        particles: np.ndarray,
    ) -> None:
        """Add the particles of an entity at rest, each property a material leaves out being given zero."""
        kernel_add_particles(
            particle_start,
            is_active,
            material_type,
            mass,
            rho0,
            mu_s,
            mu_k,
            air_resistance,
            density_relaxation,
            viscosity_relaxation,
            particles,
            self.pbd_state,
            self.pbd_info,
        )

    def add_edges(
        self,
        edge_start: int,
        particle_start: int,
        stretch_compliance: float,
        stretch_relaxation: float,
        edges: np.ndarray,
        edges_len0: np.ndarray,
    ) -> None:
        """Add the stretch constraints of the edges of an entity, given by the local indices of their particles."""
        kernel_add_edges(
            edge_start, particle_start, stretch_compliance, stretch_relaxation, edges, edges_len0, self.pbd_info
        )

    def add_inner_edges(
        self,
        inner_edge_start: int,
        particle_start: int,
        bending_compliance: float,
        bending_relaxation: float,
        inner_edges: np.ndarray,
        inner_edges_len0: np.ndarray,
    ) -> None:
        """Add the bending constraints of the inner edges of an entity, given by the local indices of its particles."""
        kernel_add_inner_edges(
            inner_edge_start,
            particle_start,
            bending_compliance,
            bending_relaxation,
            inner_edges,
            inner_edges_len0,
            self.pbd_info,
        )

    def add_elems(
        self,
        elem_start: int,
        particle_start: int,
        volume_compliance: float,
        volume_relaxation: float,
        elems: np.ndarray,
        elems_vol0: np.ndarray,
    ) -> None:
        """Add the volume constraints of the tetrahedra of an entity, given by the local indices of their particles."""
        kernel_add_elems(
            elem_start, particle_start, volume_compliance, volume_relaxation, elems, elems_vol0, self.pbd_info
        )

    # ------------------------------------------------------------------------------------
    # -------------------------------------- misc ----------------------------------------
    # ------------------------------------------------------------------------------------

    def add_entity(
        self,
        idx: int,
        surface: Surface | None,
        spec: "gs.entities.PBD | None",
        desc: PBDEntityDescription | None = None,
    ) -> PBD2DEntity | PBD3DEntity | PBDParticleEntity | PBDFreeParticleEntity:
        """Create an entity from its description, resolved from the entity spec and its surface when none is given.

        The material decides the kind of entity: a cloth or an elastic entity is described by its remeshed mesh, a
        liquid or a particle entity by its sampled particles.
        """
        material = spec.material if desc is None else desc.spec.material
        if isinstance(material, PBD.Cloth):
            if desc is None:
                desc = PBDClothDescription.resolve(spec, surface, self._particle_size)
            entity = PBD2DEntity(
                scene=self._sim.scene,
                solver=self,
                desc=desc,
                particle_size=self._particle_size,
                idx=idx,
                particle_start=self.n_particles,
                edge_start=self.n_edges,
                inner_edge_start=self.n_inner_edges,
            )
        elif isinstance(material, PBD.Elastic):
            if desc is None:
                desc = PBDElasticDescription.resolve(spec, surface, self._particle_size)
            entity = PBD3DEntity(
                scene=self._sim.scene,
                solver=self,
                desc=desc,
                particle_size=self._particle_size,
                idx=idx,
                particle_start=self.n_particles,
                edge_start=self.n_edges,
                elem_start=self.n_elems,
            )
        else:
            if desc is None:
                desc = PBDEntityDescription.resolve(
                    spec, surface, self._particle_size, self.boundary_lower, self.boundary_upper
                )
            entity_cls = PBDParticleEntity if isinstance(material, PBD.Liquid) else PBDFreeParticleEntity
            entity = entity_cls(
                scene=self._sim.scene,
                solver=self,
                desc=desc,
                particle_size=self._particle_size,
                idx=idx,
                particle_start=self.n_particles,
            )

        self._entities.append(entity)
        self._n_particles += entity.n_particles
        if isinstance(entity, PBDTetEntity):
            self._n_edges += entity.n_edges
        if isinstance(entity, PBD2DEntity):
            self._n_inner_edges += entity.n_inner_edges
        if isinstance(entity, PBD3DEntity):
            self._n_elems += entity.n_elems
        return entity

    # ------------------------------------------------------------------------------------
    # ------------------------------------ stepping --------------------------------------
    # ------------------------------------------------------------------------------------

    def substep_pre_coupling(self, i_substep: int):
        super().substep_pre_coupling(i_substep)
        if not self.is_active:
            return
        kernel_apply_external_force(
            i_substep, self._sim_state, self.pbd_state, self._sim_info, self.pbd_info, self._force_fields
        )

        # The constraints of the topology need no spatial hashing
        if self._n_edges > 0:
            kernel_solve_stretch(self.pbd_state, self.pbd_info, self.pbd_config)
        if self._n_inner_edges > 0:
            kernel_solve_bending(self.pbd_state, self.pbd_info, self.pbd_config)
        if self._n_elems > 0:
            kernel_solve_volume(self.pbd_state, self.pbd_info, self.pbd_config)

        kernel_reorder_particles(self.pbd_state)
        kernel_solve_density(self.pbd_state, self.pbd_info, self.pbd_config)
        kernel_solve_viscosity(self.pbd_state, self.pbd_info, self.pbd_config)
        kernel_solve_collision(self.pbd_state, self.pbd_info)
        kernel_compute_velocity(self.pbd_state, self.pbd_info)

    def substep_post_coupling(self, i_substep: int):
        if self.is_active:
            kernel_copy_from_reordered(self.pbd_state)
            if self._sim.rigid_solver.is_active:
                kernel_animate_particles_by_link(self.pbd_state, self._sim.rigid_solver.dyn_state.links, self.pbd_info)
            kernel_solve_boundary_collision(self.pbd_state, self.pbd_info)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from iter_data(self, "pbd_info")
        yield from iter_data(self, "pbd_state")
        yield from iter_data(self, "pbd_config")

    # ------------------------------------------------------------------------------------
    # --------------------------------------- io -----------------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    @mutates(differentiable=False)
    def fix_particles(self, particles_idx=None, envs_idx=None):
        """
        Fix some particles where they are, until they are released (see 'release_particles').

        Parameters
        ----------
        particles_idx : None | int | array_like, shape ([M,] N), optional
            Global index of the particles (see 'set_particles_pos'). If None, all particles will be considered.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        _, particles_idx, envs_idx = self._sanitize_io_variables(
            None, particles_idx, self.n_particles, "particles_idx", envs_idx, batched_idx=True, skip_allocation=True
        )
        kernel_set_particles_free(particles_idx, envs_idx, is_free=False, pbd_state=self.pbd_state)

    @gs.assert_built
    @mutates(differentiable=False)
    def fix_particles_to_link(self, link_idx, particles_idx=None, envs_idx=None):
        """
        Attach some particles to a rigid link, which carries them along until they are released (see
        'release_particles').

        Parameters
        ----------
        link_idx : int
            Global index of the rigid link.
        particles_idx, envs_idx : see 'fix_particles'.
        """
        if not self._sim.rigid_solver.is_active:
            gs.raise_exception("Attaching PBD particles to a rigid link requires an active rigid solver.")
        _, particles_idx, envs_idx = self._sanitize_io_variables(
            None, particles_idx, self.n_particles, "particles_idx", envs_idx, batched_idx=True, skip_allocation=True
        )
        kernel_attach_particles_to_link(
            particles_idx, envs_idx, link_idx, self.pbd_state, self._sim.rigid_solver.dyn_state.links
        )

    @gs.assert_built
    @mutates(differentiable=False)
    def release_particles(self, particles_idx=None, envs_idx=None):
        """Release some particles fixed in place or to a rigid link, which move freely again (see 'fix_particles')."""
        _, particles_idx, envs_idx = self._sanitize_io_variables(
            None, particles_idx, self.n_particles, "particles_idx", envs_idx, batched_idx=True, skip_allocation=True
        )
        kernel_set_particles_free(particles_idx, envs_idx, is_free=True, pbd_state=self.pbd_state)
        if self._sim.rigid_solver.is_active:
            kernel_detach_particles_from_link(particles_idx, envs_idx, self.pbd_state)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def n_fluid_particles(self) -> int:
        return sum([entity.n_fluid_particles for entity in self._entities if isinstance(entity, PBDParticleEntity)])

    @property
    def n_edges(self) -> int:
        return self._n_edges

    @property
    def n_inner_edges(self) -> int:
        return self._n_inner_edges

    @property
    def n_elems(self) -> int:
        return self._n_elems

    @property
    def hash_grid_res(self) -> tuple[int, int, int]:
        return self._hash_grid_res

    @property
    def hash_grid_cell_size(self) -> float:
        return self._hash_grid_cell_size


# ------------------------------------------------------------------------------------
# ------------------------------------- kernels --------------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_poly6(dist: float, pbd_info: PBDInfo):
    """Return the poly6 smoothing kernel at a distance divided by the scale of the distances (see PBDInfo)."""
    result = gs.qd_float(0.0)
    if 0 < dist < 1.0:
        falloff = (1.0 - dist**2) ** 3
        result = pbd_info.POLY6_COEF[None] * falloff
    return result


@qd.func
def func_spiky_grad(offset: qd.types.vector(3), pbd_info: PBDInfo):
    """Return the gradient of the spiky smoothing kernel at a vector (see PBDInfo)."""
    result = qd.Vector.zero(gs.qd_float, 3)
    dist_scale = pbd_info.dist_scale[None]
    dist = offset.norm() / dist_scale
    if 0 < dist < 1.0:
        falloff = (1.0 - dist) ** 2
        result = (pbd_info.SPIKY_COEF[None] * falloff / dist) * offset / dist_scale
    return result


@qd.func
def func_s_corr(offset: qd.types.vector(3), poly6_ref: float, pbd_info: PBDInfo):
    """
    Return the artificial pressure of the density constraint between two particles at a vector.

    `poly6_ref` is the poly6 smoothing kernel at the reference distance of the artificial pressure (see PBDInfo).
    """
    ratio = func_poly6(offset.norm() / pbd_info.dist_scale[None], pbd_info) / poly6_ref
    return -1.0 * pbd_info.S_CORR_K[None] * ratio**4


@qd.func
def func_apply_dpos(i_p: int, i_b: int, particles: PBDParticles):
    """Apply the correction a constraint projection accumulated on a particle, then clear it."""
    particles.pos[i_p, i_b] = particles.pos[i_p, i_b] + particles.dpos[i_p, i_b]
    particles.dpos[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.kernel
def kernel_apply_external_force(
    i_substep: int,
    sim_state: SimulatorState,
    pbd_state: PBDState,
    sim_info: SimulatorInfo,
    pbd_info: PBDInfo,
    force_fields: qd.template(),
):
    """
    Advance the free particles by gravity, the force fields and the air resistance of a cloth, from where they start.

    The particles that are not free still move by their velocity, which carries those attached to a rigid link.
    """
    dt = pbd_info.substep_dt[None]
    for i_p, i_b in qd.ndrange(*pbd_state.particles.pos.shape, axes=qd.static(eoa(pbd_state.particles.pos_prev))):
        pbd_state.particles.pos_prev[i_p, i_b] = pbd_state.particles.pos[i_p, i_b]
        if pbd_state.particles.is_free[i_p, i_b]:
            vel = pbd_state.particles.vel[i_p, i_b] + pbd_info.gravity[i_b] * dt
            pos = pbd_state.particles.pos[i_p, i_b]
            t = func_get_time(i_b, i_substep, sim_state, sim_info)
            acc = force_fields.func_add_acc(i_p, pos, vel, acc=qd.Vector.zero(gs.qd_float, 3), t=t)
            vel = vel + acc * dt
            if pbd_info.particles.material_type[i_p] == PBDSolver.MATERIAL.CLOTH:
                f_air_resistance = pbd_info.particles.air_resistance[i_p] * vel.norm() * vel
                vel = vel - f_air_resistance / pbd_info.particles.mass[i_p] * dt
            pbd_state.particles.vel[i_p, i_b] = vel
        pbd_state.particles.pos[i_p, i_b] = pbd_state.particles.pos[i_p, i_b] + pbd_state.particles.vel[i_p, i_b] * dt


@qd.kernel(fastcache=True)
def kernel_solve_stretch(pbd_state: PBDState, pbd_info: PBDInfo, pbd_config: qd.template()):
    """Project the stretch constraints of the edges on the particles, the given number of times."""
    for _ in qd.static(range(pbd_config.n_stretch_iterations)):
        for i_edge, i_b in qd.ndrange(
            pbd_info.edges.len0.shape[0],
            pbd_state.particles.pos.shape[1],
            axes=qd.static(eoa(pbd_state.particles.pos)),
        ):
            EPS = pbd_info.EPS[None]
            i_p1, i_p2 = pbd_info.edges.particles_idx[i_edge]
            w1 = pbd_state.particles.is_free[i_p1, i_b] / pbd_info.particles.mass[i_p1]
            w2 = pbd_state.particles.is_free[i_p2, i_b] / pbd_info.particles.mass[i_p2]
            offset_12 = pbd_state.particles.pos[i_p1, i_b] - pbd_state.particles.pos[i_p2, i_b]
            C = offset_12.norm() - pbd_info.edges.len0[i_edge]
            alpha = pbd_info.edges.stretch_compliance[i_edge] / pbd_info.substep_dt_sq[None]
            dp = -C / (w1 + w2 + alpha) * offset_12 / offset_12.norm(EPS) * pbd_info.edges.stretch_relaxation[i_edge]
            qd.atomic_add(pbd_state.particles.dpos[i_p1, i_b], dp * w1)
            qd.atomic_add(pbd_state.particles.dpos[i_p2, i_b], -dp * w2)
        func_apply_topology_dpos(pbd_state, pbd_info)


@qd.kernel(fastcache=True)
def kernel_solve_bending(pbd_state: PBDState, pbd_info: PBDInfo, pbd_config: qd.template()):
    """
    Project the bending constraints of the inner edges on the particles, the given number of times.

    It follows the bending constraint projection of position based dynamics, extended by its compliance (XPBD).
    """
    for _ in qd.static(range(pbd_config.n_bending_iterations)):
        for i_inner_edge, i_b in qd.ndrange(
            pbd_info.inner_edges.len0.shape[0],
            pbd_state.particles.pos.shape[1],
            axes=qd.static(eoa(pbd_state.particles.pos)),
        ):
            particles_idx = pbd_info.inner_edges.particles_idx[i_inner_edge]
            w = qd.Vector(
                [
                    pbd_state.particles.is_free[particles_idx[i_p_], i_b] / pbd_info.particles.mass[particles_idx[i_p_]]
                    for i_p_ in qd.static(range(4))
                ]
            )
            if w.sum() > 0.0:
                p1 = pbd_state.particles.pos[particles_idx[0], i_b]
                p2 = pbd_state.particles.pos[particles_idx[1], i_b] - p1
                p3 = pbd_state.particles.pos[particles_idx[2], i_b] - p1
                p4 = pbd_state.particles.pos[particles_idx[3], i_b] - p1
                n1_norm = p2.cross(p3).norm()
                n2_norm = p2.cross(p4).norm()
                n1 = p2.cross(p3) / n1_norm
                n2 = p2.cross(p4) / n2_norm
                cos_angle = qd.math.clamp(n1.dot(n2), -1.0, 1.0)

                q3 = (p2.cross(n2) + n1.cross(p2) * cos_angle) / n1_norm
                q4 = (p2.cross(n1) + n2.cross(p2) * cos_angle) / n2_norm
                q2 = (
                    -(p3.cross(n2) + n1.cross(p3) * cos_angle) / n1_norm
                    - (p4.cross(n1) + n2.cross(p4) * cos_angle) / n2_norm
                )
                q1 = -q2 - q3 - q4
                sum_wq_sq = w[0] * q1.norm_sqr() + w[1] * q2.norm_sqr() + w[2] * q3.norm_sqr() + w[3] * q4.norm_sqr()
                C = qd.acos(cos_angle) - qd.acos(-1.0)

                alpha = pbd_info.inner_edges.bending_compliance[i_inner_edge] / pbd_info.substep_dt_sq[None]
                dlam = (
                    -qd.sqrt(1 - cos_angle**2)
                    * C
                    / (sum_wq_sq + alpha)
                    * pbd_info.inner_edges.bending_relaxation[i_inner_edge]
                )

                qs = qd.Matrix.cols([q1, q2, q3, q4])
                for i_p_ in qd.static(range(4)):
                    qd.atomic_add(pbd_state.particles.dpos[particles_idx[i_p_], i_b], w[i_p_] * dlam * qs[:, i_p_])
        func_apply_topology_dpos(pbd_state, pbd_info)


@qd.kernel(fastcache=True)
def kernel_solve_volume(pbd_state: PBDState, pbd_info: PBDInfo, pbd_config: qd.template()):
    """Project the volume constraints of the tetrahedra on the particles, the given number of times."""
    for _ in qd.static(range(pbd_config.n_volume_iterations)):
        for i_el, i_b in qd.ndrange(
            pbd_info.elems.vol0.shape[0],
            pbd_state.particles.pos.shape[1],
            axes=qd.static(eoa(pbd_state.particles.pos)),
        ):
            particles_idx = pbd_info.elems.particles_idx[i_el]
            p1 = pbd_state.particles.pos[particles_idx[0], i_b]
            p2 = pbd_state.particles.pos[particles_idx[1], i_b]
            p3 = pbd_state.particles.pos[particles_idx[2], i_b]
            p4 = pbd_state.particles.pos[particles_idx[3], i_b]

            qs = qd.Matrix.cols(
                [
                    (p4 - p2).cross(p3 - p2) / 6.0,
                    (p3 - p1).cross(p4 - p1) / 6.0,
                    (p4 - p1).cross(p2 - p1) / 6.0,
                    (p2 - p1).cross(p3 - p1) / 6.0,
                ]
            )
            wq_sq = qd.Vector(
                [
                    pbd_state.particles.is_free[particles_idx[i_p_], i_b]
                    / pbd_info.particles.mass[particles_idx[i_p_]]
                    * qs[:, i_p_].norm_sqr()
                    for i_p_ in qd.static(range(4))
                ]
            )
            if wq_sq.sum() > 0.0:
                C = gu.qd_tet_vol(p1, p2, p3, p4) - pbd_info.elems.vol0[i_el]
                alpha = pbd_info.elems.volume_compliance[i_el] / pbd_info.substep_dt_sq[None]
                dlam = -C / (wq_sq.sum() + alpha) * pbd_info.elems.volume_relaxation[i_el]
                for i_p_ in qd.static(range(4)):
                    qd.atomic_add(pbd_state.particles.dpos[particles_idx[i_p_], i_b], dlam * wq_sq[i_p_] * qs[:, i_p_])
        func_apply_topology_dpos(pbd_state, pbd_info)


@qd.func
def func_apply_topology_dpos(pbd_state: PBDState, pbd_info: PBDInfo):
    """Apply the corrections of a projection of the constraints of the topology to the free physical particles."""
    for i_p, i_b in qd.ndrange(*pbd_state.particles.pos.shape, axes=qd.static(eoa(pbd_state.particles.is_free))):
        if (
            pbd_state.particles.is_free[i_p, i_b]
            and pbd_info.particles.material_type[i_p] != PBDSolver.MATERIAL.PARTICLE
        ):
            func_apply_dpos(i_p, i_b, pbd_state.particles)


@qd.func
def func_copy_particle(i_p_src: int, i_p_dst: int, i_b: int, particles_src: PBDParticles, particles_dst: PBDParticles):
    """Copy the state of a particle onto a slot of the same environment, its activity aside."""
    particles_dst.pos[i_p_dst, i_b] = particles_src.pos[i_p_src, i_b]
    particles_dst.vel[i_p_dst, i_b] = particles_src.vel[i_p_src, i_b]
    particles_dst.pos_prev[i_p_dst, i_b] = particles_src.pos_prev[i_p_src, i_b]
    particles_dst.dpos[i_p_dst, i_b] = particles_src.dpos[i_p_src, i_b]
    particles_dst.lam[i_p_dst, i_b] = particles_src.lam[i_p_src, i_b]
    particles_dst.is_free[i_p_dst, i_b] = particles_src.is_free[i_p_src, i_b]


@qd.kernel(fastcache=True)
def kernel_reorder_particles(pbd_state: PBDState):
    """Sort the particles by hash grid cell, into the copies that the neighborhood constraints run on."""
    func_hash_sort_particles(pbd_state.particles.pos, pbd_state.particles.is_active, pbd_state.hash_grid)

    # The active particles take the first sorted indices (see func_hash_sort_particles)
    for i_p_, i_b in qd.ndrange(
        *pbd_state.particles.pos.shape, axes=qd.static(eoa(pbd_state.particles_reordered.is_active))
    ):
        is_active = i_p_ < pbd_state.hash_grid.n_particles[i_b]
        pbd_state.particles_reordered.is_active[i_p_, i_b] = is_active
        if is_active:
            i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
            func_copy_particle(i_p, i_p_, i_b, pbd_state.particles, pbd_state.particles_reordered)


@qd.kernel(fastcache=True)
def kernel_copy_from_reordered(pbd_state: PBDState):
    """Give the active particles back the state of their sorted copy."""
    for i_p_, i_b in qd.ndrange(
        *pbd_state.particles.pos.shape, axes=qd.static(eoa(pbd_state.particles_reordered.is_active))
    ):
        if pbd_state.particles_reordered.is_active[i_p_, i_b]:
            i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
            func_copy_particle(i_p_, i_p, i_b, pbd_state.particles_reordered, pbd_state.particles)


@qd.func
def func_solve_collision(i_p_: int, j_p_: int, i_b: int, pbd_state: PBDState, pbd_info: PBDInfo):
    """Accumulate the correction of a sorted particle colliding with another one, friction included."""
    i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
    j_p = pbd_state.hash_grid.particles_idx[j_p_, i_b]
    EPS = pbd_info.EPS[None]
    offset_ij = pbd_state.particles_reordered.pos[i_p_, i_b] - pbd_state.particles_reordered.pos[j_p_, i_b]
    dist = offset_ij.norm(EPS)
    dist0 = (pbd_info.particles.pos0[i_p] - pbd_info.particles.pos0[j_p]).norm(EPS)
    # The particles touch at twice their radius
    dist_ref = pbd_info.particle_size[None]
    if dist < dist_ref and dist0 > dist_ref:
        w_i = pbd_state.particles_reordered.is_free[i_p_, i_b] / pbd_info.particles.mass[i_p]
        w_j = pbd_state.particles_reordered.is_free[j_p_, i_b] / pbd_info.particles.mass[j_p]
        n = offset_ij / dist
        dpos_i = pbd_state.particles_reordered.dpos[i_p_, i_b] + w_i / (w_i + w_j) * (dist_ref - dist) * n

        # Friction of unified particle physics, from the tangential displacements of the particles over the substep
        pos_delta_i = pbd_state.particles_reordered.pos[i_p_, i_b] - pbd_state.particles_reordered.pos_prev[i_p_, i_b]
        pos_delta_j = pbd_state.particles_reordered.pos[j_p_, i_b] - pbd_state.particles_reordered.pos_prev[j_p_, i_b]
        pos_delta_ij = pos_delta_i - pos_delta_j
        dpos_tan = -(pos_delta_ij - n * n.dot(pos_delta_ij))
        depth = dist_ref - dist
        mu_s = qd.max(pbd_info.particles.mu_s[i_p], pbd_info.particles.mu_s[j_p])
        mu_k = qd.max(pbd_info.particles.mu_k[i_p], pbd_info.particles.mu_k[j_p])
        if dpos_tan.norm() < mu_s * depth:
            dpos_i = dpos_i + w_i / (w_i + w_j) * dpos_tan
        else:
            dpos_i = dpos_i + w_i / (w_i + w_j) * dpos_tan * qd.min(1.0, mu_k * depth / dpos_tan.norm(EPS))
        pbd_state.particles_reordered.dpos[i_p_, i_b] = dpos_i


@qd.kernel(fastcache=True)
def kernel_solve_collision(pbd_state: PBDState, pbd_info: PBDInfo):
    """Project the collisions of the sorted particles with their neighbors, two liquid particles never colliding."""
    for i_p_, i_b in qd.ndrange(
        *pbd_state.particles_reordered.pos.shape, axes=qd.static(eoa(pbd_state.particles_reordered.is_active))
    ):
        if pbd_state.particles_reordered.is_active[i_p_, i_b]:
            i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
            material_type_i = pbd_info.particles.material_type[i_p]
            if material_type_i != PBDSolver.MATERIAL.PARTICLE:
                base = func_hash_wrap_cell(
                    func_hash_pos_to_cell(pbd_state.particles_reordered.pos[i_p_, i_b], pbd_state.hash_grid) - 1,
                    pbd_state.hash_grid,
                )
                n_cells = func_count_distinct_cells(3, pbd_state.hash_grid)
                for offset in qd.grouped(qd.ndrange(n_cells[0], n_cells[1], n_cells[2])):
                    i_s = func_hash_cell_to_slot(base + offset, pbd_state.hash_grid)
                    j_p_start = pbd_state.hash_grid.slots_particle_start[i_s, i_b]
                    for j_p_ in range(j_p_start, pbd_state.hash_grid.slots_n_particles[i_s, i_b] + j_p_start):
                        j_p = pbd_state.hash_grid.particles_idx[j_p_, i_b]
                        is_liquid_pair = (
                            material_type_i == PBDSolver.MATERIAL.LIQUID
                            and pbd_info.particles.material_type[j_p] == PBDSolver.MATERIAL.LIQUID
                        )
                        is_any_free = (
                            pbd_state.particles_reordered.is_free[i_p_, i_b]
                            or pbd_state.particles_reordered.is_free[j_p_, i_b]
                        )
                        if i_p_ != j_p_ and is_any_free and not is_liquid_pair:
                            func_solve_collision(i_p_, j_p_, i_b, pbd_state, pbd_info)

    for i_p_, i_b in qd.ndrange(
        *pbd_state.particles_reordered.pos.shape, axes=qd.static(eoa(pbd_state.particles_reordered.is_active))
    ):
        if pbd_state.particles_reordered.is_active[i_p_, i_b]:
            i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
            if (
                pbd_state.particles_reordered.is_free[i_p_, i_b]
                and pbd_info.particles.material_type[i_p] != PBDSolver.MATERIAL.PARTICLE
            ):
                func_apply_dpos(i_p_, i_b, pbd_state.particles_reordered)


@qd.kernel(fastcache=True)
def kernel_solve_boundary_collision(pbd_state: PBDState, pbd_info: PBDInfo):
    """Keep every particle inside the boundary, whether free or not."""
    for i_p, i_b in qd.ndrange(*pbd_state.particles.pos.shape, axes=qd.static(eoa(pbd_state.particles.pos))):
        pos, vel = func_impose_cube_boundary(
            pbd_state.particles.pos[i_p, i_b], pbd_state.particles.vel[i_p, i_b], pbd_info.boundary
        )
        pbd_state.particles.pos[i_p, i_b] = pos
        pbd_state.particles.vel[i_p, i_b] = vel


@qd.kernel(fastcache=True)
def kernel_solve_density(pbd_state: PBDState, pbd_info: PBDInfo, pbd_config: qd.template()):
    """
    Project the density constraints of the sorted liquid particles, the given number of times.

    It follows position based fluids: a Lagrange multiplier per particle, then the correction of its position, with an
    artificial pressure that keeps the particles from clustering.
    """
    for _ in qd.static(range(pbd_config.n_density_iterations)):
        for i_p_, i_b in qd.ndrange(
            *pbd_state.particles_reordered.pos.shape, axes=qd.static(eoa(pbd_state.particles_reordered.pos))
        ):
            i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
            if (
                pbd_state.particles_reordered.is_active[i_p_, i_b]
                and pbd_info.particles.material_type[i_p] == PBDSolver.MATERIAL.LIQUID
            ):
                pos_i = pbd_state.particles_reordered.pos[i_p_, i_b]
                rho0_i = pbd_info.particles.rho0[i_p]
                dist_scale = pbd_info.dist_scale[None]
                base = func_hash_wrap_cell(func_hash_pos_to_cell(pos_i, pbd_state.hash_grid) - 1, pbd_state.hash_grid)
                sum_q_sq = gs.qd_float(0.0)
                rho_i = gs.qd_float(0.0)
                q_i = qd.Vector.zero(gs.qd_float, 3)
                n_cells = func_count_distinct_cells(3, pbd_state.hash_grid)
                for offset in qd.grouped(qd.ndrange(n_cells[0], n_cells[1], n_cells[2])):
                    i_s = func_hash_cell_to_slot(base + offset, pbd_state.hash_grid)
                    j_p_start = pbd_state.hash_grid.slots_particle_start[i_s, i_b]
                    for j_p_ in range(j_p_start, pbd_state.hash_grid.slots_n_particles[i_s, i_b] + j_p_start):
                        j_p = pbd_state.hash_grid.particles_idx[j_p_, i_b]
                        offset_ij = pos_i - pbd_state.particles_reordered.pos[j_p_, i_b]
                        # The kernel is dimensionless in particle coordinates. Each sample contributes
                        # its mass per unit particle volume to the density constraint.
                        rho_i += func_poly6(offset_ij.norm() / dist_scale, pbd_info) * pbd_info.particles.rho0[j_p]
                        q_j = func_spiky_grad(offset_ij, pbd_info) / rho0_i
                        q_i += q_j
                        sum_q_sq += q_j.dot(q_j)
                C = (rho_i / rho0_i) - 1.0
                sum_q_sq += q_i.dot(q_i)
                pbd_state.particles_reordered.lam[i_p_, i_b] = -1.0 * (C / (sum_q_sq + pbd_info.LAM_EPS[None]))

        for i_p_, i_b in qd.ndrange(
            *pbd_state.particles_reordered.pos.shape, axes=qd.static(eoa(pbd_state.particles_reordered.pos))
        ):
            i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
            if (
                pbd_state.particles_reordered.is_active[i_p_, i_b]
                and pbd_info.particles.material_type[i_p] == PBDSolver.MATERIAL.LIQUID
            ):
                # What the particle contributes to the correction it takes from each neighbor, read once for all of them
                pos_i = pbd_state.particles_reordered.pos[i_p_, i_b]
                lam_i = pbd_state.particles_reordered.lam[i_p_, i_b]
                rho0_i = pbd_info.particles.rho0[i_p]
                dist_scale = pbd_info.dist_scale[None]
                relaxation_i = pbd_info.particles.density_relaxation[i_p]
                poly6_ref = func_poly6(pbd_info.S_CORR_DELTA_Q[None], pbd_info)
                base = func_hash_wrap_cell(func_hash_pos_to_cell(pos_i, pbd_state.hash_grid) - 1, pbd_state.hash_grid)
                dpos_i = pbd_state.particles_reordered.dpos[i_p_, i_b]
                n_cells = func_count_distinct_cells(3, pbd_state.hash_grid)
                for offset in qd.grouped(qd.ndrange(n_cells[0], n_cells[1], n_cells[2])):
                    i_s = func_hash_cell_to_slot(base + offset, pbd_state.hash_grid)
                    j_p_start = pbd_state.hash_grid.slots_particle_start[i_s, i_b]
                    for j_p_ in range(j_p_start, pbd_state.hash_grid.slots_n_particles[i_s, i_b] + j_p_start):
                        if i_p_ != j_p_:
                            offset_ij = pos_i - pbd_state.particles_reordered.pos[j_p_, i_b]
                            lam_sum = (
                                lam_i
                                + pbd_state.particles_reordered.lam[j_p_, i_b]
                                + func_s_corr(offset_ij, poly6_ref, pbd_info)
                            )
                            dpos_i = (
                                dpos_i
                                + lam_sum * func_spiky_grad(offset_ij, pbd_info) / rho0_i * dist_scale * relaxation_i
                            )
                pbd_state.particles_reordered.dpos[i_p_, i_b] = dpos_i

        func_apply_liquid_dpos(pbd_state, pbd_info)


@qd.kernel(fastcache=True)
def kernel_solve_viscosity(pbd_state: PBDState, pbd_info: PBDInfo, pbd_config: qd.template()):
    """Project the viscosity of the sorted liquid particles, the given number of times, smoothing their velocity."""
    for _ in qd.static(range(pbd_config.n_viscosity_iterations)):
        for i_p_, i_b in qd.ndrange(
            *pbd_state.particles_reordered.pos.shape, axes=qd.static(eoa(pbd_state.particles_reordered.pos))
        ):
            i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
            if (
                pbd_state.particles_reordered.is_active[i_p_, i_b]
                and pbd_info.particles.material_type[i_p] == PBDSolver.MATERIAL.LIQUID
            ):
                # The displacement of the particle over the substep, read once for all its neighbors
                pos_i = pbd_state.particles_reordered.pos[i_p_, i_b]
                pos_delta_i = pos_i - pbd_state.particles_reordered.pos_prev[i_p_, i_b]
                dist_scale = pbd_info.dist_scale[None]
                base = func_hash_wrap_cell(func_hash_pos_to_cell(pos_i, pbd_state.hash_grid) - 1, pbd_state.hash_grid)
                xsph_sum = qd.Vector.zero(gs.qd_float, 3)
                n_cells = func_count_distinct_cells(3, pbd_state.hash_grid)
                for offset in qd.grouped(qd.ndrange(n_cells[0], n_cells[1], n_cells[2])):
                    i_s = func_hash_cell_to_slot(base + offset, pbd_state.hash_grid)
                    j_p_start = pbd_state.hash_grid.slots_particle_start[i_s, i_b]
                    for j_p_ in range(j_p_start, pbd_state.hash_grid.slots_n_particles[i_s, i_b] + j_p_start):
                        pos_j = pbd_state.particles_reordered.pos[j_p_, i_b]
                        pos_delta_ji = (pos_j - pbd_state.particles_reordered.pos_prev[j_p_, i_b]) - pos_delta_i
                        xsph_sum += func_poly6((pos_i - pos_j).norm() / dist_scale, pbd_info) * pos_delta_ji
                pbd_state.particles_reordered.dpos[i_p_, i_b] = (
                    pbd_state.particles_reordered.dpos[i_p_, i_b]
                    + xsph_sum * pbd_info.particles.viscosity_relaxation[i_p]
                )

        func_apply_liquid_dpos(pbd_state, pbd_info)


@qd.func
def func_apply_liquid_dpos(pbd_state: PBDState, pbd_info: PBDInfo):
    """Apply the corrections of a projection of the constraints of the liquids to the free sorted liquid particles."""
    for i_p_, i_b in qd.ndrange(
        *pbd_state.particles_reordered.pos.shape, axes=qd.static(eoa(pbd_state.hash_grid.particles_idx))
    ):
        i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
        if (
            pbd_state.particles_reordered.is_active[i_p_, i_b]
            and pbd_state.particles_reordered.is_free[i_p_, i_b]
            and pbd_info.particles.material_type[i_p] == PBDSolver.MATERIAL.LIQUID
        ):
            func_apply_dpos(i_p_, i_b, pbd_state.particles_reordered)


@qd.kernel(fastcache=True)
def kernel_compute_velocity(pbd_state: PBDState, pbd_info: PBDInfo):
    """Set the velocity of the sorted particles to their displacement over the substep."""
    for i_p_, i_b in qd.ndrange(
        *pbd_state.particles_reordered.pos.shape, axes=qd.static(eoa(pbd_state.particles_reordered.vel))
    ):
        if pbd_state.particles_reordered.is_active[i_p_, i_b]:
            pbd_state.particles_reordered.vel[i_p_, i_b] = (
                pbd_state.particles_reordered.pos[i_p_, i_b] - pbd_state.particles_reordered.pos_prev[i_p_, i_b]
            ) / pbd_info.substep_dt[None]


# ------------------------------------------------------------------------------------
# --------------------------------------- io -----------------------------------------
# ------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def kernel_add_particles(
    i_p_start: int,
    is_active: bool,
    material_type: int,
    mass: float,
    rho0: float,
    mu_s: float,
    mu_k: float,
    air_resistance: float,
    density_relaxation: float,
    viscosity_relaxation: float,
    particles_pos: qd.types.ndarray(),
    pbd_state: PBDState,
    pbd_info: PBDInfo,
):
    for i_p_ in range(particles_pos.shape[0]):
        i_p = i_p_ + i_p_start
        pbd_info.particles.pos0[i_p] = qd.Vector(
            [particles_pos[i_p_, 0], particles_pos[i_p_, 1], particles_pos[i_p_, 2]]
        )
        pbd_info.particles.material_type[i_p] = material_type
        pbd_info.particles.mass[i_p] = mass
        pbd_info.particles.rho0[i_p] = rho0
        pbd_info.particles.mu_s[i_p] = mu_s
        pbd_info.particles.mu_k[i_p] = mu_k
        pbd_info.particles.air_resistance[i_p] = air_resistance
        pbd_info.particles.density_relaxation[i_p] = density_relaxation
        pbd_info.particles.viscosity_relaxation[i_p] = viscosity_relaxation

    for i_p_, i_b in qd.ndrange(
        particles_pos.shape[0], pbd_state.particles.pos.shape[1], axes=qd.static(eoa(pbd_state.particles.pos))
    ):
        i_p = i_p_ + i_p_start
        pbd_state.particles.pos[i_p, i_b] = qd.Vector(
            [particles_pos[i_p_, 0], particles_pos[i_p_, 1], particles_pos[i_p_, 2]]
        )
        pbd_state.particles.vel[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
        pbd_state.particles.dpos[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
        pbd_state.particles.is_free[i_p, i_b] = True
        pbd_state.particles.is_active[i_p, i_b] = is_active


@qd.kernel(fastcache=True)
def kernel_add_edges(
    i_edge_start: int,
    i_p_start: int,
    stretch_compliance: float,
    stretch_relaxation: float,
    edges: qd.types.ndarray(),
    edges_len0: qd.types.ndarray(),
    pbd_info: PBDInfo,
):
    for i_edge_ in range(edges.shape[0]):
        i_edge = i_edge_ + i_edge_start
        pbd_info.edges.stretch_compliance[i_edge] = stretch_compliance
        pbd_info.edges.stretch_relaxation[i_edge] = stretch_relaxation
        pbd_info.edges.len0[i_edge] = edges_len0[i_edge_]
        pbd_info.edges.particles_idx[i_edge] = qd.Vector([edges[i_edge_, 0], edges[i_edge_, 1]]) + i_p_start


@qd.kernel(fastcache=True)
def kernel_add_inner_edges(
    i_inner_edge_start: int,
    i_p_start: int,
    bending_compliance: float,
    bending_relaxation: float,
    inner_edges: qd.types.ndarray(),
    inner_edges_len0: qd.types.ndarray(),
    pbd_info: PBDInfo,
):
    for i_inner_edge_ in range(inner_edges.shape[0]):
        i_inner_edge = i_inner_edge_ + i_inner_edge_start
        pbd_info.inner_edges.bending_compliance[i_inner_edge] = bending_compliance
        pbd_info.inner_edges.bending_relaxation[i_inner_edge] = bending_relaxation
        pbd_info.inner_edges.len0[i_inner_edge] = inner_edges_len0[i_inner_edge_]
        pbd_info.inner_edges.particles_idx[i_inner_edge] = (
            qd.Vector([inner_edges[i_inner_edge_, i] for i in qd.static(range(4))]) + i_p_start
        )


@qd.kernel(fastcache=True)
def kernel_add_elems(
    i_el_start: int,
    i_p_start: int,
    volume_compliance: float,
    volume_relaxation: float,
    elems: qd.types.ndarray(),
    elems_vol0: qd.types.ndarray(),
    pbd_info: PBDInfo,
):
    for i_el_ in range(elems.shape[0]):
        i_el = i_el_ + i_el_start
        pbd_info.elems.volume_compliance[i_el] = volume_compliance
        pbd_info.elems.volume_relaxation[i_el] = volume_relaxation
        pbd_info.elems.vol0[i_el] = elems_vol0[i_el_]
        pbd_info.elems.particles_idx[i_el] = qd.Vector([elems[i_el_, i] for i in qd.static(range(4))]) + i_p_start


@qd.kernel(fastcache=True)
def kernel_set_particles_free(
    particles_idx: qd.types.ndarray(), envs_idx: qd.types.ndarray(), is_free: bool, pbd_state: PBDState
):
    for i_p_, i_b_ in qd.ndrange(
        particles_idx.shape[1], envs_idx.shape[0], axes=qd.static(eoa(pbd_state.particles.is_free))
    ):
        i_p = particles_idx[i_b_, i_p_]
        i_b = envs_idx[i_b_]
        pbd_state.particles.is_free[i_p, i_b] = is_free


@qd.kernel(fastcache=True)
def kernel_attach_particles_to_link(
    particles_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    i_l: int,
    pbd_state: PBDState,
    links_state: LinksState,
):
    """Set some particles in some environments to be animated by a rigid link, keeping their offset to it."""
    for i_p_, i_b_ in qd.ndrange(
        particles_idx.shape[1], envs_idx.shape[0], axes=qd.static(eoa(pbd_state.particles.is_free))
    ):
        i_p = particles_idx[i_b_, i_p_]
        i_b = envs_idx[i_b_]
        local_pos = qd_inv_transform_by_trans_quat(
            pbd_state.particles.pos[i_p, i_b], links_state.pos[i_l, i_b], links_state.quat[i_l, i_b]
        )
        pbd_state.particles.is_free[i_p, i_b] = False
        pbd_state.attach_link_idx[i_p, i_b] = i_l
        pbd_state.attach_local_pos[i_p, i_b] = local_pos


@qd.kernel(fastcache=True)
def kernel_detach_particles_from_link(
    particles_idx: qd.types.ndarray(), envs_idx: qd.types.ndarray(), pbd_state: PBDState
):
    """Detach some particles from the rigid links animating them."""
    for i_p_, i_b_ in qd.ndrange(
        particles_idx.shape[1], envs_idx.shape[0], axes=qd.static(eoa(pbd_state.attach_link_idx))
    ):
        i_p = particles_idx[i_b_, i_p_]
        i_b = envs_idx[i_b_]
        pbd_state.attach_link_idx[i_p, i_b] = -1
        pbd_state.attach_local_pos[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.kernel(fastcache=True)
def kernel_animate_particles_by_link(pbd_state: PBDState, links_state: LinksState, pbd_info: PBDInfo):
    """
    Give every particle animated by a rigid link the velocity that brings it to its target on the link.

    The target moves with the link, whose velocity the particle takes, plus the velocity correcting its position over
    the substep, at an inverse time step clamped to avoid large jerks. It runs after both the rigid and the PBD solvers
    updated, so the correction lags one substep behind.
    """
    for i_p, i_b in qd.ndrange(*pbd_state.particles.pos.shape, axes=qd.static(eoa(pbd_state.particles.pos))):
        i_l = -1
        if pbd_state.particles.is_active[i_p, i_b]:
            i_l = pbd_state.attach_link_idx[i_p, i_b]
        if i_l >= 0:
            target_world_pos = qd_transform_by_trans_quat(
                pbd_state.attach_local_pos[i_p, i_b],
                links_state.pos[i_l, i_b],
                links_state.quat[i_l, i_b],
            )
            target_world_vel = func_vel_at_point(i_l, i_b, target_world_pos, links_state)

            pos_correction = target_world_pos - pbd_state.particles.pos[i_p, i_b]
            corrective_vel = pos_correction * pbd_info.animate_inv_dt[None]
            pbd_state.particles.vel[i_p, i_b] = corrective_vel + target_world_vel


class PBDScopedRenderContext(ParticleScopedRenderContext, ScopedRenderContext[PBDSolver]):
    """The particles of the PBD solver as drawn (see 'ParticleScopedRenderContext'), and the marker of its fixed
    particles, as its visual options ask."""

    def build(self) -> None:
        super().build()
        solver = self.owner
        # The marker of the fixed particles, drawn at every particle and shown at those fixed, which fixing or releasing
        # a particle changes (see 'fix_particles').
        self._fixed_particles: Points | None = None
        if solver.options.vis.constraints:
            self._fixed_particles = Points(
                ArrayRef(solver._particles_pos),
                radius=solver.particle_radius * FIXED_PARTICLE_SIZE_SCALE,
                color=CONSTRAINT_COLOR,
                is_active=torch.zeros((solver.n_envs_, solver.n_particles), dtype=gs.tc_bool, device=gs.device),
                invalidated_by={solver: (StateChange.GEOMETRY, StateChange.DYNAMICS, StateChange.MODEL)},
            )

    def update_markers(self, envs_idx: torch.Tensor) -> tuple[Shape, ...]:
        solver = self.owner
        boundary = super().update_markers(envs_idx)
        if self._fixed_particles is None:
            return boundary
        is_free = qd_to_torch(solver.pbd_state.particles.is_free, envs_idx, transpose=True)
        fixed_is_active = self._fixed_particles.is_active
        is_fixed = torch.logical_not(is_free)
        if self._entities_visible:
            for entity in solver.entities:
                is_visible = self._entities_visible.get(entity.idx)
                if is_visible is not None:
                    p_slice = slice(entity.particle_start, entity.particle_start + entity.n_particles)
                    is_fixed[:, p_slice] = is_fixed[:, p_slice] & is_visible[envs_idx, None]
        fixed_is_active[envs_idx] = is_fixed
        return (self._fixed_particles, *boundary)
