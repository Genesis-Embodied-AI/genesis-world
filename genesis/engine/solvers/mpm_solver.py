from collections.abc import Iterator, Sequence
from enum import auto
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.mesh as mu
import genesis.utils.sdf as sdf
from genesis.engine.boundaries import CubeBoundary, func_impose_cube_boundary
from genesis.engine.entities import MPMEntity
from genesis.engine.entities.mpm_entity import MPMEntityDescription
from genesis.engine.materials import MPM
from genesis.engine.materials.MPM.base import (
    MPM_MODEL,
    func_corotated_stress,
    func_diagonal,
    func_diagonal_matrix,
    func_volumetric_stress,
)
from genesis.engine.materials.MPM.elastic import func_neohookean_stress
from genesis.engine.materials.MPM.elasto_plastic import func_von_mises_projection, func_yield_clamp
from genesis.engine.materials.MPM.liquid import func_liquid_projection, func_liquid_return_map
from genesis.engine.materials.MPM.muscle import func_muscle_stress
from genesis.engine.materials.MPM.sand import func_sand_projection, func_sand_stress
from genesis.engine.materials.MPM.snow import func_snow_hardening, func_snow_plastic_volume_ratio
from genesis.engine.render_context import (
    LABELS_HUE_STEP,
    Points,
    ScopedRenderContext,
    Shape,
    ShapeRoles,
    select_view_shapes,
)
from genesis.engine.solvers.rigid.abd.forward_dynamics import func_vel_at_point
from genesis.engine.solvers.rigid.abd.misc import func_add_external_wrench
from genesis.engine.solvers.rigid.data import GEOMS, GeomsInfo, GeomsState, LinksState, RigidData, RigidInfo
from genesis.engine.state_change import StateChange, mutates
from genesis.engine.states.solvers import SystemCheckpoint
from genesis.grad.bridge import register_custom_backward, reversed_with
from genesis.options.solvers import MPMOptions
from genesis.options.surfaces import Surface
from genesis.utils.data import (
    ENVS,
    Config,
    ConfigItem,
    Data,
    DataItem,
    DataKind,
    Size,
    eoa,
    field,
    iter_data,
    opt_in,
)
from genesis.utils.geom import PARTICLES, SpatialHashGrid, func_sort_particles_by_slot, hash_grid_sizes
from genesis.utils.misc import broadcast_tensor, qd_from_torch, qd_isfinite, qd_to_torch, tensor_to_array
from genesis.utils.sdf import SDFInfo
from genesis.utils.simt import qd_block_scan, requires_deterministic_accumulation

from .base_solver import ERROR_CODE, Solver, kernel_set_actu
from .particle_solver import ParticleScopedRenderContext, ParticleSolver

if TYPE_CHECKING:
    from genesis.engine.simulator import Simulator


class MPM_ERROR_CODE(ERROR_CODE):
    """The error flags the material point method (MPM) solver writes in its errno (see 'Solver.register_errors')."""

    INVALID_VELOCITY_NAN = auto()
    INVALID_SOLVE_NAN = auto()
    OVERFLOW_GRID_RANGE = auto()


# The cells of the grid of the material point method (MPM) solver along each axis
GRID_X = Size("grid_x")
GRID_Y = Size("grid_y")
GRID_Z = Size("grid_z")
# The tiles of cells of the grid, and the groups of environments a warp gathers the cells of a tile for (see MPMTiles)
TILES = Size("tiles")
ACTIVE_TILES = Size("active_tiles")
ENVS_GROUPS = Size("envs_groups")
# The distinct materials of the entities (see MPMMaterials)
MATERIALS = Size("materials")
# The arrays of the sparse reset of the grid, which the backward pass and the implicit solver leave out (see MPMGrid)
SPARSE_GRID_RESET = "sparse_grid_reset"
# The arrays of the compatible particle-in-cell (CPIC) separation of the particles from the cells by the rigid geoms
CPIC = "cpic"
# The arrays of the deterministic transfer of the particles to the grid (see MPMConfig)
DETERMINISTIC = "deterministic"
# The per-particle affine momentum scratch shared by deterministic gather and shared-memory tiled P2G
AFFINE_MOMENTUM = "affine_momentum"
# The arrays of the shared-memory tiled particle-to-grid transfer on GPU (see MPMSharedP2G)
SHARED_P2G = "shared_p2g"
# The arrays the backward pass alone reads
GRAD = "grad"
# The arrays of the explicit transfers, which the implicit solver leaves out
EXPLICIT = "explicit"


class MPMParticles(Data, kind=DataKind.STATE, shape=(PARTICLES, ENVS)):
    """Runtime state of the material point method (MPM) particles, one value per particle and environment."""

    pos: qd.Tensor = field((float, 3), grad=True, change=StateChange.GEOMETRY)
    vel: qd.Tensor = field((float, 3), grad=True, change=StateChange.DYNAMICS)
    # The affine velocity field
    C: qd.Tensor = field((float, (3, 3)), grad=True)
    # The deformation gradient
    F: qd.Tensor = field((float, (3, 3)), grad=True)
    # The state a substep integrates, which it copies to the state once over (see 'kernel_copy_next_to_state')
    pos_next: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True)
    vel_next: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True)
    C_next: qd.Tensor = field((float, (3, 3)), kind=DataKind.SCRATCH, grad=True)
    F_next: qd.Tensor = field((float, (3, 3)), kind=DataKind.SCRATCH, grad=True)
    Jp_next: qd.Tensor = field(float, kind=DataKind.SCRATCH, grad=True)
    # The deformation gradient advected over the substep, before the plasticity of the material applies, and its
    # singular value decomposition
    F_tmp: qd.Tensor = field((float, (3, 3)), kind=DataKind.SCRATCH, labels=EXPLICIT, grad=True)
    U: qd.Tensor = field((float, (3, 3)), kind=DataKind.SCRATCH, labels=EXPLICIT, grad=True)
    V: qd.Tensor = field((float, (3, 3)), kind=DataKind.SCRATCH, labels=EXPLICIT, grad=True)
    S: qd.Tensor = field((float, (3, 3)), kind=DataKind.SCRATCH, labels=EXPLICIT, grad=True)
    # The actuation of the muscles
    actu: qd.Tensor = field(float, grad=True)
    # The plastic state: the volume ratio of the snow, or the logarithmic volume correction of the sand
    Jp: qd.Tensor = field(float, grad=True)
    is_active: qd.Tensor = field(bool, change=StateChange.GEOMETRY)
    # The momentum per unit offset a particle gives the cells of its stencil, its stress and affine velocity together
    affine_momentum: qd.Tensor = field((float, (3, 3)), kind=DataKind.SCRATCH, labels=AFFINE_MOMENTUM)
    # The velocity a particle gathers from the grid, before the boundary applies (see kernel_transfer_grid_to_particles)
    vel_tmp: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, grad=True, labels=GRAD)
    # The flat index of the lowest cell of the stencil of a particle, which tells apart the cells sharing a slot
    cell_idx: qd.Tensor = field(int, kind=DataKind.SCRATCH, labels=DETERMINISTIC)


class MPMParticlesInfo(Data, kind=DataKind.INFO, shape=(PARTICLES,)):
    """
    Model parameters of the material point method (MPM) particles, one value per particle.

    `default_Jp` is the plastic state `Jp` a particle takes back when its position is set, and `is_free` whether it
    moves or acts as a boundary condition of the grid.
    """

    material_idx: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    mass: qd.Tensor = field(float, kind=DataKind.CONSTANT)
    default_Jp: qd.Tensor = field(float, kind=DataKind.CONSTANT)
    is_free: qd.Tensor = field(bool)
    muscle_group: qd.Tensor = field(int)
    muscle_direction: qd.Tensor = field((float, 3))


class MPMMaterials(Data, kind=DataKind.CONSTANT, shape=(MATERIALS,)):
    """
    Model parameters of the distinct materials of the material point method (MPM) entities, one value per material.

    `model` is the constitutive model of a material (see MPM_MODEL) and `mu` and `lam` its Lame parameters. The yield
    bounds, the von Mises yield stress and the coefficient `sand_alpha` of the Drucker-Prager yield surface belong to
    the plastic models reading them. `is_muscle` marks a muscle, whose active stiffness is `muscle_stiffness`.
    """

    model: qd.Tensor = field(int)
    mu: qd.Tensor = field(float)
    lam: qd.Tensor = field(float)
    yield_lower: qd.Tensor = field(float)
    yield_higher: qd.Tensor = field(float)
    von_mises_yield_stress: qd.Tensor = field(float)
    sand_alpha: qd.Tensor = field(float)
    is_muscle: qd.Tensor = field(bool)
    muscle_stiffness: qd.Tensor = field(float)


class MPMGrid(Data, kind=DataKind.SCRATCH, shape=(GRID_X, GRID_Y, GRID_Z, ENVS)):
    """
    The background grid of the material point method (MPM), one value per cell and environment.

    `momentum` holds what the particles scatter, and `vel_out` the velocity of the cells once the grid is updated.
    Without gradient, the cells touched by a substep are zeroed right after it, listed once across the environments:
    `is_dirty` marks a listed cell, and `dirty_cells_idx` holds the flat indices of the `n_dirty_cells` listed cells.
    With gradient, the grid is zeroed whole at the start of every substep instead.
    """

    mass: qd.Tensor = field(float, labels=EXPLICIT, grad=True)
    momentum: qd.Tensor = field((float, 3), labels=EXPLICIT, grad=True)
    vel_out: qd.Tensor = field((float, 3), labels=EXPLICIT, grad=True)
    is_dirty: qd.Tensor = field(int, shape=(GRID_X, GRID_Y, GRID_Z), labels=SPARSE_GRID_RESET)
    dirty_cells_idx: qd.Tensor = field(int, shape=(GRID_X * GRID_Y * GRID_Z,), labels=SPARSE_GRID_RESET)
    n_dirty_cells: qd.Tensor = field(int, shape=(1,), labels=SPARSE_GRID_RESET)


class MPMParticlesCPIC(Data, kind=DataKind.STATE, shape=(PARTICLES, GEOMS, ENVS)):
    """
    The separation of the material point method (MPM) particles from the cells of the grid by the thin rigid geoms
    (CPIC).

    `rigid_normal` is the normal of each rigid geom the particle last saw on its side, kept from one substep to the next
    while the particle does not cross the geom. `cell_geom_idx` is the geom separating the particle from each cell of
    its stencil, -1 for none, which the transfer to the grid finds and the integration of the particles reads.
    """

    rigid_normal: qd.Tensor = field((float, 3))
    cell_geom_idx: qd.Tensor = field(int, shape=(PARTICLES, 3, 3, 3, ENVS), kind=DataKind.SCRATCH)


class MPMTiles(Data, kind=DataKind.SCRATCH, shape=(TILES * ENVS_GROUPS,)):
    """The cubic tiles of cells of the grid that the stencils of the particles cover, by group of environments."""

    # Whether the lowest cell of the stencil of some particle of the group lies in the tile
    is_occupied: qd.Tensor = field(bool, shape=(TILES, ENVS_GROUPS))
    # The tiles some stencil of the group covers, `active_tile_idx` being the flat index of each of the `n_active` tiles
    # of group `active_envs_group_idx`, in no particular order
    n_active: qd.Tensor = field(int, shape=(1,))
    active_tile_idx: qd.Tensor = field(int)
    active_envs_group_idx: qd.Tensor = field(int)


class MPMSharedP2G(Data, kind=DataKind.SCRATCH):
    """Per-tile particle grouping for shared-memory particle-to-grid (P2G) transfer on GPU."""

    tiles_n_particles: qd.Tensor = field(int, shape=(TILES, ENVS))
    tiles_active_idx: qd.Tensor = field(int, shape=(TILES, ENVS))
    n_active: qd.Tensor = field(int, shape=(1,))
    active_tile_idx: qd.Tensor = field(int, shape=(ACTIVE_TILES,))
    active_env_idx: qd.Tensor = field(int, shape=(ACTIVE_TILES,))
    active_particle_end: qd.Tensor = field(int, shape=(ACTIVE_TILES,))
    particles_tile_idx: qd.Tensor = field(int, shape=(PARTICLES, ENVS))
    particles_idx: qd.Tensor = field(int, shape=(PARTICLES * ENVS,))


class MPMState(Data, kind=DataKind.STATE):
    """Runtime state of the material point method (MPM) solver."""

    particles: MPMParticles
    grid: MPMGrid
    particles_cpic: MPMParticlesCPIC = field(labels=CPIC)
    # The particles sorted by the lowest cell of their stencil, a slot of the hash grid hashing each cell
    hash_grid: SpatialHashGrid
    tiles: MPMTiles = field(labels=DETERMINISTIC)
    shared_p2g: MPMSharedP2G = field(labels=SHARED_P2G)


class MPMInfo(Data, kind=DataKind.CONSTANT):
    """Model parameters of the material point method (MPM) solver."""

    particles: MPMParticlesInfo
    materials: MPMMaterials
    boundary: CubeBoundary
    gravity: qd.Tensor = field((float, 3), shape=(ENVS,), kind=DataKind.INFO)
    substep_dt: qd.Tensor = field(float, shape=())
    # The size of a cell of the grid, which spans the cells from `grid_offset` on
    dx: qd.Tensor = field(float, shape=())
    inv_dx: qd.Tensor = field(float, shape=())
    grid_offset: qd.Tensor = field((int, 3), shape=())
    # The volume a particle stands for, scaled up by `particle_volume_scale` for numerical robustness, which the masses
    # exchanged with the other solvers divide out
    particle_volume: qd.Tensor = field(float, shape=())
    particle_volume_scale: qd.Tensor = field(float, shape=())
    # The factor turning the stress of a particle into the momentum it gives the grid over a substep
    stress_scale: qd.Tensor = field(float, shape=())
    # The bound away from zero of the gaps between singular values that the gradient of the decomposition divides by
    EPS: qd.Tensor = field(float, shape=())


# TODO: 'scene.reset' restores the state alone, so constraints set after a saved state survive its restore. To revisit,
# as state carried by the checkpoints or as an explicit reset of the parameters the setters configure.
class MPMParticleConstraints(Data, kind=DataKind.INFO, shape=(PARTICLES, ENVS)):
    """
    The critically damped springs pulling some particles toward their targets, one per particle and environment.

    A constrained particle is pulled toward `target_pos`, or toward the point `link_local_pos` of the rigid link of
    index `link_idx` when it is not -1.
    """

    is_constrained: qd.Tensor = field(bool)
    target_pos: qd.Tensor = field((float, 3))
    stiffness: qd.Tensor = field(float)
    link_idx: qd.Tensor = field(int)
    link_local_pos: qd.Tensor = field((float, 3))


class MPMConfig(Config):
    """The compile-time configuration of the kernels of the material point method (MPM) solver."""

    # Whether the singular value decomposition of the advected deformation gradient is computed, which a material
    # reading it and the backward pass require. Otherwise J is the determinant of the advected deformation gradient.
    is_svd_needed: bool
    # Whether the grid is zeroed whole before every substep, instead of sparsely after it (see MPMGrid)
    requires_grad: bool
    # Whether the rigid geoms separate the particles from the cells of the grid (see MPMParticlesCPIC)
    is_cpic: bool
    # Whether the transfer to the grid and the coupling forces sum in a fixed order across threads, with
    # `use_deterministic_algorithms` (see kernel_transfer_particles_to_grid and 'cfrc_external_sums' in LinksState)
    is_deterministic: bool
    # Whether the non-deterministic GPU transfer to the grid accumulates 4x4x4 tiles in shared memory
    enable_shared_p2g: bool
    # Whether deterministic GPU gather uses one 64-thread block per (tile, env) with shared-memory slot ranges
    enable_tile_gather: bool


class MPMData(Data):
    """
    Every array of the material point method (MPM) solver but its particle constraints.

    The solver allocates it once its scene is built.
    """

    mpm_info: MPMInfo
    mpm_state: MPMState
    errno: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.STATE)

    def __init__(self, solver: "MPMSolver"):
        is_implicit = solver.use_implicit_solver
        if is_implicit:
            grid_x = grid_y = grid_z = 1
            n_tiles = 1
        else:
            grid_x, grid_y, grid_z = solver._grid_res.tolist()
            # See TILE_DIM and N_ENVS_GROUP in 'func_sort_particles'
            n_tiles = int(np.prod((solver._grid_res + 3) // 4))
        values = {}
        unused = {(MPMData.mpm_info, MPMData.mpm_state): True}
        if solver.is_active:
            info_values = dict(
                boundary=dict(lower=solver.boundary_lower, upper=solver.boundary_upper, restitution=0.0),
                substep_dt=solver.substep_dt,
                dx=solver._dx,
                inv_dx=solver._inv_dx,
                grid_offset=tuple(solver._lower_bound_cell.tolist()),
                particle_volume=solver._particle_volume,
                particle_volume_scale=solver._particle_volume_scale,
                stress_scale=-solver.substep_dt * solver._particle_volume * 4 * solver._inv_dx**2,
                EPS=gs.EPS,
            )
            values = dict(mpm_info=info_values)
            unused = {
                SPARSE_GRID_RESET: solver._requires_grad or is_implicit,
                CPIC: not solver.mpm_config.is_cpic,
                DETERMINISTIC: not solver.mpm_config.is_deterministic,
                AFFINE_MOMENTUM: not (solver.mpm_config.is_deterministic or solver.mpm_config.enable_shared_p2g),
                SHARED_P2G: not solver.mpm_config.enable_shared_p2g,
                GRAD: not solver._requires_grad or is_implicit,
                EXPLICIT: is_implicit,
                MPMData.mpm_state.hash_grid: not solver.mpm_config.is_deterministic,
                # The flat index of a cell picks its slot (see func_sort_particles), so the grid of the hash goes unread
                (MPMData.mpm_state.hash_grid.cell_size, MPMData.mpm_state.hash_grid.grid_res): True,
            }
        super().__init__(
            sizes=dict(
                particles=solver.n_particles,
                materials=len(solver._materials_idx),
                envs=solver.n_envs_,
                grid_x=grid_x,
                grid_y=grid_y,
                grid_z=grid_z,
                geoms=solver.sim.rigid_solver.n_geoms_,
                # The slots of the hash grid hash the cells of the grid, one per particle
                **hash_grid_sizes(max(solver.n_particles, 1)),
                tiles=n_tiles,
                active_tiles=min(n_tiles * solver.n_envs_, max(solver.n_particles * solver.n_envs_, 1)),
                envs_groups=(solver.n_envs_ + 31) // 32,
            ),
            values=values,
            # The particles and the cells of the grid keep the environments innermost, as the kernels loop them
            env_first={
                (
                    MPMData.mpm_state.particles,
                    MPMData.mpm_state.particles_cpic,
                    MPMData.mpm_state.grid.mass,
                    MPMData.mpm_state.grid.momentum,
                    MPMData.mpm_state.grid.vel_out,
                    MPMData.mpm_state.hash_grid,
                    MPMData.mpm_state.shared_p2g.particles_tile_idx,
                    MPMData.mpm_state.shared_p2g.tiles_n_particles,
                    MPMData.mpm_state.shared_p2g.tiles_active_idx,
                ): False
            },
            unused=unused,
            requires_grad=solver._requires_grad,
        )


class MPMSolver(ParticleSolver, Solver[MPMOptions]):
    entity_spec_cls: ClassVar[type[gs.entities.Spec]] = gs.entities.MPM

    # Its whole state lives in the arrays 'data' yields (see 'CheckpointMixin')
    is_checkpointable = True

    # ------------------------------------------------------------------------------------
    # --------------------------------- Initialization -----------------------------------
    # ------------------------------------------------------------------------------------

    def __init__(self, sim: "Simulator", options: MPMOptions) -> None:
        super().__init__(sim, options)

        self._grid_density = options.grid_density
        self._enable_CPIC = options.enable_CPIC
        self._use_implicit_solver = options.use_implicit_solver
        # The rigid geoms separate the particles from the cells by their SDF (see MPMParticlesCPIC)
        opt_in(SDFInfo, cond=lambda: self.is_active and self._enable_CPIC)
        # The grid and the particles sum their forces on the rigid links exactly when the order of the sums is fixed.
        # The implicit solver couples with the rigid links within its Newton solve instead.
        opt_in(
            RigidData.dyn_state.links.cfrc_external_sums,
            cond=lambda: self.is_active and not self._use_implicit_solver and requires_deterministic_accumulation(),
        )

        # The actual volume of a particle may be very small, which its mass would suffer from numerically. The volume
        # is scaled up, which changes nothing to the MPM simulation itself, and the couplings scale the mass back.
        self._particle_volume_real = self._particle_size**3
        self._particle_volume_scale = 1e3
        self._particle_volume = self._particle_volume_real * self._particle_volume_scale

        # Other derived parameters
        self._dx = 1.0 / self._grid_density
        self._inv_dx = self._grid_density
        self._lower_bound_cell = np.round(self._grid_density * self._lower_bound).astype(gs.np_int)
        self._upper_bound_cell = np.round(self._grid_density * self._upper_bound).astype(gs.np_int)
        # Both corners included
        self._grid_res = self._upper_bound_cell - self._lower_bound_cell + 1
        self._grid_offset = qd.Vector(self._lower_bound_cell)
        # The implicit solver allocates only the blocks of the grid its particles reach (see MPMSparseGrid)
        if not self._use_implicit_solver and np.prod(self._grid_res) > 1e9:
            gs.raise_exception(
                """Grid size larger than 1e9 not supported by MPM solver.
Please reduce 'grid_density', or set tighter boundaries via 'lower_bound' / 'upper_bound'."""
            )

        # The index of each distinct material of the entities, by which the particles read the parameters of their
        # material (see MPMMaterials). Equal materials share an index.
        self._materials_idx: dict[MPM.Base, int] = {}

        # The particles stay a few cells away from the walls, where the stencil of a particle reaches outside the grid
        self.boundary_padding = 3 * self._dx

        self.mpm_state: MPMState | None = None
        self.mpm_info: MPMInfo | None = None
        self.mpm_config: MPMConfig | None = None
        self.particle_constraints: MPMParticleConstraints | None = None
        self.data_manager: MPMData | None = None
        # Whether a particle was ever attached, which gates the launch of the constraint kernel
        self._is_constrained = False

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        if self.is_active and self._enable_CPIC and self._requires_grad:
            gs.raise_exception(
                "CPIC is not supported in differentiable mode yet. Submit a feature request if you need it."
            )

        is_implicit = self.is_active and self._use_implicit_solver
        if is_implicit and not isinstance(self._sim.coupler.options, gs.options.LegacyCouplerOptions):
            gs.raise_exception(
                f"The implicit MPM solver requires LegacyCouplerOptions, got {type(self._sim.coupler.options).__name__}."
            )

        materials = tuple(self._materials_idx)
        models = {m.model_id for m in materials}
        # When every material is neo-Hookean or an inviscid liquid, nothing reads U, S, V, and the transfer to the grid
        # takes J from the determinant of the advected deformation gradient. The backward pass always decomposes.
        # TODO: validate the J = det(F_tmp) shortcut composes with quadrants autograd before enabling it there.
        is_deterministic = requires_deterministic_accumulation() and not is_implicit
        self.mpm_config = MPMConfig(
            is_svd_needed=self._requires_grad or bool(models - {MPM_MODEL.NEOHOOKEAN, MPM_MODEL.LIQUID}),
            requires_grad=self._requires_grad,
            is_cpic=self._enable_CPIC and self._sim.rigid_solver.is_active,
            is_deterministic=is_deterministic,
            enable_shared_p2g=(
                self.is_active
                and not is_implicit
                and gs.backend != gs.cpu
                and self.n_envs_ <= 8
                and not self._requires_grad
                and not is_deterministic
            ),
            enable_tile_gather=(
                self.is_active
                and not is_implicit
                and gs.backend != gs.cpu
                and self.n_envs_ < 32
                and not self._requires_grad
                and is_deterministic
            ),
        )

        self.data_manager = MPMData(self)
        self.mpm_state = self.data_manager.mpm_state
        self.mpm_info = self.data_manager.mpm_info
        self.particle_constraints = MPMParticleConstraints(
            sizes=dict(particles=self._n_particles, envs=self.n_envs_), env_first=False, unused=not self.is_active
        )
        if self.is_active:
            kernel_clear_particle_constraints(self.particle_constraints)
            # A parameter that a material does not have is stored as zero, and no model of that material reads it
            materials_info = self.mpm_info.materials
            for array, values in (
                (materials_info.model, [m.model_id for m in materials]),
                (materials_info.mu, [m.mu for m in materials]),
                (materials_info.lam, [m.lam for m in materials]),
                (
                    materials_info.yield_lower,
                    [m.yield_lower if isinstance(m, MPM.ElastoPlastic) else 0.0 for m in materials],
                ),
                (
                    materials_info.yield_higher,
                    [m.yield_higher if isinstance(m, MPM.ElastoPlastic) else 0.0 for m in materials],
                ),
                (
                    materials_info.von_mises_yield_stress,
                    [m.von_mises_yield_stress if isinstance(m, MPM.ElastoPlastic) else 0.0 for m in materials],
                ),
                (materials_info.sand_alpha, [m.alpha if isinstance(m, MPM.Sand) else 0.0 for m in materials]),
                (materials_info.is_muscle, [isinstance(m, MPM.Muscle) for m in materials]),
                (materials_info.muscle_stiffness, [m.E if isinstance(m, MPM.Muscle) else 0.0 for m in materials]),
            ):
                qd_from_torch(array, torch.from_numpy(np.array(values)))
            if gs.use_zerocopy.is_supported and gs.backend == gs.metal:
                torch.mps.synchronize()
        # The errors of each env, raised at the beginning of the next step (see 'Solver.register_errors')
        self.register_errors(
            self.data_manager.errno,
            {
                MPM_ERROR_CODE.INVALID_VELOCITY_NAN: lambda: (
                    """Invalid MPM particle velocities causing 'nan' or 'inf'.
Please decrease the simulation timestep or adjust the material parameters."""
                ),
                MPM_ERROR_CODE.INVALID_SOLVE_NAN: lambda: (
                    "The Newton solve of the implicit MPM solver produced values that are not finite. Please decrease "
                    "the simulation timestep or adjust the material parameters."
                ),
                MPM_ERROR_CODE.OVERFLOW_GRID_RANGE: lambda: (
                    "MPM particles have positions that are not finite, or left the range the sparse grid of the "
                    "implicit solver indexes."
                ),
            },
        )

        self._particles_pos = self.mpm_state.particles.pos
        self._particles_vel = self.mpm_state.particles.vel
        self._particles_is_active = self.mpm_state.particles.is_active
        self._particles_mass = self.mpm_info.particles.mass

        if self.is_active:
            for entity in self._entities:
                entity._add_to_solver()

            if not self._use_implicit_solver:
                # See: https://github.com/taichi-dev/taichi_elements/blob/d19678869a28b09a32ef415b162e35dc929b792d/engine/mpm_solver.py#L84
                suggested_dt = 2e-2 * self._dx
                if self.substep_dt > suggested_dt:
                    gs.logger.warning(
                        f"""Current `substep_dt` ({self.substep_dt:.6g}) is greater than suggested_dt
({suggested_dt:.6g}, calculated based on `grid_density`). Simulation might be unstable."""
                    )

        self._build_gravity(self.mpm_info.gravity)

        self._is_built = True
        self.changelog.register_arrays(self.data)

    # ------------------------------------------------------------------------------------
    # -------------------------------------- misc ----------------------------------------
    # ------------------------------------------------------------------------------------

    def add_entity(
        self,
        idx: int,
        surface: Surface | None,
        spec: "gs.entities.MPM | None",
        desc: MPMEntityDescription | None = None,
    ) -> MPMEntity:
        """Create an entity from its description, resolved from the entity spec and its surface when none is given."""
        if desc is None:
            desc = MPMEntityDescription.resolve(
                spec, surface, self._particle_size, self.boundary_lower, self.boundary_upper
            )
        entity = MPMEntity(
            scene=self._sim.scene,
            solver=self,
            desc=desc,
            particle_size=self._particle_size,
            idx=idx,
            particle_start=self.n_particles,
        )
        self._materials_idx.setdefault(desc.spec.material, len(self._materials_idx))
        self._entities.append(entity)
        self._n_particles += entity.n_particles
        return entity

    def add_particles(self, is_active: bool, particle_start: int, material: MPM.Base, pos: np.ndarray) -> None:
        """Add the particles of an entity at rest, with the parameters of its material, between two steps."""
        kernel_add_particles(
            particle_start,
            self._materials_idx[material],
            is_active,
            material._default_Jp,
            material.rho,
            pos,
            self.mpm_state,
            self.mpm_info,
        )

    # ------------------------------------------------------------------------------------
    # ------------------------------------ stepping --------------------------------------
    # ------------------------------------------------------------------------------------

    def substep_pre_coupling(self, i_substep: int) -> None:
        super().substep_pre_coupling(i_substep)
        if self._use_implicit_solver:
            # The Newton solve in LegacyCoupler runs the implicit P2G, prediction, solve and G2P
            return
        if self._requires_grad:
            kernel_compute_F_tmp(self.mpm_state, self.mpm_info, compute_svd=False)
            kernel_reset_grid(self.mpm_state)
            kernel_svd(self.mpm_state, self.mpm_info)
        else:
            # The sparse reset at the end of the previous substep leaves the grid zeroed for this one
            kernel_compute_F_tmp(self.mpm_state, self.mpm_info, self.mpm_config.is_svd_needed)
        rigid_solver = self._sim.rigid_solver
        kernel_transfer_particles_to_grid(
            self.mpm_state,
            rigid_solver.dyn_state.geoms,
            self.mpm_info,
            rigid_solver.dyn_info.geoms,
            rigid_solver.rigid_info,
            rigid_solver.collider.sdf.sdf_info,
            self.mpm_config,
            is_backward=False,
        )

    def substep_post_coupling(self, i_substep: int) -> None:
        if self._use_implicit_solver:
            kernel_copy_next_to_state(self.mpm_state, self._errno)
            return
        rigid_solver = self._sim.rigid_solver
        # With gradient, the advection of the particles reads back the velocity they gathered, which the backward pass
        # of the gather reverses alone (see kernel_transfer_grid_to_particles_grad)
        if self._requires_grad:
            kernel_transfer_grid_to_particles(
                self.mpm_state,
                rigid_solver.dyn_state.links,
                self.mpm_info,
                rigid_solver.dyn_info.geoms,
                rigid_solver.rigid_info,
                self.mpm_config,
            )
            kernel_advect_particles(self.mpm_state, self.mpm_info, self._errno)
        else:
            kernel_integrate_particles(
                self.mpm_state,
                rigid_solver.dyn_state.links,
                self.mpm_info,
                rigid_solver.dyn_info.geoms,
                rigid_solver.rigid_info,
                self.mpm_config,
                self._errno,
            )

        # The particle constraints apply once the particles left the grid
        if self._is_constrained:
            kernel_apply_particle_constraints(
                self.mpm_state, rigid_solver.dyn_state.links, self.particle_constraints, self.mpm_info
            )

        # The grid is not read after the integration of the particles, so the cells the substep touched are zeroed now,
        # across all envs, and the list of them emptied (see MPMGrid).
        if not self._requires_grad:
            kernel_reset_dirty_cells(self.mpm_state)
            if gs.use_zerocopy:
                n_dirty_cells = qd_to_torch(self.mpm_state.grid.n_dirty_cells, copy=False)
                n_dirty_cells.zero_()
                # The next kernel reads the count (see qd_zero_grad in misc.py)
                if gs.backend == gs.metal:
                    torch.mps.synchronize()
            else:
                kernel_clear_n_dirty_cells(self.mpm_state)

        kernel_copy_next_to_state(self.mpm_state, self._errno)

    # ------------------------------------------------------------------------------------
    # ------------------------------------ gradient --------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def is_differentiable(self) -> bool:
        return not self._enable_CPIC

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from iter_data(self, "mpm_config")
        yield from iter_data(self.data_manager, "mpm_info")
        yield from iter_data(self, "particle_constraints")
        yield from iter_data(self.data_manager, "mpm_state")
        yield from iter_data(self.data_manager, "errno", DataKind.STATE, envs_axis=0)

    # ------------------------------------------------------------------------------------
    # --------------------------------------- io -----------------------------------------
    # ------------------------------------------------------------------------------------

    def _reset_particles(self, particles_idx: torch.Tensor, envs_idx: torch.Tensor, reset_deformation: bool) -> None:
        if reset_deformation:
            kernel_reset_particles_deformation(particles_idx, envs_idx, self.mpm_state, self.mpm_info)

    @gs.assert_built
    @mutates
    def set_particles_actu(self, actus, particles_idx=None, envs_idx=None, *, n_groups: int = 1) -> None:
        """
        Set the actuation of some particles, each particle taking the actuation of its muscle group.

        Parameters
        ----------
        actus : array_like, shape ([M,] [N,] [n_groups,])
            Actuation of each muscle group, for each particle.
        particles_idx : None | int | array_like, shape ([M,] N), optional
            Global index of the particles (see 'set_particles_pos'). If None, all particles will be considered.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        n_groups : int, optional
            The number of muscle groups. Defaults to 1.
        """
        actus, particles_idx, envs_idx = self._sanitize_io_variables(
            actus, particles_idx, self.n_particles, "particles_idx", envs_idx, (n_groups,), batched_idx=True
        )
        kernel_set_actu(
            particles_idx, envs_idx, actus, self.mpm_info.particles.muscle_group, self.mpm_state.particles.actu
        )

    def get_particles_actu(self, particles_idx=None, envs_idx=None, *, copy: bool | None = True) -> torch.Tensor:
        """Get the actuation of some particles (see 'set_particles_actu')."""
        tensor = self._read_data(self.mpm_state.particles.actu, envs_idx, particles_idx, copy=copy)
        return tensor[0] if self.n_envs == 0 else tensor

    @mutates
    def set_particles_muscle_group(self, muscle_group, particles_idx=None) -> None:
        """Set the muscle group of some particles, shared by every environment."""
        self._write_data(
            self.mpm_info.particles.muscle_group,
            muscle_group,
            particles_idx,
            self.n_particles,
            "particles_idx",
            dtype=gs.tc_int,
            is_batched=False,
        )
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()

    def get_particles_muscle_group(self, particles_idx=None, *, copy: bool | None = True) -> torch.Tensor:
        """Get the muscle group of some particles (see 'set_particles_muscle_group')."""
        return self._read_data(self.mpm_info.particles.muscle_group, None, particles_idx, copy=copy, is_batched=False)

    @mutates
    def set_particles_muscle_direction(self, muscle_direction, particles_idx=None) -> None:
        """Set the unit direction of the muscle fibers of some particles, shared by every environment."""
        self._write_data(
            self.mpm_info.particles.muscle_direction,
            muscle_direction,
            particles_idx,
            self.n_particles,
            "particles_idx",
            element_shape=(3,),
            is_batched=False,
        )
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()

    @mutates
    def set_particles_free(self, free, particles_idx=None) -> None:
        """Set whether some particles move freely or stay fixed, shared by every environment."""
        self._write_data(
            self.mpm_info.particles.is_free,
            free,
            particles_idx,
            self.n_particles,
            "particles_idx",
            dtype=gs.tc_bool,
            is_batched=False,
        )
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()

    def get_particles_free(self, particles_idx=None, *, copy: bool | None = True) -> torch.Tensor:
        """Get whether some particles move freely (see 'set_particles_free')."""
        return self._read_data(self.mpm_info.particles.is_free, None, particles_idx, copy=copy, is_batched=False)

    # ------------------------------------------------------------------------------------
    # -------------------------------- particle constraints ------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    @mutates
    def set_particle_constraints(
        self, particles_mask, link_idx: int, stiffness: float, *, particles_start: int = 0
    ) -> None:
        """
        Attach some particles to a rigid link with critically damped springs.

        Each particle is pulled toward the position it holds now, expressed in the frame of the link. A spring applies the
        force -k (x - x_t) - 2 sqrt(k m) (v - v_t) to a particle of mass m, x_t and v_t being the position and velocity
        of its target.

        Parameters
        ----------
        particles_mask : array_like, shape ([n_envs,] n_particles)
            Boolean mask over consecutive particles of the solver, selecting those to attach.
        link_idx : int
            Global index of the rigid link.
        stiffness : float
            Stiffness of the springs.
        particles_start : int, optional
            Global index of the particle the mask starts at. Defaults to 0.
        """
        if not isinstance(link_idx, int):
            gs.raise_exception("link_idx must be an integer.")
        particles_mask = self._broadcast_particles_mask(particles_mask, particles_start)
        rigid_solver = self._sim.rigid_solver
        # The attachment is a configuration of the constraint, which carries no gradient
        with torch.no_grad():
            link_pos = rigid_solver.get_links_pos(links_idx=link_idx)[..., 0, :]
            link_quat = rigid_solver.get_links_quat(links_idx=link_idx)[..., 0, :]
        link_pos = broadcast_tensor(link_pos, gs.tc_float, (self.n_envs_, 3)).contiguous()
        link_quat = broadcast_tensor(link_quat, gs.tc_float, (self.n_envs_, 4)).contiguous()
        kernel_set_particle_constraints(
            particles_start,
            link_idx,
            stiffness,
            particles_mask,
            link_pos,
            link_quat,
            self.mpm_state,
            self.particle_constraints,
        )
        self._is_constrained = True

    def load_checkpoint(
        self,
        checkpoint: SystemCheckpoint,
        *,
        boundary_only: bool = False,
        envs_idx: int | Sequence[int] | np.ndarray | torch.Tensor | None = None,
    ) -> list[DataItem]:
        items = super().load_checkpoint(checkpoint, boundary_only=boundary_only, envs_idx=envs_idx)
        # A full record made after some particle was attached brings its constraints back (see '_is_constrained'). A
        # boundary record holds the state alone, which leaves the constraints as they are.
        if not boundary_only and not self._is_constrained:
            if qd_to_torch(self.particle_constraints.is_constrained, transpose=True).any():
                self._is_constrained = True
        return items

    def _broadcast_particles_mask(self, particles_mask, particles_start: int) -> torch.Tensor:
        # A missing mask selects every particle from `particles_start` on
        n_particles = -1
        if particles_mask is None:
            particles_mask = True
            n_particles = self.n_particles - particles_start
        particles_mask = broadcast_tensor(
            particles_mask, gs.tc_bool, (self.n_envs_, n_particles), ("envs_idx", "particles_idx")
        ).contiguous()
        if particles_start < 0 or particles_start + particles_mask.shape[1] > self.n_particles:
            gs.raise_exception("The particle mask overruns the particles of the solver.")
        return particles_mask

    @gs.assert_built
    @mutates
    def remove_particle_constraints(self, particles_mask=None, *, particles_start: int = 0) -> None:
        """
        Detach some particles from the rigid link they are attached to (see 'set_particle_constraints').

        Parameters
        ----------
        particles_mask : None | array_like, shape ([n_envs,] n_particles), optional
            Boolean mask over consecutive particles of the solver, selecting those to detach. If None, all particles
            from `particles_start` on will be detached. Defaults to None.
        particles_start : int, optional
            Global index of the particle the mask starts at. Defaults to 0.
        """
        if not self._is_constrained:
            return
        particles_mask = self._broadcast_particles_mask(particles_mask, particles_start)
        kernel_remove_particle_constraints(particles_start, particles_mask, self.particle_constraints)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def particle_mass_scale(self) -> float:
        return self._particle_volume_scale

    @property
    def use_implicit_solver(self) -> bool:
        return self._use_implicit_solver

    @property
    def grid_density(self) -> float:
        return self._grid_density

    @property
    def dx(self) -> float:
        return self._dx

    @property
    def inv_dx(self) -> float:
        return self._inv_dx

    @property
    def particle_volume_real(self) -> float:
        return self._particle_volume_real

    @property
    def particle_volume(self) -> float:
        return self._particle_volume

    @property
    def particle_volume_scale(self) -> float:
        return self._particle_volume_scale

    @property
    def lower_bound_cell(self) -> np.ndarray:
        return self._lower_bound_cell

    @property
    def upper_bound_cell(self) -> np.ndarray:
        return self._upper_bound_cell

    @property
    def grid_res(self) -> np.ndarray:
        return self._grid_res

    @property
    def grid_offset(self) -> qd.Vector:
        return self._grid_offset

    @property
    def enable_CPIC(self) -> bool:
        return self._enable_CPIC


# ------------------------------------------------------------------------------------
# ------------------------------------ materials -------------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_particle_lame(i_mat: int, Jp: float, mpm_info: MPMInfo):
    """Return `(model, mu, lam)` for material `i_mat`, applying snow hardening from plastic volume ratio `Jp`."""
    model = mpm_info.materials.model[i_mat]
    mu = mpm_info.materials.mu[i_mat]
    lam = mpm_info.materials.lam[i_mat]
    if model == MPM_MODEL.SNOW:
        hardening = func_snow_hardening(Jp)
        mu = mu * hardening
        lam = lam * hardening
    return model, mu, lam


@qd.func
def func_plastic_project(
    i_mat: int,
    F: qd.types.matrix(3, 3),
    U_in: qd.types.matrix(3, 3),
    S_in: qd.types.matrix(3, 3),
    V_in: qd.types.matrix(3, 3),
    J_in: float,
    Jp: float,
    mpm_info: MPMInfo,
    compute_svd: qd.template(),
    liquid_J_min: float = 0.0,
):
    """Apply the plastic return map of material `i_mat` to `F`, returning `(F_proj, sigma_proj, Jp_proj)`.

    When `compute_svd` is False, uses caller-provided `(U_in, S_in, V_in, J_in)` (explicit MPM). When `compute_svd` is
    True, computes `qd_svd(F)` lazily for solid plastic models and clamps liquid `det(F)` to `[liquid_J_min, 1.0]`.
    """
    model = mpm_info.materials.model[i_mat]
    mu = mpm_info.materials.mu[i_mat]
    lam = mpm_info.materials.lam[i_mat]
    eps = mpm_info.EPS[None]

    F_proj = F
    sigma_proj = func_diagonal(S_in)
    Jp_proj = Jp
    if model == MPM_MODEL.LIQUID or model == MPM_MODEL.VISCOUS_LIQUID:
        if qd.static(compute_svd):
            F_proj = func_liquid_return_map(F, liquid_J_min)
        else:
            F_proj = func_liquid_projection(J_in)
    elif model != MPM_MODEL.COROTATED and model != MPM_MODEL.NEOHOOKEAN:
        U = U_in
        sigma = sigma_proj
        V = V_in
        if qd.static(compute_svd):
            U, S_svd, V = gu.qd_svd(F)
            sigma = func_diagonal(S_svd)
            sigma_proj = sigma
        is_projected = False
        if model == MPM_MODEL.VON_MISES:
            sigma_proj, is_projected, _d_sigma = func_von_mises_projection(
                sigma, mu, mpm_info.materials.von_mises_yield_stress[i_mat], eps
            )
        elif model == MPM_MODEL.YIELD_CLAMP or model == MPM_MODEL.SNOW:
            sigma_proj, _d_sigma = func_yield_clamp(
                sigma, mpm_info.materials.yield_lower[i_mat], mpm_info.materials.yield_higher[i_mat]
            )
            is_projected = True
            if model == MPM_MODEL.SNOW:
                Jp_proj, _d_Jp_sigma, _d_Jp_Jp = func_snow_plastic_volume_ratio(sigma, sigma_proj, Jp)
        elif model == MPM_MODEL.SAND:
            sigma_proj, Jp_proj, _d_sigma, _d_sigma_Jp, _d_Jp_sigma, _d_Jp_Jp = func_sand_projection(
                sigma, Jp, mu, lam, mpm_info.materials.sand_alpha[i_mat], eps
            )
            is_projected = True
        if is_projected:
            F_proj = U @ func_diagonal_matrix(sigma_proj) @ V.transpose()
    return F_proj, sigma_proj, Jp_proj


@qd.func
def func_copy_particle_to_next(i_p: int, i_b: int, mpm_state: MPMState):
    """Copy a particle's current state unchanged into its next-substep buffers."""
    mpm_state.particles.pos_next[i_p, i_b] = mpm_state.particles.pos[i_p, i_b]
    mpm_state.particles.vel_next[i_p, i_b] = mpm_state.particles.vel[i_p, i_b]
    mpm_state.particles.C_next[i_p, i_b] = mpm_state.particles.C[i_p, i_b]
    mpm_state.particles.F_next[i_p, i_b] = mpm_state.particles.F[i_p, i_b]
    mpm_state.particles.Jp_next[i_p, i_b] = mpm_state.particles.Jp[i_p, i_b]


@qd.func
def func_constrained_particle_target(
    i_p: int,
    i_b: int,
    particle_constraints: MPMParticleConstraints,
    links_state: LinksState,
    mpm_info: MPMInfo,
):
    """Return `(target_pos, target_vel, stiffness, mass_real, damping)` for a constrained particle."""
    target_pos = particle_constraints.target_pos[i_p, i_b]
    target_vel = qd.Vector.zero(gs.qd_float, 3)
    i_l = particle_constraints.link_idx[i_p, i_b]
    if i_l >= 0:
        target_pos = gu.qd_transform_by_trans_quat(
            particle_constraints.link_local_pos[i_p, i_b], links_state.pos[i_l, i_b], links_state.quat[i_l, i_b]
        )
        target_vel = func_vel_at_point(i_l, i_b, target_pos, links_state)
    stiffness = particle_constraints.stiffness[i_p, i_b]
    mass_real = mpm_info.particles.mass[i_p] / mpm_info.particle_volume_scale[None]
    damping = 2.0 * qd.math.sqrt(stiffness * mass_real)
    return target_pos, target_vel, stiffness, mass_real, damping


@qd.func
def func_particle_material(
    i_mat: int,
    J: float,
    F_tmp: qd.types.matrix(3, 3),
    U: qd.types.matrix(3, 3),
    S: qd.types.matrix(3, 3),
    V: qd.types.matrix(3, 3),
    Jp: float,
    actu: float,
    muscle_direction: qd.types.vector(3),
    mpm_info: MPMInfo,
):
    """
    Return the deformation gradient and the plastic state of a particle once plasticity applies, and its stress.

    The stress is the Kirchhoff stress. The plastic state `Jp` is the plastic volume ratio of the snow and the
    logarithmic volume correction of the sand, and the one given is the one the substep starts from.
    """
    # U, S, V hold the singular value decomposition only when MPMConfig.is_svd_needed, which every model reading them
    # must therefore set (see the build of MPMConfig).
    F_proj, sigma_proj, Jp_proj = func_plastic_project(i_mat, F_tmp, U, S, V, J, Jp, mpm_info, compute_svd=False)

    # The corotated models share one instance of their stress, each picking its deformation gradient and its Lame
    # parameters. A viscous liquid reads the advected deformation gradient, whose shear the plasticity removes, and
    # the snow hardens with the plastic volume ratio it starts the substep from.
    model, mu, lam = func_particle_lame(i_mat, Jp, mpm_info)
    stress = qd.Matrix.zero(gs.qd_float, 3, 3)
    if model == MPM_MODEL.NEOHOOKEAN:
        stress = func_neohookean_stress(mu, lam, J, F_tmp)
    elif model == MPM_MODEL.LIQUID:
        stress = func_volumetric_stress(lam, J)
    elif model == MPM_MODEL.SAND:
        stress = func_sand_stress(mu, lam, U, sigma_proj)
    else:
        F_stress = F_tmp if model == MPM_MODEL.VISCOUS_LIQUID else F_proj
        R = U @ V.transpose()
        stress = func_corotated_stress(mu=mu, lam=lam, J=J, F=F_stress, R=R)
    if mpm_info.materials.is_muscle[i_mat]:
        stress += func_muscle_stress(mpm_info.materials.muscle_stiffness[i_mat], actu, F_tmp, muscle_direction)
    return F_proj, Jp_proj, stress


# ------------------------------------------------------------------------------------
# ------------------------------------- kernels --------------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_quadratic_bspline_stencil(pos: qd.types.vector(3), mpm_info: MPMInfo):
    """
    Return the lowest cell of the stencil of a position, its offset from it in cells, and the weights of the stencil.

    The weights are those of the quadratic B-spline along each axis, one row per cell offset 0, 1, 2 of the stencil.
    """
    inv_dx = mpm_info.inv_dx[None]
    base = qd.floor(pos * inv_dx - 0.5).cast(gs.qd_int)
    frac = pos * inv_dx - base.cast(gs.qd_float)
    w = qd.Matrix.rows([0.5 * (1.5 - frac) ** 2, 0.75 - (frac - 1.0) ** 2, 0.5 * (frac - 0.5) ** 2])
    return base, frac, w


@qd.kernel(fastcache=True)
def kernel_compute_F_tmp(mpm_state: MPMState, mpm_info: MPMInfo, compute_svd: qd.template()):
    """
    Advect the deformation gradient of the active particles over the substep, by their affine velocity field.

    With `compute_svd`, its singular value decomposition follows in the same pass, which keeps the advected deformation
    gradient in registers. The backward pass reverses the decomposition apart, through 'kernel_svd'.
    """
    for i_p, i_b in qd.ndrange(*mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles.F_tmp))):
        if mpm_state.particles.is_active[i_p, i_b]:
            F_tmp = (
                qd.Matrix.identity(gs.qd_float, 3) + mpm_info.substep_dt[None] * mpm_state.particles.C[i_p, i_b]
            ) @ mpm_state.particles.F[i_p, i_b]
            mpm_state.particles.F_tmp[i_p, i_b] = F_tmp
            if qd.static(compute_svd):
                U, S, V = gu.qd_svd(F_tmp)
                mpm_state.particles.U[i_p, i_b] = U
                mpm_state.particles.S[i_p, i_b] = S
                mpm_state.particles.V[i_p, i_b] = V


@qd.kernel(fastcache=True)
def kernel_svd_grad(mpm_state: MPMState, mpm_info: MPMInfo):
    """Reverse the singular value decomposition of the substep, consuming the adjoint of its factors like autodiff."""
    for i_p, i_b in qd.ndrange(*mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles.F_tmp.grad))):
        if mpm_state.particles.is_active[i_p, i_b]:
            mpm_state.particles.F_tmp.grad[i_p, i_b] = mpm_state.particles.F_tmp.grad[i_p, i_b] + func_backward_svd(
                mpm_state.particles.U.grad[i_p, i_b],
                mpm_state.particles.S.grad[i_p, i_b],
                mpm_state.particles.V.grad[i_p, i_b],
                mpm_state.particles.U[i_p, i_b],
                mpm_state.particles.S[i_p, i_b],
                mpm_state.particles.V[i_p, i_b],
                mpm_info.EPS[None],
            )
            mpm_state.particles.U.grad[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)
            mpm_state.particles.S.grad[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)
            mpm_state.particles.V.grad[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)


# The decomposition is reversed in closed form, which autodiff cannot derive.
@register_custom_backward(kernel_svd_grad)
@qd.kernel(fastcache=True)
def kernel_svd(mpm_state: MPMState, mpm_info: MPMInfo):
    """Compute the singular value decomposition of the advected deformation gradient of the active particles."""
    for i_p, i_b in qd.ndrange(*mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles.U))):
        if mpm_state.particles.is_active[i_p, i_b]:
            U, S, V = gu.qd_svd(mpm_state.particles.F_tmp[i_p, i_b])
            mpm_state.particles.U[i_p, i_b] = U
            mpm_state.particles.S[i_p, i_b] = S
            mpm_state.particles.V[i_p, i_b] = V


@reversed_with(is_backward=True)
@qd.kernel(fastcache=True)
def kernel_transfer_particles_to_grid(
    mpm_state: MPMState,
    geoms_state: GeomsState,
    mpm_info: MPMInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    mpm_config: qd.template(),
    is_backward: qd.template(),
):
    """
    Update the deformation of the active particles, then transfer their momentum and mass to the grid.

    The material of each particle updates its deformation gradient and plastic state into the next state and gives
    its stress, which enters the momentum. Under compatible particle-in-cell (CPIC), a cell separated from a
    particle by a rigid geom gets nothing from it. A cell in the stencil of a particle held in place gets no momentum,
    as a boundary condition of the grid. Without gradient, the cells touched are listed for the sparse reset (see
    MPMGrid).

    The particles scatter into the cells with atomic additions, whose order follows the threads. With
    `is_deterministic` (see MPMConfig), the particles are sorted instead, and each cell gathers them in a fixed order
    (see func_gather_particles), which gives the same sums bit for bit from one run to the next and across the
    environments holding the same particles. The variant autodiff reverses (`is_backward`) scatters, whose reverse
    accumulates the adjoint of each particle in its own thread.
    """
    P2G_BLOCK_DIM = qd.static(128)
    USE_SHARED_P2G = qd.static(mpm_config.enable_shared_p2g and not is_backward)
    USE_DIRECT_SCATTER = qd.static(not mpm_config.is_deterministic and not USE_SHARED_P2G or is_backward)
    for i_p, i_b in qd.ndrange(*mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles.F))):
        i_tile = -1
        if mpm_state.particles.is_active[i_p, i_b]:
            # The determinant of F_tmp equals that of S, since U and V of the singular value decomposition are proper
            # rotations (see MPMConfig). J is declared before the branches, which quadrants scopes locally.
            J = gs.qd_float(0.0)
            if qd.static(mpm_config.is_svd_needed):
                J = mpm_state.particles.S[i_p, i_b].determinant()
            else:
                J = mpm_state.particles.F_tmp[i_p, i_b].determinant()
            i_mat = mpm_info.particles.material_idx[i_p]
            F_proj, Jp_proj, stress = func_particle_material(
                i_mat,
                J,
                mpm_state.particles.F_tmp[i_p, i_b],
                mpm_state.particles.U[i_p, i_b],
                mpm_state.particles.S[i_p, i_b],
                mpm_state.particles.V[i_p, i_b],
                mpm_state.particles.Jp[i_p, i_b],
                mpm_state.particles.actu[i_p, i_b],
                mpm_info.particles.muscle_direction[i_p],
                mpm_info,
            )
            mpm_state.particles.F_next[i_p, i_b] = F_proj
            mpm_state.particles.Jp_next[i_p, i_b] = Jp_proj
            mass = mpm_info.particles.mass[i_p]
            affine_momentum = mpm_info.stress_scale[None] * stress + mass * mpm_state.particles.C[i_p, i_b]
            if qd.static((mpm_config.is_deterministic or USE_SHARED_P2G) and not is_backward):
                mpm_state.particles.affine_momentum[i_p, i_b] = affine_momentum

            if qd.static(mpm_config.is_cpic or USE_DIRECT_SCATTER or USE_SHARED_P2G):
                base, frac, w = func_quadratic_bspline_stencil(mpm_state.particles.pos[i_p, i_b], mpm_info)
                grid_offset = mpm_info.grid_offset[None]
                if qd.static(USE_SHARED_P2G):
                    tiles_y = (mpm_state.grid.mass.shape[1] + 3) >> 2
                    tiles_z = (mpm_state.grid.mass.shape[2] + 3) >> 2
                    cell0 = base - grid_offset
                    i_tile = ((cell0[0] >> 2) * tiles_y + (cell0[1] >> 2)) * tiles_z + (cell0[2] >> 2)
                    if qd.atomic_add(mpm_state.shared_p2g.tiles_n_particles[i_tile, i_b], 1) == 0:
                        i_t_ = qd.atomic_add(mpm_state.shared_p2g.n_active[0], 1)
                        mpm_state.shared_p2g.active_tile_idx[i_t_] = i_tile
                        mpm_state.shared_p2g.active_env_idx[i_t_] = i_b
                        mpm_state.shared_p2g.tiles_active_idx[i_tile, i_b] = i_t_
                if qd.static(mpm_config.is_cpic or USE_DIRECT_SCATTER):
                    for offset in qd.static(qd.grouped(qd.ndrange(3, 3, 3))):
                        i_g_sep = -1
                        if qd.static(mpm_config.is_cpic):
                            # The cell is separated from the particle by the first geom whose sides they lie on differ
                            cell_pos = (base + offset) * mpm_info.dx[None]
                            for i_g in range(mpm_state.particles_cpic.rigid_normal.shape[1]):
                                if i_g_sep == -1 and geoms_info.needs_coup[i_g]:
                                    sdf_normal_cell = sdf.func_normal_world(
                                        i_g, i_b, cell_pos, geoms_state, geoms_info, rigid_info, sdf_info
                                    )
                                    if mpm_state.particles_cpic.rigid_normal[i_p, i_g, i_b].dot(sdf_normal_cell) < 0:
                                        i_g_sep = i_g
                            mpm_state.particles_cpic.cell_geom_idx[i_p, offset[0], offset[1], offset[2], i_b] = i_g_sep
                        if qd.static(USE_DIRECT_SCATTER):
                            if i_g_sep == -1:
                                dpos = (offset.cast(gs.qd_float) - frac) * mpm_info.dx[None]
                                weight = gs.qd_float(1.0)
                                for i in qd.static(range(3)):
                                    weight *= w[offset[i], i]
                                cell = base - grid_offset + offset
                                qd.atomic_add(
                                    mpm_state.grid.momentum[cell[0], cell[1], cell[2], i_b],
                                    weight * (mass * mpm_state.particles.vel[i_p, i_b] + affine_momentum @ dpos),
                                )
                                mass_contrib = weight * mass
                                mass_prev = qd.atomic_add(
                                    mpm_state.grid.mass[cell[0], cell[1], cell[2], i_b], mass_contrib
                                )
                                # The masses are non-negative, so the first contribution of an env to a cell claims the
                                # cell in the dirty flag shared by the envs, and the first env claiming it lists it
                                # (see MPMGrid)
                                if qd.static(not mpm_config.requires_grad):
                                    if mass_prev <= 0.0 and mass_contrib > 0.0:
                                        if qd.atomic_or(mpm_state.grid.is_dirty[cell[0], cell[1], cell[2]], 1) == 0:
                                            i_cell_dirty_ = qd.atomic_add(mpm_state.grid.n_dirty_cells[0], 1)
                                            grid_y, grid_z = mpm_state.grid.mass.shape[1], mpm_state.grid.mass.shape[2]
                                            i_cell = (cell[0] * grid_y + cell[1]) * grid_z + cell[2]
                                            mpm_state.grid.dirty_cells_idx[i_cell_dirty_] = i_cell
        if qd.static(USE_SHARED_P2G):
            mpm_state.shared_p2g.particles_tile_idx[i_p, i_b] = i_tile

    if qd.static(mpm_config.is_deterministic and not is_backward):
        func_sort_particles(mpm_state, mpm_info, mpm_config)
        func_gather_particles(mpm_state, mpm_info, mpm_config, is_g2p_backward=False)
    else:
        if qd.static(USE_SHARED_P2G):
            # Prefix-sum active (tile, env) particle counts, group particle indices by tile, and accumulate each
            # 4x4x4 tile's 6x6x6 output stencil in 3.5 KB shared memory before flushing once per non-empty cell.
            for _, i_lane in qd.ndrange(1, 32):
                n_active = mpm_state.shared_p2g.n_active[0]
                running = 0
                for i_chunk_ in range((n_active + 31) // 32):
                    i_t_ = i_chunk_ * 32 + i_lane
                    n_tile_p = 0
                    if i_t_ < n_active:
                        i_t = mpm_state.shared_p2g.active_tile_idx[i_t_]
                        i_b = mpm_state.shared_p2g.active_env_idx[i_t_]
                        n_tile_p = mpm_state.shared_p2g.tiles_n_particles[i_t, i_b]
                    incl, chunk_total = qd_block_scan(n_tile_p)
                    if i_t_ < n_active:
                        mpm_state.shared_p2g.active_particle_end[i_t_] = running + incl - n_tile_p
                    running = running + chunk_total

            for i_p, i_b in qd.ndrange(*mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles.F))):
                i_t = mpm_state.shared_p2g.particles_tile_idx[i_p, i_b]
                if i_t >= 0:
                    i_t_ = mpm_state.shared_p2g.tiles_active_idx[i_t, i_b]
                    i_p_out = qd.atomic_add(mpm_state.shared_p2g.active_particle_end[i_t_], 1)
                    mpm_state.shared_p2g.particles_idx[i_p_out] = i_p

            qd.loop_config(block_dim=P2G_BLOCK_DIM)
            for i_t_, tid in qd.ndrange(mpm_state.shared_p2g.n_active[0], P2G_BLOCK_DIM):
                sh_mass = qd.simt.block.SharedArray((216,), gs.qd_float)
                # FIXME: quadrants#1296 - atomic_add on vector SharedArray uses wrong offsets, requiring scalar (216, 3)
                # storage and component-wise loops instead of SharedArray((216,), qd.types.vector(3, gs.qd_float)).
                sh_mom = qd.simt.block.SharedArray((216, 3), gs.qd_float)
                for i_chunk_ in qd.static(range(2)):
                    i_c_ = i_chunk_ * P2G_BLOCK_DIM + tid
                    if i_c_ < 216:
                        sh_mass[i_c_] = 0.0
                        for i in qd.static(range(3)):
                            sh_mom[i_c_, i] = 0.0
                qd.simt.block.sync()
                i_t = mpm_state.shared_p2g.active_tile_idx[i_t_]
                i_b = mpm_state.shared_p2g.active_env_idx[i_t_]
                grid_y, grid_z = mpm_state.grid.mass.shape[1], mpm_state.grid.mass.shape[2]
                tiles_y = (grid_y + 3) >> 2
                tiles_z = (grid_z + 3) >> 2
                tile_origin = qd.Vector([i_t // (tiles_y * tiles_z), (i_t // tiles_z) % tiles_y, i_t % tiles_z]) << 2
                grid_offset = mpm_info.grid_offset[None]
                dx = mpm_info.dx[None]
                n_tile_p = mpm_state.shared_p2g.tiles_n_particles[i_t, i_b]
                i_p_start = mpm_state.shared_p2g.active_particle_end[i_t_] - n_tile_p
                for i_chunk_ in range((n_tile_p + P2G_BLOCK_DIM - 1) // P2G_BLOCK_DIM):
                    i_rel = i_chunk_ * P2G_BLOCK_DIM + tid
                    if i_rel < n_tile_p:
                        i_p = mpm_state.shared_p2g.particles_idx[i_p_start + i_rel]
                        base, frac, w = func_quadratic_bspline_stencil(mpm_state.particles.pos[i_p, i_b], mpm_info)
                        local_base = base - grid_offset - tile_origin
                        mass = mpm_info.particles.mass[i_p]
                        vel_mass = mass * mpm_state.particles.vel[i_p, i_b]
                        affine_momentum = mpm_state.particles.affine_momentum[i_p, i_b]
                        for offset in qd.static(qd.grouped(qd.ndrange(3, 3, 3))):
                            is_sep = False
                            if qd.static(mpm_config.is_cpic):
                                is_sep = (
                                    mpm_state.particles_cpic.cell_geom_idx[i_p, offset[0], offset[1], offset[2], i_b]
                                    != -1
                                )
                            if not is_sep:
                                dpos = (offset.cast(gs.qd_float) - frac) * dx
                                weight = gs.qd_float(1.0)
                                for i in qd.static(range(3)):
                                    weight *= w[offset[i], i]
                                local_cell = local_base + offset
                                i_c_ = (local_cell[0] * 6 + local_cell[1]) * 6 + local_cell[2]
                                mom_contrib = weight * (vel_mass + affine_momentum @ dpos)
                                qd.atomic_add(sh_mass[i_c_], weight * mass)
                                for i in qd.static(range(3)):
                                    qd.atomic_add(sh_mom[i_c_, i], mom_contrib[i])
                qd.simt.block.sync()
                for i_chunk_ in qd.static(range(2)):
                    i_c_ = i_chunk_ * P2G_BLOCK_DIM + tid
                    if i_c_ < 216:
                        mass_cell = sh_mass[i_c_]
                        if mass_cell > 0.0:
                            cell = tile_origin + qd.Vector([i_c_ // 36, i_c_ % 36 // 6, i_c_ % 6])
                            qd.atomic_add(
                                mpm_state.grid.momentum[cell[0], cell[1], cell[2], i_b],
                                qd.Vector([sh_mom[i_c_, 0], sh_mom[i_c_, 1], sh_mom[i_c_, 2]]),
                            )
                            mass_prev = qd.atomic_add(mpm_state.grid.mass[cell[0], cell[1], cell[2], i_b], mass_cell)
                            if mass_prev <= 0.0:
                                if qd.atomic_or(mpm_state.grid.is_dirty[cell[0], cell[1], cell[2]], 1) == 0:
                                    i_cell_dirty_ = qd.atomic_add(mpm_state.grid.n_dirty_cells[0], 1)
                                    i_cell = (cell[0] * grid_y + cell[1]) * grid_z + cell[2]
                                    mpm_state.grid.dirty_cells_idx[i_cell_dirty_] = i_cell
                if tid == 0:
                    mpm_state.shared_p2g.tiles_n_particles[i_t, i_b] = 0
                qd.simt.block.sync()

            for _ in range(1):
                mpm_state.shared_p2g.n_active[0] = 0

        # The particles held in place act as boundary conditions of the grid, zeroing the cells of their stencils once
        # every particle scattered into them, as the gather does (see func_gather_particles)
        for i_p, i_b in qd.ndrange(*mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles.F))):
            if mpm_state.particles.is_active[i_p, i_b] and not mpm_info.particles.is_free[i_p]:
                base, frac, w = func_quadratic_bspline_stencil(mpm_state.particles.pos[i_p, i_b], mpm_info)
                for offset in qd.static(qd.grouped(qd.ndrange(3, 3, 3))):
                    cell = base - mpm_info.grid_offset[None] + offset
                    mpm_state.grid.momentum[cell[0], cell[1], cell[2], i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.func
def func_sort_particles(mpm_state: MPMState, mpm_info: MPMInfo, mpm_config: qd.template()):
    """
    Sort the active particles by the lowest cell of their stencil, and list the tiles their stencils cover.

    The particles of a slot of the hash grid follow each other in ascending order of index, the cells sharing a slot
    telling their particles apart by `cell_idx`. Called at the top level of a kernel, whose loops it runs in parallel
    (see MPMTiles).
    """
    # The cells per side of a tile of the grid, and the environments the lanes of a warp gather a cell for
    TILE_DIM = qd.static(4)
    N_ENVS_GROUP = qd.static(32)
    grid_res = qd.Vector([mpm_state.grid.mass.shape[0], mpm_state.grid.mass.shape[1], mpm_state.grid.mass.shape[2]])
    tiles_res = (grid_res + TILE_DIM - 1) // TILE_DIM

    for i_p, i_b in qd.ndrange(*mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles.pos))):
        i_s = -1
        i_cell = -1
        if mpm_state.particles.is_active[i_p, i_b]:
            base, frac, w = func_quadratic_bspline_stencil(mpm_state.particles.pos[i_p, i_b], mpm_info)
            cell = base - mpm_info.grid_offset[None]
            i_cell = (cell[0] * grid_res[1] + cell[1]) * grid_res[2] + cell[2]
            i_s = i_cell % mpm_state.hash_grid.slots_n_particles.shape[0]
            tile = cell // TILE_DIM
            i_t = (tile[0] * tiles_res[1] + tile[1]) * tiles_res[2] + tile[2]
            mpm_state.tiles.is_occupied[i_t, i_b // N_ENVS_GROUP] = True
        mpm_state.hash_grid.particles_slot_idx[i_p, i_b] = i_s
        mpm_state.particles.cell_idx[i_p, i_b] = i_cell
        if i_p == 0 and i_b == 0:
            mpm_state.tiles.n_active[0] = 0

    func_sort_particles_by_slot(mpm_state.hash_grid)

    # A tile is active when it or a tile below it along some axes holds the lowest cell of a stencil
    for i_t, i_group in qd.ndrange(*mpm_state.tiles.is_occupied.shape):
        tile = qd.Vector([i_t // (tiles_res[1] * tiles_res[2]), i_t // tiles_res[2] % tiles_res[1], i_t % tiles_res[2]])
        is_active = False
        for i_offset in range(8):
            tile_src = tile - qd.Vector([i_offset // 4, i_offset // 2 % 2, i_offset % 2])
            if (tile_src >= 0).all():
                i_t_src = (tile_src[0] * tiles_res[1] + tile_src[1]) * tiles_res[2] + tile_src[2]
                if mpm_state.tiles.is_occupied[i_t_src, i_group]:
                    is_active = True
        if is_active:
            i_t_ = qd.atomic_add(mpm_state.tiles.n_active[0], 1)
            mpm_state.tiles.active_tile_idx[i_t_] = i_t
            mpm_state.tiles.active_envs_group_idx[i_t_] = i_group

    for i_t, i_group in qd.ndrange(*mpm_state.tiles.is_occupied.shape):
        mpm_state.tiles.is_occupied[i_t, i_group] = False


@qd.func
def func_gather_slot_contribution(
    i_b: int,
    i_cell: int,
    i_p_start: int,
    n_slot: int,
    offset: qd.types.vector(3, dtype=qd.i32),
    mass_cell: float,
    momentum: qd.types.vector(3),
    vel_out_grad: qd.types.vector(3),
    is_fixed: bool,
    mpm_state: MPMState,
    mpm_info: MPMInfo,
    mpm_config: qd.template(),
    is_g2p_backward: qd.template(),
):
    for i_p_ in range(i_p_start, i_p_start + n_slot):
        i_p = mpm_state.hash_grid.particles_idx[i_p_, i_b]
        if mpm_state.particles.cell_idx[i_p, i_b] == i_cell:
            _, frac, w = func_quadratic_bspline_stencil(mpm_state.particles.pos[i_p, i_b], mpm_info)
            weight = gs.qd_float(1.0)
            for i in qd.static(range(3)):
                weight *= qd.select(offset[i] == 0, w[0, i], qd.select(offset[i] == 1, w[1, i], w[2, i]))
            if qd.static(is_g2p_backward):
                dpos = offset.cast(gs.qd_float) - frac
                vel_out_grad += weight * (
                    mpm_state.particles.vel_tmp.grad[i_p, i_b]
                    + 4 * mpm_info.inv_dx[None] * (mpm_state.particles.C_next.grad[i_p, i_b] @ dpos)
                )
            else:
                is_separated = False
                if qd.static(mpm_config.is_cpic):
                    i_g_sep = mpm_state.particles_cpic.cell_geom_idx[i_p, offset[0], offset[1], offset[2], i_b]
                    is_separated = i_g_sep != -1
                if not is_separated:
                    mass = mpm_info.particles.mass[i_p]
                    dpos = (offset.cast(gs.qd_float) - frac) * mpm_info.dx[None]
                    momentum += weight * (
                        mass * mpm_state.particles.vel[i_p, i_b] + mpm_state.particles.affine_momentum[i_p, i_b] @ dpos
                    )
                    mass_cell += weight * mass
                if not mpm_info.particles.is_free[i_p]:
                    is_fixed = True
    return mass_cell, momentum, vel_out_grad, is_fixed


@qd.func
def func_store_gathered_cell(
    i_b: int,
    cell: qd.types.vector(3, dtype=qd.i32),
    mass_cell: float,
    momentum: qd.types.vector(3),
    vel_out_grad: qd.types.vector(3),
    is_fixed: bool,
    mpm_state: MPMState,
    mpm_config: qd.template(),
    is_g2p_backward: qd.template(),
):
    if qd.static(is_g2p_backward):
        mpm_state.grid.vel_out.grad[cell[0], cell[1], cell[2], i_b] = (
            mpm_state.grid.vel_out.grad[cell[0], cell[1], cell[2], i_b] + vel_out_grad
        )
    else:
        mom = qd.Vector.zero(gs.qd_float, 3) if is_fixed else momentum
        mpm_state.grid.mass[cell[0], cell[1], cell[2], i_b] = mass_cell
        mpm_state.grid.momentum[cell[0], cell[1], cell[2], i_b] = mom
        # The first env holding mass in a cell lists it (see MPMGrid)
        if qd.static(not mpm_config.requires_grad):
            if mass_cell > 0.0:
                if qd.atomic_or(mpm_state.grid.is_dirty[cell[0], cell[1], cell[2]], 1) == 0:
                    i_cell_dirty_ = qd.atomic_add(mpm_state.grid.n_dirty_cells[0], 1)
                    grid_y, grid_z = mpm_state.grid.mass.shape[1], mpm_state.grid.mass.shape[2]
                    i_cell = (cell[0] * grid_y + cell[1]) * grid_z + cell[2]
                    mpm_state.grid.dirty_cells_idx[i_cell_dirty_] = i_cell


@qd.func
def func_gather_particles(
    mpm_state: MPMState, mpm_info: MPMInfo, mpm_config: qd.template(), is_g2p_backward: qd.template()
):
    """
    Gather into each cell of the active tiles the mass and momentum of the particles whose stencil covers it.

    With `is_g2p_backward`, the cells add the adjoint of their velocity instead, which the particles give them through
    the adjoint of the velocity and affine velocity field they gathered (see kernel_transfer_grid_to_particles_grad).

    A thread sums the particles of one cell and environment, cell of its stencil by cell, in ascending order of index
    within each of them. The lanes of a warp hold the same cell for consecutive environments, which read the same
    particles at neighbouring addresses while the environments hold them in the same cells. Called at the top level of
    a kernel, after func_sort_particles.
    """
    # See TILE_DIM and N_ENVS_GROUP in 'func_sort_particles'
    TILE_DIM = qd.static(4)
    N_ENVS_GROUP = qd.static(32)
    N_CELLS_TILE = qd.static(TILE_DIM**3)
    B = mpm_state.particles.pos.shape[1]
    grid_res = qd.Vector([mpm_state.grid.mass.shape[0], mpm_state.grid.mass.shape[1], mpm_state.grid.mass.shape[2]])
    tiles_res = (grid_res + TILE_DIM - 1) // TILE_DIM
    if qd.static(mpm_config.enable_tile_gather):
        # One 64-thread block per active (tile, env) when B < 32 eliminates 32 - B idle warp lanes and stages the
        # 6x6x6 source-cell ranges once in 1.7 KB shared memory while preserving exact summation order.
        qd.loop_config(block_dim=N_CELLS_TILE)
        for i_tb, i_cell_ in qd.ndrange(mpm_state.tiles.n_active[0] * B, N_CELLS_TILE):
            i_t_ = i_tb // B
            i_b = i_tb % B
            i_t = mpm_state.tiles.active_tile_idx[i_t_]
            tile = qd.Vector(
                [i_t // (tiles_res[1] * tiles_res[2]), i_t // tiles_res[2] % tiles_res[1], i_t % tiles_res[2]]
            )
            tile_origin = tile * TILE_DIM
            sh_start = qd.simt.block.SharedArray((216,), gs.qd_int)
            sh_count = qd.simt.block.SharedArray((216,), gs.qd_int)
            n_slots = mpm_state.hash_grid.slots_n_particles.shape[0]
            for i_chunk_ in qd.static(range(4)):
                i_s_ = i_chunk_ * N_CELLS_TILE + i_cell_
                if i_s_ < 216:
                    base = tile_origin + qd.Vector([i_s_ // 36, i_s_ % 36 // 6, i_s_ % 6]) - 2
                    n_slot = 0
                    i_p_start = 0
                    if (base >= 0).all() and (base < grid_res).all():
                        i_s = ((base[0] * grid_res[1] + base[1]) * grid_res[2] + base[2]) % n_slots
                        i_p_start = mpm_state.hash_grid.slots_particle_start[i_s, i_b]
                        n_slot = mpm_state.hash_grid.slots_n_particles[i_s, i_b]
                    sh_start[i_s_] = i_p_start
                    sh_count[i_s_] = n_slot
            qd.simt.block.sync()
            local_cell = qd.Vector([i_cell_ // TILE_DIM**2, i_cell_ // TILE_DIM % TILE_DIM, i_cell_ % TILE_DIM])
            cell = tile_origin + local_cell
            if (cell < grid_res).all():
                mass_cell = gs.qd_float(0.0)
                momentum = qd.Vector.zero(gs.qd_float, 3)
                vel_out_grad = qd.Vector.zero(gs.qd_float, 3)
                is_fixed = False
                for i_offset in range(27):
                    offset = qd.Vector([i_offset // 9, i_offset // 3 % 3, i_offset % 3])
                    local_base = local_cell + 2 - offset
                    i_s_ = (local_base[0] * 6 + local_base[1]) * 6 + local_base[2]
                    n_slot = sh_count[i_s_]
                    if n_slot > 0:
                        base = cell - offset
                        i_cell = (base[0] * grid_res[1] + base[1]) * grid_res[2] + base[2]
                        mass_cell, momentum, vel_out_grad, is_fixed = func_gather_slot_contribution(
                            i_b,
                            i_cell,
                            sh_start[i_s_],
                            n_slot,
                            offset,
                            mass_cell,
                            momentum,
                            vel_out_grad,
                            is_fixed,
                            mpm_state,
                            mpm_info,
                            mpm_config,
                            is_g2p_backward,
                        )
                func_store_gathered_cell(
                    i_b, cell, mass_cell, momentum, vel_out_grad, is_fixed, mpm_state, mpm_config, is_g2p_backward
                )
            qd.simt.block.sync()
    else:
        for i_t_, i_cell_, i_b_ in qd.ndrange(mpm_state.tiles.n_active[0], N_CELLS_TILE, N_ENVS_GROUP):
            i_b = mpm_state.tiles.active_envs_group_idx[i_t_] * N_ENVS_GROUP + i_b_
            i_t = mpm_state.tiles.active_tile_idx[i_t_]
            tile = qd.Vector(
                [i_t // (tiles_res[1] * tiles_res[2]), i_t // tiles_res[2] % tiles_res[1], i_t % tiles_res[2]]
            )
            cell = tile * TILE_DIM + qd.Vector(
                [i_cell_ // TILE_DIM**2, i_cell_ // TILE_DIM % TILE_DIM, i_cell_ % TILE_DIM]
            )
            if i_b < B and (cell < grid_res).all():
                mass_cell = gs.qd_float(0.0)
                momentum = qd.Vector.zero(gs.qd_float, 3)
                vel_out_grad = qd.Vector.zero(gs.qd_float, 3)
                is_fixed = False
                for i_offset in range(27):
                    offset = qd.Vector([i_offset // 9, i_offset // 3 % 3, i_offset % 3])
                    base = cell - offset
                    if (base >= 0).all():
                        i_cell = (base[0] * grid_res[1] + base[1]) * grid_res[2] + base[2]
                        i_s = i_cell % mpm_state.hash_grid.slots_n_particles.shape[0]
                        mass_cell, momentum, vel_out_grad, is_fixed = func_gather_slot_contribution(
                            i_b,
                            i_cell,
                            mpm_state.hash_grid.slots_particle_start[i_s, i_b],
                            mpm_state.hash_grid.slots_n_particles[i_s, i_b],
                            offset,
                            mass_cell,
                            momentum,
                            vel_out_grad,
                            is_fixed,
                            mpm_state,
                            mpm_info,
                            mpm_config,
                            is_g2p_backward,
                        )
                func_store_gathered_cell(
                    i_b, cell, mass_cell, momentum, vel_out_grad, is_fixed, mpm_state, mpm_config, is_g2p_backward
                )


@qd.func
def func_point_vel_after_collision_with_rigid_geom(
    i_g: int,
    vel: qd.types.vector(3),
    vel_rigid: qd.types.vector(3),
    normal_rigid: qd.types.vector(3),
    influence: float,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
):
    """
    Return the velocity of a point bouncing off a rigid geom, and whether it moves into the geom.

    The velocity relative to the geom loses its normal part by the restitution and its tangential part by the friction
    of the geom, `influence` blending the result with the velocity the point had.
    """
    # v w.r.t rigid
    vel_rel = vel - vel_rigid
    # Negative if inward
    vel_rel_normal_magnitude = vel_rel.dot(normal_rigid)

    is_colliding = vel_rel_normal_magnitude < 0
    vel_bounced = vel
    if is_colliding:
        # tangential component
        vel_rel_tan = vel_rel - vel_rel_normal_magnitude * normal_rigid
        vel_rel_tan_norm = vel_rel_tan.norm(rigid_info.EPS[None])

        # tangential component after friction
        vel_rel_tan_frictional = (
            vel_rel_tan
            / vel_rel_tan_norm
            * qd.max(0, vel_rel_tan_norm + vel_rel_normal_magnitude * geoms_info.coup_friction[i_g])
        )

        # normal component after collision
        vel_rel_normal_reflected = -normal_rigid * vel_rel_normal_magnitude * geoms_info.coup_restitution[i_g]

        # normal + tangential component
        vel_rel_bounced = vel_rel_tan_frictional + vel_rel_normal_reflected

        # apply influence
        vel_bounced = vel_rigid + vel_rel_bounced * influence + vel_rel * (1 - influence)
    return vel_bounced, is_colliding


@qd.func
def func_point_vel_after_two_way_collision_with_rigid_geom(
    i_g: int,
    i_b: int,
    pos_world: qd.types.vector(3),
    vel: qd.types.vector(3),
    mass: float,
    normal_rigid: qd.types.vector(3),
    influence: float,
    links_state: LinksState,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
):
    """
    Return the velocity of a point of the given mass colliding with a rigid geom, and the force its momentum change
    applies the link of the geom, if it collides.

    The normal of the geom and its influence at the point are given (see
    'func_point_vel_after_collision_with_rigid_geom').
    """
    vel_rigid = func_vel_at_point(geoms_info.link_idx[i_g], i_b, pos_world, links_state)
    vel_bounced, is_colliding = func_point_vel_after_collision_with_rigid_geom(
        i_g, vel, vel_rigid, normal_rigid, influence, geoms_info, rigid_info
    )
    force = -mass * (vel_bounced - vel) / rigid_info.substep_dt[None]
    return vel_bounced, force, is_colliding


@qd.func
def func_add_particle_vel(i_p: int, i_b: int, vel: qd.types.vector(3), mpm_state: MPMState):
    """Add a velocity to particle i_p of env i_b, as another coupling drives it."""
    mpm_state.particles.vel[i_p, i_b] = mpm_state.particles.vel[i_p, i_b] + vel


@qd.func
def func_gather_grid_velocity(
    i_p: int,
    i_b: int,
    mpm_state: MPMState,
    links_state: LinksState,
    mpm_info: MPMInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    mpm_config: qd.template(),
):
    """
    Return the velocity and the affine velocity field an active particle gathers from the cells of its stencil.

    Under compatible particle-in-cell (CPIC), a cell separated from the particle by a rigid geom gives it the velocity
    of the collision of the particle with the geom instead, whose reaction pushes the link of the geom (see
    func_add_external_wrench).
    """
    inv_dx = mpm_info.inv_dx[None]
    base, frac, w = func_quadratic_bspline_stencil(mpm_state.particles.pos[i_p, i_b], mpm_info)
    vel = qd.Vector.zero(gs.qd_float, 3)
    C = qd.Matrix.zero(gs.qd_float, 3, 3)
    # A runtime loop over the cells of the stencil keeps a single inlined copy of the collision with the rigid geoms
    for i_offset in range(27):
        offset = qd.Vector([i_offset // 9, i_offset // 3 % 3, i_offset % 3])
        dpos = offset.cast(gs.qd_float) - frac
        cell = base - mpm_info.grid_offset[None] + offset
        vel_given = mpm_state.grid.vel_out[cell[0], cell[1], cell[2], i_b]
        weight = gs.qd_float(1.0)
        for i in qd.static(range(3)):
            weight *= qd.select(offset[i] == 0, w[0, i], qd.select(offset[i] == 1, w[1, i], w[2, i]))

        if qd.static(mpm_config.is_cpic):
            i_g_sep = mpm_state.particles_cpic.cell_geom_idx[i_p, offset[0], offset[1], offset[2], i_b]
            if i_g_sep != -1:
                pos = mpm_state.particles.pos[i_p, i_b]
                vel_given, force, is_colliding = func_point_vel_after_two_way_collision_with_rigid_geom(
                    i_g_sep,
                    i_b,
                    pos,
                    mpm_state.particles.vel[i_p, i_b],
                    mass=mpm_info.particles.mass[i_p] * weight / mpm_info.particle_volume_scale[None],
                    normal_rigid=mpm_state.particles_cpic.rigid_normal[i_p, i_g_sep, i_b],
                    influence=1.0,
                    links_state=links_state,
                    geoms_info=geoms_info,
                    rigid_info=rigid_info,
                )
                if is_colliding:
                    # FIXME: The MPM solver must know nothing of the rigid solver. The collision of the particles with the
                    # rigid geoms and the force it applies to their links belong in the coupler, in a kernel of its own.
                    func_add_external_wrench(
                        geoms_info.link_idx[i_g_sep],
                        i_b,
                        pos,
                        force,
                        torque=qd.Vector.zero(gs.qd_float, 3),
                        links_state=links_state,
                        is_exact=mpm_config.is_deterministic,
                    )

        vel += weight * vel_given
        C += 4 * inv_dx * weight * vel_given.outer_product(dpos)
    return vel, C


@qd.func
def func_advect_particle(
    i_p: int, i_b: int, vel: qd.types.vector(3), mpm_state: MPMState, mpm_info: MPMInfo, errno: qd.Tensor
):
    """Advect an active particle by the velocity it gathered from the grid into the next state, within the boundary."""
    # A velocity that is not finite flags its env, whose state kernel_copy_next_to_state leaves as it was
    if not qd_isfinite(vel):
        errno[i_b] = errno[i_b] | MPM_ERROR_CODE.INVALID_VELOCITY_NAN

    pos = mpm_state.particles.pos[i_p, i_b] + mpm_info.substep_dt[None] * vel

    # The boundary keeps an exploding simulation from reading cells out of the grid
    pos_next, vel_next = func_impose_cube_boundary(pos, vel, mpm_info.boundary)

    mpm_state.particles.vel_next[i_p, i_b] = vel_next
    mpm_state.particles.pos_next[i_p, i_b] = pos_next


@qd.kernel(fastcache=True)
def kernel_integrate_particles(
    mpm_state: MPMState,
    links_state: LinksState,
    mpm_info: MPMInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    mpm_config: qd.template(),
    errno: qd.Tensor,
):
    """
    Gather the velocity of the grid back to the active particles and advect them into the next state.

    The inactive particles carry their state unchanged to the next one.
    """
    for i_p, i_b in qd.ndrange(*mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles.is_active))):
        if mpm_state.particles.is_active[i_p, i_b]:
            vel, C = func_gather_grid_velocity(
                i_p, i_b, mpm_state, links_state, mpm_info, geoms_info, rigid_info, mpm_config
            )
            mpm_state.particles.C_next[i_p, i_b] = C
            func_advect_particle(i_p, i_b, vel, mpm_state, mpm_info, errno)
        else:
            mpm_state.particles.vel_next[i_p, i_b] = mpm_state.particles.vel[i_p, i_b]
            mpm_state.particles.pos_next[i_p, i_b] = mpm_state.particles.pos[i_p, i_b]
            mpm_state.particles.C_next[i_p, i_b] = mpm_state.particles.C[i_p, i_b]
            mpm_state.particles.F_next[i_p, i_b] = mpm_state.particles.F[i_p, i_b]
            mpm_state.particles.Jp_next[i_p, i_b] = mpm_state.particles.Jp[i_p, i_b]


@qd.kernel(fastcache=True)
def kernel_transfer_grid_to_particles_grad(
    mpm_state: MPMState,
    links_state: LinksState,
    mpm_info: MPMInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    mpm_config: qd.template(),
):
    """
    Reverse the gather of the velocity of the grid, consuming the adjoint of what it wrote like autodiff.

    Each cell of the grid sums the adjoint of its velocity from the particles whose stencil covers it, gathered in a
    fixed order with `is_deterministic` (see func_gather_particles) and added by each particle otherwise. Each particle
    adds the adjoint of its position, through the weights of its stencil, in its own thread.
    """
    if qd.static(mpm_config.is_deterministic):
        func_sort_particles(mpm_state, mpm_info, mpm_config)
        func_gather_particles(mpm_state, mpm_info, mpm_config, is_g2p_backward=True)

    for i_p, i_b in qd.ndrange(*mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles.is_active))):
        if mpm_state.particles.is_active[i_p, i_b]:
            inv_dx = mpm_info.inv_dx[None]
            vel_grad = mpm_state.particles.vel_tmp.grad[i_p, i_b]
            C_grad = mpm_state.particles.C_next.grad[i_p, i_b]
            base, frac, w = func_quadratic_bspline_stencil(mpm_state.particles.pos[i_p, i_b], mpm_info)
            # The derivatives of the weights of the quadratic B-spline along each axis, one row per cell offset
            d_w_d_frac = qd.Matrix.rows([frac - 1.5, -2.0 * (frac - 1.0), frac - 0.5])
            frac_grad = qd.Vector.zero(gs.qd_float, 3)
            for offset in qd.static(qd.grouped(qd.ndrange(3, 3, 3))):
                dpos = offset.cast(gs.qd_float) - frac
                cell = base - mpm_info.grid_offset[None] + offset
                grid_vel = mpm_state.grid.vel_out[cell[0], cell[1], cell[2], i_b]
                weight = gs.qd_float(1.0)
                for i in qd.static(range(3)):
                    weight *= w[offset[i], i]
                d_weight_d_frac = qd.Vector(
                    [
                        d_w_d_frac[offset[0], 0] * w[offset[1], 1] * w[offset[2], 2],
                        w[offset[0], 0] * d_w_d_frac[offset[1], 1] * w[offset[2], 2],
                        w[offset[0], 0] * w[offset[1], 1] * d_w_d_frac[offset[2], 2],
                    ]
                )
                C_grad_dpos = C_grad @ dpos
                frac_grad += (grid_vel.dot(vel_grad) + 4 * inv_dx * grid_vel.dot(C_grad_dpos)) * d_weight_d_frac
                frac_grad -= 4 * inv_dx * weight * (C_grad.transpose() @ grid_vel)
                if qd.static(not mpm_config.is_deterministic):
                    qd.atomic_add(
                        mpm_state.grid.vel_out.grad[cell[0], cell[1], cell[2], i_b],
                        weight * (vel_grad + 4 * inv_dx * C_grad_dpos),
                    )
            mpm_state.particles.pos.grad[i_p, i_b] = mpm_state.particles.pos.grad[i_p, i_b] + inv_dx * frac_grad
            mpm_state.particles.vel_tmp.grad[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
        else:
            mpm_state.particles.C.grad[i_p, i_b] = (
                mpm_state.particles.C.grad[i_p, i_b] + mpm_state.particles.C_next.grad[i_p, i_b]
            )
            mpm_state.particles.F.grad[i_p, i_b] = (
                mpm_state.particles.F.grad[i_p, i_b] + mpm_state.particles.F_next.grad[i_p, i_b]
            )
            mpm_state.particles.Jp.grad[i_p, i_b] = (
                mpm_state.particles.Jp.grad[i_p, i_b] + mpm_state.particles.Jp_next.grad[i_p, i_b]
            )
            mpm_state.particles.F_next.grad[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)
            mpm_state.particles.Jp_next.grad[i_p, i_b] = 0.0
        mpm_state.particles.C_next.grad[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)


# The gather is reversed by hand, which reduces the adjoint of the cells of the grid in a fixed order where autodiff
# would add it with atomic additions.
@register_custom_backward(kernel_transfer_grid_to_particles_grad)
@qd.kernel(fastcache=True)
def kernel_transfer_grid_to_particles(
    mpm_state: MPMState,
    links_state: LinksState,
    mpm_info: MPMInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    mpm_config: qd.template(),
):
    """
    Gather the velocity of the grid back to the active particles, ahead of their advection (kernel_advect_particles).

    The inactive particles carry their affine velocity field, deformation and plastic state to the next state.
    """
    for i_p, i_b in qd.ndrange(*mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles.is_active))):
        if mpm_state.particles.is_active[i_p, i_b]:
            vel, C = func_gather_grid_velocity(
                i_p, i_b, mpm_state, links_state, mpm_info, geoms_info, rigid_info, mpm_config
            )
            mpm_state.particles.vel_tmp[i_p, i_b] = vel
            mpm_state.particles.C_next[i_p, i_b] = C
        else:
            mpm_state.particles.C_next[i_p, i_b] = mpm_state.particles.C[i_p, i_b]
            mpm_state.particles.F_next[i_p, i_b] = mpm_state.particles.F[i_p, i_b]
            mpm_state.particles.Jp_next[i_p, i_b] = mpm_state.particles.Jp[i_p, i_b]


@qd.kernel(fastcache=True)
def kernel_advect_particles(mpm_state: MPMState, mpm_info: MPMInfo, errno: qd.Tensor):
    """Advect the active particles by the velocity they gathered from the grid, the inactive ones staying in place."""
    for i_p, i_b in qd.ndrange(*mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles.is_active))):
        if mpm_state.particles.is_active[i_p, i_b]:
            func_advect_particle(i_p, i_b, mpm_state.particles.vel_tmp[i_p, i_b], mpm_state, mpm_info, errno)
        else:
            mpm_state.particles.vel_next[i_p, i_b] = mpm_state.particles.vel[i_p, i_b]
            mpm_state.particles.pos_next[i_p, i_b] = mpm_state.particles.pos[i_p, i_b]


@qd.kernel(fastcache=True)
def kernel_copy_next_to_state(mpm_state: MPMState, errno: qd.Tensor):
    """
    Copy the state the substep integrated to the state of the particles, unless their velocities are not finite.

    The state of an env flagged with a velocity that is not finite stays as it was before the substep, so it stays
    finite. The flag holds until the error raises at the beginning of the next step, which freezes the environment for
    the rest of its step, as in the rigid solver.
    """
    for i_p, i_b in qd.ndrange(*mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles.pos))):
        if errno[i_b] == 0:
            mpm_state.particles.pos[i_p, i_b] = mpm_state.particles.pos_next[i_p, i_b]
            mpm_state.particles.vel[i_p, i_b] = mpm_state.particles.vel_next[i_p, i_b]
            mpm_state.particles.C[i_p, i_b] = mpm_state.particles.C_next[i_p, i_b]
            mpm_state.particles.F[i_p, i_b] = mpm_state.particles.F_next[i_p, i_b]
            mpm_state.particles.Jp[i_p, i_b] = mpm_state.particles.Jp_next[i_p, i_b]


@qd.kernel(fastcache=True)
def kernel_reset_grid(mpm_state: MPMState):
    """Zero the grid of a substep."""
    for i_x, i_y, i_z, i_b in qd.ndrange(*mpm_state.grid.mass.shape):
        mpm_state.grid.mass[i_x, i_y, i_z, i_b] = 0.0
        mpm_state.grid.momentum[i_x, i_y, i_z, i_b] = qd.Vector.zero(gs.qd_float, 3)
        mpm_state.grid.vel_out[i_x, i_y, i_z, i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.kernel(fastcache=True)
def kernel_reset_dirty_cells(mpm_state: MPMState):
    """
    Zero the cells the transfer to the grid touched, across all envs, with their dirty flags.

    The list of the cells is shared by the envs (see MPMGrid), so the threads past its length idle, and the first env
    alone clears the flag of a cell, for the next substep.
    """
    grid_y, grid_z = mpm_state.grid.mass.shape[1], mpm_state.grid.mass.shape[2]
    for i_cell_, i_b in qd.ndrange(
        mpm_state.grid.dirty_cells_idx.shape[0], mpm_state.grid.mass.shape[3], axes=qd.static(eoa(mpm_state.grid.mass))
    ):
        if i_cell_ < mpm_state.grid.n_dirty_cells[0]:
            i_cell = mpm_state.grid.dirty_cells_idx[i_cell_]
            i_z = i_cell % grid_z
            i_y = i_cell // grid_z % grid_y
            i_x = i_cell // grid_z // grid_y
            mpm_state.grid.mass[i_x, i_y, i_z, i_b] = 0.0
            mpm_state.grid.momentum[i_x, i_y, i_z, i_b] = qd.Vector.zero(gs.qd_float, 3)
            mpm_state.grid.vel_out[i_x, i_y, i_z, i_b] = qd.Vector.zero(gs.qd_float, 3)
            if i_b == 0:
                mpm_state.grid.is_dirty[i_x, i_y, i_z] = 0


@qd.kernel(fastcache=True)
def kernel_clear_n_dirty_cells(mpm_state: MPMState):
    mpm_state.grid.n_dirty_cells[0] = 0


# ------------------------------------------------------------------------------------
# --------------------------------------- io -----------------------------------------
# ------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def kernel_add_particles(
    i_p_start: int,
    i_mat: int,
    is_active: bool,
    default_Jp: float,
    rho: float,
    pos: qd.types.ndarray(),
    mpm_state: MPMState,
    mpm_info: MPMInfo,
):
    """Add the particles of an entity at rest, with the parameters of its material."""
    for i_p_ in range(pos.shape[0]):
        i_p = i_p_ + i_p_start
        mpm_info.particles.material_idx[i_p] = i_mat
        mpm_info.particles.default_Jp[i_p] = default_Jp
        mpm_info.particles.mass[i_p] = mpm_info.particle_volume[None] * rho
        mpm_info.particles.is_free[i_p] = True
        mpm_info.particles.muscle_group[i_p] = 0
        mpm_info.particles.muscle_direction[i_p] = qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float)

    for i_p_, i_b in qd.ndrange(
        pos.shape[0], mpm_state.particles.pos.shape[1], axes=qd.static(eoa(mpm_state.particles.is_active))
    ):
        i_p = i_p_ + i_p_start
        mpm_state.particles.is_active[i_p, i_b] = is_active
        mpm_state.particles.pos[i_p, i_b] = qd.Vector([pos[i_p_, 0], pos[i_p_, 1], pos[i_p_, 2]])
        mpm_state.particles.vel[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
        mpm_state.particles.F[i_p, i_b] = qd.Matrix.identity(gs.qd_float, 3)
        mpm_state.particles.C[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)
        mpm_state.particles.Jp[i_p, i_b] = default_Jp
        mpm_state.particles.actu[i_p, i_b] = 0.0


@qd.kernel(fastcache=True)
def kernel_reset_particles_deformation(
    particles_idx: qd.types.ndarray(), envs_idx: qd.types.ndarray(), mpm_state: MPMState, mpm_info: MPMInfo
):
    """Reset the deformation of some particles between two steps, as they are at rest."""
    for i_p_, i_b_ in qd.ndrange(particles_idx.shape[1], envs_idx.shape[0], axes=qd.static(eoa(mpm_state.particles.F))):
        i_p = particles_idx[i_b_, i_p_]
        i_b = envs_idx[i_b_]
        # See 'kernel_set_values' in base_solver.py
        if i_p >= 0:
            mpm_state.particles.F[i_p, i_b] = qd.Matrix.identity(gs.qd_float, 3)
            mpm_state.particles.C[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)
            mpm_state.particles.Jp[i_p, i_b] = mpm_info.particles.default_Jp[i_p]


# ------------------------------------------------------------------------------------
# -------------------------------- particle constraints ------------------------------
# ------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def kernel_clear_particle_constraints(particle_constraints: MPMParticleConstraints):
    for i_p, i_b in qd.ndrange(
        *particle_constraints.link_idx.shape, axes=qd.static(eoa(particle_constraints.is_constrained))
    ):
        particle_constraints.is_constrained[i_p, i_b] = False
        particle_constraints.link_idx[i_p, i_b] = -1


@qd.kernel(fastcache=True)
def kernel_set_particle_constraints(
    i_p_start: int,
    i_l: int,
    stiffness: float,
    particles_mask: qd.types.ndarray(),
    link_pos: qd.types.ndarray(),
    link_quat: qd.types.ndarray(),
    mpm_state: MPMState,
    particle_constraints: MPMParticleConstraints,
):
    """Attach the particles a mask selects to a link, pulled toward where they are now, in the frame of the link."""
    for i_p_, i_b in qd.ndrange(
        particles_mask.shape[1], particles_mask.shape[0], axes=qd.static(eoa(particle_constraints.is_constrained))
    ):
        if particles_mask[i_b, i_p_]:
            i_p = i_p_ + i_p_start
            pos = mpm_state.particles.pos[i_p, i_b]
            l_pos = qd.Vector([link_pos[i_b, 0], link_pos[i_b, 1], link_pos[i_b, 2]], dt=gs.qd_float)
            l_quat = qd.Vector(
                [link_quat[i_b, 0], link_quat[i_b, 1], link_quat[i_b, 2], link_quat[i_b, 3]], dt=gs.qd_float
            )
            particle_constraints.is_constrained[i_p, i_b] = True
            particle_constraints.target_pos[i_p, i_b] = pos
            particle_constraints.stiffness[i_p, i_b] = stiffness
            particle_constraints.link_idx[i_p, i_b] = i_l
            particle_constraints.link_local_pos[i_p, i_b] = gu.qd_inv_transform_by_trans_quat(pos, l_pos, l_quat)


@qd.kernel(fastcache=True)
def kernel_remove_particle_constraints(
    i_p_start: int, particles_mask: qd.types.ndarray(), particle_constraints: MPMParticleConstraints
):
    for i_p_, i_b in qd.ndrange(
        particles_mask.shape[1], particles_mask.shape[0], axes=qd.static(eoa(particle_constraints.is_constrained))
    ):
        if particles_mask[i_b, i_p_]:
            i_p = i_p_ + i_p_start
            particle_constraints.is_constrained[i_p, i_b] = False
            particle_constraints.link_idx[i_p, i_b] = -1


@qd.kernel(fastcache=True)
def kernel_apply_particle_constraints(
    mpm_state: MPMState,
    links_state: LinksState,
    particle_constraints: MPMParticleConstraints,
    mpm_info: MPMInfo,
):
    """Pull the constrained particles toward their target with a critically damped spring, in the next state."""
    for i_p, i_b in qd.ndrange(
        *mpm_state.particles.pos.shape, axes=qd.static(eoa(particle_constraints.is_constrained))
    ):
        if mpm_state.particles.is_active[i_p, i_b] and particle_constraints.is_constrained[i_p, i_b]:
            # The target of a particle attached to a link follows the link. It stays a local, since autodiff cannot
            # reverse an array read back after it is overwritten in the same kernel.
            target_pos, target_vel, stiffness, mass_real, damping = func_constrained_particle_target(
                i_p, i_b, particle_constraints, links_state, mpm_info
            )

            # The spring is integrated by backward Euler on the offset to the target, the offset moving with the
            # relative velocity it gives, which keeps it stable whatever its stiffness. The rigid solver has already
            # stepped and g2p has already advected the particle, so both offset and relative velocity are taken at the
            # end of the substep: m (v' - v) = -dt (k (x - x_t + dt (v' - v_t)) + c (v' - v_t)).
            dt = mpm_info.substep_dt[None]
            dt_damping_stiffness = dt * damping + dt**2 * stiffness

            vel_error = mpm_state.particles.vel_next[i_p, i_b] - target_vel
            pos_error = mpm_state.particles.pos_next[i_p, i_b] - target_pos
            dvel = -(dt_damping_stiffness * vel_error + dt * stiffness * pos_error) / (mass_real + dt_damping_stiffness)
            # An accumulation, which autodiff reverses, where an overwrite of the velocity it reads is not
            qd.atomic_add(mpm_state.particles.vel_next[i_p, i_b], dvel)


@qd.func
def func_signmax(a: float, eps: float):
    """Return a value of the sign of `a` and the magnitude of `a`, at least `eps`."""
    sign = qd.select(a >= 0, 1.0, -1.0)
    return sign * qd.max(qd.abs(a), eps)


@qd.func
def func_backward_svd(
    U_grad: qd.types.matrix(3, 3),
    S_grad: qd.types.matrix(3, 3),
    V_grad: qd.types.matrix(3, 3),
    U: qd.types.matrix(3, 3),
    S: qd.types.matrix(3, 3),
    V: qd.types.matrix(3, 3),
    eps: float,
):
    """Return the adjoint of a matrix from those of the factors U, S, V of its singular value decomposition."""
    V_transpose = V.transpose()
    U_transpose = U.transpose()
    S_term = U @ S_grad @ V_transpose

    S_sq = qd.Vector([S[0, 0], S[1, 1], S[2, 2]]) ** 2
    gaps_inv = qd.Matrix.zero(gs.qd_float, 3, 3)
    for i, j in qd.static(qd.ndrange(3, 3)):
        if qd.static(i != j):
            gaps_inv[i, j] = 1.0 / func_signmax(S_sq[j] - S_sq[i], eps)
    U_term = U @ ((gaps_inv * (U_transpose @ U_grad - U_grad.transpose() @ U)) @ S) @ V_transpose
    V_term = U @ (S @ ((gaps_inv * (V_transpose @ V_grad - V_grad.transpose() @ V)) @ V_transpose))
    return U_term + V_term + S_term


class MPMScopedRenderContext(ParticleScopedRenderContext, ScopedRenderContext[MPMSolver]):
    """The particles of the MPM solver as drawn (see 'ParticleScopedRenderContext'). In its debug representation, a
    muscle holding several muscle groups draws the particles of each group in a color of its own, as the visual options
    of the solver ask (see 'MPMVisOptions.muscle_groups')."""

    boundary_color = (1.0, 1.0, 0.0, 1.0)

    def build(self) -> None:
        super().build()
        solver = self.owner
        # The muscles by their rank among the entities of the solver, and the particles of each of their muscle groups
        # met so far, which stand for the particles of the muscle in its debug representation while it holds several
        self._muscles: list[tuple[int, MPMEntity]] = []
        if solver.options.vis.muscle_groups:
            self._muscles = [
                (i_e, entity) for i_e, entity in enumerate(solver.entities) if isinstance(entity.material, MPM.Muscle)
            ]
        self._muscle_groups_points: dict[tuple[int, int], Points] = {}
        self._muscle_groups_shown: tuple[Points, ...] = ()
        # The particles of a muscle follow the writes of its muscle groups too, a change of the model, so that the
        # shapes are refreshed as the groups change
        invalidated_by = {solver: (StateChange.GEOMETRY, StateChange.DYNAMICS, StateChange.MODEL)}
        shapes = list(self._shapes)
        for i_e, _entity in self._muscles:
            i_s = shapes.index(self._entities_points[i_e])
            shapes[i_s] = shapes[i_s].fork(invalidated_by=invalidated_by)
        self._shapes = tuple(shapes)

    def update_shapes(self, envs_idx: torch.Tensor | None, view: str) -> tuple[Shape, ...]:
        if envs_idx is not None and self._muscles:
            solver = self.owner
            # The muscle groups are shared by every environment and change at runtime (see 'set_particles_muscle_group')
            particles_group = solver.get_particles_muscle_group()
            particles_is_active = qd_to_torch(solver._particles_is_active, envs_idx, transpose=True)
            shapes = list(self._shapes)
            groups_points = []
            for i_e, entity in self._muscles:
                particles_slice = slice(entity.particle_start, entity.particle_start + entity.n_particles)
                entity_particles_group = particles_group[particles_slice]
                groups = tensor_to_array(torch.unique(entity_particles_group)).tolist()
                is_grouped = len(groups) > 1
                # The particles of the entity leave its debug representation to those of its groups, as a fork keeping
                # their identity
                i_s = shapes.index(self._entities_points[i_e])
                points = shapes[i_s]
                if points.roles.is_debug[0] == is_grouped:
                    roles = ShapeRoles.of(entity.idx, is_looks=points.roles.is_looks, is_debug=not is_grouped)
                    shapes[i_s] = points.fork(roles=roles)
                if not is_grouped:
                    continue
                for group in groups:
                    group_points = self._muscle_groups_points.get((entity.idx, group))
                    if group_points is None:
                        group_rgb = mu.hsv_to_rgb(
                            np.array([(group * LABELS_HUE_STEP) % 1.0]), saturation=0.8, value=0.95
                        )
                        group_points = points.fork(
                            uid=gs.UID(),
                            surface=gs.surfaces.Default(color=tuple(group_rgb[0].tolist())),
                            is_active=torch.zeros(
                                (solver.n_envs_, entity.n_particles), dtype=torch.bool, device=gs.device
                            ),
                            roles=ShapeRoles.of(entity.idx, is_looks=False, is_debug=True),
                            invalidated_by=points.invalidated_by,
                        )
                        self._muscle_groups_points[(entity.idx, group)] = group_points
                    group_points.is_active[envs_idx] = torch.logical_and(
                        particles_is_active[:, particles_slice], entity_particles_group == group
                    )
                    groups_points.append(group_points)
            self._shapes = tuple(shapes)
            self._muscle_groups_shown = tuple(groups_points)
        return (*super().update_shapes(envs_idx, view), *select_view_shapes(self._muscle_groups_shown, view))
