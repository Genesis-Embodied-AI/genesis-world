import math
import weakref
from collections.abc import Iterator
from enum import auto
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

import quadrants as qd

import genesis as gs
from genesis.engine.boundaries import CubeBoundary, func_impose_cube_boundary
from genesis.engine.entities import SPHEntity
from genesis.engine.entities.sph_entity import SPHEntityDescription
from genesis.engine.materials import SPH
from genesis.engine.state_change import ItemsMask, StateChange
from genesis.options.solvers import SPHOptions
from genesis.options.surfaces import Surface
from genesis.utils.data import (
    ENVS,
    WORKERS,
    Config,
    ConfigItem,
    Data,
    DataItem,
    DataKind,
    Size,
    eoa,
    field,
    is_opted_in,
    iter_data,
    opt_in,
)
from genesis.utils.geom import (
    PARTICLES,
    SpatialHashGrid,
    func_count_distinct_cells,
    func_hash_cell_to_slot,
    func_hash_pos_to_cell,
    func_hash_sort_particles,
    func_hash_wrap_cell,
    hash_grid_sizes,
)
from genesis.utils.misc import assign_indexed_tensor, get_gpu_core_count, indices_to_mask, qd_to_torch, qd_isfinite
from genesis.utils.simt import (
    BLOCK_LOG2_LANES,
    ExactSums,
    func_exact_sum_add,
    func_exact_sum_take,
    qd_block_sum,
)

from .base_solver import ERROR_CODE, SimulatorState
from .particle_solver import ParticlesInfo, ParticlesState, ParticleSolver

if TYPE_CHECKING:
    from genesis.engine.simulator import Simulator


class SPH_ERROR_CODE(ERROR_CODE):
    INVALID_PRESSURE_SOLVE = auto()


SPH_ENTITIES = Size("sph_entities")
GROUP_PARTICLES = Size("group_particles")

# The DFSPH reductions use exact sums for parallel execution and scalar sums for serial execution
DFSPH_SERIAL = "dfsph_serial"


class SPHParticles(ParticlesState):
    """State of the smoothed particle hydrodynamics (SPH) particles, one value per particle and environment.

    The divergence-free SPH (DFSPH) density solve carries the pressure `p` from one substep to the next.
    """

    p: qd.Tensor = field(float, kind=DataKind.WARM_START, invalidated_by=(StateChange.GEOMETRY,))
    is_active: qd.Tensor = field(bool, change=StateChange.GEOMETRY)


class SPHSortedParticles(ParticlesState, kind=DataKind.SCRATCH):
    """Particles in hash cell order for the current substep.

    The divergence and density solves share the diagonal factor `dfsph_factor`. Their source `dfsph_source` is the
    positive rate of change of the relative density for divergence and the predicted relative density at the end of
    the substep for density.
    """

    # The substep computes these at the positions it starts from, which it moves afterward
    acc: qd.Tensor = field((float, 3))
    rho: qd.Tensor = field(float)
    p: qd.Tensor = field(float)
    dfsph_factor: qd.Tensor = field(float)
    dfsph_source: qd.Tensor = field(float)
    is_active: qd.Tensor = field(bool)


class SPHParticlesInfo(ParticlesInfo):
    """
    Model parameters of the smoothed particle hydrodynamics (SPH) particles, one value per particle.

    `rho0` is the rest density, `mu` the viscosity and `surface_tension` the surface tension coefficient, in N/m.
    """

    rho0: qd.Tensor = field(float)
    # Density change per unit pressure, rho0 / bulk_modulus = 1 / c²
    inv_sound_speed_sq: qd.Tensor = field(float)
    mu: qd.Tensor = field(float)
    surface_tension: qd.Tensor = field(float)
    # Reciprocal of the distance from the first layer centre to the no-slip plane. Zero for free slip
    inv_wall_distance: qd.Tensor = field(float)
    entity_idx: qd.Tensor = field(int, shape=(GROUP_PARTICLES,))


class SPHEnvsSolve(Data, kind=DataKind.SCRATCH, shape=(SPH_ENTITIES, ENVS)):
    """
    DFSPH convergence and divergence line search per pressure group and environment.

    Each connected component of neighboring liquid entities takes an independent pressure step. Its smallest entity
    index identifies it in both solves. Each component has three exact sums for residual, compression work and squared
    correction. Serial execution uses scalar sums.
    """

    sums: ExactSums = field(opt_in=True)
    err_sum: qd.Tensor = field(float, labels=DFSPH_SERIAL)
    n_active_particles: qd.Tensor = field(int)
    is_solving: qd.Tensor = field(bool)
    compression_work: qd.Tensor = field(float, labels=DFSPH_SERIAL)
    correction_norm_sq: qd.Tensor = field(float, labels=DFSPH_SERIAL)
    divergence_step: qd.Tensor = field(float)
    parent_idx: qd.Tensor = field(int)
    group_idx: qd.Tensor = field(int)


class SPHSolveLoop(Data, kind=DataKind.SCRATCH, shape=()):
    """
    The passes of a solve of divergence-free smoothed particle hydrodynamics (DFSPH), which runs on the device as long
    as an environment iterates on (see kernel_solve_incompressibility).

    The flag is an ndarray on every backend, since graph.do_while takes the same ndarray on every call.
    """

    n_passes: qd.Tensor = field(int)
    has_correction: qd.Tensor = field(bool)
    is_looping: qd.Tensor = field(qd.i32, ndarray=True)


class SPHBoundaryParticles(Data, kind=DataKind.SCRATCH, shape=(PARTICLES, WORKERS)):
    """The moving boundaries around each SPH particle over the current substep, in the order of the particles."""

    # The kernel volume of the solids behind the boundaries around the particle, with its gradient and its first moment
    # applied to the gravity, in the units of the walls of the domain (see func_wall_volume and func_segment_volume)
    volume: qd.Tensor = field(float)
    volume_grad: qd.Tensor = field((float, 3))
    moment_gravity: qd.Tensor = field((float, 3))
    # The velocity of the boundaries dotted with the gradient of their kernel volume, summed over the segments around the
    # particle, which moves the density like the neighbors of the particle
    vel_flux: qd.Tensor = field(float)
    # The distance from the particle to the nearest surface of the moving boundaries, negative inside a geom
    surface_dist: qd.Tensor = field(float)
    # The particle pushes each segment around it by `impulse_coef * grad + impulse_gravity_coef * moment_gravity` over
    # the substep, with `grad` and `moment_gravity` the volume gradient and the first moment applied to the gravity of
    # the segment
    impulse_coef: qd.Tensor = field(float)
    impulse_gravity_coef: qd.Tensor = field(float)
    # The boundaries around the particle, those of lowest index in ascending order and -1 past the last one, the last
    # one merging all the others as -2 when there are more of them. The particle pushes the segments of each of the
    # boundaries it meets as an equality on top, by its coefficient times their volume gradient (see
    # kernel_sph_boundaries_impulse).
    boundaries_idx: qd.Tensor = field((int, 4))
    boundaries_impulse_coef: qd.Tensor = field((float, 4))
    # Uncompressed thickness and boundary pair of a sampled film, carried only while both contacts persist
    film_width: qd.Tensor = field(float, shape=(PARTICLES, ENVS), kind=DataKind.WARM_START, invalidated_by=(StateChange.GEOMETRY,))
    film_boundaries_idx: qd.Tensor = field((int, 2), shape=(PARTICLES, ENVS), kind=DataKind.WARM_START, invalidated_by=(StateChange.GEOMETRY,))
    # Compression of a liquid film or isolated drop in units of speed, with elastic energy m v^2 / 2
    drop_compression_speed: qd.Tensor = field(float, shape=(PARTICLES, ENVS), kind=DataKind.WARM_START, invalidated_by=(StateChange.GEOMETRY,))
    # Defer the split between normal compression and bulk flow until the liquid volume is known, after the neighbor
    # reduction.
    film_gradient: qd.Tensor = field(float)
    # A zero gap is a closed film. A negative gap means there is no candidate pair.
    film_gap: qd.Tensor = field(float)
    film_speed: qd.Tensor = field(float)
    divergence_impulse_coef: qd.Tensor = field(float)


class SPHState(Data, kind=DataKind.STATE):
    """
    Runtime state of the smoothed particle hydrodynamics (SPH) solver.

    The substep runs on the copy of the particles sorted by hash grid cell, `particles_reordered`, which the particles
    take back at its end.
    """

    particles: SPHParticles
    particles_reordered: SPHSortedParticles
    # The gradient of the color field of the liquid at each sorted particle, the walls counted as liquid and every
    # particle at its rest volume, which points into the liquid across its free surface
    particles_normal_reordered: qd.Tensor = field((float, 3), shape=(PARTICLES, WORKERS), kind=DataKind.SCRATCH)
    # The stiffness that the next Jacobi iteration of DFSPH applies, read by the neighbors of each sorted particle
    particles_kappa_reordered: qd.Tensor = field(float, shape=(PARTICLES, WORKERS), kind=DataKind.SCRATCH)
    envs_solve: SPHEnvsSolve
    solve_loop: SPHSolveLoop
    # The moving boundaries around each particle, which a coupler opts in
    boundary: SPHBoundaryParticles = field(opt_in=True)
    hash_grid: SpatialHashGrid
    # Sticky error flags per environment (see ErrnoMixin.register_errors)
    errno: qd.Tensor = field(int, shape=(ENVS,))
    # The wall extension maps particle pressures to walls by normalized kernel weights. Its transpose distributes the
    # normal velocity back to the same constraints.
    wall_grad: qd.Tensor = field((float, 3), shape=(PARTICLES, WORKERS), kind=DataKind.SCRATCH)
    inv_weight: qd.Tensor = field(float, shape=(PARTICLES, WORKERS), kind=DataKind.SCRATCH)
    wall_rate: qd.Tensor = field(float, shape=(PARTICLES, WORKERS), kind=DataKind.SCRATCH)
    # Accumulated divergence multiplier at each sorted particle for this substep
    divergence_kappa: qd.Tensor = field(float, shape=(PARTICLES, WORKERS), kind=DataKind.SCRATCH)
    # Substep geometry shared by all pressure iterations on the sorted particles
    wall_moment_gravity: qd.Tensor = field((float, 3), shape=(PARTICLES, WORKERS), kind=DataKind.SCRATCH)
    wall_head: qd.Tensor = field(float, shape=(PARTICLES, WORKERS), kind=DataKind.SCRATCH)
    # Bits 0..26 select cells of the 3 x 3 x 3 stencil with a neighbor. Bit 27 marks wall support and bit 28
    # a free surface. The sorted particles keep the same neighbors throughout both pressure solves.
    neighbor_mask: qd.Tensor = field(int, shape=(PARTICLES, WORKERS), kind=DataKind.SCRATCH)


class SPHInfo(Data, kind=DataKind.CONSTANT):
    """Model parameters of the smoothed particle hydrodynamics (SPH) solver."""

    particles: SPHParticlesInfo
    boundary: CubeBoundary
    gravity: qd.Tensor = field((float, 3), shape=(ENVS,), kind=DataKind.INFO)
    substep_dt: qd.Tensor = field(float, shape=())
    particle_size: qd.Tensor = field(float, shape=())
    # The volume a particle stands for
    particle_volume: qd.Tensor = field(float, shape=())
    # Diameter of a spherical drop occupying the volume of a single sample
    drop_diameter: qd.Tensor = field(float, shape=())
    # Liquid kernel volume of one layer on the square lattice
    sheet_volume: qd.Tensor = field(float, shape=())
    support_radius: qd.Tensor = field(float, shape=())
    # The normalization of the cubic kernel
    w_norm: qd.Tensor = field(float, shape=())
    # The distance below which the gradient of the cubic kernel is zero
    W_DIST_MIN: qd.Tensor = field(float, shape=())
    # The squared distance that regularizes the viscosity of a pair of particles
    viscosity_eps: qd.Tensor = field(float, shape=())
    # Inverse missing volume per unit area of a planar interface
    inv_cohesion_length: qd.Tensor = field(float, shape=())
    # The magnitude of the color gradient below which a particle takes no part in the surface tension
    surface_normal_min: qd.Tensor = field(float, shape=())
    # The average density error that ends the density solve of DFSPH, in kg/m^3
    density_err_tol: qd.Tensor = field(float, shape=())
    # The average density rate that ends the divergence solve of DFSPH, in kg/m^3/s
    divergence_err_tol: qd.Tensor = field(float, shape=())
    shear_scale: qd.Tensor = field(float, shape=())
    wall_radius: qd.Tensor = field(float, shape=())
    wall_w_norm: qd.Tensor = field(float, shape=())
    impulse_compliance: qd.Tensor = field(float, shape=())
    PRESSURE_MOMENTUM: qd.Tensor = field(float, shape=())
    JACOBI_RELAXATION: qd.Tensor = field(float, shape=())
    # The share of the pressure of the previous substep that warm-starts the density solve
    WARM_START_SCALE: qd.Tensor = field(float, shape=())
    # The sum of squared kernel gradients below which a particle takes no pressure
    FACTOR_EPS: qd.Tensor = field(float, shape=())
    # Minimum number of liquid neighbors for the divergence solve when the density is below rest density
    MIN_NEIGHBORS: qd.Tensor = field(int, shape=())


class SPHConfig(Config):
    """The parts of the smoothed particle hydrodynamics (SPH) solver that its kernels compile in."""

    # Whether the domain is thinner than twice the support radius along an axis, which puts the walls on both sides of
    # a particle within its support radius (see func_wall_volume)
    is_domain_thin: bool
    # Whether moving boundaries push on the particles (see SPHBoundaryParticles)
    has_boundary: bool
    # Sum DFSPH errors exactly whenever threads run in parallel. Rounding can change the stopping iteration
    use_exact_sums: bool
    # Log2 of the lanes sharing each particle. Zero selects one thread per particle
    log2_n_neighbor_lanes: int


class SPHSolver(ParticleSolver):
    entity_spec_cls: ClassVar[type[gs.entities.Spec]] = gs.entities.SPH

    # Its whole state lives in the arrays 'data' yields (see 'CheckpointMixin')
    is_checkpointable = True

    # ------------------------------------------------------------------------------------
    # --------------------------------- Initialization -----------------------------------
    # ------------------------------------------------------------------------------------

    def __init__(self, sim: "Simulator", options: SPHOptions) -> None:
        super().__init__(sim, options)

        self._support_radius = options._support_radius

        # A change in the reduction order can change the stopping iteration. A serial loop already has a fixed order.
        if gs.backend != gs.cpu or qd.cfg.cpu_max_num_threads > 1:
            opt_in(SPHState.envs_solve.sums, cond=lambda: self.is_active)

        # DFSPH parameters
        self._max_divergence_error = options.max_divergence_error
        self._max_density_error_percent = options.max_density_error_percent
        self._max_divergence_solver_iterations = options.max_divergence_solver_iterations
        self._max_density_solver_iterations = options.max_density_solver_iterations

        # The samplers place one particle per cube of the particle size, the spacing over which the kernel sums to one
        self._particle_volume = self._particle_size**3

        self._hash_grid_cell_size = options.hash_grid_cell_size
        self._hash_grid_res = options._hash_grid_res

        # Coefficient for computing stable timestep
        self._stable_dt_coef = 1.0

        self.sph_state: SPHState | None = None
        self.sph_info: SPHInfo | None = None
        self.sph_config: SPHConfig | None = None

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        use_exact_sums = is_opted_in(SPHState.envs_solve.sums)
        sizes = dict(envs=self.n_envs_, particles=self._n_particles)
        hash_grid_values = dict(cell_size=self._hash_grid_cell_size, grid_res=self._hash_grid_res)
        # A single environment keeps adjacent particles contiguous. More lanes hide the latency of the neighbor and
        # boundary walks even beyond one particle per core. Keep the existing reduction order for batches, where the
        # environment index runs fastest.
        cooperative_limit = get_gpu_core_count() * (4 if self.n_envs_ == 1 else 1)
        self.sph_config = SPHConfig(
            is_domain_thin=self.is_active
            and bool(np.any(self.boundary_upper - self.boundary_lower < 2 * self._support_radius)),
            has_boundary=self.is_active and is_opted_in(SPHState.boundary),
            use_exact_sums=use_exact_sums,
            # Share a cell across as many lanes as it holds particles at rest, up to one subgroup
            log2_n_neighbor_lanes=(
                max(
                    0,
                    min(
                        BLOCK_LOG2_LANES, math.floor(math.log2((self._hash_grid_cell_size / self._particle_size) ** 3))
                    ),
                )
                if 0 < self._n_particles * self.n_envs_ <= cooperative_limit
                else 0
            ),
        )
        self.sph_state = SPHState(
            sizes=dict(
                sizes,
                # Reuse pressure and contact scratch across consecutive groups of environments. A quarter million
                # particles keep the GPU busy while bounding scratch independently of the batch size. A single
                # environment always stays together, since its particles interact.
                workers=min(self.n_envs_, max(1, (1 << 18) // max(1, self._n_particles))),
                # The residual, compression work and squared velocity correction each have one slot
                sph_entities=len(self.entities),
                exact_sum_slots=3 * len(self.entities),
                exact_sum_bins=3,
                **hash_grid_sizes(math.prod(self._hash_grid_res)),
            ),
            values=dict(hash_grid=hash_grid_values),
            # The units of the bins of the exact sums and the loop of the solves span no environment
            env_first={None: False, (SPHState.envs_solve.sums.bins_unit, SPHState.solve_loop): None},
            unused=(
                {
                    DFSPH_SERIAL: use_exact_sums,
                }
                if self.is_active
                else True
            ),
        )
        wall_radius = 0.8572396575970038 * self._support_radius
        # The pressure quadrature uses the wall radius. Normalize its projection onto the first liquid layer so the
        # Navier shear retains the original liquid kernel's planar weight at half a spacing.
        q = 0.5 * self._particle_size / wall_radius
        wall_weight = (1.4 - 8.0 * q**2 + 24.0 * q**4 - 19.2 * q**5) / wall_radius
        self.register_errors(
            self.sph_state.errno,
            {
                SPH_ERROR_CODE.INVALID_PRESSURE_SOLVE: lambda: (
                    "Non-finite residual or velocity correction in the SPH pressure solve."
                )
            },
        )
        if self.is_active:
            # TODO: Support per-particle density
            # The rest density the incompressibility solves target, that of the first particle as the particles store it
            density0 = float(gs.np_float(self._entities[0].material.rho))
            density_err_tol = self._max_density_error_percent * 0.01 * density0
            divergence_err_tol = 1.0 / self.substep_dt * self._max_divergence_error * 0.01 * density0
            if use_exact_sums:
                # Resolve the residual to 20 bits below tolerance. Work and squared corrections scale quadratically
                # with velocity, so retain another 32 bits below that unit for the divergence line search.
                exp = math.floor(math.log2(min(density_err_tol, divergence_err_tol))) - 20
                self.sph_state.envs_solve.sums.bins_unit.from_numpy(
                    2.0 ** (exp + 32 * np.arange(-1, 2, dtype=gs.np_float))
                )
        info_values = {}
        # Regularize wall impulses at the grid scale. Use the same compliance for the density solve only when the
        # material leaves the bulk modulus unspecified.
        impulse_compliance = (self.substep_dt / (5.0 * self._particle_size)) ** 2
        viscosity_eps = 0.01 * self._support_radius**2
        if self.is_active:
            info_values = dict(
                boundary=dict(lower=self.boundary_lower, upper=self.boundary_upper, restitution=0.0),
                substep_dt=self.substep_dt,
                particle_size=self._particle_size,
                particle_volume=self._particle_volume,
                drop_diameter=(6.0 * self._particle_volume / math.pi) ** (1.0 / 3.0),
                sheet_volume=(2.0 + 8.0 * (1.0 - math.sqrt(0.5)) ** 3) / math.pi,
                # A square lattice of one layer contributes 0.700603283 at its centre. At half a spacing to each wall,
                # each cubic half-space must supply half the remaining volume.
                shear_scale=0.4875 / (self._particle_size * wall_weight),
                wall_radius=wall_radius,
                wall_w_norm=8.0 / np.pi / wall_radius**3,
                support_radius=self._support_radius,
                w_norm=8.0 / np.pi / self._support_radius**3,
                W_DIST_MIN=1e-5,
                viscosity_eps=viscosity_eps,
                # The color gradient of the particles deeper than the first two layers below the free surface is noise,
                # whose direction would corrupt the curvature (see func_task_compute_non_pressure_forces) Integrating
                # the missing half-space of the cubic kernel over depth gives pi times its third moment, 31 R / 280.
                inv_cohesion_length=280.0 / (31.0 * self._support_radius),
                surface_normal_min=0.2 / self._support_radius,
                density_err_tol=density_err_tol,
                divergence_err_tol=divergence_err_tol,
                impulse_compliance=impulse_compliance,
                PRESSURE_MOMENTUM=0.5,
                JACOBI_RELAXATION=0.5,
                # A larger share saves density iterations, but leaves undamped a breathing mode of the pressure that the
                # average density error barely sees, which the loss of the other half damps.
                WARM_START_SCALE=0.9,
                FACTOR_EPS=1e-6,
                MIN_NEIGHBORS=20,
            )
        self.sph_info = SPHInfo(
            sizes=dict(sizes, group_particles=self._n_particles if len(self.entities) > 1 else 0),
            values=info_values,
            unused=not self.is_active,
        )
        if len(self.entities) > 1:
            entity_idx = np.repeat(
                np.arange(len(self.entities), dtype=gs.np_int), [e.n_particles for e in self.entities]
            )
            self.sph_info.particles.entity_idx.from_numpy(entity_idx)
        self._particles_pos = self.sph_state.particles.pos
        self._particles_vel = self.sph_state.particles.vel
        self._particles_is_active = self.sph_state.particles.is_active
        self._particles_mass = self.sph_info.particles.mass

        if self.is_active:
            for entity in self.entities:
                entity._add_to_solver()

            # Compute stable timestep for the given particle properties (mu) and support radius and print warning
            # if the current timestep is larger than the stable timestep. This formula is derived from
            # 'func_task_compute_non_pressure_forces', which computes the acceleration due to non-pressure forces. The
            # timestep is compared through its product with the viscosity, which is zero for an inviscid liquid.
            mu_max = max([entity.material.mu for entity in self._entities])
            if self.substep_dt * mu_max > self._stable_dt_coef * viscosity_eps:
                stable_dt = self._stable_dt_coef * viscosity_eps / mu_max
                gs.logger.warning(
                    f"""Current timestep ({self.substep_dt:.4g}) is larger than the stable timestep ({stable_dt:.4g}) for SPH
solver. Please consider reducing the timestep, liquid viscosity (mu), or increasing the particle size."""
                )

        self._build_gravity(self.sph_info.gravity)

        self._is_built = True
        self.changelog.register_arrays(self.data)

        if self.is_active:
            sph_state = self.sph_state
            solver = weakref.proxy(self)

            def reset_pressure_and_film(masks: tuple[ItemsMask, ...] | None) -> None:
                # The pressure belongs to a particle's previous neighborhood. An edit leaves disconnected pools alone
                if gs.use_zerocopy:
                    pressure = qd_to_torch(sph_state.particles.p, transpose=True, copy=False)
                for envs_idx, items in masks or ((None, None),):
                    particles_idx = None
                    if items:
                        ((_, particles_idx),) = items
                    if gs.use_zerocopy:
                        mask = indices_to_mask(envs_idx, particles_idx, pair_rows=True)
                        assign_indexed_tensor(pressure, mask, value=0.0)
                        film = sph_state.boundary
                        if solver.sph_config.has_boundary:
                            for array, value in (
                                (film.film_width, 0.0),
                                (film.drop_compression_speed, 0.0),
                                (film.film_boundaries_idx, -1),
                            ):
                                view = qd_to_torch(array, transpose=True, copy=False)
                                assign_indexed_tensor(view, mask, value)
                    elif particles_idx is None:
                        envs_mask = torch.zeros(solver.n_envs_, dtype=torch.bool, device=gs.device)
                        assign_indexed_tensor(envs_mask, indices_to_mask(envs_idx), value=True)
                        kernel_reset_pressure_and_film(envs_mask, sph_state, solver.sph_config)
                    else:
                        _, particles_idx, envs_idx = solver._sanitize_io_variables(
                            None,
                            particles_idx,
                            solver.n_particles,
                            "particles_idx",
                            envs_idx if solver.n_envs else None,
                            batched_idx=True,
                            skip_allocation=True,
                        )
                        kernel_clear_particles_pressure(particles_idx, envs_idx, sph_state, solver.sph_config)
                if gs.use_zerocopy and gs.backend == gs.metal:
                    torch.mps.synchronize()

            self.changelog.register_refresh(reset_pressure_and_film, track_item_indices=True)

    # ------------------------------------------------------------------------------------
    # -------------------------------------- misc ----------------------------------------
    # ------------------------------------------------------------------------------------

    def add_entity(
        self,
        idx: int,
        surface: Surface | None,
        spec: "gs.entities.SPH | None",
        desc: SPHEntityDescription | None = None,
    ) -> SPHEntity:
        """Create an entity from its description, resolved from the entity spec and its surface when none is given."""
        if desc is None:
            desc = SPHEntityDescription.resolve(
                spec, surface, self._particle_size, self.boundary_lower, self.boundary_upper
            )
        entity = SPHEntity(
            scene=self._sim.scene,
            solver=self,
            desc=desc,
            particle_size=self._particle_size,
            idx=idx,
            particle_start=self.n_particles,
        )
        self._entities.append(entity)
        self._n_particles += entity.n_particles
        return entity

    def add_particles(self, is_active: bool, particle_start: int, material: SPH.Base, pos: np.ndarray) -> None:
        """Add the particles of an entity at rest, with the parameters of its material."""
        inv_sound_speed_sq = 0.0 if material.bulk_modulus is None else material.rho / material.bulk_modulus
        kernel_add_particles(
            particle_start,
            is_active,
            material.rho,
            inv_sound_speed_sq,
            material.mu,
            material.surface_tension,
            0.0 if material.slip_length is None else 1.0 / (0.5 * self._particle_size + material.slip_length),
            pos,
            self.sph_state,
            self.sph_info,
            self.sph_config,
        )

    # ------------------------------------------------------------------------------------
    # ------------------------------------- DFSPH ----------------------------------------
    # ------------------------------------------------------------------------------------

    def _solve_incompressibility(self, i_b_start: int, n_envs: int, solve_density: bool) -> None:
        n_iters_max = self._max_density_solver_iterations if solve_density else self._max_divergence_solver_iterations

        kernel_solve_incompressibility(
            i_b_start,
            n_envs,
            n_iters_max,
            self.sph_state.solve_loop.is_looping,
            self.sph_state,
            self.sph_info,
            self.sph_config,
            solve_density,
        )

    # ------------------------------------------------------------------------------------
    # ------------------------------------ stepping --------------------------------------
    # ------------------------------------------------------------------------------------

    def substep_pre_coupling(self):
        # With coupled boundaries the coupler already advanced the liquid when it computed the reaction
        if self.is_active and not self.sph_config.has_boundary:
            kernel_reorder_particles(self.sph_state)
            n_workers = self.sph_state.wall_grad.shape[1]
            for i_b_start in range(0, self.n_envs_, n_workers):
                self.advance_velocity(i_b_start, min(n_workers, self.n_envs_ - i_b_start))

    def advance_velocity(self, i_b_start: int, n_envs: int) -> None:
        """Advance the sorted liquid with the boundary geometry and velocities at the start of the substep."""
        kernel_compute_rho_and_dfsph_factor(i_b_start, n_envs, self.sph_state, self.sph_info, self.sph_config)
        self._solve_incompressibility(i_b_start, n_envs, solve_density=False)
        kernel_compute_non_pressure_forces(
            i_b_start, n_envs, self._sim.sim_state, self.sph_state, self.sph_info, self.sph_config, self._force_fields
        )
        kernel_predict_velocity(i_b_start, n_envs, self.sph_state, self.sph_info)
        self._solve_incompressibility(i_b_start, n_envs, solve_density=True)

    def substep_post_coupling(self):
        if self.is_active:
            kernel_advect_position(self.sph_state, self.sph_info)
            kernel_copy_from_reordered(self.sph_state)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from iter_data(self, "sph_info")
        yield from iter_data(self, "sph_state")
        yield from iter_data(self, "sph_config")

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def particle_volume(self) -> float:
        return self._particle_volume

    @property
    def support_radius(self) -> float:
        return self._support_radius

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
def func_cubic_kernel(dist: float, support_radius: float, w_norm: float):
    """
    Return the cubic spline smoothing kernel at a distance.

    `support_radius` is the support radius of the kernel (h in the SPH literature), and `w_norm` its normalization.
    """
    value = gs.qd_float(0.0)
    dist_rel = dist / support_radius
    if dist_rel <= 1.0:
        if dist_rel <= 0.5:
            q_sq = dist_rel**2
            q_cube = q_sq * dist_rel
            value = w_norm * (6.0 * q_cube - 6.0 * q_sq + 1.0)
        else:
            value = 2 * w_norm * (1.0 - dist_rel) ** 3
    return value


@qd.func
def func_cubic_kernel_derivative(offset: qd.types.vector(3), support_radius: float, w_norm: float, dist_min: float):
    """Return the gradient of the cubic spline smoothing kernel at a vector (see func_cubic_kernel)."""
    value = qd.Vector.zero(gs.qd_float, 3)
    dist = offset.norm()
    dist_rel = dist / support_radius
    if dist > dist_min and dist_rel <= 1.0:
        dist_rel_grad = offset / (dist * support_radius)
        if dist_rel <= 0.5:
            value = 6.0 * w_norm * dist_rel * (3.0 * dist_rel - 2.0) * dist_rel_grad
        else:
            value = -6.0 * w_norm * (1.0 - dist_rel) ** 2 * dist_rel_grad
    return value


@qd.func
def func_cubic_kernel_radial_integral(dist: float, support_radius: float, w_norm: float):
    """Return the integral of the cubic spline smoothing kernel times r^2 from 0 to a distance."""
    dist_rel = qd.min(dist / support_radius, 1.0)
    u_sq = dist_rel**2
    u_cube = u_sq * dist_rel
    value = gs.qd_float(0.0)
    if dist_rel <= 0.5:
        value = w_norm * (u_cube**2 - 1.2 * u_cube * u_sq + u_cube / 3.0)
    else:
        value = w_norm * (0.5**6 - 1.2 * 0.5**5 + 0.5**3 / 3.0) + 2.0 * w_norm * (
            (u_cube / 3.0 - 0.75 * u_sq**2 + 0.6 * u_cube * u_sq - u_cube**2 / 6.0)
            - (0.5**3 / 3.0 - 0.75 * 0.5**4 + 0.6 * 0.5**5 - 0.5**6 / 6.0)
        )
    return value * support_radius**3


@qd.func
def func_segment_volume(
    pos: qd.types.vector(3),
    gravity: qd.types.vector(3),
    corners: qd.types.matrix(3, 3),
    normal: qd.types.vector(3),
    area: float,
    extent: float,
    quad_bary: qd.template(),
    quad_weight: qd.template(),
    support_radius: float,
    w_norm: float,
):
    """
    Return the kernel volume of the solid behind a surface segment around a point, with its gradient and its first
    moment applied to the gravity.

    These are the integrals over the solid of the kernel, of its gradient and of its gradient times the offset to the
    point, taken to the segment by the divergence theorem and integrated over it by quadrature. The first moment is
    returned multiplied by the gravity, the only vector it is ever applied to.

    Parameters
    ----------
    pos : qd.types.vector(3)
        The point, in the frame of the segment.
    gravity : qd.types.vector(3)
        The gravity of the liquid, in the frame of the segment.
    corners : qd.types.matrix(3, 3)
        The corners of the segment, one per row.
    normal : qd.types.vector(3)
        The unit normal of the segment, out of the solid.
    area : float
        The area of the segment.
    extent : float
        The largest distance from the centroid of the segment to its corners.
    quad_bary : qd.template()
        The barycentric coordinates of the quadrature points.
    quad_weight : qd.template()
        The weights of the quadrature points.
    support_radius : float
        The support radius of the kernel.
    w_norm : float
        The normalization of the kernel.
    """
    volume = gs.qd_float(0.0)
    volume_grad = qd.Vector.zero(gs.qd_float, 3)
    moment_gravity = qd.Vector.zero(gs.qd_float, 3)
    corner_1 = corners[0, :]
    corner_2 = corners[1, :]
    corner_3 = corners[2, :]
    centroid = (corner_1 + corner_2 + corner_3) / 3.0
    if (centroid - pos).norm() < support_radius + extent:
        # The far field of the radial antiderivative is the solid angle of the segment, singular on the surface, which
        # is taken in closed form (Van Oosterom and Strackee) and the smooth remainder by quadrature
        for i_quad in range(quad_weight.shape[0]):
            offset = corners.transpose() @ quad_bary[i_quad] - pos
            dist = qd.max(offset.norm(), 1e-9)
            weight = quad_weight[i_quad] * area
            volume = volume + weight * func_cubic_kernel_radial_integral(
                dist, support_radius, w_norm
            ) / dist**3 * offset.dot(normal)
            grad = -weight * func_cubic_kernel(dist, support_radius, w_norm) * normal
            volume_grad = volume_grad + grad
            moment_gravity = moment_gravity + offset.dot(gravity) * grad
        offset_1, offset_2, offset_3 = corner_1 - pos, corner_2 - pos, corner_3 - pos
        dist_1, dist_2, dist_3 = offset_1.norm(), offset_2.norm(), offset_3.norm()
        solid_angle = 2.0 * qd.atan2(
            offset_1.dot(offset_2.cross(offset_3)),
            dist_1 * dist_2 * dist_3
            + offset_1.dot(offset_2) * dist_3
            + offset_1.dot(offset_3) * dist_2
            + offset_2.dot(offset_3) * dist_1,
        )
        volume = volume - solid_angle / (4.0 * qd.math.pi)
    moment_gravity = moment_gravity + volume * gravity
    return volume, volume_grad, moment_gravity


@qd.func
def func_segment_dist(pos: qd.types.vector(3), corners: qd.types.matrix(3, 3), eps: float):
    """Return the distance from a point to a triangle."""
    corner_1 = corners[0, :]
    corner_2 = corners[1, :]
    corner_3 = corners[2, :]
    area_normal = (corner_2 - corner_1).cross(corner_3 - corner_1)
    area_normal_norm = area_normal.norm()
    normal = area_normal / qd.max(area_normal_norm, eps)
    signed_dist = (pos - corner_1).dot(normal)
    pos_proj = pos - signed_dist * normal
    # The projection lies inside the triangle where it is on the inner side of its three edges, a degenerate triangle
    # having no inside
    is_inside = (
        area_normal_norm > eps
        and (corner_2 - corner_1).cross(pos_proj - corner_1).dot(normal) >= 0.0
        and (corner_3 - corner_2).cross(pos_proj - corner_2).dot(normal) >= 0.0
        and (corner_1 - corner_3).cross(pos_proj - corner_3).dot(normal) >= 0.0
    )
    dist = qd.abs(signed_dist)
    if not is_inside:
        dist_sq = gs.qd_float(qd.math.inf)
        for i_edge in qd.static(range(3)):
            offset = pos - corners[i_edge, :]
            edge = corners[(i_edge + 1) % 3, :] - corners[i_edge, :]
            t = qd.math.clamp(offset.dot(edge) / qd.max(edge.norm_sqr(), 1e-30), 0.0, 1.0)
            dist_sq = qd.min(dist_sq, (offset - t * edge).norm_sqr())
        dist = qd.sqrt(dist_sq)
    return dist


@qd.func
def func_wall_volume(
    i_lane: int,
    pos: qd.types.vector(3),
    gravity: qd.types.vector(3),
    sph_info: SPHInfo,
    sph_config: qd.template(),
    log2_n_lanes: qd.template(),
    is_needed: bool,
):
    """
    Return the kernel-weighted volume of the walls of the domain around a point, with its gradient and its first moment
    applied to the gravity.

    The walls stand for liquid particles at rest beyond the domain, on the lattice of the samplers continued from each
    wall. The first moment, of the gradient over the offsets to these ghost particles, turns the hydrostatic pressure
    over them into a force. The 2**`log2_n_lanes` lanes of a subgroup tile share the nodes of the lattice, lane `i_lane`
    taking every n-th node, and every lane gets the sum. Every lane of the tile calls it, the volume being zero where
    `is_needed` is false.
    """
    # Without the ghost particles, the particles within the support radius of a wall lack neighbors, and the liquid
    # compresses until they make up for them. The support radius spans two particle sizes, so four nodes per axis on the
    # lattice of the nearest wall cover it. In a thin domain, the nodes within the support radius along an axis are
    # those beyond the lower wall on its own lattice, those inside the domain on the lattice of the nearest wall, and
    # those beyond the upper wall on its own lattice, in this order, five at most since the lattice of the far wall is
    # offset from that of the nearest one. A thin domain alone pays for these nodes, which slow down every step.
    N_NODES_AXIS = qd.static(5 if sph_config.is_domain_thin else 4)
    N_LANES = qd.static(2**log2_n_lanes)
    support_radius, w_norm = sph_info.support_radius[None], sph_info.w_norm[None]
    particle_size, particle_volume = sph_info.particle_size[None], sph_info.particle_volume[None]
    volume = gs.qd_float(0.0)
    volume_grad = qd.Vector.zero(gs.qd_float, 3)
    moment_gravity = qd.Vector.zero(gs.qd_float, 3)
    dist_lower = pos - sph_info.boundary.lower[None]
    dist_upper = sph_info.boundary.upper[None] - pos
    if is_needed and qd.min(dist_lower.min(), dist_upper.min()) < support_radius:
        dist_near = qd.min(dist_lower, dist_upper)
        near_dir = qd.select(dist_lower <= dist_upper, 1.0, -1.0)
        node_start = qd.floor(dist_near / particle_size - 0.5 * (N_NODES_AXIS - 1), gs.qd_int)
        n_lower = qd.Vector.zero(gs.qd_int, 3)
        n_inner = qd.Vector.zero(gs.qd_int, 3)
        n_upper = qd.Vector.zero(gs.qd_int, 3)
        if qd.static(sph_config.is_domain_thin):
            n_lower = qd.max(qd.ceil((support_radius - dist_lower) / particle_size - 0.5, gs.qd_int), 0)
            n_upper = qd.max(qd.ceil((support_radius - dist_upper) / particle_size - 0.5, gs.qd_int), 0)
            node_start = qd.max(qd.floor((dist_near - support_radius) / particle_size - 0.5, gs.qd_int) + 1, 0)
            node_end = qd.min(
                qd.ceil((dist_near + support_radius) / particle_size - 0.5, gs.qd_int),
                qd.floor((dist_lower + dist_upper) / particle_size - 0.5, gs.qd_int) + 1,
            )
            n_inner = qd.max(node_end - node_start, 0)
        for i_chunk_ in range((N_NODES_AXIS**3 + N_LANES - 1) // N_LANES):
            i_node = i_chunk_ * N_LANES + i_lane
            node = qd.Vector(
                [i_node // N_NODES_AXIS**2, i_node // N_NODES_AXIS % N_NODES_AXIS, i_node % N_NODES_AXIS], dt=gs.qd_int
            )
            # The offset to the node along each axis, and whether the node lies beyond a wall
            offset = near_dir * ((node_start + node + 0.5) * particle_size - dist_near)
            is_ghost = (node_start + node < 0).any()
            if qd.static(sph_config.is_domain_thin):
                is_lower = node < n_lower
                is_upper = node >= n_lower + n_inner
                offset = qd.select(
                    is_lower,
                    -dist_lower - (node + 0.5) * particle_size,
                    qd.select(
                        is_upper,
                        dist_upper + (node - n_lower - n_inner + 0.5) * particle_size,
                        near_dir * ((node_start + node - n_lower + 0.5) * particle_size - dist_near),
                    ),
                )
                is_ghost = (node < n_lower + n_inner + n_upper).all() and (is_lower | is_upper).any()
            if is_ghost and i_node < N_NODES_AXIS**3:
                grad = -particle_volume * func_cubic_kernel_derivative(
                    offset, support_radius, w_norm, sph_info.W_DIST_MIN[None]
                )
                volume = volume + particle_volume * func_cubic_kernel(offset.norm(), support_radius, w_norm)
                volume_grad = volume_grad + grad
                moment_gravity = moment_gravity + offset.dot(gravity) * grad
    if qd.static(N_LANES > 1):
        volume = qd_block_sum(volume, log2_n_lanes)
        for i in qd.static(range(3)):
            volume_grad[i] = qd_block_sum(volume_grad[i], log2_n_lanes)
            moment_gravity[i] = qd_block_sum(moment_gravity[i], log2_n_lanes)
    return volume, volume_grad, moment_gravity


@qd.func
def func_boundary_volume(
    i_p_: int,
    i_b: int,
    i_w: int,
    i_lane: int,
    sph_state: SPHState,
    sph_info: SPHInfo,
    sph_config: qd.template(),
    log2_n_lanes: qd.template(),
    is_needed: bool,
):
    """
    Return the kernel-weighted volume of the walls and the moving boundaries around a sorted particle, with its gradient
    and its first moment applied to the gravity (see func_wall_volume and SPHBoundaryParticles).
    """
    pos = sph_state.particles_reordered.pos[i_p_, i_b]
    gravity = sph_info.gravity[i_b]
    volume, volume_grad, moment_gravity = func_wall_volume(
        i_lane, pos, gravity, sph_info, sph_config, log2_n_lanes=log2_n_lanes, is_needed=is_needed
    )
    if qd.static(sph_config.has_boundary):
        i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
        volume = volume + sph_state.boundary.volume[i_p, i_w]
        volume_grad = volume_grad + sph_state.boundary.volume_grad[i_p, i_w]
        moment_gravity = moment_gravity + sph_state.boundary.moment_gravity[i_p, i_w]
    return volume, volume_grad, moment_gravity


@qd.func
def func_join_pressure_groups(i_hi: int, i_lo: int, i_b: int, sph_state: SPHState):
    """Join two entities during the parallel neighbor walk, always linking toward the smaller index."""
    upper = i_hi
    lower = i_lo
    for _ in range(i_hi):
        if upper > lower:
            previous = qd.atomic_min(sph_state.envs_solve.parent_idx[upper, i_b], lower)
            # If another edge already linked this entity, preserve both links by joining the previous parent to the new
            # one. The larger endpoint strictly decreases on every retry.
            if previous == upper:
                upper = lower
            else:
                upper = qd.max(previous, lower)
                lower = qd.min(previous, lower)


@qd.func
def func_pressure_group_idx(i_p_: int, i_b: int, sph_state: SPHState, sph_info: SPHInfo):
    i_g = 0
    if sph_state.envs_solve.group_idx.shape[0] > 1 and sph_state.particles_reordered.is_active[i_p_, i_b]:
        i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
        i_e = sph_info.particles.entity_idx[i_p]
        i_g = sph_state.envs_solve.group_idx[i_e, i_b]
    return i_g


@qd.func
def func_for_all_neighbors(
    i_p_: int,
    i_b: int,
    i_w: int,
    i_lane: int,
    ret: qd.template(),
    sph_state: SPHState,
    sph_info: SPHInfo,
    func_task: qd.template(),
    n_lanes: qd.template(),
    find_contacts: qd.template() = False,
):
    """
    Run a task on every sorted particle within the support radius of a sorted particle, the particle itself excluded.

    `func_task` takes the indices of both particles, the environment, scratch index, `ret`, state and info, and
    accumulates its result in `ret`. With `n_lanes` above one, the lanes of a subgroup tile take the particle together,
    lane `i_lane` taking every `n_lanes`-th neighbor of each cell, and their shares of `ret` sum up after.
    """
    i_e = 0
    if qd.static(find_contacts):
        if sph_state.envs_solve.parent_idx.shape[0] > 1:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            i_e = sph_info.particles.entity_idx[i_p]
    pos_i = sph_state.particles_reordered.pos[i_p_, i_b]
    cell_i = func_hash_pos_to_cell(pos_i, sph_state.hash_grid)
    base = func_hash_wrap_cell(cell_i - 1, sph_state.hash_grid)
    mask = 0
    n_cells = func_count_distinct_cells(3, sph_state.hash_grid)
    cell_size = sph_state.hash_grid.cell_size[None]
    dist_lower = pos_i - cell_i * cell_size
    dist_upper = cell_size - dist_lower
    support_radius = sph_info.support_radius[None]
    n_slots = n_cells[0] * n_cells[1] * n_cells[2]
    if qd.static(not find_contacts):
        mask = sph_state.neighbor_mask[i_p_, i_w] & ((1 << 27) - 1)
        n_slots = qd.cast(qd.math.popcnt(mask), gs.qd_int)
    for i_slot in range(n_slots):
        offset = qd.Vector.zero(gs.qd_int, 3)
        visit = True
        if qd.static(find_contacts):
            offset = qd.Vector(
                [i_slot // (n_cells[1] * n_cells[2]), i_slot // n_cells[2] % n_cells[1], i_slot % n_cells[2]]
            )
            # A short wrapped axis visits each slot once and cannot cull it by the distance to one image
            dist_cell = qd.select(
                n_cells < 3, 0.0, qd.select(offset == 0, dist_lower, qd.select(offset == 2, dist_upper, 0.0))
            )
            visit = dist_cell.norm_sqr() < support_radius**2
        else:
            bit = qd.cast(qd.math.ffs(mask), gs.qd_int) - 1
            mask = mask & (mask - 1)
            offset = qd.Vector([bit // 9, bit // 3 % 3, bit % 3])
        if visit:
            i_s = func_hash_cell_to_slot(base + offset, sph_state.hash_grid)
            j_p_start = sph_state.hash_grid.slots_particle_start[i_s, i_b]
            n_particles_slot = sph_state.hash_grid.slots_n_particles[i_s, i_b]
            for i_chunk_ in range((n_particles_slot + n_lanes - 1) // n_lanes):
                j_p_ = j_p_start + i_chunk_ * n_lanes + i_lane
                if j_p_ < j_p_start + n_particles_slot:
                    offset_ij = pos_i - sph_state.particles_reordered.pos[j_p_, i_b]
                    if i_p_ != j_p_ and offset_ij.norm() < support_radius:
                        if qd.static(find_contacts):
                            ret.cells = ret.cells | (1 << (offset[0] * 9 + offset[1] * 3 + offset[2]))
                            # Each pair is visited in both directions. Only the higher endpoint joins the groups.
                            if i_e > 0:
                                j_p = sph_state.hash_grid.particles_idx[j_p_, i_b]
                                j_e = sph_info.particles.entity_idx[j_p]
                                if i_e > j_e:
                                    func_join_pressure_groups(i_e, j_e, i_b, sph_state)
                        func_task(i_p_, j_p_, i_b, i_w, ret, sph_state, sph_info)


@qd.kernel(fastcache=True)
def kernel_reorder_particles(sph_state: SPHState):
    func_reorder_particles(sph_state)


@qd.func
def func_reorder_particles(sph_state: SPHState):
    """Sort the particles by the cell of the hash grid they lie in, into the copies the substep runs on."""
    func_hash_sort_particles(sph_state.particles.pos, sph_state.particles.is_active, sph_state.hash_grid)

    # The active particles take the first sorted indices (see func_hash_sort_particles)
    for i_p_, i_b in qd.ndrange(
        *sph_state.particles.pos.shape, axes=qd.static(eoa(sph_state.particles_reordered.is_active))
    ):
        is_active = i_p_ < sph_state.hash_grid.n_particles[i_b]
        sph_state.particles_reordered.is_active[i_p_, i_b] = is_active
        if is_active:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            sph_state.particles_reordered.pos[i_p_, i_b] = sph_state.particles.pos[i_p, i_b]
            sph_state.particles_reordered.vel[i_p_, i_b] = sph_state.particles.vel[i_p, i_b]
            sph_state.particles_reordered.p[i_p_, i_b] = sph_state.particles.p[i_p, i_b]


@qd.kernel(fastcache=True)
def kernel_copy_from_reordered(sph_state: SPHState):
    """Give the active particles back the state of their sorted copy."""
    for i_p_, i_b in qd.ndrange(
        *sph_state.particles.pos.shape, axes=qd.static(eoa(sph_state.particles_reordered.is_active))
    ):
        if sph_state.particles_reordered.is_active[i_p_, i_b]:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            sph_state.particles.pos[i_p, i_b] = sph_state.particles_reordered.pos[i_p_, i_b]
            sph_state.particles.vel[i_p, i_b] = sph_state.particles_reordered.vel[i_p_, i_b]
            sph_state.particles.p[i_p, i_b] = sph_state.particles_reordered.p[i_p_, i_b]


@qd.func
def func_task_compute_non_pressure_forces(
    i_p_: int, j_p_: int, i_b: int, i_w: int, ret: qd.template(), sph_state: SPHState, sph_info: SPHInfo
):
    offset_ij = sph_state.particles_reordered.pos[i_p_, i_b] - sph_state.particles_reordered.pos[j_p_, i_b]
    dist_ij = offset_ij.norm()
    j_p = sph_state.hash_grid.particles_idx[j_p_, i_b]
    mass_j = sph_info.particles.mass[j_p]

    # Surface tension as a continuum surface force: the curvature of the free surface is minus the divergence of its
    # unit normal, summed over the neighbors at the free surface (see surface_normal_min in SPHInfo)
    normal_i = sph_state.particles_normal_reordered[i_p_, i_w]
    normal_j = sph_state.particles_normal_reordered[j_p_, i_w]
    normal_min = sph_info.surface_normal_min[None]
    if normal_i.norm() > normal_min and normal_j.norm() > normal_min:
        vol_j = mass_j / sph_state.particles_reordered.rho[j_p_, i_b]
        w_grad_ij = func_cubic_kernel_derivative(
            offset_ij, sph_info.support_radius[None], sph_info.w_norm[None], sph_info.W_DIST_MIN[None]
        )
        # Weight the neighboring interface area by its projection onto the local tangent plane. An opposite face of a
        # thin sheet does not sample the curvature of this face.
        unit_i, unit_j = normal_i.normalized(), normal_j.normalized()
        projected_area = qd.max(unit_i.dot(unit_j), 0.0)
        curvature_ij = -vol_j * projected_area * (unit_j - unit_i).dot(w_grad_ij)
        ret.acc = (
            ret.acc + ret.surface_tension_i * curvature_ij / sph_state.particles_reordered.rho[i_p_, i_b] * normal_i
        )

        # On opposite faces of a sheet there is no shared tangent sample for curvature. Transmit the interfacial stress
        # along the bond through liquid. The inward normals must point toward each other.
        if (
            sph_state.neighbor_mask[i_p_, i_w] & (1 << 28) != 0
            and sph_state.neighbor_mask[j_p_, i_w] & (1 << 28) != 0
            and unit_i.dot(offset_ij) < 0.0
            and unit_j.dot(offset_ij) > 0.0
        ):
            alignment = qd.max(-unit_i.dot(unit_j), 0.0)
            tension = ret.surface_tension_i + sph_info.particles.surface_tension[j_p]
            volume = sph_info.particle_volume[None]
            force = alignment * tension * volume**2 * sph_info.inv_cohesion_length[None] * w_grad_ij
            ret.acc = ret.acc + force / ret.mass_i

    # Viscosity, normalized by twice the dimension plus two. The pair takes the mean of the viscosities and of the
    # densities of both particles, so that the forces between them cancel and the viscosity conserves momentum.
    viscosity_coef = 2 * (3 + 2)
    vel_offset_ij = (sph_state.particles_reordered.vel[i_p_, i_b] - sph_state.particles_reordered.vel[j_p_, i_b]).dot(
        offset_ij
    )
    mu_ij = 0.5 * (ret.mu_i + sph_info.particles.mu[j_p])
    rho_ij = 0.5 * (ret.rho_i + sph_state.particles_reordered.rho[j_p_, i_b])
    ret.acc += (
        viscosity_coef
        * mu_ij
        * (mass_j / rho_ij)
        * vel_offset_ij
        / (dist_ij**2 + sph_info.viscosity_eps[None])
        * func_cubic_kernel_derivative(
            offset_ij, sph_info.support_radius[None], sph_info.w_norm[None], sph_info.W_DIST_MIN[None]
        )
    )


@qd.kernel
def kernel_compute_non_pressure_forces(
    i_b_start: int,
    n_envs: int,
    sim_state: SimulatorState,
    sph_state: SPHState,
    sph_info: SPHInfo,
    sph_config: qd.template(),
    force_fields: qd.template(),
):
    """Predict velocity from gravity, surface tension, viscosity and force fields in the original particle order."""
    # On GPU, the lanes of a subgroup tile take a particle together (see func_for_all_neighbors)
    N_LANES = qd.static(2**sph_config.log2_n_neighbor_lanes)
    n_particles = sph_state.particles_reordered.pos.shape[0]
    # The environments run fastest, as the arrays keep them innermost
    for i_p_, i_w, i_lane in qd.ndrange(n_particles, n_envs, N_LANES):
        i_b = i_b_start + i_w
        is_active = sph_state.particles_reordered.is_active[i_p_, i_b]
        # The parameters of the particle, read once for all its neighbors
        i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
        ret = qd.Struct(
            acc=qd.Vector.zero(gs.qd_float, 3),
            mass_i=sph_info.particles.mass[i_p],
            surface_tension_i=sph_info.particles.surface_tension[i_p],
            mu_i=sph_info.particles.mu[i_p],
            rho_i=sph_state.particles_reordered.rho[i_p_, i_b],
        )
        if is_active:
            func_for_all_neighbors(
                i_p_, i_b, i_w, i_lane, ret, sph_state, sph_info, func_task_compute_non_pressure_forces, n_lanes=N_LANES
            )
        if qd.static(N_LANES > 1):
            for i in qd.static(range(3)):
                ret.acc[i] = qd_block_sum(ret.acc[i], sph_config.log2_n_neighbor_lanes)
        if is_active and i_lane == 0:
            acc = force_fields.func_add_acc(
                sph_info.gravity[i_b] + ret.acc,
                sph_state.particles_reordered.pos[i_p_, i_b],
                sph_state.particles_reordered.vel[i_p_, i_b],
                sim_state.t[i_b],
                i_p_,
            )
            # Neighbors still read the sorted velocities. Stage the prediction in the original order.
            sph_state.particles.vel[i_p, i_b] = (
                sph_state.particles_reordered.vel[i_p_, i_b] + sph_info.substep_dt[None] * acc
            )


@qd.kernel(fastcache=True)
def kernel_advect_position(sph_state: SPHState, sph_info: SPHInfo):
    """Advance the position of the sorted particles by their velocity, inside the boundary."""
    for i_p_, i_b in qd.ndrange(
        *sph_state.particles_reordered.pos.shape, axes=qd.static(eoa(sph_state.particles_reordered.pos))
    ):
        if sph_state.particles_reordered.is_active[i_p_, i_b]:
            pos = sph_state.particles_reordered.pos[i_p_, i_b]
            # A particle reaching a wall stops approaching it, as it does the moving boundaries (see
            # kernel_sph_boundary_contacts). The density solve holds the liquid off the wall only where the particle has
            # enough neighbors, which a particle carried ahead of the liquid lacks.
            approach_dist = 0.25 * sph_info.particle_size[None]
            is_near_lower = pos - sph_info.boundary.lower[None] < approach_dist
            is_near_upper = sph_info.boundary.upper[None] - pos < approach_dist
            vel = sph_state.particles_reordered.vel[i_p_, i_b]
            vel_clamped = qd.select(is_near_lower, qd.max(vel, 0.0), qd.select(is_near_upper, qd.min(vel, 0.0), vel))
            pos_advected = pos + sph_info.substep_dt[None] * vel_clamped
            pos_next, vel_next = func_impose_cube_boundary(pos_advected, vel_clamped, sph_info.boundary)
            sph_state.particles_reordered.pos[i_p_, i_b] = pos_next
            sph_state.particles_reordered.vel[i_p_, i_b] = vel_next


# ------------------------------------------------------------------------------------
# ------------------------------------- DFSPH ----------------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_liquid_thickness(inv_weight: float, sph_info: SPHInfo):
    # A second layer of liquid fills half the missing support of a single sheet. Only the liquid kernel sum counts
    # toward the layer thickness.
    coverage = sph_info.particle_volume[None] / inv_weight
    extra = (coverage - sph_info.sheet_volume[None]) / (1.0 - sph_info.sheet_volume[None])
    diameter = sph_info.drop_diameter[None]
    return diameter + (2.0 * sph_info.particle_size[None] - diameter) * qd.math.clamp(2.0 * extra, 0.0, 1.0)


@qd.func
def func_task_compute_rho(
    i_p_: int, j_p_: int, i_b: int, i_w: int, ret: qd.template(), sph_state: SPHState, sph_info: SPHInfo
):
    offset_ij = sph_state.particles_reordered.pos[i_p_, i_b] - sph_state.particles_reordered.pos[j_p_, i_b]
    support_radius, w_norm = sph_info.support_radius[None], sph_info.w_norm[None]
    particle_volume = sph_info.particle_volume[None]
    w_grad_ij = func_cubic_kernel_derivative(offset_ij, support_radius, w_norm, sph_info.W_DIST_MIN[None])
    weight = func_cubic_kernel(offset_ij.norm(), support_radius, w_norm)
    ret.volume = ret.volume + particle_volume * weight
    ret.pos_sum = ret.pos_sum + weight * sph_state.particles_reordered.pos[j_p_, i_b]
    ret.normal = ret.normal + particle_volume * w_grad_ij


@qd.func
def func_task_pressure_diagonal(
    i_p_: int, j_p_: int, i_b: int, i_w: int, ret: qd.template(), sph_state: SPHState, sph_info: SPHInfo
):
    offset = sph_state.particles_reordered.pos[i_p_, i_b] - sph_state.particles_reordered.pos[j_p_, i_b]
    vel = sph_state.particles_reordered.vel[i_p_, i_b] - sph_state.particles_reordered.vel[j_p_, i_b]
    grad = sph_info.particle_volume[None] * func_cubic_kernel_derivative(
        offset, sph_info.support_radius[None], sph_info.w_norm[None], sph_info.W_DIST_MIN[None]
    )
    weight = func_cubic_kernel(offset.norm(), sph_info.support_radius[None], sph_info.w_norm[None])
    grad_j = weight * sph_state.inv_weight[j_p_, i_w] * sph_state.wall_grad[j_p_, i_w] - grad
    ret.grad_sq_sum = ret.grad_sq_sum + grad_j.norm_sqr()
    ret.normal = ret.normal + grad
    ret.volume = ret.volume + weight * sph_info.particle_volume[None]
    ret.rhodot = ret.rhodot + vel.dot(grad) + weight * sph_state.wall_rate[j_p_, i_w]
    ret.n_neighbors = ret.n_neighbors + 1


@qd.kernel(fastcache=True)
def kernel_compute_rho_and_dfsph_factor(
    i_b_start: int, n_envs: int, sph_state: SPHState, sph_info: SPHInfo, sph_config: qd.template()
):
    """
    Compute the density, the color gradient and the factor of the divergence and density solves of the sorted particles.

    All particles need their kernel normalizers before the second pass builds the diagonal of the pressure system and
    measures the initial divergence.
    """
    for i_g, i_w in qd.ndrange(sph_state.envs_solve.is_solving.shape[0], n_envs):
        i_b = i_b_start + i_w
        sph_state.envs_solve.is_solving[i_g, i_b] = True
        sph_state.envs_solve.n_active_particles[i_g, i_b] = 0
        sph_state.envs_solve.parent_idx[i_g, i_b] = i_g

    # On GPU, the lanes of a subgroup tile take a particle together (see func_for_all_neighbors)
    N_LANES = qd.static(2**sph_config.log2_n_neighbor_lanes)
    n_particles = sph_state.particles_reordered.pos.shape[0]
    # The environments run fastest, as the arrays keep them innermost
    for i_p_, i_w, i_lane in qd.ndrange(n_particles, n_envs, N_LANES):
        i_b = i_b_start + i_w
        is_active = sph_state.particles_reordered.is_active[i_p_, i_b]
        # The color gradient is the sum of the kernel gradients that the DFSPH factor takes
        ret = qd.Struct(
            volume=gs.qd_float(0.0),
            cells=0,
            pos_sum=qd.Vector.zero(gs.qd_float, 3),
            normal=qd.Vector.zero(gs.qd_float, 3),
        )
        if is_active:
            func_for_all_neighbors(
                i_p_,
                i_b,
                i_w,
                i_lane,
                ret,
                sph_state,
                sph_info,
                func_task_compute_rho,
                n_lanes=N_LANES,
                find_contacts=True,
            )
        if qd.static(N_LANES > 1):
            # Merge the lanes' cell sets before any lane leaves the subgroup.
            for i_bit in qd.static(range(sph_config.log2_n_neighbor_lanes)):
                ret.cells = ret.cells | qd.simt.subgroup.shuffle_xor(ret.cells, qd.u32(1 << i_bit))
            ret.volume = qd_block_sum(ret.volume, sph_config.log2_n_neighbor_lanes)
            for i in qd.static(range(3)):
                ret.normal[i] = qd_block_sum(ret.normal[i], sph_config.log2_n_neighbor_lanes)
                ret.pos_sum[i] = qd_block_sum(ret.pos_sum[i], sph_config.log2_n_neighbor_lanes)
        wall_volume, wall_volume_grad, wall_moment_gravity = func_boundary_volume(
            i_p_, i_b, i_w, i_lane, sph_state, sph_info, sph_config, sph_config.log2_n_neighbor_lanes, is_active
        )
        if is_active and i_lane == 0:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            # The particle itself weighs into its density by the kernel at distance 0
            w_self = func_cubic_kernel(0.0, sph_info.support_radius[None], sph_info.w_norm[None])
            rho0 = sph_info.particles.rho0[i_p]
            rho = (sph_info.particle_volume[None] * w_self + wall_volume + ret.volume) * rho0
            sph_state.particles_reordered.rho[i_p_, i_b] = rho
            # The walls weigh the stiffness of the neighbors through kernel gradients that are all zero beyond the
            # support radius of the particle (see func_wall_volume). The distance to the surface of the moving
            # boundaries takes a margin of one particle size, as their quadrature points lie on that surface. The
            # particles keep their positions over the solves of the substep.
            pos = sph_state.particles_reordered.pos[i_p_, i_b]
            support_radius = sph_info.support_radius[None]
            wall_dist = qd.min((pos - sph_info.boundary.lower[None]).min(), (sph_info.boundary.upper[None] - pos).min())
            is_near_boundary = wall_dist < support_radius
            # The ghost lattice extends beyond the free surface. Its full volume belongs in pressure, but filling every
            # ghost with liquid color bends even a flat interface. At each domain face, extend just enough color to give
            # a right contact angle. Each face can contribute anywhere between its empty and fully wet gradient.
            surface_normal = wall_volume_grad + ret.normal
            if is_near_boundary:
                interior_normal = ret.normal
                if qd.static(sph_config.has_boundary):
                    interior_normal = interior_normal + sph_state.boundary.volume_grad[i_p, i_w]
                dist_near = qd.min(pos - sph_info.boundary.lower[None], sph_info.boundary.upper[None] - pos)
                lower = qd.min(surface_normal, interior_normal)
                upper = qd.max(surface_normal, interior_normal)
                surface_normal = qd.select(
                    dist_near < support_radius, qd.max(lower, qd.min(upper, 0.0)), surface_normal
                )
            sph_state.particles_normal_reordered[i_p_, i_w] = surface_normal

            if qd.static(sph_config.has_boundary):
                if sph_state.boundary.surface_dist[i_p, i_w] < support_radius + sph_info.particle_size[None]:
                    is_near_boundary = True
            sph_state.neighbor_mask[i_p_, i_w] = ret.cells | qd.select(is_near_boundary, 1 << 27, 0)

            inv_weight = sph_info.particle_volume[None] / (sph_info.particle_volume[None] * w_self + ret.volume)
            sph_state.inv_weight[i_p_, i_w] = inv_weight
            sph_state.wall_grad[i_p_, i_w] = wall_volume_grad
            # Positions stay fixed through both solves. Extrapolate the body force once from the same weighted centroid
            # that supplies the wall pressure, including the particle itself.
            sph_state.wall_moment_gravity[i_p_, i_w] = wall_moment_gravity
            pos_sum = ret.pos_sum + w_self * pos
            sph_state.wall_head[i_p_, i_w] = sph_info.gravity[i_b].dot(pos - pos_sum * inv_weight)
            rate = sph_state.particles_reordered.vel[i_p_, i_b].dot(wall_volume_grad)
            if qd.static(sph_config.has_boundary):
                gradient = sph_state.boundary.film_gradient[i_p, i_w]
                if gradient > 0.0:
                    limit = func_liquid_thickness(inv_weight, sph_info)
                    distance = qd.max(sph_state.boundary.film_gap[i_p, i_w] - limit, 0.0)
                    compression = qd.max(
                        0.0, sph_state.boundary.film_speed[i_p, i_w] - distance / sph_info.substep_dt[None]
                    )
                    sph_state.boundary.vel_flux[i_p, i_w] = (
                        sph_state.boundary.vel_flux[i_p, i_w] + gradient * compression
                    )
                rate = rate - sph_state.boundary.vel_flux[i_p, i_w]
            sph_state.wall_rate[i_p_, i_w] = inv_weight * rate

    # Resolve each connected component once per entity. Other threads still follow the parent links.
    for i_e, i_w in qd.ndrange(sph_state.envs_solve.parent_idx.shape[0], n_envs):
        i_b = i_b_start + i_w
        i_g = sph_state.envs_solve.parent_idx[i_e, i_b]
        if i_g < i_e:
            # Parents have smaller indices, so at most i_g edges remain.
            for _ in range(i_g):
                i_g = sph_state.envs_solve.parent_idx[i_g, i_b]
        sph_state.envs_solve.group_idx[i_e, i_b] = i_g

    for i_p_, i_w, i_lane in qd.ndrange(n_particles, n_envs, N_LANES):
        i_b = i_b_start + i_w
        is_active = sph_state.particles_reordered.is_active[i_p_, i_b]
        ret = qd.Struct(
            normal=qd.Vector.zero(gs.qd_float, 3),
            grad_sq_sum=gs.qd_float(0.0),
            rhodot=gs.qd_float(0.0),
            n_neighbors=0,
            volume=gs.qd_float(0.0),
        )
        if is_active:
            func_for_all_neighbors(
                i_p_, i_b, i_w, i_lane, ret, sph_state, sph_info, func_task_pressure_diagonal, n_lanes=N_LANES
            )
        if qd.static(N_LANES > 1):
            ret.volume = qd_block_sum(ret.volume, sph_config.log2_n_neighbor_lanes)
            ret.grad_sq_sum = qd_block_sum(ret.grad_sq_sum, sph_config.log2_n_neighbor_lanes)
            ret.rhodot = qd_block_sum(ret.rhodot, sph_config.log2_n_neighbor_lanes)
            ret.n_neighbors = qd_block_sum(ret.n_neighbors, sph_config.log2_n_neighbor_lanes)
            for i in qd.static(range(3)):
                ret.normal[i] = qd_block_sum(ret.normal[i], sph_config.log2_n_neighbor_lanes)
        if is_active and i_lane == 0:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            w_self = func_cubic_kernel(0.0, sph_info.support_radius[None], sph_info.w_norm[None])
            support_radius = sph_info.support_radius[None]
            wall_volume_grad = sph_state.wall_grad[i_p_, i_w]
            i_g = func_pressure_group_idx(i_p_, i_b, sph_state, sph_info)
            qd.atomic_add(sph_state.envs_solve.n_active_particles[i_g, i_b], 1)
            share_self = w_self * sph_state.inv_weight[i_p_, i_w]
            grad_sum = ret.normal + (1.0 + share_self) * wall_volume_grad
            factor_denom = ret.grad_sq_sum + grad_sum.norm_sqr()
            factor = gs.qd_float(0.0)
            # A single line of liquid on the sampling lattice has one neighbor on each side. Below that support, a
            # moving wall can compress a drop against an opposing wall whose gradient cancels its own. Resolve the
            # individual contacts in that case.
            has_support = ret.n_neighbors > 0
            if qd.static(sph_config.has_boundary):
                boundaries_idx = sph_state.boundary.boundaries_idx[i_p, i_w]
                if boundaries_idx[0] != -1:
                    w_neighbor = func_cubic_kernel(sph_info.particle_size[None], support_radius, sph_info.w_norm[None])
                    has_support = ret.volume >= 2.0 * sph_info.particle_volume[None] * w_neighbor
            if has_support and factor_denom > sph_info.FACTOR_EPS[None]:
                factor = -1.0 / factor_denom
            else:
                sph_state.particles_reordered.p[i_p_, i_b] = 0.0
            sph_state.particles_reordered.dfsph_factor[i_p_, i_b] = factor
            if (
                ret.n_neighbors < sph_info.MIN_NEIGHBORS[None]
                and sph_state.particles_reordered.rho[i_p_, i_b] < sph_info.particles.rho0[i_p]
            ):
                sph_state.neighbor_mask[i_p_, i_w] = sph_state.neighbor_mask[i_p_, i_w] | (1 << 28)
            sph_state.divergence_kappa[i_p_, i_w] = 0.0

            func_store_density_error(
                i_p_,
                i_g,
                i_b,
                i_w,
                ret.rhodot,
                wall_volume_grad,
                sph_state,
                sph_info,
                sph_config,
                solve_density=False,
            )


@qd.func
def func_task_compute_density_rate(
    i_p_: int, j_p_: int, i_b: int, i_w: int, ret: qd.template(), sph_state: SPHState, sph_info: SPHInfo
):
    vel_ij = sph_state.particles_reordered.vel[i_p_, i_b] - sph_state.particles_reordered.vel[j_p_, i_b]
    offset_ij = sph_state.particles_reordered.pos[i_p_, i_b] - sph_state.particles_reordered.pos[j_p_, i_b]
    ret.rhodot += sph_info.particle_volume[None] * vel_ij.dot(
        func_cubic_kernel_derivative(
            offset_ij, sph_info.support_radius[None], sph_info.w_norm[None], sph_info.W_DIST_MIN[None]
        )
    )
    weight = func_cubic_kernel(offset_ij.norm(), sph_info.support_radius[None], sph_info.w_norm[None])
    ret.rhodot = ret.rhodot + weight * sph_state.wall_rate[j_p_, i_w]


@qd.func
def func_compute_density_rate(
    i_b_start: int,
    n_envs: int,
    sph_state: SPHState,
    sph_info: SPHInfo,
    sph_config: qd.template(),
    solve_density: qd.template(),
):
    """
    Compute what a solve of divergence-free smoothed particle hydrodynamics (DFSPH) cancels for the sorted particles.

    See func_store_density_error.
    """
    # On GPU, the lanes of a subgroup tile take a particle together (see func_for_all_neighbors)
    N_LANES = qd.static(2**sph_config.log2_n_neighbor_lanes)
    n_particles = sph_state.particles_reordered.pos.shape[0]
    # The environments run fastest, as the arrays keep them innermost
    for i_p_, i_w, i_lane in qd.ndrange(n_particles, n_envs, N_LANES):
        i_b = i_b_start + i_w
        # The pass counter advances here, where no thread reads it (see func_update_convergence)
        if i_p_ == 0 and i_w == 0 and i_lane == 0:
            sph_state.solve_loop.n_passes[None] = sph_state.solve_loop.n_passes[None] + 1
        i_g = func_pressure_group_idx(i_p_, i_b, sph_state, sph_info)
        is_in_solve = sph_state.envs_solve.is_solving[i_g, i_b] and sph_state.particles_reordered.is_active[i_p_, i_b]
        ret = qd.Struct(rhodot=gs.qd_float(0.0))
        if is_in_solve:
            func_for_all_neighbors(
                i_p_, i_b, i_w, i_lane, ret, sph_state, sph_info, func_task_compute_density_rate, n_lanes=N_LANES
            )
        if qd.static(N_LANES > 1):
            ret.rhodot = qd_block_sum(ret.rhodot, sph_config.log2_n_neighbor_lanes)
        if is_in_solve and i_lane == 0:
            wall_volume_grad = sph_state.wall_grad[i_p_, i_w]
            func_store_density_error(
                i_p_,
                i_g,
                i_b,
                i_w,
                ret.rhodot,
                wall_volume_grad,
                sph_state,
                sph_info,
                sph_config,
                solve_density,
            )


@qd.func
def func_store_density_error(
    i_p_: int,
    i_g: int,
    i_b: int,
    i_w: int,
    rhodot_neighbors: float,
    wall_volume_grad: qd.types.vector(3),
    sph_state: SPHState,
    sph_info: SPHInfo,
    sph_config: qd.template(),
    solve_density: qd.template(),
):
    """
    Store what a solve of divergence-free smoothed particle hydrodynamics (DFSPH) cancels for a sorted particle.

    `rhodot_neighbors` is the rate of change of the density due to the neighbors of the particle, and `wall_volume_grad`
    is the gradient of the kernel volume of the boundaries around it. The divergence solve cancels the positive rate of
    change of the density, and the density solve the predicted relative density at the end of the substep. The particle
    gets the stiffness that the next Jacobi iteration applies to cancel it, and adds its error to that of its pressure
    group, summed for func_update_convergence.
    """
    # The walls are at rest, while the moving boundaries carry their own velocity
    i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
    rhodot = rhodot_neighbors + sph_state.particles_reordered.vel[i_p_, i_b].dot(wall_volume_grad)
    if qd.static(sph_config.has_boundary):
        rhodot = rhodot - sph_state.boundary.vel_flux[i_p, i_w]
    w_self = func_cubic_kernel(dist=0.0, support_radius=sph_info.support_radius[None], w_norm=sph_info.w_norm[None])
    rhodot = rhodot + w_self * sph_state.wall_rate[i_p_, i_w]
    rho0 = sph_info.particles.rho0[i_p]
    err = gs.qd_float(0.0)
    if qd.static(solve_density):
        rho_rel_next = sph_state.particles_reordered.rho[i_p_, i_b] / rho0 + sph_info.substep_dt[None] * rhodot
        sph_state.particles_reordered.dfsph_source[i_p_, i_b] = rho_rel_next

        # The stiffness accumulated by the density solve is carried over from one substep to the next, so the iterations
        # update it in both directions: they take back the part the liquid no longer needs, and clamp it so that the
        # pressure never pulls the liquid together. The update is relaxed (see JACOBI_RELAXATION in SPHInfo).
        kappa = -sph_state.particles_reordered.p[i_p_, i_b] / rho0
        # p = rho0 * c^2 * (rho_rel_next - 1) in the compressed liquid
        err_rel = rho_rel_next - 1.0 + kappa * sph_info.particles.inv_sound_speed_sq[i_p]
        dkappa = sph_info.JACOBI_RELAXATION[None] * err_rel * sph_state.particles_reordered.dfsph_factor[i_p_, i_b]
        # Momentum acts on the last projected pressure change. The warm start is an initial guess
        if sph_state.solve_loop.has_correction[None]:
            previous = sph_state.particles_kappa_reordered[i_p_, i_w]
            if previous * dkappa > 0.0:
                dkappa = dkappa + sph_info.PRESSURE_MOMENTUM[None] * previous
        sph_state.particles_kappa_reordered[i_p_, i_w] = qd.min(kappa + dkappa, 0.0) - kappa

        # A particle under pressure counts its expansion as well, which the iterations correct by taking pressure back,
        # while a particle free of pressure only counts its compression, the liquid being free to expand.
        if kappa >= 0.0:
            err_rel = qd.max(err_rel, 0.0)
        err = rho0 * qd.abs(err_rel)
    else:
        # An underfilled surface particle can approach a wall until its support fills. The density solve accounts for
        # that remaining space, even when two approaching walls cancel each other's gradients. Project the total
        # impulse. A compressed sample can expand on the next pass as its neighbors also react. Release excess pressure
        # in that case.
        kappa = sph_state.divergence_kappa[i_p_, i_w]
        if sph_state.neighbor_mask[i_p_, i_w] & (1 << 28) != 0:
            rhodot = 0.0
        # A moving surface contributes an externally imposed rate which the particles cannot cancel when squeezed
        # between opposing surfaces. Regularize only the wall contribution to the divergence solve. A free liquid
        # constraint still cancels compression in one projection.
        compliance = gs.qd_float(0.0)
        relaxation = gs.qd_float(1.0)
        if qd.static(sph_config.has_boundary):
            if sph_state.boundary.volume[i_p, i_w] > 0.0:
                compliance = sph_info.impulse_compliance[None] / sph_info.substep_dt[None] ** 2
                relaxation = sph_info.JACOBI_RELAXATION[None]
        rhodot = rhodot + compliance * kappa
        sph_state.particles_reordered.dfsph_source[i_p_, i_b] = rhodot
        factor = sph_state.particles_reordered.dfsph_factor[i_p_, i_b]
        factor = factor / (1.0 - factor * compliance)
        change = relaxation * rhodot * factor
        sph_state.particles_kappa_reordered[i_p_, i_w] = qd.min(kappa + change, 0.0) - kappa
        if kappa >= 0.0:
            rhodot = qd.max(rhodot, 0.0)
        err = rho0 * qd.abs(rhodot)
    if sph_state.particles_reordered.dfsph_factor[i_p_, i_b] != 0.0:
        if qd.static(sph_config.use_exact_sums):
            func_exact_sum_add(i_s=3 * i_g, i_b=i_b, value=err, exact_sums=sph_state.envs_solve.sums)
        else:
            qd.atomic_add(sph_state.envs_solve.err_sum[i_g, i_b], err)


@qd.kernel(fastcache=True)
def kernel_predict_velocity(i_b_start: int, n_envs: int, sph_state: SPHState, sph_info: SPHInfo):
    """
    Copy the predicted velocities into neighbor order and initialize the density solve.

    Every environment takes part in the density solve that follows (see func_update_convergence). The warm start of
    that solve applies part of the pressure carried over from the previous substep to every particle (see
    WARM_START_SCALE in SPHInfo). The density of a particle at rest deep in the liquid sits on either side of its rest
    value, so warm-starting the compressed particles alone would drop the pressure of about half of them to zero, against
    neighbors keeping it, and the pressure gradient between them would shake the liquid.
    """
    for i_g, i_w in qd.ndrange(sph_state.envs_solve.is_solving.shape[0], n_envs):
        i_b = i_b_start + i_w
        sph_state.envs_solve.is_solving[i_g, i_b] = True

    dt = sph_info.substep_dt[None]
    for i_p_, i_w in qd.ndrange(
        sph_state.particles_reordered.pos.shape[0], n_envs, axes=qd.static(eoa(sph_state.particles_reordered.vel))
    ):
        i_b = i_b_start + i_w
        if sph_state.particles_reordered.is_active[i_p_, i_b]:
            # The density solve corrects a density error over the substep, which turns the DFSPH factor of the
            # divergence solve, a velocity correction per density rate, into an acceleration per density error. The
            # linear equation of state adds the compliance to the pressure diagonal.
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            sph_state.particles_reordered.vel[i_p_, i_b] = sph_state.particles.vel[i_p, i_b]
            inv_sound_speed_sq = sph_info.particles.inv_sound_speed_sq[i_p]
            factor = sph_state.particles_reordered.dfsph_factor[i_p_, i_b]
            sph_state.particles_reordered.dfsph_factor[i_p_, i_b] = factor / (dt**2 - factor * inv_sound_speed_sq)

            rho0 = sph_info.particles.rho0[i_p]
            # Only unload the previous pressure where the density no longer supports it. A new compression still needs
            # the velocity predictor before applying pressure, or the same correction can be counted twice.
            pressure = sph_state.particles_reordered.p[i_p_, i_b]
            strain = sph_state.particles_reordered.rho[i_p_, i_b] - rho0
            residual = strain - pressure * inv_sound_speed_sq
            p = qd.max(
                0.0,
                sph_info.WARM_START_SCALE[None] * pressure
                - sph_info.JACOBI_RELAXATION[None]
                * sph_state.particles_reordered.dfsph_factor[i_p_, i_b]
                * qd.min(residual, 0.0),
            )
            sph_state.particles_reordered.p[i_p_, i_b] = p
            sph_state.particles_kappa_reordered[i_p_, i_w] = -p / rho0


@qd.func
def func_task_solver_iteration(
    i_p_: int, j_p_: int, i_b: int, i_w: int, ret: qd.template(), sph_state: SPHState, sph_info: SPHInfo
):
    # The stiffness already holds the inverse of the density, which is the same for every particle of a liquid
    kappa_j = sph_state.particles_kappa_reordered[j_p_, i_w]
    kappa_ij = ret.kappa_i + kappa_j
    offset_ij = sph_state.particles_reordered.pos[i_p_, i_b] - sph_state.particles_reordered.pos[j_p_, i_b]
    if kappa_ij != 0.0:
        grad_j = -sph_info.particle_volume[None] * func_cubic_kernel_derivative(
            offset_ij, sph_info.support_radius[None], sph_info.w_norm[None], sph_info.W_DIST_MIN[None]
        )
        ret.dv = ret.dv - ret.dv_scale * kappa_ij * grad_j

    # Only the pressure changes between passes. The interpolation weights and hydrostatic head are fixed
    if ret.is_near_boundary:
        w_ij = func_cubic_kernel(offset_ij.norm(), sph_info.support_radius[None], sph_info.w_norm[None])
        ret.kappa_sum = ret.kappa_sum + w_ij * kappa_j


@qd.func
def func_solver_iteration(
    i_b_start: int,
    n_envs: int,
    sph_state: SPHState,
    sph_info: SPHInfo,
    sph_config: qd.template(),
    solve_density: qd.template(),
):
    """
    Run one Jacobi iteration of the divergence or the density solve of divergence-free smoothed particle hydrodynamics
    (DFSPH) on the velocity of the sorted particles.

    The velocity of every particle changes by the stiffness of its own and of its neighbors. The divergence solve
    corrects velocities directly, while the density solve accelerates over the substep. The first pass of the density
    solve is its warm start.
    """
    # On GPU, the lanes of a subgroup tile take a particle together (see func_for_all_neighbors)
    N_LANES = qd.static(2**sph_config.log2_n_neighbor_lanes)
    n_particles = sph_state.particles_reordered.pos.shape[0]
    # The environments run fastest, as the arrays keep them innermost
    for i_p_, i_w, i_lane in qd.ndrange(n_particles, n_envs, N_LANES):
        i_b = i_b_start + i_w
        # Every thread reads the pass counter and one thread clears the loop flag, which spares the pass the launches of
        # serial statements (see func_update_convergence).
        if i_p_ == 0 and i_w == 0 and i_lane == 0:
            sph_state.solve_loop.is_looping[()] = 0
            if qd.static(solve_density):
                sph_state.solve_loop.has_correction[None] = sph_state.solve_loop.n_passes[None] > 0
        is_warm_start = False
        if qd.static(solve_density):
            is_warm_start = sph_state.solve_loop.n_passes[None] == 0
        i_g = func_pressure_group_idx(i_p_, i_b, sph_state, sph_info)
        is_in_solve = sph_state.envs_solve.is_solving[i_g, i_b] and sph_state.particles_reordered.is_active[i_p_, i_b]
        dv_scale = gs.qd_float(1.0)
        if qd.static(solve_density):
            dv_scale = sph_info.substep_dt[None]
        kappa_i = sph_state.particles_kappa_reordered[i_p_, i_w]
        # The neighbors weigh the stiffness of the walls near them alone (see 'neighbor_mask')
        is_near_boundary = sph_state.neighbor_mask[i_p_, i_w] & (1 << 27) != 0
        ret = qd.Struct(
            dv=qd.Vector.zero(gs.qd_float, 3),
            kappa_i=kappa_i,
            dv_scale=dv_scale,
            is_near_boundary=is_near_boundary,
            kappa_sum=gs.qd_float(0.0),
        )
        if is_in_solve:
            func_for_all_neighbors(
                i_p_, i_b, i_w, i_lane, ret, sph_state, sph_info, func_task_solver_iteration, n_lanes=N_LANES
            )
        if qd.static(N_LANES > 1):
            ret.kappa_sum = qd_block_sum(ret.kappa_sum, sph_config.log2_n_neighbor_lanes)
            for i in qd.static(range(3)):
                ret.dv[i] = qd_block_sum(ret.dv[i], sph_config.log2_n_neighbor_lanes)
        if is_in_solve and i_lane == 0:
            w_self = func_cubic_kernel(0.0, sph_info.support_radius[None], sph_info.w_norm[None])
            ret.kappa_sum = ret.kappa_sum + w_self * kappa_i

            # The ghost particles of the walls take the stiffness of the liquid around the particle (see
            # func_wall_volume). The warm start applies the pressure itself, which adds the hydrostatic
            # pressure of the body force between them, while the iterations correct it.
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            kappa_wall = ret.kappa_sum * sph_state.inv_weight[i_p_, i_w]
            wall_dv = qd.Vector.zero(gs.qd_float, 3)
            # A drop without a pressure constraint has no hydrostatic column to extend into the wall. Extrapolating
            # gravity there would pull it back toward an overhead surface as it separates.
            has_hydrostatic_load = is_warm_start and sph_state.particles_reordered.dfsph_factor[i_p_, i_b] != 0.0
            if has_hydrostatic_load:
                kappa_wall = kappa_wall - sph_state.wall_head[i_p_, i_w]
                wall_dv = -sph_state.wall_moment_gravity[i_p_, i_w]
            wall_volume_grad = sph_state.wall_grad[i_p_, i_w]
            wall_dv = wall_dv + (kappa_i + kappa_wall) * wall_volume_grad
            vel = sph_state.particles_reordered.vel[i_p_, i_b]
            proposed = vel + ret.dv + dv_scale * wall_dv
            if qd.static(sph_config.has_boundary):
                impulse_scale = dv_scale * sph_info.particles.mass[i_p]
                impulse_coef = impulse_scale * (kappa_i + kappa_wall)
                if qd.static(solve_density):
                    sph_state.boundary.impulse_coef[i_p, i_w] = sph_state.boundary.impulse_coef[i_p, i_w] - impulse_coef
                    if has_hydrostatic_load:
                        sph_state.boundary.impulse_gravity_coef[i_p, i_w] = impulse_scale
                else:
                    sph_state.boundary.divergence_impulse_coef[i_p, i_w] = impulse_coef
            if qd.static(solve_density):
                sph_state.particles_reordered.vel[i_p_, i_b] = proposed
                rate = proposed.dot(wall_volume_grad)
                if qd.static(sph_config.has_boundary):
                    rate = rate - sph_state.boundary.vel_flux[i_p, i_w]
                sph_state.wall_rate[i_p_, i_w] = sph_state.inv_weight[i_p_, i_w] * rate
                # The stiffness kappa_i is the pressure this pass applies to cancel the density error, up to the -1/rho0
                # scaling carried by dfsph_factor, so summing -kappa_i * rho0 over the density solve yields the implicit
                # pressure field that enforces incompressibility. The warm start applies the pressure as it stands (see
                # kernel_predict_velocity).
                if not is_warm_start:
                    rho0 = sph_info.particles.rho0[i_p]
                    sph_state.particles_reordered.p[i_p_, i_b] = (
                        sph_state.particles_reordered.p[i_p_, i_b] - kappa_i * rho0
                    )
            else:
                # The compression gradient is the negative adjoint of the velocity response in the bulk. Measure both
                # terms in particle spacings per second so the reduction resolves small impulses independently of the
                # world scale.
                # Keep the trial velocity in particle order and the accepted velocity in cell order until the
                # reduction determines the step length. Each active particle owns one slot in each ordering.
                sph_state.particles.vel[i_p, i_b] = proposed
                scale = 1.0 / sph_info.particle_size[None] ** 2
                work = -kappa_i * sph_state.particles_reordered.dfsph_source[i_p_, i_b] * scale
                norm_sq = (ret.dv + wall_dv).norm_sqr() * scale
                # The compliant constraints add their diagonal term to the pressure quadratic
                if qd.static(sph_config.has_boundary):
                    if sph_state.boundary.volume[i_p, i_w] > 0.0:
                        compliance = sph_info.impulse_compliance[None] / sph_info.substep_dt[None] ** 2
                        norm_sq = norm_sq + compliance * kappa_i**2 * scale
                if qd.static(sph_config.use_exact_sums):
                    for i_sum in range(2):
                        value = qd.select(i_sum == 0, work, norm_sq)
                        func_exact_sum_add(
                            i_s=3 * i_g + i_sum + 1, i_b=i_b, value=value, exact_sums=sph_state.envs_solve.sums
                        )
                else:
                    qd.atomic_add(sph_state.envs_solve.compression_work[i_g, i_b], work)
                    qd.atomic_add(sph_state.envs_solve.correction_norm_sq[i_g, i_b], norm_sq)

    if qd.static(not solve_density):
        for i_g, i_w in qd.ndrange(sph_state.envs_solve.is_solving.shape[0], n_envs):
            i_b = i_b_start + i_w
            if sph_state.envs_solve.is_solving[i_g, i_b]:
                work = gs.qd_float(0.0)
                norm_sq = gs.qd_float(0.0)
                if qd.static(sph_config.use_exact_sums):
                    for i_sum in range(2):
                        value = func_exact_sum_take(
                            i_s=3 * i_g + i_sum + 1, i_b=i_b, exact_sums=sph_state.envs_solve.sums
                        )
                        if i_sum == 0:
                            work = value
                        else:
                            norm_sq = value
                else:
                    work = sph_state.envs_solve.compression_work[i_g, i_b]
                    norm_sq = sph_state.envs_solve.correction_norm_sq[i_g, i_b]
                    sph_state.envs_solve.compression_work[i_g, i_b] = 0.0
                    sph_state.envs_solve.correction_norm_sq[i_g, i_b] = 0.0
                # The change in the pressure objective along this direction is 0.5 * step^2 * norm_sq - step * work.
                # Take its minimizer if a full Jacobi pass would raise the objective.
                step = gs.qd_float(1.0)
                if not qd_isfinite(work) or not qd_isfinite(norm_sq):
                    qd.atomic_or(sph_state.errno[i_b], SPH_ERROR_CODE.INVALID_PRESSURE_SOLVE)
                if norm_sq > 2.0 * work:
                    step = work / norm_sq
                sph_state.envs_solve.divergence_step[i_g, i_b] = step

        for i_p_, i_w in qd.ndrange(n_particles, n_envs):
            i_b = i_b_start + i_w
            i_g = func_pressure_group_idx(i_p_, i_b, sph_state, sph_info)
            if sph_state.envs_solve.is_solving[i_g, i_b] and sph_state.particles_reordered.is_active[i_p_, i_b]:
                step = sph_state.envs_solve.divergence_step[i_g, i_b]
                i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
                proposed = sph_state.particles.vel[i_p, i_b]
                if step != 1.0:
                    vel = sph_state.particles_reordered.vel[i_p_, i_b]
                    proposed = vel + step * (proposed - vel)
                sph_state.particles_reordered.vel[i_p_, i_b] = proposed
                kappa = sph_state.particles_kappa_reordered[i_p_, i_w]
                sph_state.divergence_kappa[i_p_, i_w] = sph_state.divergence_kappa[i_p_, i_w] + step * kappa
                rate = proposed.dot(sph_state.wall_grad[i_p_, i_w])
                if qd.static(sph_config.has_boundary):
                    rate = rate - sph_state.boundary.vel_flux[i_p, i_w]
                    impulse_coef = sph_state.boundary.divergence_impulse_coef[i_p, i_w]
                    sph_state.boundary.impulse_coef[i_p, i_w] = (
                        sph_state.boundary.impulse_coef[i_p, i_w] - step * impulse_coef
                    )
                sph_state.wall_rate[i_p_, i_w] = sph_state.inv_weight[i_p_, i_w] * rate


@qd.func
def func_update_convergence(
    i_b_start: int,
    n_envs: int,
    max_iters: int,
    sph_state: SPHState,
    sph_info: SPHInfo,
    sph_config: qd.template(),
    solve_density: qd.template(),
):
    """
    Stop the solve of divergence-free smoothed particle hydrodynamics (DFSPH) of the groups that converged.

    Pressure groups stop independently once their mean density error meets the tolerance. The density solve must first
    complete its warm start. The error summed by the density rate pass is reset once read, for the next pass. The loop
    runs on as long as an environment iterates on, for `max_iters` iterations at most. The pass counter already counts
    the current pass, and the loop flag starts the pass cleared (see func_solver_iteration).
    """
    for i_g, i_w in qd.ndrange(sph_state.envs_solve.is_solving.shape[0], n_envs):
        i_b = i_b_start + i_w
        # The density solve counts its warm start among its passes
        n_passes = sph_state.solve_loop.n_passes[None]
        n_iters = n_passes
        is_stoppable = True
        if qd.static(solve_density):
            n_iters = n_passes - 1
            is_stoppable = n_iters > 0
        if sph_state.envs_solve.is_solving[i_g, i_b]:
            err_tol = sph_info.divergence_err_tol[None]
            if qd.static(solve_density):
                err_tol = sph_info.density_err_tol[None]
            err = gs.qd_float(0.0)
            if qd.static(sph_config.use_exact_sums):
                err = func_exact_sum_take(i_s=3 * i_g, i_b=i_b, exact_sums=sph_state.envs_solve.sums)
            else:
                err = sph_state.envs_solve.err_sum[i_g, i_b]
                sph_state.envs_solve.err_sum[i_g, i_b] = 0.0
            if not qd_isfinite(err):
                qd.atomic_or(sph_state.errno[i_b], SPH_ERROR_CODE.INVALID_PRESSURE_SOLVE)
            if is_stoppable and err <= err_tol * sph_state.envs_solve.n_active_particles[i_g, i_b]:
                sph_state.envs_solve.is_solving[i_g, i_b] = False
            elif n_iters < max_iters:
                sph_state.solve_loop.is_looping[()] = 1


@qd.kernel(graph=True, fastcache=True)
def kernel_solve_incompressibility(
    i_b_start: int,
    n_envs: int,
    max_iters: int,
    is_looping: qd.types.ndarray(qd.i32, ndim=0),
    sph_state: SPHState,
    sph_info: SPHInfo,
    sph_config: qd.template(),
    solve_density: qd.template(),
):
    """
    Run the divergence or the density solve of divergence-free smoothed particle hydrodynamics (DFSPH) on the device.

    The warm start of the density solve applies the pressure carried over from the previous substep, which overshoots
    wherever that pressure corrected a density error at once. The average density error leaves such particles unnoticed,
    so the density solve iterates at least once to take their pressure back. Otherwise, the pressure keeps pushing them
    apart substep after substep. The divergence solve checks its convergence before its first iteration, on the error
    that comes with the DFSPH factor (see kernel_compute_rho_and_dfsph_factor), so that a divergence-free velocity
    field leaves its loop without walking over the neighbors.
    """
    sph_state.solve_loop.n_passes[None] = 0
    is_looping[()] = 1
    if qd.static(not solve_density):
        func_update_convergence(i_b_start, n_envs, max_iters, sph_state, sph_info, sph_config, solve_density)
    # FIXME: quadrants#1083 - the statements before a graph do_while run again on every pass when the loop body opens
    # with bare statements, so the loop body opens with a for loop.
    while qd.graph.do_while(is_looping):
        func_solver_iteration(i_b_start, n_envs, sph_state, sph_info, sph_config, solve_density)
        func_compute_density_rate(i_b_start, n_envs, sph_state, sph_info, sph_config, solve_density)
        func_update_convergence(i_b_start, n_envs, max_iters, sph_state, sph_info, sph_config, solve_density)


# ------------------------------------------------------------------------------------
# --------------------------------------- io -----------------------------------------
# ------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def kernel_add_particles(
    i_p_start: int,
    is_active: bool,
    rho: float,
    inv_sound_speed_sq: float,
    mu: float,
    surface_tension: float,
    inv_wall_distance: float,
    pos: qd.types.ndarray(),
    sph_state: SPHState,
    sph_info: SPHInfo,
    sph_config: qd.template(),
):
    """Add the particles of an entity at rest, with the parameters of its material."""
    for i_p_, i_b in qd.ndrange(
        pos.shape[0], sph_state.particles.pos.shape[1], axes=qd.static(eoa(sph_state.particles.is_active))
    ):
        i_p = i_p_ + i_p_start
        sph_state.particles.is_active[i_p, i_b] = is_active
        sph_state.particles.pos[i_p, i_b] = qd.Vector([pos[i_p_, 0], pos[i_p_, 1], pos[i_p_, 2]])
        sph_state.particles.vel[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
        sph_state.particles.p[i_p, i_b] = 0.0
        if qd.static(sph_config.has_boundary):
            sph_state.boundary.film_width[i_p, i_b] = 0.0
            sph_state.boundary.drop_compression_speed[i_p, i_b] = 0.0
            sph_state.boundary.film_boundaries_idx[i_p, i_b] = qd.Vector([-1, -1], dt=gs.qd_int)

    for i_p_ in range(pos.shape[0]):
        i_p = i_p_ + i_p_start
        sph_info.particles.rho0[i_p] = rho
        sph_info.particles.inv_sound_speed_sq[i_p] = qd.select(
            inv_sound_speed_sq == 0.0, sph_info.impulse_compliance[None], inv_sound_speed_sq
        )
        sph_info.particles.mu[i_p] = mu
        sph_info.particles.surface_tension[i_p] = surface_tension
        sph_info.particles.inv_wall_distance[i_p] = inv_wall_distance
        sph_info.particles.mass[i_p] = sph_info.particle_volume[None] * rho


@qd.kernel(fastcache=True)
def kernel_clear_particles_pressure(
    particles_idx: qd.types.ndarray(), envs_idx: qd.types.ndarray(), sph_state: SPHState, sph_config: qd.template()
):
    for i_p_, i_b_ in qd.ndrange(particles_idx.shape[1], envs_idx.shape[0], axes=qd.static(eoa(sph_state.particles.p))):
        i_p = particles_idx[i_b_, i_p_]
        i_b = envs_idx[i_b_]
        # See 'kernel_set_values' in base_solver.py
        if i_p >= 0:
            sph_state.particles.p[i_p, i_b] = 0.0
            if qd.static(sph_config.has_boundary):
                sph_state.boundary.film_width[i_p, i_b] = 0.0
                sph_state.boundary.drop_compression_speed[i_p, i_b] = 0.0
                sph_state.boundary.film_boundaries_idx[i_p, i_b] = qd.Vector([-1, -1], dt=gs.qd_int)


@qd.kernel(fastcache=True)
def kernel_reset_pressure_and_film(envs_mask: qd.types.ndarray(), sph_state: SPHState, sph_config: qd.template()):
    for i_p, i_b in qd.ndrange(*sph_state.particles.p.shape, axes=qd.static(eoa(sph_state.particles.p))):
        if envs_mask[i_b]:
            sph_state.particles.p[i_p, i_b] = 0.0
            if qd.static(sph_config.has_boundary):
                sph_state.boundary.film_width[i_p, i_b] = 0.0
                sph_state.boundary.drop_compression_speed[i_p, i_b] = 0.0
                sph_state.boundary.film_boundaries_idx[i_p, i_b] = qd.Vector([-1, -1], dt=gs.qd_int)
