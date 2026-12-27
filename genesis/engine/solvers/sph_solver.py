from collections.abc import Iterator
from enum import auto
import math
from typing import TYPE_CHECKING, ClassVar
import weakref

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
    func_exact_sum_take_block,
    qd_block_sum,
)

from .base_solver import ERROR_CODE, SimulatorState
from .particle_solver import ParticlesInfo, ParticlesState, ParticleSolver

if TYPE_CHECKING:
    from genesis.engine.simulator import Simulator


class SPH_ERROR_CODE(ERROR_CODE):
    INVALID_PRESSURE_SOLVE = auto()
    INVALID_PARTICLE_STATE = auto()


SPH_ENTITIES = Size("sph_entities")
NEIGHBOR_LANES = Size("neighbor_lanes")
GROUP_PARTICLES = Size("group_particles")

# The DFSPH reductions use exact sums for parallel execution and scalar sums for serial execution
DFSPH_SERIAL = "dfsph_serial"


class SPHParticles(ParticlesState):
    """Particle state, including the pressure carried over from the previous density solve."""

    p: qd.Tensor = field(float, kind=DataKind.WARM_START, invalidated_by=(StateChange.GEOMETRY,))
    is_active: qd.Tensor = field(bool, change=StateChange.GEOMETRY)


class SPHSortedParticles(Data, kind=DataKind.SCRATCH, shape=(PARTICLES, WORKERS)):
    """Liquid in hash cell order for the environments currently being solved.

    The divergence and density solves share the same diagonal factor. Their source is the positive rate of change of
    relative density for divergence and the predicted relative density at the end of the substep for density.
    """

    pos: qd.Tensor = field((float, 3))
    vel: qd.Tensor = field((float, 3))
    p: qd.Tensor = field(float)
    is_active: qd.Tensor = field(bool)
    rho: qd.Tensor = field(float)
    dfsph_factor: qd.Tensor = field(float)
    dfsph_source: qd.Tensor = field(float)
    vel_pred: qd.Tensor = field((float, 3))


class SPHParticlesInfo(ParticlesInfo):
    """
    Model parameters of the smoothed particle hydrodynamics (SPH) particles, one value per particle.

    `rho0` is the rest density, `mu` the viscosity and `surface_tension` the surface tension coefficient, in N/m.
    """

    rho0: qd.Tensor = field(float)
    # Density change per unit pressure, rho0 / bulk_modulus = 1 / c^2
    inv_sound_speed_sq: qd.Tensor = field(float)
    mu: qd.Tensor = field(float)
    surface_tension: qd.Tensor = field(float)
    # Navier slip length. A negative length denotes free slip
    slip_length: qd.Tensor = field(float)
    entity_idx: qd.Tensor = field(int, shape=(GROUP_PARTICLES,))


class SPHEnvsSolve(Data, kind=DataKind.SCRATCH, shape=(SPH_ENTITIES, ENVS)):
    """
    Convergence of divergence-free smoothed particle hydrodynamics (DFSPH) per pressure group and environment.

    Each connected component of neighboring liquid entities takes an independent pressure step. Its smallest entity
    index identifies it in both solves. The divergence line search sums work and squared correction separately. The
    residual pass splits its contributions between the two accumulators to reduce contention. Each pass reads and clears
    both sums before the next begins. Serial execution uses scalar sums.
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
    # The share of the relaxation that the density solve applies, and the error of its previous pass
    density_step: qd.Tensor = field(float)
    density_err_prev: qd.Tensor = field(float)


class SPHSolveLoop(Data, kind=DataKind.SCRATCH, shape=()):
    """
    The passes of a solve of divergence-free smoothed particle hydrodynamics (DFSPH), which runs on the device as long
    as an environment iterates on (see func_solve_incompressibility).

    The flag is an ndarray on every backend, since graph.do_while takes the same ndarray on every call.
    """

    n_passes: qd.Tensor = field(int)
    has_correction: qd.Tensor = field(bool)
    is_looping: qd.Tensor = field(qd.i32, ndarray=True)


class SPHFilm(Data, kind=DataKind.WARM_START, shape=(PARTICLES, ENVS), invalidated_by=(StateChange.GEOMETRY,)):
    """Contact data carried between steps while the same two surfaces confine a film or drop."""

    # The uncompressed thickness persists only while the same two surfaces confine the liquid
    width: qd.Tensor = field(float)
    boundaries_idx: qd.Tensor = field((int, 2))
    # Compression of an isolated drop in units of speed, with elastic energy m v^2 / 2
    drop_compression_speed: qd.Tensor = field(float)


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
    # The boundaries around the particle in ascending order, with -1 past the last one. If more than four meet,
    # the last slot merges all but the first three under index -2.
    boundaries_idx: qd.Tensor = field((int, 4))
    # FEM and merged boundaries distribute the contact impulse by segment volume gradient. Individual rigid links
    # take the opposite impulse directly at the particle (see kernel_sph_boundary_contacts).
    boundaries_impulse_coef: qd.Tensor = field((float, 4), opt_in=True)
    # Two opposing surfaces enclose a film of liquid whose normal compression the contact solve carries
    is_film: qd.Tensor = field(bool)
    divergence_impulse_coef: qd.Tensor = field(float)
    # The closest fixed face in contact and the velocity change it supplies during density projection
    contact_normal: qd.Tensor = field((float, 3))
    contact_speed: qd.Tensor = field(float)
    accel_flux: qd.Tensor = field(float)
    # Share of the boundary against which this particle exerts pressure
    pressure_coverage: qd.Tensor = field(float)
    film: SPHFilm = field(opt_in=True)


class SPHState(Data, kind=DataKind.STATE):
    """
    Runtime state of the smoothed particle hydrodynamics (SPH) solver.

    Groups of environments share the sorted particle buffers for pressure and contact. Scattering the results back to
    particle order before the next group starts makes the whole batch available to coupling and advection.
    """

    particles: SPHParticles
    particles_reordered: SPHSortedParticles
    # Surface tension along the inward color normal, in N/m. The Hessian of the smoothing kernel acts on differences of
    # these vectors to give a pair force (see func_task_compute_non_pressure_forces).
    capillary_stress: qd.Tensor = field((float, 3), shape=(PARTICLES, WORKERS), kind=DataKind.SCRATCH)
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
    # Each lane marks its own occupied cells in bits 0..26. Lane zero also records wall support in bit 27, insufficient
    # support in bit 28 and a filled stencil where the solver corrects expansion in bit 29.
    neighbor_mask: qd.Tensor = field(int, shape=(PARTICLES, NEIGHBOR_LANES, WORKERS), kind=DataKind.SCRATCH)
    # Isotropic contribution to the capillary stress in Pa
    cohesion: qd.Tensor = field(float, shape=(PARTICLES, WORKERS), kind=DataKind.SCRATCH)
    # Derivative of the surface energy with respect to the fraction of the wall covered by liquid
    wetting_pressure: qd.Tensor = field(float, shape=(PARTICLES, WORKERS), kind=DataKind.SCRATCH)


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
    # Extra kernel volume that brings two coincident particles to their rest density
    compression_weight: qd.Tensor = field(float, shape=())
    # The distance below which the gradient of the cubic kernel is zero
    W_DIST_MIN: qd.Tensor = field(float, shape=())
    # The squared distance that regularizes the viscosity of a pair of particles
    viscosity_eps: qd.Tensor = field(float, shape=())
    # Neighbor weights on a regular lattice and coefficients of the capillary traction
    bulk_weight: qd.Tensor = field(float, shape=())
    surface_weight: qd.Tensor = field(float, shape=())
    wall_cohesion_weight: qd.Tensor = field(float, shape=())
    surface_cohesion: qd.Tensor = field(float, shape=())
    cohesion_linear: qd.Tensor = field(float, shape=())
    cohesion_quadratic: qd.Tensor = field(float, shape=())
    surface_stress_scale: qd.Tensor = field(float, shape=())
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
    # The smallest share of the relaxation that a diverging density solve falls back to
    DENSITY_STEP_MIN: qd.Tensor = field(float, shape=())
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
    has_exact_sums: bool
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

        # A change in the reduction order can change the stopping iteration. A serial loop already has a fixed order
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

        self.sph_state: SPHState | None = None
        self.sph_info: SPHInfo | None = None
        self.sph_config: SPHConfig | None = None

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        has_exact_sums = is_opted_in(SPHState.envs_solve.sums)
        sizes = dict(envs=self.n_envs_, particles=self._n_particles)
        hash_grid_values = dict(cell_size=self._hash_grid_cell_size, grid_res=self._hash_grid_res)
        # Extra lanes hide the latency of the neighbor and boundary walks when one environment underuses the GPU
        cooperative_limit = get_gpu_core_count() * (16 if self.n_envs_ == 1 else 1)
        self.sph_config = SPHConfig(
            is_domain_thin=self.is_active
            and bool(np.any(self.boundary_upper - self.boundary_lower < 2 * self._support_radius)),
            has_boundary=self.is_active and is_opted_in(SPHState.boundary),
            has_exact_sums=has_exact_sums,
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
        # Keep each environment whole, even if it alone exceeds the scratch budget of 2**20 particles. Rounding down to
        # a power of two avoids a partial final group for power-of-two batches.
        max_workers = max(1, 2**20 // max(1, self._n_particles))
        self.sph_state = SPHState(
            sizes=dict(
                sizes,
                workers=min(self.n_envs_, 2 ** (max_workers.bit_length() - 1)),
                neighbor_lanes=2**self.sph_config.log2_n_neighbor_lanes,
                # The line search and residual pass each consume their sums before the next pass begins
                sph_entities=len(self.entities),
                exact_sum_slots=32 * len(self.entities),
                exact_sum_bins=3,
                **hash_grid_sizes(n_slots=math.prod(self._hash_grid_res)),
            ),
            values=dict(hash_grid=hash_grid_values),
            # Adjacent threads visit nearby particles in one environment. The same index in another environment can
            # belong to a different cell, so interleaving environments scatters neighbor reads.
            env_first={
                None: True,
                SPHState.envs_solve: False,
                (SPHState.envs_solve.sums.bins_unit, SPHState.solve_loop): None,
            },
            unused={DFSPH_SERIAL: has_exact_sums} if self.is_active else True,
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
                ),
                SPH_ERROR_CODE.INVALID_PARTICLE_STATE: lambda: "Non-finite SPH particle position or velocity.",
            },
        )
        if self.is_active:
            # TODO: Support per-particle density
            # The rest density the incompressibility solves target, that of the first particle as the particles store it
            density0 = float(gs.np_float(self._entities[0].material.rho))
            density_err_tol = self._max_density_error_percent * 0.01 * density0
            divergence_err_tol = 1.0 / self.substep_dt * self._max_divergence_error * 0.01 * density0
            if has_exact_sums:
                # Resolve the residual to 20 bits below tolerance. Work and squared corrections scale quadratically with
                # velocity, so retain another 32 bits below that unit for the divergence line search.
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
            # Calibrate the surface tension on a flat interface. In particle spacings, the layer under a surface
            # particle has one neighbor directly below it, four at sqrt(2), and four at sqrt(3). The negative Hessian of
            # the cubic kernel is g I + h xx^T at offset x. A cohesion coefficient k adds k g x. The normal force on the
            # layer must vanish. The first moment along either tangent must equal one, so that the force per unit length
            # transmitted across a cut of the surface is exactly sigma.
            radii = np.sqrt([1.0, 2.0, 3.0])
            layer = np.array([1.0, 4.0, 4.0])
            tangential = np.array([0.0, 2.0, 4.0])
            g = 0.75 * (2.0 - radii) ** 2 / (math.pi * radii)
            h = (-1.5 * (2.0 - radii) / math.pi - g) / radii**2
            traction = g * (1.0 + 5.0 * (radii - 1.0) * (2.0 - radii))
            k = -np.dot(layer, g + h) / np.dot(layer, traction)
            sheet_moment = 2.0 * traction[0] + 4.0 * traction[1]
            moment = k * (sheet_moment + np.dot(tangential, traction)) + np.dot(tangential, h)
            sheet_volume = (2.0 + 8.0 * (1.0 - math.sqrt(0.5)) ** 3) / math.pi
            # One embedded surface layer is missing the nine neighbors above it
            t = 1.0 - radii
            weights = (1.0 + t) ** 3 * (7.0 - 9.0 * t - 12.0 * t**2)
            below = np.dot(layer, weights)
            surface_weight = 4.0 * (weights[0] + weights[1]) + below

            # In a single layer the two normals cancel. Cohesion alone must transmit twice the surface tension across a
            # cut. Interpolate quadratically between a full surface, this sheet and an isolated pair. The pair
            # coefficient follows from the missing half-space integral per area, 31 R / 280.
            surface_cohesion = k / (moment * self._particle_size)
            sheet_cohesion = 2.0 / (sheet_moment * self._particle_size)
            pair_cohesion = 280.0 / (31.0 * self._support_radius)
            sheet_fraction = below / (surface_weight - weights[0])
            sheet_slope = (sheet_cohesion - surface_cohesion) / sheet_fraction
            curvature = (pair_cohesion - surface_cohesion - sheet_slope) / (1.0 - sheet_fraction)

            info_values = dict(
                boundary=dict(lower=self.boundary_lower, upper=self.boundary_upper, restitution=0.0),
                substep_dt=self.substep_dt,
                particle_size=self._particle_size,
                particle_volume=self._particle_volume,
                drop_diameter=(6.0 * self._particle_volume / math.pi) ** (1.0 / 3.0),
                sheet_volume=sheet_volume,
                # A square lattice of one layer contributes 0.700603283 at its centre. At half a spacing to each wall,
                # each cubic half-space must supply half the remaining volume.
                shear_scale=0.4875 / (self._particle_size * wall_weight),
                wall_radius=wall_radius,
                wall_w_norm=8.0 / np.pi / wall_radius**3,
                support_radius=self._support_radius,
                w_norm=8.0 / np.pi / self._support_radius**3,
                compression_weight=1.0 - 2.0 / math.pi,
                W_DIST_MIN=1e-5,
                viscosity_eps=viscosity_eps,
                # Integrating the missing half-space of the cubic kernel gives 31 R / 280 per unit area
                bulk_weight=surface_weight + below,
                surface_weight=surface_weight,
                wall_cohesion_weight=2.0 * below / (1.0 - sheet_volume),
                surface_cohesion=surface_cohesion,
                cohesion_linear=pair_cohesion - surface_cohesion - curvature,
                cohesion_quadratic=curvature,
                surface_stress_scale=1.0 / moment,
                density_err_tol=density_err_tol,
                divergence_err_tol=divergence_err_tol,
                impulse_compliance=impulse_compliance,
                PRESSURE_MOMENTUM=0.5,
                JACOBI_RELAXATION=0.5,
                DENSITY_STEP_MIN=0.125,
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

            # The explicit integration of the viscosity diverges past a timestep set by the largest eigenvalue of its
            # discrete operator (see 'func_task_compute_non_pressure_forces'). With particles one particle size apart, it
            # is 0.037 * support_radius**2 / mu on a regular lattice, and down to 0.025 with disordered particles. The
            # timestep is compared through its product with the viscosity, which is zero for an inviscid liquid.
            dt_mu_max = 0.025 * self._support_radius**2
            mu_max = max(entity.material.mu for entity in self._entities)
            if self.substep_dt * mu_max > dt_mu_max:
                gs.logger.warning(
                    f"The viscosity of SPH liquids may be unstable for substeps above {dt_mu_max / mu_max:.4g}s (currently "
                    f"{self.substep_dt:.4g}s). Consider reducing the timestep or 'mu', or increasing the particle size."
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
                        film = sph_state.boundary.film
                        if film.width is not None:
                            for array, value in (
                                (film.width, 0.0),
                                (film.drop_compression_speed, 0.0),
                                (film.boundaries_idx, -1),
                            ):
                                view = qd_to_torch(array, transpose=True, copy=False)
                                assign_indexed_tensor(view, mask, value)
                    elif particles_idx is None:
                        envs_mask = torch.zeros(solver.n_envs_, dtype=torch.bool, device=gs.device)
                        assign_indexed_tensor(envs_mask, indices_to_mask(envs_idx), value=True)
                        kernel_reset_pressure_and_film(envs_mask, sph_state)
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
                        kernel_clear_particles_pressure(particles_idx, envs_idx, sph_state)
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
        slip_length = -1.0 if material.slip_length is None else material.slip_length
        kernel_add_particles(
            particle_start,
            is_active,
            material.rho,
            inv_sound_speed_sq,
            material.mu,
            material.surface_tension,
            slip_length,
            pos,
            self.sph_state,
            self.sph_info,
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
                n_envs = min(n_workers, self.n_envs_ - i_b_start)
                self.advance_velocity(i_b_start, n_envs)
                kernel_copy_from_reordered(i_b_start, n_envs, self.sph_state)

    def advance_velocity(self, i_b_start: int, n_envs: int, boundaries_acc: qd.Tensor | None = None) -> None:
        """Advance particle velocities, accounting for wall acceleration in the hydrostatic pressure when available."""
        kernel_solve_divergence(
            i_b_start,
            n_envs,
            self._max_divergence_solver_iterations,
            self.sph_state.solve_loop.is_looping,
            boundaries_acc,
            self.sph_state,
            self.sph_info,
            self.sph_config,
        )
        kernel_compute_non_pressure_forces(
            i_b_start, n_envs, self._sim_state, self.sph_state, self.sph_info, self.sph_config, self._force_fields
        )
        kernel_solve_density(
            i_b_start,
            n_envs,
            self._max_density_solver_iterations,
            self.sph_state.solve_loop.is_looping,
            self.sph_state,
            self.sph_info,
            self.sph_config,
        )

    def substep_post_coupling(self):
        if self.is_active:
            kernel_advect_position(self.sph_state, self.sph_info)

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
def func_cohesive_weight(ratio: float):
    """Primitive of the radial cohesive force in units of 1 / (16 pi), equal to seven at one particle spacing."""
    t = 1.0 - ratio
    weight = qd.max(1.0 + t, 0.0) ** 3 * (7.0 - 9.0 * t - 12.0 * t**2)
    if t > 0.0:
        weight = weight + t**3 * (-16.0 + 60.0 * t + 48.0 * t**2)
    return weight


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
    weight = gs.qd_float(0.0)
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
                dist = offset.norm()
                volume = volume + particle_volume * func_cubic_kernel(dist, support_radius, w_norm)
                weight = weight + func_cohesive_weight(ratio=dist / particle_size)
                volume_grad = volume_grad + grad
                moment_gravity = moment_gravity + offset.dot(gravity) * grad
    if qd.static(N_LANES > 1):
        volume = qd_block_sum(volume, log2_n_lanes)
        weight = qd_block_sum(weight, log2_n_lanes)
        for i in qd.static(range(3)):
            volume_grad[i] = qd_block_sum(volume_grad[i], log2_n_lanes)
            moment_gravity[i] = qd_block_sum(moment_gravity[i], log2_n_lanes)
    return volume, volume_grad, moment_gravity, weight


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
def func_pressure_group_idx(i_p_: int, i_b: int, i_w: int, sph_state: SPHState, sph_info: SPHInfo):
    i_g = 0
    if sph_state.envs_solve.group_idx.shape[0] > 1 and sph_state.particles_reordered.is_active[i_p_, i_w]:
        i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
        i_e = sph_info.particles.entity_idx[i_p]
        i_g = sph_state.envs_solve.group_idx[i_e, i_b]
    return i_g


@qd.func
def func_pair_travel(
    offset_ij: qd.types.vector(3),
    vel_i: qd.types.vector(3),
    vel_j: qd.types.vector(3),
    dist_ij: float,
    sph_info: SPHInfo,
):
    vel_ij = vel_i - vel_j
    radius = qd.max(dist_ij, sph_info.W_DIST_MIN[None])
    travel = sph_info.substep_dt[None] * vel_ij.dot(offset_ij) / radius
    # Keep the tangent stiffness of a small acoustic disturbance. For fast motion the averaged gradient spans up to the
    # whole predicted displacement.
    return travel * qd.min(1.0, qd.abs(travel) / sph_info.particle_size[None])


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
    solve_density: qd.template() = False,
    include_self: qd.template() = False,
):
    """
    Visit sorted neighbors within the support radius, excluding the query particle by default.

    Each task receives the pair offset and distance. The density solve uses the same predicted radial displacement for
    the rate, diagonal and pressure impulse in every iteration. With several lanes per particle, each lane takes every
    'n_lanes'-th neighbor and the caller sums the results.
    """
    i_e = 0
    if qd.static(find_contacts):
        if sph_state.envs_solve.parent_idx.shape[0] > 1:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            i_e = sph_info.particles.entity_idx[i_p]
    pos_i = sph_state.particles_reordered.pos[i_p_, i_w]
    cell_i = func_hash_pos_to_cell(pos_i, sph_state.hash_grid)
    base = func_hash_wrap_cell(cell_i - 1, sph_state.hash_grid)
    mask = 0
    support_radius = sph_info.support_radius[None]
    support_radius_sq = support_radius * support_radius
    n_cells = qd.Vector.zero(gs.qd_int, 3)
    dist_lower = qd.Vector.zero(gs.qd_float, 3)
    dist_upper = qd.Vector.zero(gs.qd_float, 3)
    n_slots = 0
    if qd.static(find_contacts or include_self):
        n_cells = func_count_distinct_cells(3, sph_state.hash_grid)
    if qd.static(find_contacts):
        cell_size = sph_state.hash_grid.cell_size[None]
        dist_lower = pos_i - cell_i * cell_size
        dist_upper = cell_size - dist_lower
        n_slots = n_cells[0] * n_cells[1] * n_cells[2]
    else:
        mask = sph_state.neighbor_mask[i_p_, i_lane, i_w] & ((1 << 27) - 1)
        if qd.static(include_self):
            home = qd.min(n_cells - 1, 1)
            mask = mask | (1 << (9 * home[0] + 3 * home[1] + home[2]))
        n_slots = qd.cast(qd.math.popcnt(mask), gs.qd_int)
    for i_slot in range(n_slots):
        offset = qd.Vector.zero(gs.qd_int, 3)
        is_visited = True
        if qd.static(find_contacts):
            offset = qd.Vector(
                [i_slot // (n_cells[1] * n_cells[2]), i_slot // n_cells[2] % n_cells[1], i_slot % n_cells[2]]
            )
            # A short wrapped axis visits each slot once and cannot cull it by the distance to one image
            dist_cell = qd.select(
                n_cells < 3, 0.0, qd.select(offset == 0, dist_lower, qd.select(offset == 2, dist_upper, 0.0))
            )
            is_visited = dist_cell.norm_sqr() < support_radius_sq
        else:
            bit = qd.cast(qd.math.ffs(mask), gs.qd_int) - 1
            mask = mask & (mask - 1)
            offset = qd.Vector([bit // 9, bit // 3 % 3, bit % 3])
        if is_visited:
            i_s = func_hash_cell_to_slot(base + offset, sph_state.hash_grid)
            j_p_start = sph_state.hash_grid.slots_particle_start[i_s, i_b]
            n_particles_slot = sph_state.hash_grid.slots_n_particles[i_s, i_b]
            for i_chunk_ in range((n_particles_slot + n_lanes - 1 - i_lane) // n_lanes):
                j_p_ = j_p_start + i_chunk_ * n_lanes + i_lane
                offset_ij = pos_i - sph_state.particles_reordered.pos[j_p_, i_w]
                dist_sq = offset_ij.norm_sqr()
                if (qd.static(include_self) or i_p_ != j_p_) and dist_sq < support_radius_sq:
                    dist_ij = qd.sqrt(dist_sq)
                    if qd.static(find_contacts):
                        ret.cells = ret.cells | (1 << (offset[0] * 9 + offset[1] * 3 + offset[2]))
                        # Each pair is visited in both directions. Only the higher endpoint joins the groups
                        if i_e > 0:
                            j_p = sph_state.hash_grid.particles_idx[j_p_, i_b]
                            j_e = sph_info.particles.entity_idx[j_p]
                            if i_e > j_e:
                                func_join_pressure_groups(i_e, j_e, i_b, sph_state)
                    func_task(i_p_, j_p_, i_b, i_w, offset_ij, dist_ij, ret, sph_state, sph_info, solve_density)


@qd.kernel(fastcache=True)
def kernel_reorder_particles(sph_state: SPHState):
    func_hash_sort_particles(sph_state.particles.pos, sph_state.particles.is_active, sph_state.hash_grid)


@qd.kernel(fastcache=True)
def kernel_copy_from_reordered(i_b_start: int, n_envs: int, sph_state: SPHState):
    """Return contact displacements, velocities and pressure to the original particle order."""
    for i_w, i_p_ in qd.ndrange(n_envs, sph_state.particles.pos.shape[0]):
        i_b = i_b_start + i_w
        if sph_state.particles_reordered.is_active[i_p_, i_w]:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            sph_state.particles.pos[i_p, i_b] = sph_state.particles_reordered.pos[i_p_, i_w]
            sph_state.particles.vel[i_p, i_b] = sph_state.particles_reordered.vel[i_p_, i_w]
            sph_state.particles.p[i_p, i_b] = sph_state.particles_reordered.p[i_p_, i_w]


@qd.func
def func_task_compute_non_pressure_forces(
    i_p_: int,
    j_p_: int,
    i_b: int,
    i_w: int,
    offset_ij: qd.types.vector(3),
    dist_ij: float,
    ret: qd.template(),
    sph_state: SPHState,
    sph_info: SPHInfo,
    solve_density: qd.template() = False,
):
    j_p = sph_state.hash_grid.particles_idx[j_p_, i_b]
    mass_j = sph_info.particles.mass[j_p]

    volume = sph_info.particle_volume[None]
    spacing = sph_info.particle_size[None]
    rho_j = sph_state.particles_reordered.rho[j_p_, i_w]

    # Near one particle spacing, the attraction from |W'| increases as particles approach and amplifies spacing errors.
    # A positive slope there restores the spacing. In units of the particle spacing, the moments of |W'| weighted by x
    # and x (x - 1) (2 - x) are 3/4 and -3/20 in kernel units. A factor of five cancels the pressure of a uniform line.
    cohesion_j = sph_state.cohesion[j_p_, i_w]
    wetting = ret.wetting_i + sph_state.wetting_pressure[j_p_, i_w]
    stress_j = sph_state.capillary_stress[j_p_, i_w]
    # A right contact angle reflects the liquid across the wall. The two particles interact with each other's images at
    # the same distance, so their tangential forces cancel.
    reach = sph_info.support_radius[None]
    pos_sum = sph_state.particles_reordered.pos[i_p_, i_w] + sph_state.particles_reordered.pos[j_p_, i_w]
    lower = pos_sum - 2.0 * sph_info.boundary.lower[None]
    upper = pos_sum - 2.0 * sph_info.boundary.upper[None]
    n_lower = qd.select(lower < reach, 1, 0)
    counts = 1 + n_lower + qd.select(upper > -reach, 1, 0)
    force = qd.Vector.zero(gs.qd_float, 3)
    grad = qd.Vector.zero(gs.qd_float, 3)
    for i_image in range(counts[0] * counts[1] * counts[2]):
        offset, dist, stress = offset_ij, dist_ij, stress_j
        if i_image > 0:
            k = i_image // counts[0]
            index = qd.Vector([i_image % counts[0], k % counts[1], k // counts[1]])
            offset = qd.select(index == 0, offset_ij, qd.select(index <= n_lower, lower, upper))
            dist = offset.norm()
            stress = qd.select(index == 0, stress_j, -stress_j)
        if sph_info.W_DIST_MIN[None] < dist and dist < reach:
            direction = offset / dist
            ratio = dist / spacing
            kernel_grad = func_cubic_kernel_derivative(offset, reach, sph_info.w_norm[None], sph_info.W_DIST_MIN[None])
            if i_image == 0:
                grad = kernel_grad
            pair = (ret.cohesion_i + cohesion_j) * (1.0 + 5.0 * (ratio - 1.0) * (2.0 - ratio))
            # Apply the negative Hessian of the kernel through its radial and tangential eigenvalues
            radial = qd.select(ratio <= 1.0, 3.0 - 4.5 * ratio, -1.5 * (2.0 - ratio))
            radial = radial * sph_info.w_norm[None] / spacing**2
            tangent = -kernel_grad.dot(direction) / dist
            delta = ret.stress_i - stress
            force = (
                force
                + (pair + wetting) * kernel_grad
                + tangent * delta
                + (radial - tangent) * direction.dot(delta) * direction
            )
    ret.acc = ret.acc + volume**2 * force / ret.mass_i

    # Viscosity, normalized by twice the dimension plus two. The pair takes the mean of the viscosities and of the
    # densities of both particles, so that the forces between them cancel and the viscosity conserves momentum.
    viscosity_coef = 2 * (3 + 2)
    vel_offset_ij = (sph_state.particles_reordered.vel[i_p_, i_w] - sph_state.particles_reordered.vel[j_p_, i_w]).dot(
        offset_ij
    )
    mu_ij = 0.5 * (ret.mu_i + sph_info.particles.mu[j_p])
    rho_ij = 0.5 * (ret.rho_i + rho_j)
    ret.acc = ret.acc + (
        viscosity_coef * mu_ij * (mass_j / rho_ij) * vel_offset_ij / (dist_ij**2 + sph_info.viscosity_eps[None]) * grad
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
    for i_wp, i_lane in qd.ndrange(n_envs * sph_state.particles_reordered.pos.shape[0], N_LANES):
        n_particles = sph_state.particles_reordered.pos.shape[0]
        i_w, i_p_ = i_wp // n_particles, i_wp % n_particles
        i_b = i_b_start + i_w
        is_active = sph_state.particles_reordered.is_active[i_p_, i_w]
        # The parameters of the particle, read once for all its neighbors
        i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
        rho_i = sph_state.particles_reordered.rho[i_p_, i_w]
        ret = qd.Struct(
            acc=qd.Vector.zero(gs.qd_float, 3),
            mass_i=sph_info.particles.mass[i_p],
            cohesion_i=sph_state.cohesion[i_p_, i_w],
            wetting_i=sph_state.wetting_pressure[i_p_, i_w],
            stress_i=sph_state.capillary_stress[i_p_, i_w],
            mu_i=sph_info.particles.mu[i_p],
            rho_i=rho_i,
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
                func_task_compute_non_pressure_forces,
                n_lanes=N_LANES,
                include_self=True,
            )
        if qd.static(N_LANES > 1):
            for i in qd.static(range(3)):
                ret.acc[i] = qd_block_sum(ret.acc[i], sph_config.log2_n_neighbor_lanes)
        if is_active and i_lane == 0:
            acc = force_fields.func_add_acc(
                sph_info.gravity[i_b] + ret.acc,
                sph_state.particles_reordered.pos[i_p_, i_w],
                sph_state.particles_reordered.vel[i_p_, i_w],
                sim_state.t[i_b],
                i_p_,
            )
            # Neighbors still read the sorted velocities. Stage the prediction in the original order
            sph_state.particles.vel[i_p, i_b] = (
                sph_state.particles_reordered.vel[i_p_, i_w] + sph_info.substep_dt[None] * acc
            )


@qd.kernel(fastcache=True)
def kernel_advect_position(sph_state: SPHState, sph_info: SPHInfo):
    """Advance the position of the particles by their velocity, inside the boundary."""
    for i_p, i_b in qd.ndrange(*sph_state.particles.pos.shape, axes=(1, 0)):
        if sph_state.particles.is_active[i_p, i_b]:
            pos = sph_state.particles.pos[i_p, i_b]
            # A particle reaching a wall stops approaching it, as it does the moving boundaries (see
            # kernel_sph_boundary_contacts). The density solve holds the liquid off the wall only where the particle has
            # enough neighbors, which a particle carried ahead of the liquid lacks.
            approach_dist = 0.25 * sph_info.particle_size[None]
            is_near_lower = pos - sph_info.boundary.lower[None] < approach_dist
            is_near_upper = sph_info.boundary.upper[None] - pos < approach_dist
            vel = sph_state.particles.vel[i_p, i_b]
            vel_clamped = qd.select(is_near_lower, qd.max(vel, 0.0), qd.select(is_near_upper, qd.min(vel, 0.0), vel))
            pos_advected = pos + sph_info.substep_dt[None] * vel_clamped
            if not qd_isfinite(pos_advected) or not qd_isfinite(vel):
                qd.atomic_or(sph_state.errno[i_b], SPH_ERROR_CODE.INVALID_PARTICLE_STATE)
            pos_next, vel_next = func_impose_cube_boundary(pos_advected, vel_clamped, sph_info.boundary)
            sph_state.particles.pos[i_p, i_b] = pos_next
            sph_state.particles.vel[i_p, i_b] = vel_next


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
def func_pressure_gradient(offset: qd.types.vector(3), dist: float, travel: float, sph_info: SPHInfo):
    """Mean radial derivative of the occupied volume along the predicted motion."""
    # In particle spacings the cubic kernel is (2-x)_+^3 / (4 pi) - (1-x)_+^3 / pi. The compression term in
    # func_task_compute_rho adds to the coefficient of the inner cubic. Factor each divided difference up to its
    # cutoff to avoid subtracting nearly equal volumes at low speeds and recover the ordinary gradient at rest.
    grad = qd.Vector.zero(gs.qd_float, 3)
    if dist > sph_info.W_DIST_MIN[None]:
        spacing = sph_info.particle_size[None]
        x = dist / spacing
        y = qd.max(dist + travel, 0.0) / spacing
        span = qd.abs(y - x)
        a = 2.0 - x
        b = qd.max(2.0 - y, 0.0)
        outer = gs.qd_float(1.0)
        # Only separation can carry a neighbor out of support. A closing pair traverses the entire interval, even when
        # it starts arbitrarily close to the cutoff.
        if y > 2.0:
            outer = a / span
        u = qd.max(a - 1.0, 0.0)
        v = qd.max(b - 1.0, 0.0)
        inner = gs.qd_float(1.0)
        if span > 0.0:
            inner = qd.min(1.0, qd.max(u, v) / span)
        slope = (a**2 + a * b + b**2) * outer / (4.0 * qd.math.pi)
        slope = slope + inner * (sph_info.compression_weight[None] - 1.0 / qd.math.pi) * (u**2 + u * v + v**2)
        grad = -(slope / (spacing * dist)) * offset
    return grad


@qd.func
def func_task_compute_rho(
    i_p_: int,
    j_p_: int,
    i_b: int,
    i_w: int,
    offset_ij: qd.types.vector(3),
    dist_ij: float,
    ret: qd.template(),
    sph_state: SPHState,
    sph_info: SPHInfo,
    solve_density: qd.template() = False,
):
    support_radius, w_norm = sph_info.support_radius[None], sph_info.w_norm[None]
    particle_volume = sph_info.particle_volume[None]
    w_grad_ij = func_cubic_kernel_derivative(offset_ij, support_radius, w_norm, sph_info.W_DIST_MIN[None])
    weight = func_cubic_kernel(dist_ij, support_radius, w_norm)
    # Even at coincident centers a pair contributes just 2/pi of the rest density. Restore the missing fraction with the
    # cubic spline that leaves both the slope and the curvature unchanged at rest spacing. A quadratic term at that knot
    # interprets small shears as volume changes.
    ratio = dist_ij / sph_info.particle_size[None]
    ret.compression = ret.compression + sph_info.compression_weight[None] * qd.max(1.0 - ratio, 0.0) ** 3
    contribution = particle_volume * weight
    ret.volume = ret.volume + contribution
    ret.volume_sq = ret.volume_sq + contribution**2
    ret.cohesive_weight = ret.cohesive_weight + func_cohesive_weight(ratio)
    ret.pos_sum = ret.pos_sum + weight * sph_state.particles_reordered.pos[j_p_, i_w]
    ret.normal = ret.normal + particle_volume * w_grad_ij


@qd.func
def func_task_pressure_diagonal(
    i_p_: int,
    j_p_: int,
    i_b: int,
    i_w: int,
    offset_ij: qd.types.vector(3),
    dist_ij: float,
    ret: qd.template(),
    sph_state: SPHState,
    sph_info: SPHInfo,
    solve_density: qd.template() = False,
):
    vel = sph_state.particles_reordered.vel[i_p_, i_w] - sph_state.particles_reordered.vel[j_p_, i_w]
    grad = func_pressure_gradient(offset_ij, dist_ij, travel=0.0, sph_info=sph_info)
    weight = func_cubic_kernel(dist_ij, sph_info.support_radius[None], sph_info.w_norm[None])
    grad_j = weight * sph_state.inv_weight[j_p_, i_w] * sph_state.wall_grad[j_p_, i_w] - grad
    ret.grad_sq_sum = ret.grad_sq_sum + grad_j.norm_sqr()
    ret.normal = ret.normal + grad
    ret.rhodot = ret.rhodot + vel.dot(grad) + weight * sph_state.wall_rate[j_p_, i_w]
    ret.n_neighbors = ret.n_neighbors + 1


@qd.func
def func_initialize_pressure_solve(i_b_start: int, n_envs: int, sph_state: SPHState, solve_density: qd.template()):
    """Start all groups together, reusing the groups from the divergence solve for the density solve."""
    for i_g, i_w in qd.ndrange(sph_state.envs_solve.is_solving.shape[0], n_envs):
        i_b = i_b_start + i_w
        sph_state.envs_solve.density_step[i_g, i_b] = 1.0
        sph_state.envs_solve.is_solving[i_g, i_b] = True
        if qd.static(not solve_density):
            sph_state.envs_solve.n_active_particles[i_g, i_b] = 0
            sph_state.envs_solve.parent_idx[i_g, i_b] = i_g
        if i_g == 0 and i_w == 0:
            sph_state.solve_loop.n_passes[None] = 0
            sph_state.solve_loop.is_looping[()] = 1


@qd.kernel(graph=True, fastcache=True)
def kernel_solve_divergence(
    i_b_start: int,
    n_envs: int,
    max_iters: int,
    is_looping: qd.types.ndarray(qd.i32, ndim=0),
    boundaries_acc: qd.Tensor | None,
    sph_state: SPHState,
    sph_info: SPHInfo,
    sph_config: qd.template(),
):
    """
    Compute density, the color gradient and the pressure factor for divergence-free smoothed particle hydrodynamics
    (DFSPH) on the sorted particles, then correct the divergence.

    All particles need their kernel normalizers before the second pass builds the diagonal of the pressure system and
    measures the initial divergence.
    """
    # The hash grid packs the active particles first. Each worker gathers one environment in that order
    for i_w, i_p_ in qd.ndrange(n_envs, sph_state.particles.pos.shape[0]):
        i_b = i_b_start + i_w
        is_active = i_p_ < sph_state.hash_grid.n_particles[i_b]
        sph_state.particles_reordered.is_active[i_p_, i_w] = is_active
        if is_active:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            sph_state.particles_reordered.pos[i_p_, i_w] = sph_state.particles.pos[i_p, i_b]
            sph_state.particles_reordered.vel[i_p_, i_w] = sph_state.particles.vel[i_p, i_b]
            sph_state.particles_reordered.p[i_p_, i_w] = sph_state.particles.p[i_p, i_b]

    func_initialize_pressure_solve(i_b_start, n_envs, sph_state, solve_density=False)

    # On GPU, the lanes of a subgroup tile take a particle together (see func_for_all_neighbors)
    N_LANES = qd.static(2**sph_config.log2_n_neighbor_lanes)
    for i_wp, i_lane in qd.ndrange(n_envs * sph_state.particles_reordered.pos.shape[0], N_LANES):
        n_particles = sph_state.particles_reordered.pos.shape[0]
        i_w, i_p_ = i_wp // n_particles, i_wp % n_particles
        i_b = i_b_start + i_w
        is_active = sph_state.particles_reordered.is_active[i_p_, i_w]
        # The color gradient is the sum of the kernel gradients that the DFSPH factor takes
        ret = qd.Struct(
            volume=gs.qd_float(0.0),
            volume_sq=gs.qd_float(0.0),
            compression=gs.qd_float(0.0),
            cohesive_weight=gs.qd_float(0.0),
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
            # Each lane visits the same neighbors in every pass. Lane zero writes its mask with the support flags below
            if i_lane != 0:
                sph_state.neighbor_mask[i_p_, i_lane, i_w] = ret.cells
        if qd.static(N_LANES > 1):
            ret.compression = qd_block_sum(ret.compression, sph_config.log2_n_neighbor_lanes)
            ret.volume = qd_block_sum(ret.volume, sph_config.log2_n_neighbor_lanes)
            ret.volume_sq = qd_block_sum(ret.volume_sq, sph_config.log2_n_neighbor_lanes)
            ret.cohesive_weight = qd_block_sum(ret.cohesive_weight, sph_config.log2_n_neighbor_lanes)
            for i in qd.static(range(3)):
                ret.normal[i] = qd_block_sum(ret.normal[i], sph_config.log2_n_neighbor_lanes)
                ret.pos_sum[i] = qd_block_sum(ret.pos_sum[i], sph_config.log2_n_neighbor_lanes)
        pos = sph_state.particles_reordered.pos[i_p_, i_w]
        gravity = sph_info.gravity[i_b]
        wall_volume, domain_grad, wall_moment_gravity, domain_weight = func_wall_volume(
            i_lane,
            pos,
            gravity,
            sph_info,
            sph_config,
            log2_n_lanes=sph_config.log2_n_neighbor_lanes,
            is_needed=is_active,
        )
        if is_active and i_lane == 0:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            # The particle itself weighs into its density by the kernel at distance 0
            w_self = sph_info.w_norm[None]
            rho0 = sph_info.particles.rho0[i_p]
            liquid_volume = sph_info.particle_volume[None] * w_self + ret.volume
            inv_weight = sph_info.particle_volume[None] / liquid_volume
            # A patch of a free surface needs two neighbors. Count their joint support without self-pairs, reaching full
            # coverage when two neighbors together provide the weight at the rest spacing.
            rest = 0.25 * sph_info.particle_volume[None] * w_self
            pair_volume = 2.0 * (ret.volume**2 - ret.volume_sq)
            coverage = qd.min(1.0, ret.volume / rest, qd.sqrt(qd.max(0.0, pair_volume)) / rest)
            # Domain walls reflect a complete lattice so a flat free surface stays in equilibrium. The area wetted on a
            # solid grows from zero for an isolated particle to the full area under one liquid layer, with zero slope at
            # both limits.
            span = sph_info.sheet_volume[None] - sph_info.particle_volume[None] * w_self
            fraction = qd.min(1.0, ret.volume / span)
            wetted = fraction**2 * (3.0 - 2.0 * fraction)
            # Complete a domain face with the missing lattice. Only the wet part of a solid bears pressure
            wall_volume = coverage * wall_volume
            wall_volume_grad = coverage * domain_grad
            wall_moment_gravity = coverage * wall_moment_gravity
            solid_grad = qd.Vector.zero(gs.qd_float, 3)
            solid_weight = gs.qd_float(0.0)
            is_film = False
            if qd.static(sph_config.has_boundary):
                solid_volume = sph_state.boundary.volume[i_p, i_w]
                solid_grad = sph_state.boundary.volume_grad[i_p, i_w]
                solid_weight = sph_info.wall_cohesion_weight[None] * solid_volume
                wall_volume = wall_volume + wetted * solid_volume
                # The contact solve carries compression across a thin layer. Project its flow using liquid neighbors
                # alone where at least half the area is wetted.
                is_film = sph_state.boundary.is_film[i_p, i_w] != 0 and fraction >= 0.5
                sph_state.boundary.is_film[i_p, i_w] = is_film
                if not is_film:
                    wall_volume_grad = wall_volume_grad + wetted * solid_grad
                    wall_moment_gravity = wall_moment_gravity + wetted * sph_state.boundary.moment_gravity[i_p, i_w]
            rho = (liquid_volume + wall_volume + ret.compression) * rho0
            sph_state.particles_reordered.rho[i_p_, i_w] = rho
            surface_normal = domain_grad + wetted * solid_grad + ret.normal
            weight = ret.cohesive_weight + domain_weight + wetted * solid_weight
            tension = sph_info.particles.surface_tension[i_p]
            plane = sph_info.surface_weight[None]
            exposed = qd.math.clamp((sph_info.bulk_weight[None] - weight) / 7.0, 0.0, 1.0)
            sparse = qd.math.clamp((plane - weight) / (plane - 7.0), 0.0, 1.0)
            slope = exposed * sph_info.surface_cohesion[None] + sparse * (
                sph_info.cohesion_linear[None] + sparse * sph_info.cohesion_quadratic[None]
            )
            sph_state.cohesion[i_p_, i_w] = tension * slope
            # Extend the color field across each domain face up to a right contact angle
            support_radius = sph_info.support_radius[None]
            dist_near = qd.min(pos - sph_info.boundary.lower[None], sph_info.boundary.upper[None] - pos)
            is_near_boundary = dist_near.min() < support_radius
            if is_near_boundary:
                lower = qd.min(surface_normal, ret.normal)
                upper = qd.max(surface_normal, ret.normal)
                surface_normal = qd.select(
                    dist_near < support_radius, qd.max(lower, qd.min(upper, 0.0)), surface_normal
                )
            # A single neighbor at one spacing gives |grad W| V = 3/(4 pi d). The area of a free surface is unresolved
            # there. Let the cohesive potential take over continuously as the support thins.
            length = surface_normal.norm()
            pair = 0.75 * sph_info.w_norm[None] * sph_info.particle_volume[None] / sph_info.particle_size[None]
            area = qd.math.clamp(2.0 * (length / pair - 1.0), 0.0, 1.0)
            scale = sph_info.surface_stress_scale[None] * tension * area
            stress = scale * surface_normal / qd.max(pair, length)
            sph_state.capillary_stress[i_p_, i_w] = stress
            # A change in the neighbor weight also changes the area of solid wetted by that particle. Include the
            # derivative in the equal and opposite liquid pair impulses.
            derivative = 6.0 * fraction * (1.0 - fraction) / span
            work = tension * slope * solid_weight / (16.0 * qd.math.pi) - stress.dot(solid_grad)
            sph_state.wetting_pressure[i_p_, i_w] = derivative * work

            if qd.static(sph_config.has_boundary):
                if sph_state.boundary.surface_dist[i_p, i_w] < support_radius + sph_info.particle_size[None]:
                    is_near_boundary = True
            # A resolved interior sample has full support on both sides. A one-sided stencil, even if compressed,
            # borders air. Use the same gradient as the surface stress.
            is_interior = is_film or (
                length < pair and liquid_volume + wall_volume > 0.5 * (1.0 + sph_info.sheet_volume[None])
            )
            mask = ret.cells | qd.select(is_near_boundary, 1 << 27, 0)
            sph_state.neighbor_mask[i_p_, 0, i_w] = mask | qd.select(is_interior, 1 << 29, 0)
            sph_state.inv_weight[i_p_, i_w] = inv_weight
            sph_state.wall_grad[i_p_, i_w] = wall_volume_grad
            # Positions stay fixed through both solves. Extrapolate the body force once from the same weighted centroid
            # that supplies the wall pressure, including the particle itself.
            sph_state.wall_moment_gravity[i_p_, i_w] = wall_moment_gravity
            pos_sum = ret.pos_sum + w_self * pos
            if qd.static(boundaries_acc is not None):
                # Hydrostatic pressure is relative to the wall. Several boundaries need not accelerate together, so only
                # a single boundary defines a common frame here.
                boundaries_idx = sph_state.boundary.boundaries_idx[i_p, i_w]
                i_bd = boundaries_idx[0]
                if 0 <= i_bd < boundaries_acc.shape[0] and boundaries_idx[1] == -1:
                    gravity = gravity - boundaries_acc[i_bd, i_b]
            sph_state.wall_head[i_p_, i_w] = gravity.dot(pos - pos_sum * inv_weight)
            rate = sph_state.particles_reordered.vel[i_p_, i_w].dot(wall_volume_grad)
            if qd.static(sph_config.has_boundary):
                # Near the support edge the integrated wall volume can round to zero. Test the distance once so the
                # divergence solve and its pressure work agree on which particles need wall compliance.
                is_in_support = sph_state.boundary.surface_dist[i_p, i_w] < sph_info.wall_radius[None]
                pressure_coverage = qd.select(is_in_support and not is_film, wetted, 0.0)
                sph_state.boundary.pressure_coverage[i_p, i_w] = pressure_coverage
                rate = rate - pressure_coverage * sph_state.boundary.vel_flux[i_p, i_w]
            sph_state.wall_rate[i_p_, i_w] = inv_weight * rate

    # Resolve each connected component once per entity. Other threads still follow the parent links
    for i_e, i_w in qd.ndrange(sph_state.envs_solve.parent_idx.shape[0], n_envs):
        i_b = i_b_start + i_w
        i_g = sph_state.envs_solve.parent_idx[i_e, i_b]
        if i_g < i_e:
            # Parents have smaller indices, so at most i_g edges remain
            for _ in range(i_g):
                i_g = sph_state.envs_solve.parent_idx[i_g, i_b]
        sph_state.envs_solve.group_idx[i_e, i_b] = i_g

    for i_wp, i_lane in qd.ndrange(n_envs * sph_state.particles_reordered.pos.shape[0], N_LANES):
        n_particles = sph_state.particles_reordered.pos.shape[0]
        i_w, i_p_ = i_wp // n_particles, i_wp % n_particles
        i_b = i_b_start + i_w
        is_active = sph_state.particles_reordered.is_active[i_p_, i_w]
        ret = qd.Struct(
            normal=qd.Vector.zero(gs.qd_float, 3),
            grad_sq_sum=gs.qd_float(0.0),
            rhodot=gs.qd_float(0.0),
            n_neighbors=0,
        )
        if is_active:
            func_for_all_neighbors(
                i_p_, i_b, i_w, i_lane, ret, sph_state, sph_info, func_task_pressure_diagonal, n_lanes=N_LANES
            )
        if qd.static(N_LANES > 1):
            ret.grad_sq_sum = qd_block_sum(ret.grad_sq_sum, sph_config.log2_n_neighbor_lanes)
            ret.rhodot = qd_block_sum(ret.rhodot, sph_config.log2_n_neighbor_lanes)
            ret.n_neighbors = qd_block_sum(ret.n_neighbors, sph_config.log2_n_neighbor_lanes)
            for i in qd.static(range(3)):
                ret.normal[i] = qd_block_sum(ret.normal[i], sph_config.log2_n_neighbor_lanes)
        if is_active and i_lane == 0:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            w_self = func_cubic_kernel(0.0, sph_info.support_radius[None], sph_info.w_norm[None])
            wall_volume_grad = sph_state.wall_grad[i_p_, i_w]
            i_g = func_pressure_group_idx(i_p_, i_b, i_w, sph_state, sph_info)
            qd.atomic_add(sph_state.envs_solve.n_active_particles[i_g, i_b], 1)
            share_self = w_self * sph_state.inv_weight[i_p_, i_w]
            grad_sum = ret.normal + (1.0 + share_self) * wall_volume_grad
            factor_denom = ret.grad_sq_sum + grad_sum.norm_sqr()
            # A negative factor denotes a pressure degree of freedom. Unsupported particles keep zero
            factor = gs.qd_float(0.0)
            has_support = ret.n_neighbors > 0
            if has_support and factor_denom > sph_info.FACTOR_EPS[None]:
                factor = -1.0 / factor_denom
            else:
                sph_state.particles_reordered.p[i_p_, i_w] = 0.0
            sph_state.particles_reordered.dfsph_factor[i_p_, i_w] = factor
            if (
                sph_state.neighbor_mask[i_p_, 0, i_w] & (1 << 29) == 0
                and ret.n_neighbors < sph_info.MIN_NEIGHBORS[None]
                and sph_state.particles_reordered.rho[i_p_, i_w] < sph_info.particles.rho0[i_p]
            ):
                sph_state.neighbor_mask[i_p_, 0, i_w] = sph_state.neighbor_mask[i_p_, 0, i_w] | (1 << 28)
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
    func_solve_incompressibility(
        i_b_start, n_envs, max_iters, is_looping, sph_state, sph_info, sph_config, solve_density=False
    )


@qd.func
def func_task_compute_density_rate(
    i_p_: int,
    j_p_: int,
    i_b: int,
    i_w: int,
    offset_ij: qd.types.vector(3),
    dist_ij: float,
    ret: qd.template(),
    sph_state: SPHState,
    sph_info: SPHInfo,
    solve_density: qd.template() = False,
):
    vel_ij = ret.vel_i - sph_state.particles_reordered.vel[j_p_, i_w]
    travel = gs.qd_float(0.0)
    if qd.static(solve_density):
        travel = func_pair_travel(
            offset_ij, ret.vel_pred_i, sph_state.particles_reordered.vel_pred[j_p_, i_w], dist_ij, sph_info
        )
    grad = func_pressure_gradient(offset_ij, dist_ij, travel, sph_info)
    ret.rhodot = ret.rhodot + vel_ij.dot(grad)
    wall_rate_j = sph_state.wall_rate[j_p_, i_w]
    if wall_rate_j != 0.0:
        weight = func_cubic_kernel(dist_ij, sph_info.support_radius[None], sph_info.w_norm[None])
        ret.rhodot = ret.rhodot + weight * wall_rate_j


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
    for i_wp, i_lane in qd.ndrange(n_envs * sph_state.particles_reordered.pos.shape[0], N_LANES):
        n_particles = sph_state.particles_reordered.pos.shape[0]
        i_w, i_p_ = i_wp // n_particles, i_wp % n_particles
        i_b = i_b_start + i_w
        # The pass counter advances here, where no thread reads it (see func_update_convergence)
        if i_p_ == 0 and i_w == 0 and i_lane == 0:
            sph_state.solve_loop.n_passes[None] = sph_state.solve_loop.n_passes[None] + 1
        i_g = func_pressure_group_idx(i_p_, i_b, i_w, sph_state, sph_info)
        is_in_solve = sph_state.envs_solve.is_solving[i_g, i_b] and sph_state.particles_reordered.is_active[i_p_, i_w]
        vel_i = qd.Vector.zero(gs.qd_float, 3)
        vel_pred_i = qd.Vector.zero(gs.qd_float, 3)
        if is_in_solve:
            vel_i = sph_state.particles_reordered.vel[i_p_, i_w]
            if qd.static(solve_density):
                vel_pred_i = sph_state.particles_reordered.vel_pred[i_p_, i_w]
        ret = qd.Struct(rhodot=gs.qd_float(0.0), vel_i=vel_i, vel_pred_i=vel_pred_i)
        if is_in_solve:
            func_for_all_neighbors(
                i_p_,
                i_b,
                i_w,
                i_lane,
                ret,
                sph_state,
                sph_info,
                func_task_compute_density_rate,
                n_lanes=N_LANES,
                solve_density=solve_density,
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
    rhodot = rhodot_neighbors + sph_state.particles_reordered.vel[i_p_, i_w].dot(wall_volume_grad)
    coverage = gs.qd_float(0.0)
    if qd.static(sph_config.has_boundary):
        coverage = sph_state.boundary.pressure_coverage[i_p, i_w]
        rhodot = rhodot - coverage * sph_state.boundary.vel_flux[i_p, i_w]
    w_self = func_cubic_kernel(dist=0.0, support_radius=sph_info.support_radius[None], w_norm=sph_info.w_norm[None])
    rhodot = rhodot + w_self * sph_state.wall_rate[i_p_, i_w]
    rho0 = sph_info.particles.rho0[i_p]
    err = gs.qd_float(0.0)
    if qd.static(solve_density):
        rho_rel_next = sph_state.particles_reordered.rho[i_p_, i_w] / rho0 + sph_info.substep_dt[None] * rhodot
        sph_state.particles_reordered.dfsph_source[i_p_, i_w] = rho_rel_next

        # The stiffness accumulated by the density solve is carried over from one substep to the next, so the iterations
        # update it in both directions: they take back the part the liquid no longer needs, and clamp it so that the
        # pressure never pulls the liquid together. The update is relaxed (see JACOBI_RELAXATION in SPHInfo).
        kappa = -sph_state.particles_reordered.p[i_p_, i_w] / rho0
        # p = rho0 * c^2 * (rho_rel_next - 1) in the compressed liquid
        err_rel = rho_rel_next - 1.0 + kappa * sph_info.particles.inv_sound_speed_sq[i_p]
        dkappa = (
            sph_state.envs_solve.density_step[i_g, i_b]
            * sph_info.JACOBI_RELAXATION[None]
            * err_rel
            * sph_state.particles_reordered.dfsph_factor[i_p_, i_w]
        )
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
        if sph_state.neighbor_mask[i_p_, 0, i_w] & (1 << 28) != 0:
            rhodot = 0.0
        # A moving surface contributes an externally imposed rate which the particles cannot cancel when squeezed
        # between opposing surfaces. Regularize only the wall contribution to the divergence solve. A free liquid
        # constraint still cancels compression in one projection.
        compliance = gs.qd_float(0.0)
        relaxation = gs.qd_float(1.0)
        if coverage > 0.0:
            compliance = sph_info.impulse_compliance[None] / sph_info.substep_dt[None] ** 2
            relaxation = sph_info.JACOBI_RELAXATION[None]
        rhodot = rhodot + compliance * kappa
        sph_state.particles_reordered.dfsph_source[i_p_, i_w] = rhodot
        factor = sph_state.particles_reordered.dfsph_factor[i_p_, i_w]
        factor = factor / (1.0 - factor * compliance)
        change = relaxation * rhodot * factor
        # In a filled stencil incompressibility also forbids opening a void. Solve for a signed velocity correction
        # there, without allowing tension in the density law.
        if sph_state.neighbor_mask[i_p_, 0, i_w] & (1 << 29) == 0:
            change = qd.min(kappa + change, 0.0) - kappa
            if kappa >= 0.0:
                rhodot = qd.max(rhodot, 0.0)
        sph_state.particles_kappa_reordered[i_p_, i_w] = change
        err = rho0 * qd.abs(rhodot)
    if sph_state.particles_reordered.dfsph_factor[i_p_, i_w] < 0.0:
        if qd.static(sph_config.has_exact_sums):
            func_exact_sum_add(i_s=32 * i_g + (i_p_ & 31), i_b=i_b, value=err, exact_sums=sph_state.envs_solve.sums)
        else:
            qd.atomic_add(sph_state.envs_solve.err_sum[i_g, i_b], err)


@qd.kernel(graph=True, fastcache=True)
def kernel_solve_density(
    i_b_start: int,
    n_envs: int,
    max_iters: int,
    is_looping: qd.types.ndarray(qd.i32, ndim=0),
    sph_state: SPHState,
    sph_info: SPHInfo,
    sph_config: qd.template(),
):
    """
    Copy the predicted velocities into neighbor order and solve for density.

    Every environment takes part in the density solve that follows (see func_update_convergence). The warm start of
    that solve applies part of the pressure carried over from the previous substep to every particle (see
    WARM_START_SCALE in SPHInfo). The density of a particle at rest deep in the liquid sits on either side of its rest
    value, so warm-starting the compressed particles alone would drop the pressure of about half of them to zero, against
    neighbors keeping it, and the pressure gradient between them would shake the liquid.
    """
    func_initialize_pressure_solve(i_b_start, n_envs, sph_state, solve_density=True)
    for i_w, i_p_ in qd.ndrange(n_envs, sph_state.particles_reordered.pos.shape[0]):
        i_b = i_b_start + i_w
        if sph_state.particles_reordered.is_active[i_p_, i_w]:
            dt = sph_info.substep_dt[None]
            # The density solve corrects a density error over the substep, which turns the DFSPH factor of the
            # divergence solve, a velocity correction per density rate, into an acceleration per density error. The
            # linear equation of state adds the compliance to the pressure diagonal.
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            vel = sph_state.particles.vel[i_p, i_b]
            if qd.static(sph_config.has_boundary):
                # Include existing wall contacts in the motion used to integrate the pair gradients. A pressure impulse
                # can unload this reaction on the first iteration.
                normal = sph_state.boundary.contact_normal[i_p, i_w]
                speed = -qd.min(vel.dot(normal), 0.0)
                vel = vel + speed * normal
                sph_state.boundary.contact_speed[i_p, i_w] = speed
                sph_state.particles.vel[i_p, i_b] = vel
                sph_state.boundary.vel_flux[i_p, i_w] = (
                    sph_state.boundary.vel_flux[i_p, i_w] + dt * sph_state.boundary.accel_flux[i_p, i_w]
                )
            sph_state.particles_reordered.vel[i_p_, i_w] = vel
            sph_state.particles_reordered.vel_pred[i_p_, i_w] = vel
            inv_sound_speed_sq = sph_info.particles.inv_sound_speed_sq[i_p]
            factor = sph_state.particles_reordered.dfsph_factor[i_p_, i_w]
            sph_state.particles_reordered.dfsph_factor[i_p_, i_w] = factor / (dt**2 - factor * inv_sound_speed_sq)

            rho0 = sph_info.particles.rho0[i_p]
            # Only unload the previous pressure where the density no longer supports it. A new compression still needs
            # the velocity predictor before applying pressure, or the same correction can be counted twice.
            pressure = sph_state.particles_reordered.p[i_p_, i_w]
            strain = sph_state.particles_reordered.rho[i_p_, i_w] - rho0
            residual = strain - pressure * inv_sound_speed_sq
            p = qd.max(
                0.0,
                sph_info.WARM_START_SCALE[None] * pressure
                - sph_info.JACOBI_RELAXATION[None]
                * sph_state.particles_reordered.dfsph_factor[i_p_, i_w]
                * qd.min(residual, 0.0),
            )
            sph_state.particles_reordered.p[i_p_, i_w] = p
            sph_state.particles_kappa_reordered[i_p_, i_w] = -p / rho0
    func_solve_incompressibility(
        i_b_start, n_envs, max_iters, is_looping, sph_state, sph_info, sph_config, solve_density=True
    )


@qd.func
def func_task_solver_iteration(
    i_p_: int,
    j_p_: int,
    i_b: int,
    i_w: int,
    offset_ij: qd.types.vector(3),
    dist_ij: float,
    ret: qd.template(),
    sph_state: SPHState,
    sph_info: SPHInfo,
    solve_density: qd.template() = False,
):
    # The stiffness already holds the inverse of the density, which is the same for every particle of a liquid
    kappa_j = sph_state.particles_kappa_reordered[j_p_, i_w]
    kappa_ij = ret.kappa_i + kappa_j
    weight = gs.qd_float(0.0)
    if ret.is_near_boundary or ret.is_warm_start:
        weight = func_cubic_kernel(dist_ij, sph_info.support_radius[None], sph_info.w_norm[None])
        ret.kappa_sum = ret.kappa_sum + weight * kappa_j
    if qd.abs(kappa_ij) > 0.0 or ret.is_warm_start:
        travel = gs.qd_float(0.0)
        if qd.static(solve_density):
            travel = func_pair_travel(
                offset_ij, ret.vel_pred_i, sph_state.particles_reordered.vel_pred[j_p_, i_w], dist_ij, sph_info
            )
        grad = func_pressure_gradient(offset_ij, dist_ij, travel, sph_info)
        ret.dv = ret.dv + ret.dv_scale * kappa_ij * grad
        if ret.is_warm_start:
            grad_j = weight * sph_state.inv_weight[j_p_, i_w] * sph_state.wall_grad[j_p_, i_w] - grad
            ret.normal = ret.normal + grad
            ret.grad_sq_sum = ret.grad_sq_sum + grad_j.norm_sqr()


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
    for i_wp, i_lane in qd.ndrange(n_envs * sph_state.particles_reordered.pos.shape[0], N_LANES):
        n_particles = sph_state.particles_reordered.pos.shape[0]
        i_w, i_p_ = i_wp // n_particles, i_wp % n_particles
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
        i_g = func_pressure_group_idx(i_p_, i_b, i_w, sph_state, sph_info)
        is_in_solve = sph_state.envs_solve.is_solving[i_g, i_b] and sph_state.particles_reordered.is_active[i_p_, i_w]
        dv_scale = gs.qd_float(1.0)
        if qd.static(solve_density):
            dv_scale = sph_info.substep_dt[None]
        kappa_i = sph_state.particles_kappa_reordered[i_p_, i_w]
        # The neighbors weigh the stiffness of the walls near them alone (see 'neighbor_mask')
        is_near_boundary = sph_state.neighbor_mask[i_p_, 0, i_w] & (1 << 27) != 0
        vel_pred_i = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(solve_density):
            if is_in_solve:
                vel_pred_i = sph_state.particles_reordered.vel_pred[i_p_, i_w]
        ret = qd.Struct(
            dv=qd.Vector.zero(gs.qd_float, 3),
            kappa_i=kappa_i,
            is_warm_start=is_warm_start,
            grad_sq_sum=gs.qd_float(0.0),
            normal=qd.Vector.zero(gs.qd_float, 3),
            dv_scale=dv_scale,
            is_near_boundary=is_near_boundary,
            kappa_sum=gs.qd_float(0.0),
            vel_pred_i=vel_pred_i,
        )
        if is_in_solve:
            func_for_all_neighbors(
                i_p_,
                i_b,
                i_w,
                i_lane,
                ret,
                sph_state,
                sph_info,
                func_task_solver_iteration,
                n_lanes=N_LANES,
                solve_density=solve_density,
            )
        if qd.static(N_LANES > 1):
            if qd.static(solve_density):
                if is_warm_start:
                    ret.grad_sq_sum = qd_block_sum(ret.grad_sq_sum, sph_config.log2_n_neighbor_lanes)
                    for i in qd.static(range(3)):
                        ret.normal[i] = qd_block_sum(ret.normal[i], sph_config.log2_n_neighbor_lanes)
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
            if qd.static(solve_density):
                if is_warm_start and sph_state.particles_reordered.dfsph_factor[i_p_, i_w] < 0.0:
                    # The divergence diagonal uses the current positions. Assemble the density diagonal with the
                    # pressure gradient sampled along the predictor, once on the warm start.
                    share = w_self * sph_state.inv_weight[i_p_, i_w]
                    grad_sum = ret.normal + (1.0 + share) * sph_state.wall_grad[i_p_, i_w]
                    diag = ret.grad_sq_sum + grad_sum.norm_sqr()
                    inv_sound_speed_sq = sph_info.particles.inv_sound_speed_sq[i_p]
                    sph_state.particles_reordered.dfsph_factor[i_p_, i_w] = -1.0 / (
                        diag * dv_scale**2 + inv_sound_speed_sq
                    )
            kappa_wall = ret.kappa_sum * sph_state.inv_weight[i_p_, i_w]
            wall_dv = qd.Vector.zero(gs.qd_float, 3)
            # A drop without a pressure constraint has no hydrostatic column to extend into the wall. Extrapolating
            # gravity there would pull it back toward an overhead surface as it separates.
            has_hydrostatic_load = is_warm_start and sph_state.particles_reordered.dfsph_factor[i_p_, i_w] < 0.0
            if has_hydrostatic_load:
                kappa_wall = kappa_wall - sph_state.wall_head[i_p_, i_w]
                wall_dv = -sph_state.wall_moment_gravity[i_p_, i_w]
            wall_volume_grad = sph_state.wall_grad[i_p_, i_w]
            wall_dv = wall_dv + (kappa_i + kappa_wall) * wall_volume_grad
            vel = sph_state.particles_reordered.vel[i_p_, i_w]
            proposed = vel + ret.dv + dv_scale * wall_dv
            coverage = gs.qd_float(0.0)
            if qd.static(sph_config.has_boundary):
                coverage = sph_state.boundary.pressure_coverage[i_p, i_w]
                impulse_scale = dv_scale * sph_info.particles.mass[i_p] * coverage
                impulse_coef = impulse_scale * (kappa_i + kappa_wall)
                if qd.static(solve_density):
                    sph_state.boundary.impulse_coef[i_p, i_w] = sph_state.boundary.impulse_coef[i_p, i_w] - impulse_coef
                    if has_hydrostatic_load:
                        sph_state.boundary.impulse_gravity_coef[i_p, i_w] = impulse_scale
                else:
                    sph_state.boundary.divergence_impulse_coef[i_p, i_w] = impulse_coef
            if qd.static(solve_density):
                if qd.static(sph_config.has_boundary):
                    # Solve the unilateral point constraint together with pressure. A neighbor must see a particle that
                    # has already hit a wall stop. Let go of the reaction as the pressure rises.
                    normal = sph_state.boundary.contact_normal[i_p, i_w]
                    if normal.norm_sqr() > 0.0:
                        speed = sph_state.boundary.contact_speed[i_p, i_w]
                        delta = -qd.min(speed, proposed.dot(normal))
                        proposed = proposed + delta * normal
                        sph_state.boundary.contact_speed[i_p, i_w] = speed + delta
                sph_state.particles_reordered.vel[i_p_, i_w] = proposed
                rate = proposed.dot(wall_volume_grad)
                if qd.static(sph_config.has_boundary):
                    rate = rate - coverage * sph_state.boundary.vel_flux[i_p, i_w]
                sph_state.wall_rate[i_p_, i_w] = sph_state.inv_weight[i_p_, i_w] * rate
                # Each density pass adds -kappa_i * rho0 to the pressure because dfsph_factor includes a factor of
                # -1/rho0. Their sum is the pressure that enforces incompressibility. The warm start applies the
                # accumulated pressure once (see kernel_solve_density).
                if not is_warm_start:
                    rho0 = sph_info.particles.rho0[i_p]
                    sph_state.particles_reordered.p[i_p_, i_w] = (
                        sph_state.particles_reordered.p[i_p_, i_w] - kappa_i * rho0
                    )
            else:
                # The compression gradient is the negative adjoint of the velocity response in the bulk. Measure both
                # terms in particle spacings per second so the reduction resolves small impulses independently of the
                # world scale. Keep the trial velocity in particle order and the accepted velocity in cell order until
                # the reduction determines the step length. Each active particle owns one slot in each ordering.
                sph_state.particles.vel[i_p, i_b] = proposed
                scale = 1.0 / sph_info.particle_size[None] ** 2
                work = -kappa_i * sph_state.particles_reordered.dfsph_source[i_p_, i_w] * scale
                norm_sq = (ret.dv + wall_dv).norm_sqr() * scale
                # The compliant constraints add their diagonal term to the pressure quadratic
                if coverage > 0.0:
                    compliance = sph_info.impulse_compliance[None] / sph_info.substep_dt[None] ** 2
                    norm_sq = norm_sq + compliance * kappa_i**2 * scale
                if qd.static(sph_config.has_exact_sums):
                    for i_sum in range(2):
                        value = qd.select(i_sum == 0, work, norm_sq)
                        func_exact_sum_add(
                            i_s=32 * i_g + 16 * i_sum + (i_p_ & 15),
                            i_b=i_b,
                            value=value,
                            exact_sums=sph_state.envs_solve.sums,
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
                if qd.static(sph_config.has_exact_sums):
                    for i_sum in range(2):
                        value = func_exact_sum_take(
                            i_s=32 * i_g + 16 * i_sum, i_b=i_b, exact_sums=sph_state.envs_solve.sums, n_slots=16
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

        for i_w, i_p_ in qd.ndrange(n_envs, sph_state.particles_reordered.pos.shape[0]):
            i_b = i_b_start + i_w
            i_g = func_pressure_group_idx(i_p_, i_b, i_w, sph_state, sph_info)
            if sph_state.envs_solve.is_solving[i_g, i_b] and sph_state.particles_reordered.is_active[i_p_, i_w]:
                step = sph_state.envs_solve.divergence_step[i_g, i_b]
                i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
                proposed = sph_state.particles.vel[i_p, i_b]
                if step < 1.0:
                    vel = sph_state.particles_reordered.vel[i_p_, i_w]
                    proposed = vel + step * (proposed - vel)
                sph_state.particles_reordered.vel[i_p_, i_w] = proposed
                kappa = sph_state.particles_kappa_reordered[i_p_, i_w]
                sph_state.divergence_kappa[i_p_, i_w] = sph_state.divergence_kappa[i_p_, i_w] + step * kappa
                rate = proposed.dot(sph_state.wall_grad[i_p_, i_w])
                if qd.static(sph_config.has_boundary):
                    coverage = sph_state.boundary.pressure_coverage[i_p, i_w]
                    rate = rate - coverage * sph_state.boundary.vel_flux[i_p, i_w]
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
    N_SUM_LANES = qd.static(32 if sph_config.log2_n_neighbor_lanes > 0 else 1)
    for i_gw, i_lane in qd.ndrange(sph_state.envs_solve.is_solving.shape[0] * n_envs, N_SUM_LANES):
        i_g, i_w = i_gw // n_envs, i_gw % n_envs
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
            if qd.static(sph_config.has_exact_sums):
                err = func_exact_sum_take_block(
                    i_s=32 * i_g, i_b=i_b, i_lane=i_lane, exact_sums=sph_state.envs_solve.sums, n_lanes=N_SUM_LANES
                )
            elif i_lane == 0:
                err = sph_state.envs_solve.err_sum[i_g, i_b]
                sph_state.envs_solve.err_sum[i_g, i_b] = 0.0
            if i_lane == 0:
                if not qd_isfinite(err):
                    qd.atomic_or(sph_state.errno[i_b], SPH_ERROR_CODE.INVALID_PRESSURE_SOLVE)
                if qd.static(solve_density):
                    # The full relaxation overshoots where particles have more neighbors than usual, such as those pressed
                    # against a wall, whose pressure then alternates between two values until the iterations run out. An
                    # error that grows reveals it. A smaller relaxation from the start would slow down every other solve.
                    if n_passes > 1 and err > sph_state.envs_solve.density_err_prev[i_g, i_b]:
                        sph_state.envs_solve.density_step[i_g, i_b] = qd.max(
                            0.5 * sph_state.envs_solve.density_step[i_g, i_b], sph_info.DENSITY_STEP_MIN[None]
                        )
                    sph_state.envs_solve.density_err_prev[i_g, i_b] = err
                if is_stoppable and err <= err_tol * sph_state.envs_solve.n_active_particles[i_g, i_b]:
                    sph_state.envs_solve.is_solving[i_g, i_b] = False
                elif n_iters < max_iters:
                    sph_state.solve_loop.is_looping[()] = 1
                else:
                    sph_state.envs_solve.is_solving[i_g, i_b] = False


@qd.func
def func_solve_incompressibility(
    i_b_start: int,
    n_envs: int,
    max_iters: int,
    is_looping: qd.Tensor,
    sph_state: SPHState,
    sph_info: SPHInfo,
    sph_config: qd.template(),
    solve_density: qd.template(),
):
    """
    Run the divergence or the density solve of divergence-free smoothed particle hydrodynamics (DFSPH) on the device.

    The density solve starts with the pressure from the previous substep. Where that pressure already corrected the
    density, applying it again pushes particles apart even if the average density error is small. One iteration lets the
    solver release the excess pressure. The divergence solve checks convergence first using the error computed with the
    DFSPH factor in 'kernel_solve_divergence'. A divergence-free velocity field can skip the next neighbor pass.
    """
    if qd.static(not solve_density):
        func_update_convergence(i_b_start, n_envs, max_iters, sph_state, sph_info, sph_config, solve_density)
    # FIXME: quadrants#1083 - the statements before a graph do_while run again on every pass when the loop body opens
    # with bare statements, so the loop body opens with a for loop.
    # Unroll 4 density passes per graph do_while iteration to amortize conditional-node loopback latency while preserving
    # exact convergence: converged or max-iter groups clear is_solving so trailing passes skip work.
    N_UNROLL = qd.static(4 if solve_density else 1)
    while qd.graph.do_while(is_looping):
        for _ in qd.static(range(N_UNROLL)):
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
    slip_length: float,
    pos: qd.types.ndarray(),
    sph_state: SPHState,
    sph_info: SPHInfo,
):
    """Add the particles of an entity at rest, with the parameters of its material."""
    for i_p_, i_b in qd.ndrange(
        pos.shape[0], sph_state.particles.pos.shape[1], axes=qd.static(eoa(sph_state.particles.is_active))
    ):
        i_p = i_p_ + i_p_start
        sph_state.particles.is_active[i_p, i_b] = is_active
        sph_state.particles.pos[i_p, i_b] = qd.Vector([pos[i_p_, 0], pos[i_p_, 1], pos[i_p_, 2]])
        sph_state.particles.vel[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
        func_clear_pressure(i_p, i_b, sph_state)

    for i_p_ in range(pos.shape[0]):
        i_p = i_p_ + i_p_start
        sph_info.particles.rho0[i_p] = rho
        sph_info.particles.inv_sound_speed_sq[i_p] = qd.select(
            inv_sound_speed_sq > 0.0, inv_sound_speed_sq, sph_info.impulse_compliance[None]
        )
        sph_info.particles.mu[i_p] = mu
        sph_info.particles.surface_tension[i_p] = surface_tension
        sph_info.particles.slip_length[i_p] = slip_length
        sph_info.particles.mass[i_p] = sph_info.particle_volume[None] * rho


@qd.kernel(fastcache=True)
def kernel_clear_particles_pressure(
    particles_idx: qd.types.ndarray(), envs_idx: qd.types.ndarray(), sph_state: SPHState
):
    for i_p_, i_b_ in qd.ndrange(particles_idx.shape[1], envs_idx.shape[0], axes=qd.static(eoa(sph_state.particles.p))):
        i_p = particles_idx[i_b_, i_p_]
        i_b = envs_idx[i_b_]
        # See 'kernel_set_values' in base_solver.py
        if i_p >= 0:
            func_clear_pressure(i_p, i_b, sph_state)


@qd.func
def func_clear_pressure(i_p: int, i_b: int, sph_state: SPHState):
    sph_state.particles.p[i_p, i_b] = 0.0
    if qd.static(sph_state.boundary.film.width is not None):
        sph_state.boundary.film.width[i_p, i_b] = 0.0
        sph_state.boundary.film.drop_compression_speed[i_p, i_b] = 0.0
        sph_state.boundary.film.boundaries_idx[i_p, i_b] = qd.Vector([-1, -1], dt=gs.qd_int)


@qd.kernel(fastcache=True)
def kernel_reset_pressure_and_film(envs_mask: qd.types.ndarray(), sph_state: SPHState):
    for i_p, i_b in qd.ndrange(*sph_state.particles.p.shape, axes=qd.static(eoa(sph_state.particles.p))):
        if envs_mask[i_b]:
            func_clear_pressure(i_p, i_b, sph_state)
