"""Implicit material point method (MPM) sparse grid, stencils, material energy evaluation and linear-system assembly."""

import numpy as np

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.sdf as sdf
from genesis.engine.materials.MPM.base import MPM_MODEL, func_diagonal, func_diagonal_matrix
from genesis.engine.materials.MPM.elastic import (
    func_compression_penalty,
    func_fixed_corotated_principal,
    func_isotropic_first_piola_differential,
    func_isotropic_pair_block,
    func_isotropic_projected_modes,
    func_stable_neohookean_principal,
)
from genesis.engine.materials.MPM.elasto_plastic import func_von_mises_projection, func_yield_clamp
from genesis.engine.materials.MPM.liquid import func_liquid_principal, func_liquid_return_map_grad
from genesis.engine.materials.MPM.muscle import func_muscle_fiber_terms
from genesis.engine.materials.MPM.sand import func_extended_hencky_principal, func_sand_projection
from genesis.engine.materials.MPM.snow import func_snow_plastic_volume_ratio
from genesis.engine.solvers.rigid.abd.forward_dynamics import func_vel_at_point
from genesis.engine.solvers.rigid.constraint.solver import func_pyramid_diag_coef
from genesis.engine.solvers.rigid.data import GeomsInfo, GeomsState, LinksInfo, LinksState, RigidInfo
from genesis.utils.bcoo import (
    BCOOMatrixScratch,
    bcoo_matrix_sizes,
    bcoo_matrix_unused,
    func_add_triplet_value,
    func_build_bcoo_pattern,
    func_sell_matvec_row,
    func_set_n_triplets,
    func_write_triplet_pattern,
    func_write_triplet_value,
)
from genesis.utils.data import Data, DataKind, Size, eoa, field, iter_state_arrays
from genesis.utils.geom import PARTICLES
from genesis.utils.misc import qd_destroy_data, qd_isfinite, qd_to_numpy
from genesis.utils.sdf import SDFInfo
from genesis.utils.simt import (
    ExactSums,
    ExclusiveSumScratch,
    RadixSortScratch,
    exclusive_sum_sizes,
    exclusive_sum_unused,
    func_compact_runs,
    func_exact_sum_add,
    func_exclusive_sum,
    func_radix_sort,
    qd_block_ballot,
    qd_block_mask_rank,
    qd_block_max,
    qd_block_min,
    qd_block_shuffle,
    qd_block_sum,
    qd_segment_bounds,
    qd_segmented_sum_head,
    qd_slot_neighbors,
    radix_sort_sizes,
    radix_sort_unused,
)

from .base_solver import SimulatorInfo, SimulatorState, func_get_time
from .mpm_solver import (
    MPM_ERROR_CODE,
    MPMInfo,
    MPMParticleConstraints,
    MPMState,
    func_constrained_particle_target,
    func_copy_particle_to_next,
    func_particle_lame,
    func_plastic_project,
)

# Labels of optional contact and gradient arrays on the implicit MPM state and sparse grid
RIGID_CONTACT = "rigid_contact"
RIGID_MOVABLE = "rigid_movable"
GRAD = "grad"
# The rows of the friction pyramid of a contact: the normal tilted toward and away from each of two tangents
PYRAMID_ROWS = 4

# The particles of every environment sorted by grid cell
SORTED_PARTICLES = Size("sorted_particles")
# The blocks of the sparse grid of the implicit solver and the particle blocks among them
BLOCKS = Size("blocks")
PARTICLE_BLOCKS = Size("particle_blocks")
# The cells of a block of the sparse grid along each axis, and in all
BLOCK_DIM = 4
BLOCK_CELLS = BLOCK_DIM**3
# The block coordinates a key holds (14 bits per axis biased to be positive) and the max env count in bits above them
BLOCK_COORD_BIAS = 8192
MAX_KEY_ENVS = 1 << 16
# The smallest capacity of the sparse grid in blocks, and the growth factor on overflow
MIN_BLOCKS = 64
BLOCKS_GROWTH_FACTOR = 1.2

# The rows of the linear system of the global Newton solve, one per node of the sparse grid
ROWS = Size("rows")
# The smallest capacity of the rows, and the growth factor on overflow
MIN_ROWS = 64 * 64
ROWS_GROWTH_FACTOR = 1.2
# The nodes of a Q1 stencil and the upper-triangle pairs (i_n_, j_n_) with i_n_ <= j_n_: 8 * 9 / 2 = 36
STENCIL_NODES = 8
STENCIL_PAIRS = STENCIL_NODES * (STENCIL_NODES + 1) // 2
# Maximum nonzeros per row of a 3D Q1 stencil (3 x 3 x 3 neighborhood)
MAX_SELL_NONZEROS_PER_ROW = 27


class MPMSortedParticles(Data, kind=DataKind.SCRATCH, shape=(SORTED_PARTICLES,)):
    """Particles of every environment sorted by their sparse grid cell under the implicit solver.

    A particle is keyed by its environment, its block and its cell in the block, and `particles_idx` holds the particle
    of every sorted slot, flattened as `i_b * n_particles + i_p`, the inactive ones last. The first `n_valid` slots are
    active. `blocks_idx` numbers the block of every slot among the particle blocks (see MPMSparseGrid). `cells_idx`
    numbers the cell of every slot among the cells, whose first slots `cells_start` lists. On GPU, the slots of a cell
    are split at 32-lane chunk boundaries relative to their particle block start so one warp assembles each task, with
    `tasks_first_slot_idx` recording the first sorted slot of each task.
    """

    keys: qd.Tensor = field(qd.u64, ndarray=True)
    keys_buffer: qd.Tensor = field(qd.u64, ndarray=True)
    particles_idx: qd.Tensor = field(int, ndarray=True)
    particles_idx_buffer: qd.Tensor = field(int, ndarray=True)
    sorter: RadixSortScratch
    is_block_start: qd.Tensor = field(int, ndarray=True)
    blocks_idx: qd.Tensor = field(int, ndarray=True)
    is_cell_start: qd.Tensor = field(int, ndarray=True)
    cells_idx: qd.Tensor = field(int, ndarray=True)
    cells_start: qd.Tensor = field(int, shape=(SORTED_PARTICLES + 1,), ndarray=True)
    is_task_start: qd.Tensor = field(int, ndarray=True)
    tasks_idx: qd.Tensor = field(int, ndarray=True)
    tasks_first_slot_idx: qd.Tensor = field(int, shape=(SORTED_PARTICLES + 1,), ndarray=True)
    scanner: ExclusiveSumScratch
    n_keys: qd.Tensor = field(int, shape=(), ndarray=True)
    n_valid: qd.Tensor = field(int, shape=(), ndarray=True)
    n_cells: qd.Tensor = field(int, shape=(), ndarray=True)
    n_tasks: qd.Tensor = field(int, shape=(), ndarray=True)
    # The spring pulling a constrained particle toward its target, its stiffness dt**2 * k and damping dt * c, zero for
    # a particle left free, the position of the target at the end of the substep and its displacement over the substep
    constraint_spring: qd.Tensor = field(float, ndarray=True)
    constraint_damping: qd.Tensor = field(float, ndarray=True)
    constraint_target: qd.Tensor = field((float, 3), ndarray=True)
    constraint_target_disp: qd.Tensor = field((float, 3), ndarray=True)
    # The rows of the walls of the domain along each axis, the inward normal of the nearer wall of an axis being
    # `walls_sign` times the axis, and a zero stiffness standing for no row
    walls_stiffness: qd.Tensor = field((float, 3), ndarray=True)
    walls_target: qd.Tensor = field((float, 3), ndarray=True)
    walls_sign: qd.Tensor = field((float, 3), ndarray=True)
    # Per-task 8-node gradient contributions gathered deterministically by nodes without atomics
    tasks_grad: qd.Tensor = field((float, 3), shape=(STENCIL_NODES * SORTED_PARTICLES,), ndarray=True)
    # Polar rotation U @ V^T of start-of-substep F staged for autodiff of contact inverse weights
    polar_R: qd.Tensor = field((float, (3, 3)), ndarray=True, grad=True, labels=GRAD)


class MPMRigidContacts(Data, kind=DataKind.SCRATCH, shape=(SORTED_PARTICLES,)):
    """Contact of every sorted particle with the nearest coupled rigid geom, predicted at the start of the substep.

    `geom_idx` is the geom, -1 for none, which leaves the other arrays unset. `active_slots_idx[:n_active]` compacts
    all sorted particle slots with `geom_idx >= 0`, and `movable_slots_idx[:n_movable_active]` compacts the subset
    touching movable rigid links so rigid-coupling kernels skip static geoms. `stiffness` and `target` are the rows of
    the friction pyramid of the contact (see `func_pyramid_rows`), of outward normal `normal` and friction `friction`.
    """

    n_active: qd.Tensor = field(int, shape=(), ndarray=True)
    active_slots_idx: qd.Tensor = field(int, ndarray=True)
    n_movable_active: qd.Tensor = field(int, shape=(), ndarray=True)
    movable_slots_idx: qd.Tensor = field(int, ndarray=True)
    geom_idx: qd.Tensor = field(int, ndarray=True)
    normal: qd.Tensor = field((float, 3), ndarray=True)
    friction: qd.Tensor = field(float, ndarray=True)
    stiffness: qd.Tensor = field(float, ndarray=True)
    target: qd.Tensor = field((float, PYRAMID_ROWS), ndarray=True)
    gradient: qd.Tensor = field((float, 3), ndarray=True)
    hessian: qd.Tensor = field((float, (3, 3)), ndarray=True)
    # Staged H_c @ p_partner per movable contact for deterministic node-gather in PCG matvec
    product_partner: qd.Tensor = field((float, 3), ndarray=True)


class MPMImplicitState(Data, kind=DataKind.SCRATCH):
    """Per-substep scratch state of the implicit material point method (MPM) solver."""

    sorted_particles: MPMSortedParticles
    rigid_contacts: MPMRigidContacts = field(labels=RIGID_CONTACT)


class MPMImplicitInfo(Data, kind=DataKind.CONSTANT):
    """Model constants of the implicit material point method (MPM) solver."""

    # The inverse weight of a particle in its contact rows, in the frame of the material at rest
    contact_invweight: qd.Tensor = field((float, (3, 3)), shape=(PARTICLES,))
    # The compression over which the stiffness of a liquid fades in (see `func_liquid_principal`), and the smallest
    # volume ratio a liquid keeps
    liquid_band: qd.Tensor = field(float, shape=())
    liquid_J_min: qd.Tensor = field(float, shape=())
    # The singular value below which the extended Hencky energy continues its log linearly
    hencky_sigma_min: qd.Tensor = field(float, shape=())
    # The compression penalty of the elastic energies (see `func_compression_penalty`)
    extension_sigma_min: qd.Tensor = field(float, shape=())
    extension_stiffness: qd.Tensor = field(float, shape=())
    # Tolerance separating distinct singular values in isotropic pair eigenvalues
    pair_sigma_eps: qd.Tensor = field(float, shape=())
    # The fraction of the step to the first zero volume of a liquid particle along a Newton direction that the line
    # search starts from at most
    inversion_step_slack: qd.Tensor = field(float, shape=())
    # The solver parameters of the walls of the domain, in the form of those of the rigid solver
    wall_sol_params: qd.Tensor = field((float, 7), shape=())
    # The smallest friction coefficient of the contact of a particle with a rigid geom
    contact_min_friction: qd.Tensor = field(float, shape=())


class MPMSparseGridState(Data, kind=DataKind.SCRATCH):
    """Blocks of the sparse grid of the implicit solver, rebuilt every substep from the particles, with their nodes.

    The blocks are those of the cells of the particles (the particle blocks) and the blocks of the positive octant
    around them, which hold the nodes of their cells (the neighbor blocks). `particle_blocks_key` lists the particle
    blocks, `particle_blocks_start` bounds each particle block's contiguous slice in `sorted_particles`, and
    `blocks_key` lists all blocks, both in increasing key. `particle_blocks_neighbor_idx[8 * i_pblk + i_oct]` gives the
    block at offset `func_node_offset(i_oct)` from particle block `i_pblk`. A node is numbered `i_blk * 64 + i_local`.
    """

    n_particle_blocks: qd.Tensor = field(int, shape=(), ndarray=True)
    n_neighbor_keys: qd.Tensor = field(int, shape=(), ndarray=True)
    n_blocks: qd.Tensor = field(int, shape=(), ndarray=True)
    n_blocks_demanded: qd.Tensor = field(int, shape=(), ndarray=True)
    has_overflow: qd.Tensor = field(int, shape=(), ndarray=True)
    particle_blocks_key: qd.Tensor = field(qd.u64, shape=(PARTICLE_BLOCKS,), ndarray=True)
    particle_blocks_start: qd.Tensor = field(int, shape=(PARTICLE_BLOCKS + 1,), ndarray=True)
    neighbors_key: qd.Tensor = field(qd.u64, shape=(8 * PARTICLE_BLOCKS,), ndarray=True)
    neighbors_key_buffer: qd.Tensor = field(qd.u64, shape=(8 * PARTICLE_BLOCKS,), ndarray=True)
    neighbors_source_idx: qd.Tensor = field(int, shape=(8 * PARTICLE_BLOCKS,), ndarray=True)
    neighbors_source_idx_buffer: qd.Tensor = field(int, shape=(8 * PARTICLE_BLOCKS,), ndarray=True)
    neighbors_sorter: RadixSortScratch
    neighbors_is_block_start: qd.Tensor = field(int, shape=(8 * PARTICLE_BLOCKS,), ndarray=True)
    neighbors_block_idx: qd.Tensor = field(int, shape=(8 * PARTICLE_BLOCKS,), ndarray=True)
    neighbors_scanner: ExclusiveSumScratch
    particle_blocks_neighbor_idx: qd.Tensor = field(int, shape=(8 * PARTICLE_BLOCKS,), ndarray=True)
    blocks_key: qd.Tensor = field(qd.u64, shape=(BLOCKS,), ndarray=True)
    nodes_mass: qd.Tensor = field(float, shape=(BLOCKS * BLOCK_CELLS,), ndarray=True, grad=True)
    nodes_is_fixed: qd.Tensor = field(int, shape=(BLOCKS * BLOCK_CELLS,), ndarray=True)
    nodes_vel_free: qd.Tensor = field((float, 3), shape=(BLOCKS * BLOCK_CELLS,), ndarray=True, grad=True)
    nodes_u: qd.Tensor = field((float, 3), shape=(BLOCKS * BLOCK_CELLS,), ndarray=True)
    nodes_u_start: qd.Tensor = field((float, 3), shape=(BLOCKS * BLOCK_CELLS,), ndarray=True)
    nodes_du: qd.Tensor = field((float, 3), shape=(BLOCKS * BLOCK_CELLS,), ndarray=True)
    # Deterministic inverse topology: source particle block per (block, octant), cell per (pblk, local_cell), and flag
    blocks_source_pblk: qd.Tensor = field(int, shape=(8 * BLOCKS,), ndarray=True)
    particle_blocks_cell_idx: qd.Tensor = field(int, shape=(BLOCK_CELLS * PARTICLE_BLOCKS,), ndarray=True)
    particle_blocks_has_movable_contact: qd.Tensor = field(
        int, shape=(PARTICLE_BLOCKS,), labels=RIGID_MOVABLE, ndarray=True
    )
    nodes_momentum: qd.Tensor = field((float, 3), shape=(BLOCKS * BLOCK_CELLS,), ndarray=True, grad=True, labels=GRAD)


class NewtonRowsState(Data, kind=DataKind.SCRATCH, shape=(ROWS,)):
    """Linear system of the Newton iterations, one row of 3 unknowns per node of the sparse grid, and its solve."""

    n_rows: qd.Tensor = field(int, shape=(), ndarray=True)
    rows_env_idx: qd.Tensor = field(int, ndarray=True)
    gradient: qd.Tensor = field((float, 3), ndarray=True)
    solution: qd.Tensor = field((float, 3), ndarray=True)
    r: qd.Tensor = field((float, 3), ndarray=True)
    z: qd.Tensor = field((float, 3), ndarray=True)
    p: qd.Tensor = field((float, 3), ndarray=True)
    Ap: qd.Tensor = field((float, 3), ndarray=True)
    jacobi: qd.Tensor = field((float, (3, 3)), ndarray=True)
    matrix: BCOOMatrixScratch


def retire_dynamic_data(data: Data, replaced: list) -> None:
    """Free arrays of a replaced dynamic struct while keeping its wrapper alive (FIXME: quadrants#1074)."""
    for _, array in iter_state_arrays(data):
        qd_destroy_data(array)
    replaced.append(data)


def build_grid(
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState | None,
    mpm_info: MPMInfo,
    errno: qd.Tensor,
    sparse_grids_replaced: list[MPMSparseGridState],
    has_rigid_dofs: bool,
    n_blocks_min: int = MIN_BLOCKS,
    n_particle_blocks_min: int | None = None,
    requires_grad: bool = False,
    defer_retire: bool = False,
) -> MPMSparseGridState:
    """Build the sparse grid over active particles sorted by cell, growing capacity on overflow."""
    kernel_sort_particles(mpm_state, implicit_state, mpm_info, errno)
    n_blocks = n_blocks_min
    n_particle_blocks = n_blocks_min if n_particle_blocks_min is None else max(n_particle_blocks_min, MIN_BLOCKS)
    while True:
        needs_alloc = (
            sparse_grid is None
            or sparse_grid.blocks_key.shape[0] < n_blocks
            or sparse_grid.particle_blocks_key.shape[0] < n_particle_blocks
        )
        if needs_alloc:
            if sparse_grid is not None:
                n_blocks = max(n_blocks, sparse_grid.blocks_key.shape[0])
                n_particle_blocks = max(n_particle_blocks, sparse_grid.particle_blocks_key.shape[0])
                if defer_retire:
                    sparse_grids_replaced.append(sparse_grid)
                else:
                    retire_dynamic_data(sparse_grid, sparse_grids_replaced)
            sparse_grid = MPMSparseGridState(
                sizes={
                    BLOCKS: n_blocks,
                    PARTICLE_BLOCKS: n_particle_blocks,
                    MPMSparseGridState.neighbors_sorter: radix_sort_sizes(8 * n_particle_blocks),
                    MPMSparseGridState.neighbors_scanner: exclusive_sum_sizes(8 * n_particle_blocks),
                },
                unused={
                    **radix_sort_unused(),
                    **exclusive_sum_unused(),
                    RIGID_MOVABLE: not has_rigid_dofs,
                    GRAD: not requires_grad,
                },
                requires_grad=requires_grad,
            )
        kernel_build_blocks(implicit_state, sparse_grid)
        if not qd_to_numpy(sparse_grid.has_overflow):
            break
        n_pblk_demanded = int(qd_to_numpy(sparse_grid.n_particle_blocks))
        n_blk_demanded = int(qd_to_numpy(sparse_grid.n_blocks_demanded))
        if n_pblk_demanded > sparse_grid.particle_blocks_key.shape[0]:
            n_particle_blocks = max(
                int(np.ceil(n_pblk_demanded * BLOCKS_GROWTH_FACTOR)), sparse_grid.particle_blocks_key.shape[0] + 1
            )
        if n_blk_demanded > sparse_grid.blocks_key.shape[0]:
            n_blocks = max(int(np.ceil(n_blk_demanded * BLOCKS_GROWTH_FACTOR)), sparse_grid.blocks_key.shape[0] + 1)
    kernel_list_cells(implicit_state, sparse_grid)
    return sparse_grid


def grow_linear_system(
    n_rows: int,
    n_tasks: int,
    newton_rows: NewtonRowsState | None,
    newton_rows_replaced: list[NewtonRowsState],
    defer_retire: bool = False,
) -> NewtonRowsState:
    """Return the linear system rows sized for the current grid nodes and Hessian triplets, growing on overflow."""
    n_triplets = n_rows + STENCIL_PAIRS * n_tasks
    if newton_rows is not None:
        if newton_rows.rows_env_idx.shape[0] >= n_rows and newton_rows.matrix.triplets_key.shape[0] >= n_triplets:
            return newton_rows
        if defer_retire:
            newton_rows_replaced.append(newton_rows)
        else:
            retire_dynamic_data(newton_rows, newton_rows_replaced)
    max_rows = max(((int(np.ceil(n_rows * ROWS_GROWTH_FACTOR)) + 63) // 64) * 64, MIN_ROWS)
    max_triplets = max(int(np.ceil(n_triplets * ROWS_GROWTH_FACTOR)), MIN_ROWS)
    return NewtonRowsState(
        sizes={
            ROWS: max_rows,
            NewtonRowsState.matrix: bcoo_matrix_sizes(max_rows, max_triplets, MAX_SELL_NONZEROS_PER_ROW, block_dim=3),
        },
        unused=bcoo_matrix_unused(),
    )


# ------------------------------------------------------------------------------------
# --------------------------- sparse grid and stencils -------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_node_offset(i_n_: int):
    """Return the offset of a node of a cell from its lower corner, the 8 corners numbered in binary."""
    return qd.Vector([(i_n_ >> 2) & 1, (i_n_ >> 1) & 1, i_n_ & 1], dt=gs.qd_int)


@qd.func
def func_offset_idx(offset: qd.types.vector(3, dtype=qd.i32)):
    """Return the index of an offset of the positive octant (see `func_node_offset`)."""
    return (offset[0] << 2) | (offset[1] << 1) | offset[2]


@qd.func
def func_cell_local(cell: qd.types.vector(3, dtype=qd.i32)):
    """Return the index of a cell or of a node in its block."""
    return ((cell[0] & 3) << 4) | ((cell[1] & 3) << 2) | (cell[2] & 3)


@qd.func
def func_local_cell(i_local: int):
    """Return the offset in its block of the cell of an index (see `func_cell_local`)."""
    return qd.Vector([(i_local >> 4) & 3, (i_local >> 2) & 3, i_local & 3], dt=gs.qd_int)


@qd.func
def func_block_key(i_b: int, block: qd.types.vector(3, dtype=qd.i32)):
    """Return the key of a block of an environment: env from bit 42 on, then 14 biased bits per block axis."""
    return (
        (qd.u64(i_b) << qd.u64(42))
        | (qd.u64(block[0] + 8192) << qd.u64(28))
        | (qd.u64(block[1] + 8192) << qd.u64(14))
        | qd.u64(block[2] + 8192)
    )


@qd.func
def func_block_of_key(key: qd.u64):
    """Return the environment and the block coordinates of a block key (see `func_block_key`)."""
    block = qd.Vector(
        [
            gs.qd_int((key >> qd.u64(28)) & qd.u64(0x3FFF)) - 8192,
            gs.qd_int((key >> qd.u64(14)) & qd.u64(0x3FFF)) - 8192,
            gs.qd_int(key & qd.u64(0x3FFF)) - 8192,
        ],
        dt=gs.qd_int,
    )
    return gs.qd_int(key >> qd.u64(42)), block


@qd.func
def func_q1_node_weight(offset: qd.types.vector(3, dtype=qd.i32), fx: qd.types.vector(3), inv_dx: float):
    """Return the trilinear weight and spatial gradient of one cell corner at a fractional cell position."""
    offset_float = offset.cast(gs.qd_float)
    axes_w = offset_float * fx + (1.0 - offset_float) * (1.0 - fx)
    axes_dw = (2.0 * offset_float - 1.0) * inv_dx
    return gu.qd_vec_product(axes_w), axes_dw * gu.qd_vec_cofactor(axes_w)


@qd.func
def func_q1_stencil(fx: qd.types.vector(3), inv_dx: float):
    """Return the trilinear weights and spatial gradients of the 8 nodes of a cell."""
    w = qd.Vector.zero(gs.qd_float, 8)
    grad_w = qd.Matrix.zero(gs.qd_float, 8, 3)
    for i_n_ in qd.static(range(8)):
        offset = func_node_offset(i_n_)
        w_n, grad_w_n = func_q1_node_weight(offset, fx, inv_dx)
        w[i_n_] = w_n
        for i in qd.static(range(3)):
            grad_w[i_n_, i] = grad_w_n[i]
    return w, grad_w


@qd.func
def func_sorted_particle(i_p_: int, sorted_particles: MPMSortedParticles, n_particles: int):
    """Return the particle index, environment index and cell coordinates of a sorted slot."""
    i_flat = sorted_particles.particles_idx[i_p_]
    i_b = i_flat // n_particles
    key = sorted_particles.keys[i_p_]
    _, block = func_block_of_key(key >> qd.u64(6))
    i_local = gs.qd_int(key & qd.u64(63))
    return i_flat - i_b * n_particles, i_b, block * 4 + func_local_cell(i_local)


@qd.func
def func_stencil_slots(
    i_p_: int,
    cell: qd.types.vector(3, dtype=qd.i32),
    sorted_particles: MPMSortedParticles,
    sparse_grid: MPMSparseGridState,
):
    """Return the sparse grid node slots of the 8 corners of the cell of a sorted particle."""
    i_pblk = sorted_particles.blocks_idx[i_p_]
    slots = qd.Vector.zero(gs.qd_int, 8)
    for i_n_ in qd.static(range(8)):
        node = cell + func_node_offset(i_n_)
        octant_offset = (node >> 2) - (cell >> 2)
        i_blk = sparse_grid.particle_blocks_neighbor_idx[8 * i_pblk + func_offset_idx(octant_offset)]
        slots[i_n_] = i_blk * 64 + func_cell_local(node)
    return slots


@qd.func
def func_gather_stencil(slots: qd.types.vector(8, dtype=qd.i32), nodes_values: qd.Tensor):
    """Return the 8 x 3 matrix of vectors gathered from the 8 nodes of a stencil."""
    values = qd.Matrix.zero(gs.qd_float, 8, 3)
    for i_n_ in qd.static(range(8)):
        i_n = slots[i_n_]
        node_value = nodes_values[i_n]
        for i in qd.static(range(3)):
            values[i_n_, i] = node_value[i]
    return values


@qd.func
def func_shared_node_index(i_n_: int, local_cell: qd.types.vector(3, dtype=qd.i32)):
    """Return the shared-memory node index in [0, 125) of a stencil corner inside a 4 x 4 x 4 block."""
    offset = func_node_offset(i_n_)
    return ((local_cell[0] + offset[0]) * 5 + (local_cell[1] + offset[1])) * 5 + (local_cell[2] + offset[2])


@qd.func
def func_gather_shared_stencil(local_cell: qd.types.vector(3, dtype=qd.i32), sh_values: qd.template()):
    """Return the 8 x 3 matrix of vectors gathered from a 5 x 5 x 5 shared-memory block tile."""
    values = qd.Matrix.zero(gs.qd_float, 8, 3)
    for i_n_ in qd.static(range(8)):
        i_sh = func_shared_node_index(i_n_, local_cell)
        for i in qd.static(range(3)):
            values[i_n_, i] = sh_values[i_sh, i]
    return values


@qd.func
def func_shared_node_slot(i_pblk: int, i_sh: int, sparse_grid: MPMSparseGridState):
    """Return the global sparse grid node slot corresponding to one shared-memory node of a particle block."""
    offset = qd.Vector([i_sh // 25, (i_sh // 5) % 5, i_sh % 5], dt=gs.qd_int)
    i_oct = func_offset_idx(offset >> 2)
    i_blk = sparse_grid.particle_blocks_neighbor_idx[8 * i_pblk + i_oct]
    return i_blk * 64 + func_cell_local(offset)


@qd.func
def func_node_neighbor_cell(
    i_blk: int,
    local_node: qd.types.vector(3, dtype=qd.i32),
    i_corner: int,
    sparse_grid: MPMSparseGridState,
):
    """Return the neighbor cell index (or -1) touching `local_node` at stencil corner `i_corner`, and its pblk."""
    corner = func_node_offset(i_corner)
    diff = local_node - corner
    oct_vec = (diff < 0).cast(gs.qd_int)
    src_local = diff + 4 * oct_vec
    i_oct = func_offset_idx(oct_vec)
    i_pblk = sparse_grid.blocks_source_pblk[8 * i_blk + i_oct]
    i_cell = gs.qd_int(-1)
    if i_pblk >= 0:
        i_cell = sparse_grid.particle_blocks_cell_idx[64 * i_pblk + func_cell_local(src_local)]
    return i_cell, i_pblk


@qd.kernel(graph=True, fastcache=True)
def kernel_sort_particles(mpm_state: MPMState, implicit_state: MPMImplicitState, mpm_info: MPMInfo, errno: qd.Tensor):
    """Key every particle of every environment by the cell it lies in, and sort them by key.

    Inactive particles take the largest key and sort last. A particle out of the key range flags its environment and
    sorts last as well.
    """
    n_particles, n_envs = mpm_state.particles.pos.shape
    for i_p_ in range(implicit_state.sorted_particles.keys.shape[0]):
        key = qd.u64(0xFFFFFFFFFFFFFFFF)
        if i_p_ < n_envs * n_particles:
            i_b = i_p_ // n_particles
            i_p = i_p_ - i_b * n_particles
            if mpm_state.particles.is_active[i_p, i_b]:
                pos = mpm_state.particles.pos[i_p, i_b]
                x = pos * mpm_info.inv_dx[None]
                # Fast math keeps the test of the position as loaded, where it may fold away a test of a computed result
                is_in_range = qd_isfinite(pos) and ((x >= -32768.0) & (x < 32764.0)).all()
                if is_in_range:
                    cell = qd.floor(x).cast(gs.qd_int)
                    key = (func_block_key(i_b, cell >> 2) << qd.u64(6)) | qd.u64(func_cell_local(cell))
                else:
                    qd.atomic_or(errno[i_b], MPM_ERROR_CODE.OVERFLOW_GRID_RANGE)
        implicit_state.sorted_particles.keys[i_p_] = key
        implicit_state.sorted_particles.particles_idx[i_p_] = i_p_
    for _ in range(1):
        implicit_state.sorted_particles.n_keys[None] = implicit_state.sorted_particles.keys.shape[0]
    func_radix_sort(
        implicit_state.sorted_particles.keys,
        implicit_state.sorted_particles.keys_buffer,
        implicit_state.sorted_particles.particles_idx,
        implicit_state.sorted_particles.particles_idx_buffer,
        implicit_state.sorted_particles.n_keys,
        implicit_state.sorted_particles.sorter,
    )


@qd.kernel(graph=True, fastcache=True)
def kernel_build_blocks(implicit_state: MPMImplicitState, sparse_grid: MPMSparseGridState):
    """Count active sorted particles, build distinct blocks from positive-octant neighbor keys and flag overflow."""
    n_slots = implicit_state.sorted_particles.keys.shape[0]
    for _ in range(1):
        implicit_state.sorted_particles.n_valid[None] = 0
        sparse_grid.n_particle_blocks[None] = 0
        sparse_grid.has_overflow[None] = 0
    for i_p_ in range(n_slots):
        key = implicit_state.sorted_particles.keys[i_p_]
        is_block_start = 0
        if key != qd.u64(0xFFFFFFFFFFFFFFFF):
            is_last_valid = i_p_ == n_slots - 1
            if not is_last_valid:
                is_last_valid = implicit_state.sorted_particles.keys[i_p_ + 1] == qd.u64(0xFFFFFFFFFFFFFFFF)
            if is_last_valid:
                implicit_state.sorted_particles.n_valid[None] = i_p_ + 1
            is_block_start = 1
            if i_p_ > 0:
                if (implicit_state.sorted_particles.keys[i_p_ - 1] >> qd.u64(6)) == (key >> qd.u64(6)):
                    is_block_start = 0
        implicit_state.sorted_particles.is_block_start[i_p_] = is_block_start
    func_exclusive_sum(
        implicit_state.sorted_particles.is_block_start,
        implicit_state.sorted_particles.blocks_idx,
        implicit_state.sorted_particles.n_keys,
        implicit_state.sorted_particles.scanner,
    )
    for i_p_ in range(implicit_state.sorted_particles.n_valid[None]):
        i_pblk = (
            implicit_state.sorted_particles.blocks_idx[i_p_] + implicit_state.sorted_particles.is_block_start[i_p_] - 1
        )
        implicit_state.sorted_particles.blocks_idx[i_p_] = i_pblk
        if implicit_state.sorted_particles.is_block_start[i_p_] != 0:
            if i_pblk < sparse_grid.particle_blocks_key.shape[0]:
                sparse_grid.particle_blocks_key[i_pblk] = implicit_state.sorted_particles.keys[i_p_] >> qd.u64(6)
                sparse_grid.particle_blocks_start[i_pblk] = i_p_
        if i_p_ == implicit_state.sorted_particles.n_valid[None] - 1:
            sparse_grid.n_particle_blocks[None] = i_pblk + 1
    for _ in range(1):
        n_particle_blocks = sparse_grid.n_particle_blocks[None]
        if n_particle_blocks > sparse_grid.particle_blocks_key.shape[0]:
            sparse_grid.has_overflow[None] = 1
            sparse_grid.n_neighbor_keys[None] = 0
        else:
            sparse_grid.particle_blocks_start[n_particle_blocks] = implicit_state.sorted_particles.n_valid[None]
            sparse_grid.n_neighbor_keys[None] = 8 * n_particle_blocks
    for i_key in range(sparse_grid.n_neighbor_keys[None]):
        i_b, block = func_block_of_key(sparse_grid.particle_blocks_key[i_key >> 3])
        sparse_grid.neighbors_key[i_key] = func_block_key(i_b, block + func_node_offset(i_key & 7))
        sparse_grid.neighbors_source_idx[i_key] = i_key
    func_radix_sort(
        sparse_grid.neighbors_key,
        sparse_grid.neighbors_key_buffer,
        sparse_grid.neighbors_source_idx,
        sparse_grid.neighbors_source_idx_buffer,
        sparse_grid.n_neighbor_keys,
        sparse_grid.neighbors_sorter,
    )
    for i_key in range(sparse_grid.n_neighbor_keys[None]):
        is_block_start = 1
        if i_key > 0:
            if sparse_grid.neighbors_key[i_key] == sparse_grid.neighbors_key[i_key - 1]:
                is_block_start = 0
        sparse_grid.neighbors_is_block_start[i_key] = is_block_start
    func_exclusive_sum(
        sparse_grid.neighbors_is_block_start,
        sparse_grid.neighbors_block_idx,
        sparse_grid.n_neighbor_keys,
        sparse_grid.neighbors_scanner,
    )
    for _ in range(1):
        n_keys = sparse_grid.n_neighbor_keys[None]
        n_blocks_demanded = gs.qd_int(0)
        if n_keys > 0:
            n_blocks_demanded = (
                sparse_grid.neighbors_block_idx[n_keys - 1] + sparse_grid.neighbors_is_block_start[n_keys - 1]
            )
        sparse_grid.n_blocks_demanded[None] = n_blocks_demanded
        sparse_grid.n_blocks[None] = qd.min(n_blocks_demanded, sparse_grid.blocks_key.shape[0])
        if n_blocks_demanded > sparse_grid.blocks_key.shape[0]:
            sparse_grid.has_overflow[None] = 1
    for i in range(8 * sparse_grid.n_blocks[None]):
        sparse_grid.blocks_source_pblk[i] = -1
    for i_key in range(sparse_grid.n_neighbor_keys[None]):
        i_blk = sparse_grid.neighbors_block_idx[i_key] + sparse_grid.neighbors_is_block_start[i_key] - 1
        i_src = sparse_grid.neighbors_source_idx[i_key]
        if i_blk < sparse_grid.blocks_key.shape[0]:
            if sparse_grid.neighbors_is_block_start[i_key] != 0:
                sparse_grid.blocks_key[i_blk] = sparse_grid.neighbors_key[i_key]
            sparse_grid.blocks_source_pblk[8 * i_blk + (i_src & 7)] = i_src >> 3
        else:
            i_blk = -1
        sparse_grid.particle_blocks_neighbor_idx[i_src] = i_blk


@qd.kernel(graph=True, fastcache=True)
def kernel_list_cells(implicit_state: MPMImplicitState, sparse_grid: MPMSparseGridState):
    """Number the cells of active sorted particles and their assembly tasks.

    A task is a run of particles of one cell, split on GPU at 32-lane chunk boundaries relative to the start of its
    particle block so every task lies wholly within one warp of the block-level assembly kernel.
    """
    for i in range(64 * sparse_grid.n_particle_blocks[None]):
        sparse_grid.particle_blocks_cell_idx[i] = -1
    for i_p_ in range(implicit_state.sorted_particles.n_valid[None]):
        is_cell_start = 1
        if i_p_ > 0:
            if implicit_state.sorted_particles.keys[i_p_] == implicit_state.sorted_particles.keys[i_p_ - 1]:
                is_cell_start = 0
        is_task_start = is_cell_start
        if qd.static(gs.backend != gs.cpu):
            i_pblk = implicit_state.sorted_particles.blocks_idx[i_p_]
            if ((i_p_ - sparse_grid.particle_blocks_start[i_pblk]) & 31) == 0:
                is_task_start = 1
        implicit_state.sorted_particles.is_cell_start[i_p_] = is_cell_start
        implicit_state.sorted_particles.is_task_start[i_p_] = is_task_start
    func_compact_runs(
        implicit_state.sorted_particles.is_cell_start,
        implicit_state.sorted_particles.cells_idx,
        implicit_state.sorted_particles.cells_start,
        implicit_state.sorted_particles.n_cells,
        implicit_state.sorted_particles.n_valid,
        implicit_state.sorted_particles.scanner,
    )
    func_compact_runs(
        implicit_state.sorted_particles.is_task_start,
        implicit_state.sorted_particles.tasks_idx,
        implicit_state.sorted_particles.tasks_first_slot_idx,
        implicit_state.sorted_particles.n_tasks,
        implicit_state.sorted_particles.n_valid,
        implicit_state.sorted_particles.scanner,
    )
    for i_cell in range(implicit_state.sorted_particles.n_cells[None]):
        i_p_ = implicit_state.sorted_particles.cells_start[i_cell]
        i_pblk = implicit_state.sorted_particles.blocks_idx[i_p_]
        i_local = gs.qd_int(implicit_state.sorted_particles.keys[i_p_] & qd.u64(63))
        sparse_grid.particle_blocks_cell_idx[64 * i_pblk + i_local] = i_cell


@qd.func
def _func_mpm_p2g_gather_node(
    i_blk: int,
    i_local_node: int,
    i_substep: int,
    sim_state: SimulatorState,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    sim_info: SimulatorInfo,
    mpm_info: MPMInfo,
    force_fields: qd.template(),
    requires_grad: qd.template(),
):
    """Gather mass, momentum and free velocity onto one sparse grid node in deterministic neighbor-cell order."""
    i_n = i_blk * 64 + i_local_node
    n_particles = mpm_state.particles.pos.shape[0]
    inv_dx = mpm_info.inv_dx[None]
    dx = mpm_info.dx[None]
    dt = mpm_info.substep_dt[None]
    inv_vol_scale = 1.0 / mpm_info.particle_volume_scale[None]
    i_b, block = func_block_of_key(sparse_grid.blocks_key[i_blk])
    local_node = func_local_cell(i_local_node)
    node = block * 4 + local_node
    gravity = mpm_info.gravity[i_b]
    mass = gs.qd_float(0.0)
    momentum = qd.Vector.zero(gs.qd_float, 3)
    is_fixed = gs.qd_int(0)
    for i_corner in qd.static(range(8)):
        i_cell, _i_pblk = func_node_neighbor_cell(i_blk, local_node, i_corner, sparse_grid)
        if i_cell >= 0:
            corner = func_node_offset(i_corner)
            cell = node - corner
            i_p_start = implicit_state.sorted_particles.cells_start[i_cell]
            i_p_end = implicit_state.sorted_particles.cells_start[i_cell + 1]
            for i_p_ in range(i_p_start, i_p_end):
                i_p = implicit_state.sorted_particles.particles_idx[i_p_] - i_b * n_particles
                x_p = mpm_state.particles.pos[i_p, i_b]
                fx = x_p * inv_dx - cell.cast(gs.qd_float)
                w, _grad_w = func_q1_node_weight(corner, fx, inv_dx)
                dpos = (corner.cast(gs.qd_float) - fx) * dx
                mass_contrib = w * mpm_info.particles.mass[i_p] * inv_vol_scale
                vel_p = mpm_state.particles.vel[i_p, i_b] + dt * gravity
                mass = mass + mass_contrib
                momentum = momentum + mass_contrib * (vel_p + mpm_state.particles.C[i_p, i_b] @ dpos)
                if not mpm_info.particles.is_free[i_p]:
                    is_fixed = 1
    vel = qd.Vector.zero(gs.qd_float, 3)
    if mass > 0.0 and is_fixed == 0:
        x_n = node.cast(gs.qd_float) * dx
        vel = momentum / mass
        t = func_get_time(i_b, i_substep, sim_state, sim_info)
        acc = force_fields.func_add_acc(i_p=-1, pos=x_n, vel=vel, acc=qd.Vector.zero(gs.qd_float, 3), t=t)
        vel = vel + acc * dt
    sparse_grid.nodes_mass[i_n] = mass
    if qd.static(requires_grad):
        sparse_grid.nodes_momentum[i_n] = momentum
    sparse_grid.nodes_vel_free[i_n] = vel
    sparse_grid.nodes_is_fixed[i_n] = is_fixed
    sparse_grid.nodes_u[i_n] = qd.Vector.zero(gs.qd_float, 3)
    sparse_grid.nodes_u_start[i_n] = qd.Vector.zero(gs.qd_float, 3)
    sparse_grid.nodes_du[i_n] = qd.Vector.zero(gs.qd_float, 3)


@qd.kernel(graph=True, fastcache=True)
def kernel_mpm_p2g(
    i_substep: int,
    sim_state: SimulatorState,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    sim_info: SimulatorInfo,
    mpm_info: MPMInfo,
    force_fields: qd.template(),
    requires_grad: qd.template(),
):
    """Transfer particle mass and momentum to sparse grid nodes deterministically by APIC and set free velocity."""
    if qd.static(gs.backend == gs.cpu):
        for i_n in range(sparse_grid.n_blocks[None] * 64):
            _func_mpm_p2g_gather_node(
                i_n // 64,
                i_n % 64,
                i_substep,
                sim_state,
                mpm_state,
                implicit_state,
                sparse_grid,
                sim_info,
                mpm_info,
                force_fields,
                requires_grad,
            )
    else:
        qd.loop_config(name="mpm_p2g_gather", block_dim=64)
        for i_blk, tid in qd.ndrange(sparse_grid.n_blocks[None], 64):
            _func_mpm_p2g_gather_node(
                i_blk,
                tid,
                i_substep,
                sim_state,
                mpm_state,
                implicit_state,
                sparse_grid,
                sim_info,
                mpm_info,
                force_fields,
                requires_grad,
            )


@qd.kernel
def kernel_mpm_p2g_scatter_autodiff(
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    mpm_info: MPMInfo,
):
    """Autodiff-compatible particle-to-grid scatter whose `.grad` reverses affine particle-in-cell (APIC) weights."""
    for i_p_ in range(implicit_state.sorted_particles.keys.shape[0]):
        if i_p_ < implicit_state.sorted_particles.n_valid[None]:
            n_particles = mpm_state.particles.pos.shape[0]
            inv_dx = mpm_info.inv_dx[None]
            dx = mpm_info.dx[None]
            dt = mpm_info.substep_dt[None]
            i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
            x_p = mpm_state.particles.pos[i_p, i_b]
            fx = x_p * inv_dx - cell.cast(gs.qd_float)
            slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
            mass_p = mpm_info.particles.mass[i_p] / mpm_info.particle_volume_scale[None]
            vel_p = mpm_state.particles.vel[i_p, i_b] + dt * mpm_info.gravity[i_b]
            C_p = mpm_state.particles.C[i_p, i_b]
            for i_n_ in qd.static(range(8)):
                offset = func_node_offset(i_n_)
                w, _ = func_q1_node_weight(offset, fx, inv_dx)
                dpos = (offset.cast(gs.qd_float) - fx) * dx
                mass_contrib = w * mass_p
                i_n = slots[i_n_]
                qd.atomic_add(sparse_grid.nodes_mass[i_n], mass_contrib)
                qd.atomic_add(sparse_grid.nodes_momentum[i_n], mass_contrib * (vel_p + C_p @ dpos))


@qd.kernel
def kernel_mpm_p2g_velocity_autodiff(
    i_substep: int,
    sim_state: SimulatorState,
    sparse_grid: MPMSparseGridState,
    sim_info: SimulatorInfo,
    mpm_info: MPMInfo,
    force_fields: qd.template(),
):
    """Autodiff-compatible node free-velocity pass whose `.grad` reverses momentum division and force fields."""
    for i_n in range(sparse_grid.nodes_mass.shape[0]):
        if i_n < sparse_grid.n_blocks[None] * 64:
            mass = sparse_grid.nodes_mass[i_n]
            vel = qd.Vector.zero(gs.qd_float, 3)
            if mass > 0.0 and sparse_grid.nodes_is_fixed[i_n] == 0:
                i_b, block = func_block_of_key(sparse_grid.blocks_key[i_n // 64])
                node = block * 4 + func_local_cell(i_n % 64)
                x_n = node.cast(gs.qd_float) * mpm_info.dx[None]
                vel = sparse_grid.nodes_momentum[i_n] / mass
                t = func_get_time(i_b, i_substep, sim_state, sim_info)
                acc = force_fields.func_add_acc(i_p=-1, pos=x_n, vel=vel, acc=qd.Vector.zero(gs.qd_float, 3), t=t)
                vel = vel + acc * mpm_info.substep_dt[None]
            sparse_grid.nodes_vel_free[i_n] = vel


# ------------------------------------------------------------------------------------
# ------------------------------ material energies -----------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_elastic_principal(
    model: int,
    sigma: qd.types.vector(3),
    mu: float,
    lam: float,
    hencky_sigma_min: float,
    liquid_band: float,
    extension_sigma_min: float,
    extension_stiffness: float,
    compute_derivatives: qd.template() = True,
):
    """Return the energy density of a material model, its gradient and its Hessian in the signed singular values.

    Elastic solids add a compression penalty below `extension_sigma_min`.
    """
    psi = gs.qd_float(0.0)
    g = qd.Vector.zero(gs.qd_float, 3)
    A = qd.Matrix.zero(gs.qd_float, 3, 3)
    if model == MPM_MODEL.SAND:
        psi, g, A = func_extended_hencky_principal(
            sigma, mu, lam, hencky_sigma_min, compute_derivatives=compute_derivatives
        )
    elif model == MPM_MODEL.LIQUID or model == MPM_MODEL.VISCOUS_LIQUID:
        psi, g, A = func_liquid_principal(sigma, mu, lam, liquid_band, compute_derivatives=compute_derivatives)
    else:
        if model == MPM_MODEL.NEOHOOKEAN:
            psi, g, A = func_stable_neohookean_principal(sigma, mu, lam, compute_derivatives=compute_derivatives)
        else:
            psi, g, A = func_fixed_corotated_principal(sigma, mu, lam, compute_derivatives=compute_derivatives)
        psi_penalty, g_penalty, A_penalty = func_compression_penalty(
            sigma, mu, lam, extension_sigma_min, extension_stiffness
        )
        psi += psi_penalty
        if qd.static(compute_derivatives):
            g += g_penalty
            A += func_diagonal_matrix(A_penalty)
    return psi, g, A


@qd.func
def func_spring_terms(
    spring: float,
    damping: float,
    target: qd.types.vector(3),
    target_disp: qd.types.vector(3),
    x: qd.types.vector(3),
    disp: qd.types.vector(3),
):
    """Return the energy, gradient and isotropic Hessian scale of a constrained particle's spring over the substep."""
    gap = x + disp - target
    disp_rel = disp - target_disp
    energy = 0.5 * spring * gap.norm_sqr() + 0.5 * damping * disp_rel.norm_sqr()
    return energy, spring * gap + damping * disp_rel, spring + damping


@qd.func
def func_walls_terms(
    stiffness: qd.types.vector(3), target: qd.types.vector(3), sign: qd.types.vector(3), disp: qd.types.vector(3)
):
    """Return the energy, gradient and Hessian of domain wall rows on a particle displacement."""
    gap = sign * disp - target
    stiffness_active = stiffness * (gap < 0.0).cast(gs.qd_float)
    return 0.5 * stiffness_active.dot(gap**2), stiffness_active * gap * sign, func_diagonal_matrix(stiffness_active)


@qd.func
def func_particle_point_terms(
    i_p_: int, x: qd.types.vector(3), disp: qd.types.vector(3), sorted_particles: MPMSortedParticles
):
    """Return the energy, gradient and Hessian of the spring and wall terms acting on a sorted particle displacement."""
    energy_spring, gradient_spring, curvature_spring = func_spring_terms(
        sorted_particles.constraint_spring[i_p_],
        sorted_particles.constraint_damping[i_p_],
        sorted_particles.constraint_target[i_p_],
        sorted_particles.constraint_target_disp[i_p_],
        x,
        disp,
    )
    energy_walls, gradient_walls, hessian_walls = func_walls_terms(
        sorted_particles.walls_stiffness[i_p_],
        sorted_particles.walls_target[i_p_],
        sorted_particles.walls_sign[i_p_],
        disp,
    )
    energy = energy_spring + energy_walls
    gradient = gradient_spring + gradient_walls
    hessian = curvature_spring * qd.Matrix.identity(gs.qd_float, 3) + hessian_walls
    return energy, gradient, hessian


@qd.func
def _func_particle_constitutive(
    i_p_: int,
    i_p: int,
    i_b: int,
    x_p: qd.types.vector(3),
    w: qd.types.vector(8),
    grad_w: qd.types.matrix(8, 3),
    u_nodes: qd.types.matrix(8, 3),
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    compute_derivatives: qd.template(),
):
    """Evaluate trial deformation gradient, isotropic principal stress/Hessian, muscle fiber, and point terms."""
    dt = mpm_info.substep_dt[None]
    F = mpm_state.particles.F[i_p, i_b]
    F_trial = (qd.Matrix.identity(gs.qd_float, 3) + u_nodes.transpose() @ grad_w) @ F
    i_mat = mpm_info.particles.material_idx[i_p]
    model, mu, lam = func_particle_lame(i_mat, mpm_state.particles.Jp[i_p, i_b], mpm_info)
    U, S, V = gu.qd_svd(F_trial)
    sigma = func_diagonal(S)
    psi, g, A = func_elastic_principal(
        model,
        sigma,
        mu,
        lam,
        implicit_info.hencky_sigma_min[None],
        implicit_info.liquid_band[None],
        implicit_info.extension_sigma_min[None],
        implicit_info.extension_stiffness[None],
        compute_derivatives=compute_derivatives,
    )
    muscle_direction = mpm_info.particles.muscle_direction[i_p]
    psi_fiber, P_fiber, fiber_curvature = func_muscle_fiber_terms(
        F_trial,
        mpm_state.particles.actu[i_p, i_b],
        muscle_direction,
        mpm_info.materials.muscle_stiffness[i_mat],
        compute_derivatives=compute_derivatives,
    )
    disp = u_nodes.transpose() @ w
    energy_point, point_gradient, point_hessian = func_particle_point_terms(
        i_p_, x_p, disp, implicit_state.sorted_particles
    )
    scale = mpm_info.particle_volume[None] / mpm_info.particle_volume_scale[None] * dt**2
    return (
        F,
        U,
        sigma,
        V,
        psi,
        g,
        A,
        psi_fiber,
        P_fiber,
        fiber_curvature,
        muscle_direction,
        energy_point,
        point_gradient,
        point_hessian,
        scale,
    )


@qd.func
def func_particle_hessian_modes(
    i_p_: int,
    i_p: int,
    i_b: int,
    x_p: qd.types.vector(3),
    w: qd.types.vector(8),
    grad_w: qd.types.matrix(8, 3),
    u_nodes: qd.types.matrix(8, 3),
    gradient_contact: qd.types.vector(3),
    hessian_contact: qd.types.matrix(3, 3),
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    project_psd: qd.template() = True,
):
    """Return the gradient factors and Hessian modes of a sorted particle at current node displacements."""
    (
        F,
        U,
        sigma,
        V,
        _psi,
        g,
        A,
        _psi_fiber,
        P_fiber,
        fiber_curvature,
        muscle_direction,
        _energy_point,
        point_gradient,
        point_hessian,
        scale,
    ) = _func_particle_constitutive(
        i_p_,
        i_p,
        i_b,
        x_p,
        w,
        grad_w,
        u_nodes,
        mpm_state,
        implicit_state,
        mpm_info,
        implicit_info,
        compute_derivatives=True,
    )
    P = U @ func_diagonal_matrix(g) @ V.transpose()
    S_block, alpha, beta = func_isotropic_projected_modes(
        sigma, g, A, implicit_info.pair_sigma_eps[None], mpm_info.EPS[None], project_psd=project_psd
    )
    stress_factor = scale * (P + P_fiber) @ F.transpose()
    point_gradient += gradient_contact
    point_hessian += hessian_contact
    FV = F @ V
    fiber_vec = qd.sqrt(scale * fiber_curvature) * (F @ muscle_direction)
    return (
        stress_factor,
        point_gradient,
        FV,
        U,
        scale * S_block,
        scale * alpha,
        scale * beta,
        fiber_vec,
        point_hessian,
    )


@qd.func
def func_pair_hessian_block(
    r_i: qd.types.vector(3),
    r_j: qd.types.vector(3),
    fw_i: float,
    fw_j: float,
    pw_i: float,
    pw_j: float,
    U: qd.types.matrix(3, 3),
    S_block: qd.types.matrix(3, 3),
    alpha: qd.types.vector(3),
    beta: qd.types.vector(3),
    point_hessian: qd.types.matrix(3, 3),
):
    """Return the 3 x 3 Hessian block between two stencil nodes from their precomputed frame vectors and weights."""
    block = U @ func_isotropic_pair_block(r_i, r_j, S_block, alpha, beta) @ U.transpose()
    block += (fw_i * fw_j) * qd.Matrix.identity(gs.qd_float, 3)
    return block + (pw_i * pw_j) * point_hessian


@qd.func
def func_particle_energy_from_stencil(
    i_p_: int,
    i_p: int,
    i_b: int,
    x_p: qd.types.vector(3),
    w: qd.types.vector(8),
    grad_w: qd.types.matrix(8, 3),
    u_nodes: qd.types.matrix(8, 3),
    energy_contact: float,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
):
    """Return the incremental potential energy of a sorted particle given its gathered stencil displacements."""
    (
        _F,
        _U,
        _sigma,
        _V,
        psi,
        _g,
        _A,
        psi_fiber,
        _P_fiber,
        _fiber_k,
        _muscle_dir,
        energy_point,
        _grad_pt,
        _hess_pt,
        scale,
    ) = _func_particle_constitutive(
        i_p_,
        i_p,
        i_b,
        x_p,
        w,
        grad_w,
        u_nodes,
        mpm_state,
        implicit_state,
        mpm_info,
        implicit_info,
        compute_derivatives=False,
    )
    return scale * (psi + psi_fiber) + energy_point + energy_contact


@qd.func
def func_particle_displacement(
    i_p_: int,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    mpm_info: MPMInfo,
):
    """Return `(i_b, x_p, disp)` for a sorted particle by interpolating `sparse_grid.nodes_u` over its Q1 stencil."""
    n_particles = mpm_state.particles.pos.shape[0]
    inv_dx = mpm_info.inv_dx[None]
    i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
    x_p = mpm_state.particles.pos[i_p, i_b]
    fx = x_p * inv_dx - cell.cast(gs.qd_float)
    w, _ = func_q1_stencil(fx, inv_dx)
    slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
    disp_nodes = func_gather_stencil(slots, sparse_grid.nodes_u)
    return i_b, x_p, disp_nodes.transpose() @ w


@qd.func
def func_det_cubic(F: qd.types.matrix(3, 3), dF: qd.types.matrix(3, 3)):
    """Return the cubic polynomial coefficients of the determinant along a linear deformation step."""
    a = [F[:, j] for j in qd.static(range(3))]
    b = [dF[:, j] for j in qd.static(range(3))]
    c0 = a[0].dot(a[1].cross(a[2]))
    c1 = b[0].dot(a[1].cross(a[2])) + a[0].dot(b[1].cross(a[2])) + a[0].dot(a[1].cross(b[2]))
    c2 = a[0].dot(b[1].cross(b[2])) + b[0].dot(a[1].cross(b[2])) + b[0].dot(b[1].cross(a[2]))
    c3 = b[0].dot(b[1].cross(b[2]))
    return c0, c1, c2, c3


@qd.func
def func_cubic_first_root(c0: float, c1: float, c2: float, c3: float, t_max: float):
    """Return the smallest positive root of a cubic positive at zero up to a bound, or twice the bound if none exists."""
    t_lo = t_max
    t_hi = t_max
    a = 3.0 * c3
    b = 2.0 * c2
    if qd.abs(a) > 0.0:
        discriminant = b**2 - 4.0 * a * c1
        if discriminant > 0.0:
            root_sqrt = qd.sqrt(discriminant)
            # Citardauq form avoids catastrophic cancellation when |a| << |b|
            q_val = -0.5 * (b + qd.select(b >= 0.0, root_sqrt, -root_sqrt))
            if qd.abs(q_val) > 0.0:
                t1 = q_val / a
                t2 = c1 / q_val
                if t1 > 0.0 and t1 < t_max:
                    t_lo = t1
                if t2 > 0.0 and t2 < t_max:
                    t_hi = t2
    elif qd.abs(b) > 0.0:
        t_extremum = -c1 / b
        if t_extremum > 0.0 and t_extremum < t_max:
            t_lo = t_extremum
    if t_hi < t_lo:
        t_swap = t_lo
        t_lo = t_hi
        t_hi = t_swap
    breakpoints = qd.Vector([t_lo, t_hi, t_max], dt=gs.qd_float)
    root = 2.0 * t_max
    is_found = False
    t_left = gs.qd_float(0.0)
    for i in range(3):
        t_right = breakpoints[i]
        value_left = c0 + t_left * (c1 + t_left * (c2 + t_left * c3))
        value_right = c0 + t_right * (c1 + t_right * (c2 + t_right * c3))
        if not is_found and value_left > 0.0 and value_right <= 0.0:
            is_found = True
            bisect_lo = t_left
            bisect_hi = t_right
            for _ in range(64):
                t_mid = 0.5 * (bisect_lo + bisect_hi)
                if c0 + t_mid * (c1 + t_mid * (c2 + t_mid * c3)) > 0.0:
                    bisect_lo = t_mid
                else:
                    bisect_hi = t_mid
            root = 0.5 * (bisect_lo + bisect_hi)
        t_left = t_right
    return root


@qd.func
def func_liquid_step_cap_from_stencil(
    i_p: int,
    i_b: int,
    grad_w: qd.types.matrix(8, 3),
    u_nodes: qd.types.matrix(8, 3),
    du_nodes: qd.types.matrix(8, 3),
    mpm_state: MPMState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
):
    """Return whether a liquid particle reaches zero volume along the Newton direction, and the capped step size."""
    is_capped = False
    alpha_cap = gs.qd_float(0.0)
    i_mat = mpm_info.particles.material_idx[i_p]
    model = mpm_info.materials.model[i_mat]
    if model == MPM_MODEL.LIQUID or model == MPM_MODEL.VISCOUS_LIQUID:
        F = mpm_state.particles.F[i_p, i_b]
        F_trial = (qd.Matrix.identity(gs.qd_float, 3) + u_nodes.transpose() @ grad_w) @ F
        dF = (du_nodes.transpose() @ grad_w) @ F
        c0, c1, c2, c3 = func_det_cubic(F_trial, dF)
        if c0 > 0.0:
            slack = implicit_info.inversion_step_slack[None]
            t_max = 1.0 / slack
            root = func_cubic_first_root(c0, c1, c2, c3, t_max)
            if root <= t_max:
                is_capped = True
                alpha_cap = slack * root
    return is_capped, alpha_cap


# ------------------------------------------------------------------------------------
# ------------------------------- soft contact rows ----------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def _func_soft_row_base(sol_params: qd.types.vector(7), phi: float, diag_coef: float, eps: float):
    """Return `(stiffness, damping, aref_rest)` of a soft constraint row at gap `phi` and inverse weight `diag_coef`."""
    phi_row = qd.min(phi, 0.0)
    imp, damping, stiffness_imp, _imp_raw, _imp_x = gu.func_imp_params(sol_params, phi_row)
    stiffness = 1.0 / qd.max(diag_coef * (1.0 - imp) / imp, eps)
    aref_rest = -stiffness_imp * imp * phi_row
    return stiffness, damping, aref_rest


@qd.func
def func_band_row(sol_params: qd.types.vector(7), phi: float, vel: float, diag_coef: float, dt: float, eps: float):
    """Return the stiffness and target of a soft contact row within the contact band of its partner."""
    stiffness, damping, aref_rest = _func_soft_row_base(sol_params, phi, diag_coef, eps)
    target = -phi
    if phi <= 0.0:
        target = dt * (1.0 - dt * damping) * vel + dt**2 * aref_rest
    return stiffness, target


@qd.func
def func_pyramid_directions(normal: qd.types.vector(3), friction: float):
    """Return the directions of the rows of the friction pyramid of a contact, as the rows of a matrix."""
    tangent_a, tangent_b = gu.qd_orthogonals(normal)
    return qd.Matrix.rows(
        [
            normal - friction * tangent_a,
            normal + friction * tangent_a,
            normal - friction * tangent_b,
            normal + friction * tangent_b,
        ]
    )


@qd.func
def func_pyramid_rows(
    normal: qd.types.vector(3),
    friction: float,
    diag_coef: float,
    sol_params: qd.types.vector(7),
    phi: float,
    vel_rel: qd.types.vector(3),
    vel_partner: qd.types.vector(3),
    dt: float,
    eps: float,
):
    """Return the shared stiffness and per-row targets of friction pyramid rows within the contact band."""
    directions = func_pyramid_directions(normal, friction)
    stiffness, damping, aref_rest = _func_soft_row_base(sol_params, phi, diag_coef, eps)
    target = qd.Vector([-phi, -phi, -phi, -phi], dt=gs.qd_float)
    if phi <= 0.0:
        vel_rows = directions @ vel_rel
        target = dt * (1.0 - dt * damping) * vel_rows + dt**2 * aref_rest
    return stiffness, target + dt * (directions @ vel_partner)


@qd.func
def func_contact_invweight(
    U: qd.types.matrix(3, 3), V: qd.types.matrix(3, 3), invweight_rest: qd.types.matrix(3, 3), n: qd.types.vector(3)
):
    """Return the particle inverse weight along a direction, rotated by the polar rotation U V^T of F."""
    n_rest = V @ (U.transpose() @ n)
    return n_rest.dot(invweight_rest @ n_rest)


@qd.func
def func_pyramid_terms(
    normal: qd.types.vector(3),
    friction: float,
    stiffness: float,
    target: qd.types.vector(PYRAMID_ROWS),
    u_rel: qd.types.vector(3),
    compute_derivatives: qd.template() = True,
):
    """Return `(energy, gradient, hessian)` of friction pyramid rows in relative displacement `u_rel`."""
    directions = func_pyramid_directions(normal, friction)
    gaps = directions @ u_rel - target
    gradient = qd.Vector.zero(gs.qd_float, 3)
    hessian = qd.Matrix.zero(gs.qd_float, 3, 3)
    energy = gs.qd_float(0.0)
    if qd.static(compute_derivatives):
        stiffness_active = stiffness * (gaps < 0.0).cast(gs.qd_float)
        forces = stiffness_active * gaps
        rows_scaled = stiffness_active.outer_product(qd.Vector([1.0, 1.0, 1.0], dt=gs.qd_float)) * directions
        energy = 0.5 * forces.dot(gaps)
        gradient = directions.transpose() @ forces
        hessian = directions.transpose() @ rows_scaled
    else:
        gaps_active = qd.min(gaps, 0.0)
        energy = 0.5 * stiffness * gaps_active.norm_sqr()
    return energy, gradient, hessian


# ------------------------------------------------------------------------------------
# ---------------------- prediction, rest weights and g2p ----------------------------
# ------------------------------------------------------------------------------------


@qd.func
def _func_compact_slot(tid: int, is_selected: bool, i_p_: int, n_out: qd.Tensor, out_slots: qd.Tensor):
    """Compact selected sorted particle slot indices into `out_slots[:n_out]` via warp ballot on GPU or atomic on CPU."""
    if qd.static(gs.backend == gs.cpu):
        if is_selected:
            i_out = qd.atomic_add(n_out[None], 1)
            out_slots[i_out] = i_p_
    else:
        mask = qd_block_ballot(is_selected)
        i_rank, n_chunk = qd_block_mask_rank(mask)
        i_base = gs.qd_int(0)
        if (tid & 31) == 0 and n_chunk > 0:
            i_base = qd.atomic_add(n_out[None], n_chunk)
        i_base = qd_block_shuffle(i_base, 0)
        if is_selected:
            out_slots[i_base + i_rank] = i_p_


@qd.kernel(graph=True, fastcache=True)
def kernel_mpm_predict(
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    links_state: LinksState,
    geoms_state: GeomsState,
    particle_constraints: MPMParticleConstraints,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    links_info: LinksInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    newton_config: qd.template(),
    is_constrained: qd.template(),
):
    """Predict domain wall, rigid contact and particle-constraint rows for every active sorted particle.

    Links stand at the start of the substep when the rigid solver joins the global Newton solve
    (`newton_config.has_rigid_dofs`), and at the end of the substep otherwise. Active rigid-contact particle slots are
    compacted into `rigid_contacts.active_slots_idx[:n_active]`.
    """
    PREDICT_BLOCK_DIM = qd.static(256)
    n_particles = mpm_state.particles.pos.shape[0]
    if qd.static(newton_config.has_rigid_contact):
        for _ in range(1):
            implicit_state.rigid_contacts.n_active[None] = 0
            implicit_state.rigid_contacts.n_movable_active[None] = 0
        if qd.static(newton_config.has_rigid_dofs):
            for i_pblk in range(sparse_grid.n_particle_blocks[None]):
                sparse_grid.particle_blocks_has_movable_contact[i_pblk] = 0
    qd.loop_config(name="mpm_predict", block_dim=PREDICT_BLOCK_DIM)
    for i_chunk_, tid in qd.ndrange(
        (implicit_state.sorted_particles.n_valid[None] + PREDICT_BLOCK_DIM - 1) // PREDICT_BLOCK_DIM, PREDICT_BLOCK_DIM
    ):
        i_p_ = i_chunk_ * PREDICT_BLOCK_DIM + tid
        is_contact = False
        is_movable_contact = False
        if i_p_ < implicit_state.sorted_particles.n_valid[None]:
            dt = mpm_info.substep_dt[None]
            dx = mpm_info.dx[None]
            eps = mpm_info.EPS[None]
            lower = mpm_info.boundary.lower[None]
            upper = mpm_info.boundary.upper[None]
            i_p, i_b, _ = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
            x_p = mpm_state.particles.pos[i_p, i_b]
            v_p = mpm_state.particles.vel[i_p, i_b]
            # Nearer wall of each axis, distance positive inside the domain and inward normal sign * e_i
            gaps_upper = upper - x_p
            is_upper = gaps_upper < x_p - lower
            gaps = qd.select(is_upper, gaps_upper, x_p - lower)
            signs = 1.0 - 2.0 * is_upper.cast(gs.qd_float)
            is_near = (gaps < 2.0 * dt * qd.max(-signs * v_p, 0.0) + dx).any()

            # Nearest coupled rigid geom within reach of the particle at its relative speed
            i_g_contact = gs.qd_int(-1)
            gap_contact = gs.qd_float(0.0)
            vel_geom = qd.Vector.zero(gs.qd_float, 3)
            if qd.static(newton_config.has_rigid_contact):
                gap_contact = gs.qd_float(qd.math.inf)
                for i_g in range(geoms_info.needs_coup.shape[0]):
                    i_l = geoms_info.link_idx[i_g]
                    I_l = [i_l, i_b] if qd.static(newton_config.batch_links_info) else i_l
                    # Heterogeneous entities carry only one variant's geoms per env
                    if geoms_info.needs_coup[i_g] and links_info.geom_start[I_l] <= i_g < links_info.geom_end[I_l]:
                        delta = qd.max(
                            qd.max(geoms_state.aabb_min[i_g, i_b] - x_p, x_p - geoms_state.aabb_max[i_g, i_b]), 0.0
                        )
                        aabb_dist = delta.norm()
                        # Outside the AABB, aabb_dist bounds SDF from below; inside (aabb_dist == 0), SDF can be negative
                        if aabb_dist <= 0.0 or aabb_dist - geoms_info.coup_softness[i_g] < gap_contact:
                            gap = (
                                sdf.func_world(i_g, i_b, x_p, geoms_state, geoms_info, sdf_info)
                                - geoms_info.coup_softness[i_g]
                            )
                            if gap < gap_contact:
                                i_g_contact = i_g
                                gap_contact = gap
                if i_g_contact >= 0:
                    i_l = geoms_info.link_idx[i_g_contact]
                    vel_geom = func_vel_at_point(i_l, i_b, x_p, links_state)
                    vel_rel_norm = (v_p - vel_geom).norm()
                    if gap_contact >= 2.0 * dt * vel_rel_norm + dx:
                        i_g_contact = -1
                is_near = is_near or i_g_contact >= 0
            U = qd.Matrix.identity(gs.qd_float, 3)
            V = qd.Matrix.identity(gs.qd_float, 3)
            if is_near:
                U, _S, V = gu.qd_svd(mpm_state.particles.F[i_p, i_b])

            stiffness = qd.Vector.zero(gs.qd_float, 3)
            target = qd.Vector.zero(gs.qd_float, 3)
            for i in range(3):
                vel_n = signs[i] * v_p[i]
                if gaps[i] < 2.0 * dt * qd.max(-vel_n, 0.0) + dx:
                    normal = signs[i] * qd.Vector([gs.qd_float(i == j) for j in qd.static(range(3))], dt=gs.qd_float)
                    invweight = func_contact_invweight(U, V, implicit_info.contact_invweight[i_p], normal)
                    stiffness_i, target_i = func_band_row(
                        implicit_info.wall_sol_params[None], gaps[i], vel_n, invweight, dt, eps
                    )
                    stiffness[i] = stiffness_i
                    target[i] = target_i
            implicit_state.sorted_particles.walls_stiffness[i_p_] = stiffness
            implicit_state.sorted_particles.walls_target[i_p_] = target
            implicit_state.sorted_particles.walls_sign[i_p_] = signs

            if qd.static(newton_config.has_rigid_contact):
                if i_g_contact >= 0:
                    normal = sdf.func_normal_world(i_g_contact, i_b, x_p, geoms_state, geoms_info, rigid_info, sdf_info)
                    vel_rel = v_p - vel_geom
                    if gap_contact < 2.0 * dt * qd.max(-normal.dot(vel_rel), 0.0) + dx:
                        i_l = geoms_info.link_idx[i_g_contact]
                        I_l = [i_l, i_b] if qd.static(newton_config.batch_links_info) else i_l
                        friction = qd.max(
                            geoms_info.friction[i_g_contact] * geoms_state.friction_ratio[i_g_contact, i_b],
                            implicit_info.contact_min_friction[None],
                        )
                        invweight_particle = func_contact_invweight(U, V, implicit_info.contact_invweight[i_p], normal)
                        invweight_total = invweight_particle + links_info.invweight[I_l][0]
                        diag_coef = func_pyramid_diag_coef(invweight_total, friction, rigid_info.impratio[None])
                        sol_params_row = geoms_info.sol_params[i_g_contact]
                        sol_params_row[0] = qd.max(sol_params_row[0], 2.0 * dt)
                        stiffness_rigid, target_rigid = func_pyramid_rows(
                            normal,
                            friction,
                            diag_coef,
                            sol_params_row,
                            gap_contact,
                            vel_rel,
                            vel_geom,
                            dt,
                            eps,
                        )
                        implicit_state.rigid_contacts.normal[i_p_] = normal
                        implicit_state.rigid_contacts.friction[i_p_] = friction
                        implicit_state.rigid_contacts.stiffness[i_p_] = stiffness_rigid
                        implicit_state.rigid_contacts.target[i_p_] = target_rigid
                        is_contact = True
                        is_movable_contact = not geoms_info.is_fixed[i_g_contact]
                        if qd.static(newton_config.has_rigid_dofs):
                            if is_movable_contact:
                                i_pblk = implicit_state.sorted_particles.blocks_idx[i_p_]
                                sparse_grid.particle_blocks_has_movable_contact[i_pblk] = 1
                    else:
                        i_g_contact = -1
                implicit_state.rigid_contacts.geom_idx[i_p_] = i_g_contact

            spring = gs.qd_float(0.0)
            damping = gs.qd_float(0.0)
            target_pos = qd.Vector.zero(gs.qd_float, 3)
            target_disp = qd.Vector.zero(gs.qd_float, 3)
            if qd.static(is_constrained):
                if particle_constraints.is_constrained[i_p, i_b]:
                    target_pos, target_vel, stiffness_spring, _mass_real, damping_spring = (
                        func_constrained_particle_target(i_p, i_b, particle_constraints, links_state, mpm_info)
                    )
                    target_disp = dt * target_vel
                    spring = dt**2 * stiffness_spring
                    damping = dt * damping_spring
            if qd.static(newton_config.has_rigid_dofs):
                target_pos = target_pos + target_disp
            implicit_state.sorted_particles.constraint_spring[i_p_] = spring
            implicit_state.sorted_particles.constraint_damping[i_p_] = damping
            implicit_state.sorted_particles.constraint_target[i_p_] = target_pos
            implicit_state.sorted_particles.constraint_target_disp[i_p_] = target_disp

        if qd.static(newton_config.has_rigid_contact):
            _func_compact_slot(
                tid,
                is_contact,
                i_p_,
                implicit_state.rigid_contacts.n_active,
                implicit_state.rigid_contacts.active_slots_idx,
            )
            if qd.static(newton_config.has_rigid_dofs):
                _func_compact_slot(
                    tid,
                    is_movable_contact,
                    i_p_,
                    implicit_state.rigid_contacts.n_movable_active,
                    implicit_state.rigid_contacts.movable_slots_idx,
                )


@qd.kernel(fastcache=True)
def kernel_contact_invweight(
    nodes_diagonal: qd.types.ndarray(),
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
):
    """Compute the rest-state contact inverse weight of every particle deterministically from env 0 diagonal blocks."""
    n_particles = mpm_state.particles.pos.shape[0]
    for i_p in range(n_particles):
        mass_real = mpm_info.particles.mass[i_p] / mpm_info.particle_volume_scale[None]
        implicit_info.contact_invweight[i_p] = qd.Matrix.identity(gs.qd_float, 3) / mass_real
    for i_n in range(sparse_grid.n_blocks[None] * 64):
        i_blk = i_n // 64
        i_b, block = func_block_of_key(sparse_grid.blocks_key[i_blk])
        if i_b == 0:
            mass = sparse_grid.nodes_mass[i_n]
            if mass <= 0.0:
                mass = 1.0
            diag = mass * qd.Matrix.identity(gs.qd_float, 3)
            if sparse_grid.nodes_is_fixed[i_n] == 0:
                inv_dx = mpm_info.inv_dx[None]
                local_node = func_local_cell(i_n % 64)
                node = block * 4 + local_node
                zero_vec = qd.Vector.zero(gs.qd_float, 3)
                zero_mat = qd.Matrix.zero(gs.qd_float, 3, 3)
                for i_corner in qd.static(range(8)):
                    i_cell, _i_pblk = func_node_neighbor_cell(i_blk, local_node, i_corner, sparse_grid)
                    if i_cell >= 0:
                        corner = func_node_offset(i_corner)
                        cell = node - corner
                        i_p_start = implicit_state.sorted_particles.cells_start[i_cell]
                        i_p_end = implicit_state.sorted_particles.cells_start[i_cell + 1]
                        for i_p_ in range(i_p_start, i_p_end):
                            i_p = implicit_state.sorted_particles.particles_idx[i_p_] - i_b * n_particles
                            x_p = mpm_state.particles.pos[i_p, i_b]
                            fx = x_p * inv_dx - cell.cast(gs.qd_float)
                            w, grad_w = func_q1_stencil(fx, inv_dx)
                            slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
                            u_nodes = func_gather_stencil(slots, sparse_grid.nodes_u)
                            _sf, _pg, FV, U, S_block, alpha, beta, fiber_vec, _ph = func_particle_hessian_modes(
                                i_p_,
                                i_p,
                                i_b,
                                x_p,
                                w,
                                grad_w,
                                u_nodes,
                                zero_vec,
                                zero_mat,
                                mpm_state,
                                implicit_state,
                                mpm_info,
                                implicit_info,
                            )
                            grad_w_i = grad_w[i_corner, :]
                            r_i = FV.transpose() @ grad_w_i
                            fw_i = fiber_vec.dot(grad_w_i)
                            diag = diag + func_pair_hessian_block(
                                r_i, r_i, fw_i, fw_i, 0.0, 0.0, U, S_block, alpha, beta, zero_mat
                            )
            for i, j in qd.static(qd.ndrange(3, 3)):
                nodes_diagonal[i_n, i, j] = diag[i, j]
    for i_p_ in range(implicit_state.sorted_particles.n_valid[None]):
        inv_dx = mpm_info.inv_dx[None]
        i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
        if i_b == 0:
            fx = mpm_state.particles.pos[i_p, i_b] * inv_dx - cell.cast(gs.qd_float)
            w, _ = func_q1_stencil(fx, inv_dx)
            slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
            invweight = qd.Matrix.zero(gs.qd_float, 3, 3)
            for i_n_ in qd.static(range(8)):
                i_n = slots[i_n_]
                diag = qd.Matrix(
                    [[nodes_diagonal[i_n, i, j] for j in qd.static(range(3))] for i in qd.static(range(3))],
                    dt=gs.qd_float,
                )
                invweight += w[i_n_] ** 2 * diag.inverse()
            implicit_info.contact_invweight[i_p] = 0.5 * (invweight + invweight.transpose())


@qd.kernel(fastcache=True)
def kernel_mpm_g2p(
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    errno: qd.Tensor,
):
    """Advect active particles into the next state from solved node displacements and apply plastic return maps.

    Environments flagged with any error keep their previous state (see `kernel_copy_next_to_state`).
    """
    n_particles, n_envs = mpm_state.particles.pos.shape
    for i_p_ in range(implicit_state.sorted_particles.n_valid[None]):
        inv_dx = mpm_info.inv_dx[None]
        dt = mpm_info.substep_dt[None]
        i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
        if errno[i_b] == 0:
            x_p = mpm_state.particles.pos[i_p, i_b]
            fx = x_p * inv_dx - cell.cast(gs.qd_float)
            w, grad_w = func_q1_stencil(fx, inv_dx)
            slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
            u_nodes = func_gather_stencil(slots, sparse_grid.nodes_u)
            vel = u_nodes.transpose() @ w / dt
            C = u_nodes.transpose() @ grad_w / dt
            i_mat = mpm_info.particles.material_idx[i_p]
            F_trial = (qd.Matrix.identity(gs.qd_float, 3) + dt * C) @ mpm_state.particles.F[i_p, i_b]
            zero_mat = qd.Matrix.zero(gs.qd_float, 3, 3)
            F_proj, _sigma_proj, Jp_proj = func_plastic_project(
                i_mat,
                F_trial,
                zero_mat,
                zero_mat,
                zero_mat,
                0.0,
                mpm_state.particles.Jp[i_p, i_b],
                mpm_info,
                compute_svd=True,
                liquid_J_min=implicit_info.liquid_J_min[None],
            )
            if not qd_isfinite(vel):
                qd.atomic_or(errno[i_b], MPM_ERROR_CODE.INVALID_VELOCITY_NAN)
            mpm_state.particles.pos_next[i_p, i_b] = x_p + dt * vel
            mpm_state.particles.vel_next[i_p, i_b] = vel
            mpm_state.particles.C_next[i_p, i_b] = C
            mpm_state.particles.F_next[i_p, i_b] = F_proj
            mpm_state.particles.Jp_next[i_p, i_b] = Jp_proj
    for i_p, i_b in qd.ndrange(n_particles, n_envs, axes=qd.static(eoa(mpm_state.particles.pos))):
        if not mpm_state.particles.is_active[i_p, i_b]:
            func_copy_particle_to_next(i_p, i_b, mpm_state)


# ------------------------------------------------------------------------------------
# -------------------------------- global Newton solve -------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_staged_contact_terms(i_p_: int, implicit_state: MPMImplicitState, has_rigid_contact: qd.template()):
    """Return the staged gradient and Hessian of a sorted particle's rigid contact, zero when none."""
    gradient = qd.Vector.zero(gs.qd_float, 3)
    hessian = qd.Matrix.zero(gs.qd_float, 3, 3)
    if qd.static(has_rigid_contact):
        if implicit_state.rigid_contacts.geom_idx[i_p_] >= 0:
            gradient = implicit_state.rigid_contacts.gradient[i_p_]
            hessian = implicit_state.rigid_contacts.hessian[i_p_]
    return gradient, hessian


@qd.func
def func_node_kinetic_energy(
    mass: float, is_fixed: int, u: qd.types.vector(3), vel_free: qd.types.vector(3), dt: float
):
    """Return the kinetic energy of a sparse grid node in the incremental potential."""
    energy = gs.qd_float(0.0)
    if mass > 0.0 and is_fixed == 0:
        energy = 0.5 * mass * (u - dt * vel_free).norm_sqr()
    return energy


@qd.kernel(graph=True, fastcache=True)
def kernel_build_bcoo_pattern(
    implicit_state: MPMImplicitState, sparse_grid: MPMSparseGridState, newton_rows: NewtonRowsState
):
    """Emit fixed sparse-grid Hessian triplet coordinates and build the warp-sliced ELLPACK (SELL-32) structure once."""
    N_STENCIL_PAIRS = qd.static(36)
    for _ in range(1):
        n_nodes = sparse_grid.n_blocks[None] * 64
        n_triplets = n_nodes + N_STENCIL_PAIRS * implicit_state.sorted_particles.n_tasks[None]
        newton_rows.n_rows[None] = n_nodes
        func_set_n_triplets(n_nodes, n_triplets, newton_rows.matrix)
    for i_n in range(sparse_grid.n_blocks[None] * 64):
        i_b, _ = func_block_of_key(sparse_grid.blocks_key[i_n // 64])
        newton_rows.rows_env_idx[i_n] = i_b
        func_write_triplet_pattern(i_n, i_n, i_n, newton_rows.matrix)
    for i_task in range(implicit_state.sorted_particles.n_tasks[None]):
        n_nodes = sparse_grid.n_blocks[None] * 64
        i_p_ = implicit_state.sorted_particles.tasks_first_slot_idx[i_task]
        _i_p, _i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, 1)
        slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
        i_tri = n_nodes + N_STENCIL_PAIRS * i_task
        for i_n_ in range(8):
            slot_i = slots[i_n_]
            for j_n_ in range(i_n_, 8):
                slot_j = slots[j_n_]
                func_write_triplet_pattern(i_tri, slot_i, slot_j, newton_rows.matrix)
                i_tri += 1
    func_build_bcoo_pattern(newton_rows.matrix)


@qd.func
def _func_mpm_gather_node_gradient(
    i_blk: int,
    i_local_node: int,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    mpm_info: MPMInfo,
):
    """Gather deterministic per-task gradient contributions onto one sparse grid node and add its kinetic term."""
    i_n = i_blk * 64 + i_local_node
    grad = qd.Vector.zero(gs.qd_float, 3)
    if sparse_grid.nodes_is_fixed[i_n] == 0:
        local_node = func_local_cell(i_local_node)
        for i_corner in qd.static(range(8)):
            i_cell, _i_pblk = func_node_neighbor_cell(i_blk, local_node, i_corner, sparse_grid)
            if i_cell >= 0:
                i_p_start = implicit_state.sorted_particles.cells_start[i_cell]
                i_p_end = implicit_state.sorted_particles.cells_start[i_cell + 1]
                i_t_start = implicit_state.sorted_particles.tasks_idx[i_p_start]
                i_t_end = implicit_state.sorted_particles.tasks_idx[i_p_end - 1] + 1
                for i_task in range(i_t_start, i_t_end):
                    grad = grad + implicit_state.sorted_particles.tasks_grad[8 * i_task + i_corner]
        dt = mpm_info.substep_dt[None]
        grad = grad + sparse_grid.nodes_mass[i_n] * (sparse_grid.nodes_u[i_n] - dt * sparse_grid.nodes_vel_free[i_n])
    newton_rows.gradient[i_n] = grad


@qd.func(requires_top_level=True)
def func_mpm_assemble(
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    newton_config: qd.template(),
    project_psd: qd.template() = True,
    assemble_gradient: qd.template() = True,
):
    """Assemble the gradient and Hessian triplet values of the MPM potential deterministically."""
    ASSEMBLE_BLOCK_DIM = qd.static(128)
    N_STENCIL_PAIRS = qd.static(36)
    n_particles = mpm_state.particles.pos.shape[0]
    for i_n in range(sparse_grid.n_blocks[None] * 64):
        mass = sparse_grid.nodes_mass[i_n]
        if mass <= 0.0 or sparse_grid.nodes_is_fixed[i_n] != 0:
            mass = 1.0
        func_write_triplet_value(i_n, i_n, i_n, mass * qd.Matrix.identity(gs.qd_float, 3), newton_rows.matrix)

    if qd.static(newton_config.backend == gs.cpu):
        for i_cell in range(implicit_state.sorted_particles.n_cells[None]):
            n_nodes = sparse_grid.n_blocks[None] * 64
            inv_dx = mpm_info.inv_dx[None]
            i_p_start = implicit_state.sorted_particles.cells_start[i_cell]
            i_p_end = implicit_state.sorted_particles.cells_start[i_cell + 1]
            i_task = implicit_state.sorted_particles.tasks_idx[i_p_start]
            i_tri_start = n_nodes + N_STENCIL_PAIRS * i_task
            cell_grad = qd.Matrix.zero(gs.qd_float, 8, 3)
            for i_p_ in range(i_p_start, i_p_end):
                i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
                x_p = mpm_state.particles.pos[i_p, i_b]
                fx = x_p * inv_dx - cell.cast(gs.qd_float)
                w, grad_w = func_q1_stencil(fx, inv_dx)
                slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
                u_nodes = func_gather_stencil(slots, sparse_grid.nodes_u)
                gradient_contact, hessian_contact = func_staged_contact_terms(
                    i_p_, implicit_state, newton_config.has_rigid_contact
                )
                (
                    stress_factor,
                    point_gradient,
                    FV,
                    U,
                    S_block,
                    alpha,
                    beta,
                    fiber_vec,
                    point_hessian,
                ) = func_particle_hessian_modes(
                    i_p_,
                    i_p,
                    i_b,
                    x_p,
                    w,
                    grad_w,
                    u_nodes,
                    gradient_contact,
                    hessian_contact,
                    mpm_state,
                    implicit_state,
                    mpm_info,
                    implicit_info,
                    project_psd=project_psd,
                )
                movable = qd.Vector.zero(gs.qd_float, 8)
                for i_n_ in qd.static(range(8)):
                    slot_i = slots[i_n_]
                    is_mov = gs.qd_float(sparse_grid.nodes_is_fixed[slot_i] == 0)
                    movable[i_n_] = is_mov
                    if qd.static(assemble_gradient):
                        if is_mov > 0.0:
                            g_contrib = w[i_n_] * point_gradient + stress_factor @ grad_w[i_n_, :]
                            for i in qd.static(range(3)):
                                cell_grad[i_n_, i] = cell_grad[i_n_, i] + g_contrib[i]
                i_pair = 0
                for i_n_ in range(8):
                    slot_i = slots[i_n_]
                    mov_i = movable[i_n_]
                    grad_w_i = grad_w[i_n_, :]
                    r_i = mov_i * (FV.transpose() @ grad_w_i)
                    fw_i = mov_i * fiber_vec.dot(grad_w_i)
                    pw_i = mov_i * w[i_n_]
                    for j_n_ in range(i_n_, 8):
                        slot_j = slots[j_n_]
                        mov_j = movable[j_n_]
                        grad_w_j = grad_w[j_n_, :]
                        r_j = mov_j * (FV.transpose() @ grad_w_j)
                        fw_j = mov_j * fiber_vec.dot(grad_w_j)
                        pw_j = mov_j * w[j_n_]
                        block_ij = func_pair_hessian_block(
                            r_i, r_j, fw_i, fw_j, pw_i, pw_j, U, S_block, alpha, beta, point_hessian
                        )
                        i_tri = i_tri_start + i_pair
                        if i_p_ == i_p_start:
                            func_write_triplet_value(i_tri, slot_i, slot_j, block_ij, newton_rows.matrix)
                        else:
                            func_add_triplet_value(i_tri, slot_i, slot_j, block_ij, newton_rows.matrix)
                        i_pair += 1
            if qd.static(assemble_gradient):
                for i_n_ in qd.static(range(8)):
                    implicit_state.sorted_particles.tasks_grad[8 * i_task + i_n_] = qd.Vector(
                        [cell_grad[i_n_, 0], cell_grad[i_n_, 1], cell_grad[i_n_, 2]], dt=gs.qd_float
                    )
    else:
        qd.loop_config(name="mpm_assemble_shared", block_dim=ASSEMBLE_BLOCK_DIM)
        for i_pblk, tid in qd.ndrange(sparse_grid.n_particle_blocks[None], ASSEMBLE_BLOCK_DIM):
            sh_node_slot = qd.simt.block.SharedArray((125,), gs.qd_int)
            sh_is_fixed = qd.simt.block.SharedArray((125,), gs.qd_int)
            sh_u = qd.simt.block.SharedArray((125, 3), gs.qd_float)
            if tid < 125:
                i_n = func_shared_node_slot(i_pblk, tid, sparse_grid)
                sh_node_slot[tid] = i_n
                sh_is_fixed[tid] = sparse_grid.nodes_is_fixed[i_n]
                u_n = sparse_grid.nodes_u[i_n]
                for i in qd.static(range(3)):
                    sh_u[tid, i] = u_n[i]
            qd.simt.block.sync()
            n_nodes = sparse_grid.n_blocks[None] * 64
            inv_dx = mpm_info.inv_dx[None]
            i_b, block = func_block_of_key(sparse_grid.particle_blocks_key[i_pblk])
            block_origin = block * 4
            i_p_start = sparse_grid.particle_blocks_start[i_pblk]
            i_p_end = sparse_grid.particle_blocks_start[i_pblk + 1]
            i_lane = tid & 31
            for i_chunk_ in range((i_p_end - i_p_start + ASSEMBLE_BLOCK_DIM - 1) // ASSEMBLE_BLOCK_DIM):
                i_p_ = i_p_start + i_chunk_ * ASSEMBLE_BLOCK_DIM + tid
                is_valid = i_p_ < i_p_end
                i_task = gs.qd_int(-1)
                if is_valid:
                    i_task = implicit_state.sorted_particles.tasks_idx[i_p_]
                i_task_prev, i_task_next = qd_slot_neighbors(i_lane, i_task)
                is_head, is_tail = qd_segment_bounds(i_lane, i_task, i_task_prev, i_task_next)

                fx = qd.Vector.zero(gs.qd_float, 3)
                local_cell = qd.Vector.zero(gs.qd_int, 3)
                stress_factor = qd.Matrix.zero(gs.qd_float, 3, 3)
                point_gradient = qd.Vector.zero(gs.qd_float, 3)
                FV = qd.Matrix.zero(gs.qd_float, 3, 3)
                U = qd.Matrix.zero(gs.qd_float, 3, 3)
                S_block = qd.Matrix.zero(gs.qd_float, 3, 3)
                alpha = qd.Vector.zero(gs.qd_float, 3)
                beta = qd.Vector.zero(gs.qd_float, 3)
                fiber_vec = qd.Vector.zero(gs.qd_float, 3)
                point_hessian = qd.Matrix.zero(gs.qd_float, 3, 3)

                if is_valid:
                    i_p = implicit_state.sorted_particles.particles_idx[i_p_] - i_b * n_particles
                    i_local = gs.qd_int(implicit_state.sorted_particles.keys[i_p_] & qd.u64(63))
                    local_cell = func_local_cell(i_local)
                    cell = block_origin + local_cell
                    x_p = mpm_state.particles.pos[i_p, i_b]
                    fx = x_p * inv_dx - cell.cast(gs.qd_float)
                    w, grad_w = func_q1_stencil(fx, inv_dx)
                    u_nodes = func_gather_shared_stencil(local_cell, sh_u)
                    gradient_contact, hessian_contact = func_staged_contact_terms(
                        i_p_, implicit_state, newton_config.has_rigid_contact
                    )
                    (
                        stress_factor,
                        point_gradient,
                        FV,
                        U,
                        S_block,
                        alpha,
                        beta,
                        fiber_vec,
                        point_hessian,
                    ) = func_particle_hessian_modes(
                        i_p_,
                        i_p,
                        i_b,
                        x_p,
                        w,
                        grad_w,
                        u_nodes,
                        gradient_contact,
                        hessian_contact,
                        mpm_state,
                        implicit_state,
                        mpm_info,
                        implicit_info,
                        project_psd=project_psd,
                    )

                i_pair = 0
                for i_n_ in range(8):
                    i_sh_i = func_shared_node_index(i_n_, local_cell)
                    slot_i = sh_node_slot[i_sh_i]
                    mov_i = gs.qd_float(is_valid and sh_is_fixed[i_sh_i] == 0)
                    w_i, grad_w_i = func_q1_node_weight(func_node_offset(i_n_), fx, inv_dx)
                    if qd.static(assemble_gradient):
                        g_i = mov_i * (w_i * point_gradient + stress_factor @ grad_w_i)
                        for i in qd.static(range(3)):
                            g_i[i] = qd_segmented_sum_head(g_i[i], is_head)
                        if is_tail:
                            implicit_state.sorted_particles.tasks_grad[8 * i_task + i_n_] = g_i
                    r_i = mov_i * (FV.transpose() @ grad_w_i)
                    fw_i = mov_i * fiber_vec.dot(grad_w_i)
                    pw_i = mov_i * w_i
                    for j_n_ in range(i_n_, 8):
                        i_sh_j = func_shared_node_index(j_n_, local_cell)
                        slot_j = sh_node_slot[i_sh_j]
                        mov_j = gs.qd_float(is_valid and sh_is_fixed[i_sh_j] == 0)
                        w_j, grad_w_j = func_q1_node_weight(func_node_offset(j_n_), fx, inv_dx)
                        r_j = mov_j * (FV.transpose() @ grad_w_j)
                        fw_j = mov_j * fiber_vec.dot(grad_w_j)
                        pw_j = mov_j * w_j
                        block_ij = func_pair_hessian_block(
                            r_i, r_j, fw_i, fw_j, pw_i, pw_j, U, S_block, alpha, beta, point_hessian
                        )
                        if i_n_ == j_n_:
                            # Diagonal blocks are symmetric: reduce 6 unique scalars instead of 9
                            b00 = qd_segmented_sum_head(block_ij[0, 0], is_head)
                            b01 = qd_segmented_sum_head(block_ij[0, 1], is_head)
                            b02 = qd_segmented_sum_head(block_ij[0, 2], is_head)
                            b11 = qd_segmented_sum_head(block_ij[1, 1], is_head)
                            b12 = qd_segmented_sum_head(block_ij[1, 2], is_head)
                            b22 = qd_segmented_sum_head(block_ij[2, 2], is_head)
                            block_ij = qd.Matrix([[b00, b01, b02], [b01, b11, b12], [b02, b12, b22]], dt=gs.qd_float)
                        else:
                            for i, j in qd.static(qd.ndrange(3, 3)):
                                block_ij[i, j] = qd_segmented_sum_head(block_ij[i, j], is_head)
                        if is_tail:
                            i_tri = n_nodes + N_STENCIL_PAIRS * i_task + i_pair
                            func_write_triplet_value(i_tri, slot_i, slot_j, block_ij, newton_rows.matrix)
                        i_pair += 1
            qd.simt.block.sync()

    if qd.static(assemble_gradient):
        if qd.static(newton_config.backend == gs.cpu):
            for i_n in range(sparse_grid.n_blocks[None] * 64):
                _func_mpm_gather_node_gradient(i_n // 64, i_n % 64, implicit_state, sparse_grid, newton_rows, mpm_info)
        else:
            qd.loop_config(name="mpm_gather_gradient", block_dim=64)
            for i_blk, tid in qd.ndrange(sparse_grid.n_blocks[None], 64):
                _func_mpm_gather_node_gradient(i_blk, tid, implicit_state, sparse_grid, newton_rows, mpm_info)


@qd.func(requires_top_level=True)
def func_mpm_kinetic_energy(
    envs_mask: qd.Tensor,
    sparse_grid: MPMSparseGridState,
    exact_sums: ExactSums,
    mpm_info: MPMInfo,
    newton_config: qd.template(),
):
    """Add the kinetic energy of sparse grid nodes into `exact_sums` for each selected environment."""
    if qd.static(newton_config.backend == gs.cpu):
        for i_n in range(sparse_grid.n_blocks[None] * 64):
            i_b, _ = func_block_of_key(sparse_grid.blocks_key[i_n // 64])
            if envs_mask[i_b]:
                energy = func_node_kinetic_energy(
                    sparse_grid.nodes_mass[i_n],
                    sparse_grid.nodes_is_fixed[i_n],
                    sparse_grid.nodes_u[i_n],
                    sparse_grid.nodes_vel_free[i_n],
                    mpm_info.substep_dt[None],
                )
                func_exact_sum_add(i_n & 31, i_b, energy, exact_sums)
    else:
        qd.loop_config(name="mpm_kinetic_energy", block_dim=64)
        for i_blk, tid in qd.ndrange(sparse_grid.n_blocks[None], 64):
            i_b, _ = func_block_of_key(sparse_grid.blocks_key[i_blk])
            energy = gs.qd_float(0.0)
            if envs_mask[i_b]:
                i_n = i_blk * 64 + tid
                energy = func_node_kinetic_energy(
                    sparse_grid.nodes_mass[i_n],
                    sparse_grid.nodes_is_fixed[i_n],
                    sparse_grid.nodes_u[i_n],
                    sparse_grid.nodes_vel_free[i_n],
                    mpm_info.substep_dt[None],
                )
            warp_energy = qd_block_sum(energy)
            if (tid & 31) == 0 and envs_mask[i_b]:
                func_exact_sum_add(i_blk & 31, i_b, warp_energy, exact_sums)


@qd.func(requires_top_level=True)
def func_mpm_matvec(
    envs_mask: qd.Tensor,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    exact_sums: ExactSums,
    newton_config: qd.template(),
):
    """Set the warp-sliced ELLPACK (SELL-32) matrix-vector product Ap and accumulate p . Ap into `exact_sums`."""
    if qd.static(newton_config.backend == gs.cpu):
        for i_row in range(newton_rows.n_rows[None]):
            i_b = newton_rows.rows_env_idx[i_row]
            if envs_mask[i_b]:
                ap = func_sell_matvec_row(i_row, newton_rows.p, newton_rows.matrix, block_dim=3)
                newton_rows.Ap[i_row] = ap
                func_exact_sum_add(i_row & 31, i_b, newton_rows.p[i_row].dot(ap), exact_sums)
    else:
        qd.loop_config(name="mpm_matvec_sell", block_dim=64)
        for i_blk, tid in qd.ndrange(sparse_grid.n_blocks[None], 64):
            i_row = i_blk * 64 + tid
            i_b = newton_rows.rows_env_idx[i_row]
            dot_lane = gs.qd_float(0.0)
            if envs_mask[i_b]:
                ap = func_sell_matvec_row(i_row, newton_rows.p, newton_rows.matrix, block_dim=3)
                newton_rows.Ap[i_row] = ap
                dot_lane = newton_rows.p[i_row].dot(ap)
            warp_dot = qd_block_sum(dot_lane)
            if (tid & 31) == 0 and envs_mask[i_b]:
                func_exact_sum_add(i_blk & 31, i_b, warp_dot, exact_sums)


@qd.func
def _func_particle_line_search_bounds(
    i_p: int,
    i_b: int,
    w: qd.types.vector(8),
    grad_w: qd.types.matrix(8, 3),
    u_nodes: qd.types.matrix(8, 3),
    du_nodes: qd.types.matrix(8, 3),
    mpm_state: MPMState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
):
    """Return `(disp_max, is_capped, alpha_cap)` for one particle along the Newton direction."""
    du = du_nodes.transpose() @ w
    disp_max = qd.select(qd_isfinite(du), qd.abs(du).max(), qd.math.inf)
    is_capped, alpha_cap = func_liquid_step_cap_from_stencil(
        i_p, i_b, grad_w, u_nodes, du_nodes, mpm_state, mpm_info, implicit_info
    )
    return disp_max, is_capped, alpha_cap


@qd.func(requires_top_level=True)
def func_mpm_init_line_search(
    envs_mask: qd.Tensor,
    max_displacement: qd.Tensor,
    alpha: qd.Tensor,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    newton_config: qd.template(),
):
    """Initialize the node Newton direction and line-search step cap for every selected environment."""
    LS_BLOCK_DIM = qd.static(128)
    n_particles = mpm_state.particles.pos.shape[0]
    for i_n in range(newton_rows.n_rows[None]):
        i_b = newton_rows.rows_env_idx[i_n]
        if envs_mask[i_b]:
            sparse_grid.nodes_du[i_n] = -newton_rows.solution[i_n]
            sparse_grid.nodes_u_start[i_n] = sparse_grid.nodes_u[i_n]
    if qd.static(newton_config.backend == gs.cpu):
        for i_p_ in range(implicit_state.sorted_particles.n_valid[None]):
            inv_dx = mpm_info.inv_dx[None]
            i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
            if envs_mask[i_b]:
                fx = mpm_state.particles.pos[i_p, i_b] * inv_dx - cell.cast(gs.qd_float)
                w, grad_w = func_q1_stencil(fx, inv_dx)
                slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
                u_nodes = func_gather_stencil(slots, sparse_grid.nodes_u)
                du_nodes = func_gather_stencil(slots, sparse_grid.nodes_du)
                disp_max, is_capped, alpha_cap = _func_particle_line_search_bounds(
                    i_p, i_b, w, grad_w, u_nodes, du_nodes, mpm_state, mpm_info, implicit_info
                )
                qd.atomic_max(max_displacement[i_b], disp_max)
                if is_capped:
                    qd.atomic_min(alpha[i_b], alpha_cap)
    else:
        qd.loop_config(name="mpm_init_line_search", block_dim=LS_BLOCK_DIM)
        for i_pblk, tid in qd.ndrange(sparse_grid.n_particle_blocks[None], LS_BLOCK_DIM):
            sh_u = qd.simt.block.SharedArray((125, 3), gs.qd_float)
            sh_du = qd.simt.block.SharedArray((125, 3), gs.qd_float)
            i_b, block = func_block_of_key(sparse_grid.particle_blocks_key[i_pblk])
            is_env_active = envs_mask[i_b] != 0
            if is_env_active and tid < 125:
                i_n = func_shared_node_slot(i_pblk, tid, sparse_grid)
                u_n = sparse_grid.nodes_u[i_n]
                du_n = sparse_grid.nodes_du[i_n]
                for i in qd.static(range(3)):
                    sh_u[tid, i] = u_n[i]
                    sh_du[tid, i] = du_n[i]
            qd.simt.block.sync()
            disp_lane = gs.qd_float(0.0)
            alpha_lane = gs.qd_float(qd.math.inf)
            if is_env_active:
                inv_dx = mpm_info.inv_dx[None]
                block_origin = block * 4
                i_p_start = sparse_grid.particle_blocks_start[i_pblk]
                i_p_end = sparse_grid.particle_blocks_start[i_pblk + 1]
                for i_chunk_ in range((i_p_end - i_p_start + LS_BLOCK_DIM - 1) // LS_BLOCK_DIM):
                    i_p_ = i_p_start + i_chunk_ * LS_BLOCK_DIM + tid
                    if i_p_ < i_p_end:
                        i_p = implicit_state.sorted_particles.particles_idx[i_p_] - i_b * n_particles
                        i_local = gs.qd_int(implicit_state.sorted_particles.keys[i_p_] & qd.u64(63))
                        local_cell = func_local_cell(i_local)
                        cell = block_origin + local_cell
                        fx = mpm_state.particles.pos[i_p, i_b] * inv_dx - cell.cast(gs.qd_float)
                        w, grad_w = func_q1_stencil(fx, inv_dx)
                        u_nodes = func_gather_shared_stencil(local_cell, sh_u)
                        du_nodes = func_gather_shared_stencil(local_cell, sh_du)
                        disp_max, is_capped, alpha_cap = _func_particle_line_search_bounds(
                            i_p, i_b, w, grad_w, u_nodes, du_nodes, mpm_state, mpm_info, implicit_info
                        )
                        disp_lane = qd.max(disp_lane, disp_max)
                        if is_capped:
                            alpha_lane = qd.min(alpha_lane, alpha_cap)
            warp_disp = qd_block_max(disp_lane)
            warp_alpha = qd_block_min(alpha_lane)
            if (tid & 31) == 0 and is_env_active:
                qd.atomic_max(max_displacement[i_b], warp_disp)
                if warp_alpha < qd.math.inf:
                    qd.atomic_min(alpha[i_b], warp_alpha)
            qd.simt.block.sync()


@qd.func(requires_top_level=True)
def func_mpm_step_forward(envs_mask: qd.Tensor, alpha: qd.Tensor, sparse_grid: MPMSparseGridState):
    """Move sparse grid nodes of selected environments to the trial point along the Newton direction."""
    for i_n in range(sparse_grid.n_blocks[None] * 64):
        i_b, _ = func_block_of_key(sparse_grid.blocks_key[i_n // 64])
        if envs_mask[i_b]:
            sparse_grid.nodes_u[i_n] = sparse_grid.nodes_u_start[i_n] + alpha[i_b] * sparse_grid.nodes_du[i_n]


# ------------------------------------------------------------------------------------
# ------------------------------------- adjoint --------------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_q1_weight_hessian(i_n_: int, fx: qd.types.vector(3), inv_dx: float):
    """Return the 3 x 3 Hessian of Q1 trilinear stencil node `i_n_` with respect to world position."""
    offset = func_node_offset(i_n_).cast(gs.qd_float)
    s = 2.0 * offset - 1.0
    t = 1.0 - offset + s * fx
    inv_dx_sq = inv_dx**2
    h01 = s[0] * s[1] * t[2] * inv_dx_sq
    h02 = s[0] * s[2] * t[1] * inv_dx_sq
    h12 = s[1] * s[2] * t[0] * inv_dx_sq
    return qd.Matrix([[0.0, h01, h02], [h01, 0.0, h12], [h02, h12, 0.0]], dt=gs.qd_float)


@qd.func
def func_polar_rotation_backward(
    U: qd.types.matrix(3, 3),
    S: qd.types.matrix(3, 3),
    V: qd.types.matrix(3, 3),
    R_grad: qd.types.matrix(3, 3),
    eps: float,
):
    """Return the adjoint of a deformation gradient from that of its polar rotation."""
    G = U.transpose() @ R_grad @ V
    sigma = func_diagonal(S)
    ones = qd.Vector([1.0, 1.0, 1.0], dt=gs.qd_float)
    denom = qd.max(sigma.outer_product(ones) + ones.outer_product(sigma), eps)
    return U @ ((G - G.transpose()) / denom) @ V.transpose()


@qd.func
def func_plastic_return_map_backward(
    model: int,
    F: qd.types.matrix(3, 3),
    Jp: float,
    F_proj_grad: qd.types.matrix(3, 3),
    Jp_proj_grad: float,
    mu: float,
    lam: float,
    yield_lower: float,
    yield_higher: float,
    yield_stress: float,
    sand_alpha: float,
    liquid_J_min: float,
    pair_sigma_eps: float,
    eps: float,
):
    """Return the adjoints of the trial deformation gradient and plastic state through 'func_plastic_return_map'."""
    F_grad = F_proj_grad
    Jp_grad = Jp_proj_grad
    if model == MPM_MODEL.LIQUID or model == MPM_MODEL.VISCOUS_LIQUID:
        F_grad = func_liquid_return_map_grad(F, F_proj_grad, liquid_J_min)
    elif model != MPM_MODEL.COROTATED and model != MPM_MODEL.NEOHOOKEAN:
        U, S, V = gu.qd_svd(F)
        sigma = func_diagonal(S)
        sigma_proj = sigma
        d_sigma_proj_d_sigma = qd.Matrix.identity(gs.qd_float, 3)
        d_sigma_proj_d_Jp = qd.Vector.zero(gs.qd_float, 3)
        d_Jp_proj_d_sigma = qd.Vector.zero(gs.qd_float, 3)
        d_Jp_proj_d_Jp = gs.qd_float(1.0)
        is_yielding = True
        if model == MPM_MODEL.VON_MISES:
            sigma_proj, is_yielding, d_sigma_proj_d_sigma = func_von_mises_projection(
                sigma, mu, yield_stress, eps, compute_derivatives=True
            )
        elif model == MPM_MODEL.YIELD_CLAMP:
            sigma_proj, d_sigma_proj_d_sigma = func_yield_clamp(
                sigma, yield_lower, yield_higher, compute_derivatives=True
            )
        elif model == MPM_MODEL.SNOW:
            sigma_proj, d_sigma_proj_d_sigma = func_yield_clamp(
                sigma, yield_lower, yield_higher, compute_derivatives=True
            )
            _Jp_proj, d_Jp_partial_d_sigma, d_Jp_proj_d_Jp = func_snow_plastic_volume_ratio(
                sigma, sigma_proj, Jp, compute_derivatives=True
            )
            d_Jp_proj_d_sigma = (1.0 - func_diagonal(d_sigma_proj_d_sigma)) * d_Jp_partial_d_sigma
        else:
            (
                sigma_proj,
                _Jp_proj,
                d_sigma_proj_d_sigma,
                d_sigma_proj_d_Jp,
                d_Jp_proj_d_sigma,
                d_Jp_proj_d_Jp,
            ) = func_sand_projection(sigma, Jp, mu, lam, sand_alpha, eps, compute_derivatives=True)
        if is_yielding:
            F_grad = func_isotropic_first_piola_differential(
                U, V, sigma, sigma_proj, d_sigma_proj_d_sigma.transpose(), F_proj_grad, pair_sigma_eps
            )
            F_grad = F_grad + Jp_proj_grad * (U @ func_diagonal_matrix(d_Jp_proj_d_sigma) @ V.transpose())
            Jp_grad = Jp_proj_grad * d_Jp_proj_d_Jp + d_sigma_proj_d_Jp.dot(
                func_diagonal(U.transpose() @ F_proj_grad @ V)
            )
    return F_grad, Jp_grad


@qd.kernel
def kernel_mpm_g2p_grad(
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    errno: qd.Tensor,
):
    """Reverse 'kernel_mpm_g2p', seeding the adjoint right-hand side and consuming next-state gradients."""
    n_particles, n_envs = mpm_state.particles.pos.shape
    for i_n in range(newton_rows.n_rows[None]):
        newton_rows.gradient[i_n] = qd.Vector.zero(gs.qd_float, 3)
    for i_p_ in range(implicit_state.sorted_particles.n_valid[None]):
        inv_dx = mpm_info.inv_dx[None]
        dt = mpm_info.substep_dt[None]
        i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
        if errno[i_b] == 0:
            x_p = mpm_state.particles.pos[i_p, i_b]
            F = mpm_state.particles.F[i_p, i_b]
            Jp = mpm_state.particles.Jp[i_p, i_b]
            fx = x_p * inv_dx - cell.cast(gs.qd_float)
            w, grad_w = func_q1_stencil(fx, inv_dx)
            slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
            u_nodes = func_gather_stencil(slots, sparse_grid.nodes_u)
            C = u_nodes.transpose() @ grad_w / dt
            F_inc = qd.Matrix.identity(gs.qd_float, 3) + dt * C
            F_trial = F_inc @ F
            i_mat = mpm_info.particles.material_idx[i_p]
            F_trial_grad, Jp_grad = func_plastic_return_map_backward(
                mpm_info.materials.model[i_mat],
                F_trial,
                Jp,
                mpm_state.particles.F_next.grad[i_p, i_b],
                mpm_state.particles.Jp_next.grad[i_p, i_b],
                mpm_info.materials.mu[i_mat],
                mpm_info.materials.lam[i_mat],
                mpm_info.materials.yield_lower[i_mat],
                mpm_info.materials.yield_higher[i_mat],
                mpm_info.materials.von_mises_yield_stress[i_mat],
                mpm_info.materials.sand_alpha[i_mat],
                implicit_info.liquid_J_min[None],
                implicit_info.pair_sigma_eps[None],
                mpm_info.EPS[None],
            )
            x_grad_next = mpm_state.particles.pos_next.grad[i_p, i_b]
            v_grad = mpm_state.particles.vel_next.grad[i_p, i_b] + dt * x_grad_next
            C_grad = mpm_state.particles.C_next.grad[i_p, i_b] + dt * F_trial_grad @ F.transpose()
            x_grad = x_grad_next
            for i_n_ in qd.static(range(8)):
                v_node = u_nodes[i_n_, :] / dt
                grad_w_node = grad_w[i_n_, :]
                i_n = slots[i_n_]
                if sparse_grid.nodes_is_fixed[i_n] == 0:
                    u_grad = (w[i_n_] * v_grad + C_grad @ grad_w_node) / dt
                    qd.atomic_add(newton_rows.gradient[i_n], u_grad)
                x_grad = (
                    x_grad
                    + v_node.dot(v_grad) * grad_w_node
                    + func_q1_weight_hessian(i_n_, fx, inv_dx) @ (C_grad.transpose() @ v_node)
                )
            mpm_state.particles.pos.grad[i_p, i_b] = mpm_state.particles.pos.grad[i_p, i_b] + x_grad
            mpm_state.particles.F.grad[i_p, i_b] = (
                mpm_state.particles.F.grad[i_p, i_b] + F_inc.transpose() @ F_trial_grad
            )
            mpm_state.particles.Jp.grad[i_p, i_b] = mpm_state.particles.Jp.grad[i_p, i_b] + Jp_grad
    for i_p, i_b in qd.ndrange(n_particles, n_envs, axes=qd.static(eoa(mpm_state.particles.pos))):
        if not mpm_state.particles.is_active[i_p, i_b]:
            mpm_state.particles.pos.grad[i_p, i_b] = (
                mpm_state.particles.pos.grad[i_p, i_b] + mpm_state.particles.pos_next.grad[i_p, i_b]
            )
            mpm_state.particles.vel.grad[i_p, i_b] = (
                mpm_state.particles.vel.grad[i_p, i_b] + mpm_state.particles.vel_next.grad[i_p, i_b]
            )
            mpm_state.particles.C.grad[i_p, i_b] = (
                mpm_state.particles.C.grad[i_p, i_b] + mpm_state.particles.C_next.grad[i_p, i_b]
            )
            mpm_state.particles.F.grad[i_p, i_b] = (
                mpm_state.particles.F.grad[i_p, i_b] + mpm_state.particles.F_next.grad[i_p, i_b]
            )
            mpm_state.particles.Jp.grad[i_p, i_b] = (
                mpm_state.particles.Jp.grad[i_p, i_b] + mpm_state.particles.Jp_next.grad[i_p, i_b]
            )
        mpm_state.particles.pos_next.grad[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
        mpm_state.particles.vel_next.grad[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
        mpm_state.particles.C_next.grad[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)
        mpm_state.particles.F_next.grad[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)
        mpm_state.particles.Jp_next.grad[i_p, i_b] = 0.0


@qd.kernel
def kernel_mpm_elastic_and_kinetic_adjoint(
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
):
    """Pull the adjoint displacement back through elastic and muscle terms and seed particle-to-grid node adjoints."""
    n_particles = mpm_state.particles.pos.shape[0]
    for i_n in range(newton_rows.n_rows[None]):
        dt = mpm_info.substep_dt[None]
        mass = sparse_grid.nodes_mass[i_n]
        sparse_grid.nodes_momentum.grad[i_n] = qd.Vector.zero(gs.qd_float, 3)
        if mass > 0.0 and sparse_grid.nodes_is_fixed[i_n] == 0:
            node_lam = newton_rows.solution[i_n]
            sparse_grid.nodes_mass.grad[i_n] = -node_lam.dot(
                sparse_grid.nodes_u[i_n] - dt * sparse_grid.nodes_vel_free[i_n]
            )
            sparse_grid.nodes_vel_free.grad[i_n] = (mass * dt) * node_lam
        else:
            sparse_grid.nodes_mass.grad[i_n] = 0.0
            sparse_grid.nodes_vel_free.grad[i_n] = qd.Vector.zero(gs.qd_float, 3)
    for i_p_ in range(implicit_state.sorted_particles.n_valid[None]):
        inv_dx = mpm_info.inv_dx[None]
        dt = mpm_info.substep_dt[None]
        scale = mpm_info.particle_volume[None] / mpm_info.particle_volume_scale[None] * dt**2
        i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
        x_p = mpm_state.particles.pos[i_p, i_b]
        F = mpm_state.particles.F[i_p, i_b]
        Jp = mpm_state.particles.Jp[i_p, i_b]
        fx = x_p * inv_dx - cell.cast(gs.qd_float)
        _w, grad_w = func_q1_stencil(fx, inv_dx)
        slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
        u_nodes = func_gather_stencil(slots, sparse_grid.nodes_u)
        lam_nodes = func_gather_stencil(slots, newton_rows.solution)
        F_inc = qd.Matrix.identity(gs.qd_float, 3) + u_nodes.transpose() @ grad_w
        F_trial = F_inc @ F
        lam_grad = lam_nodes.transpose() @ grad_w
        lam_grad_F = lam_grad @ F

        i_mat = mpm_info.particles.material_idx[i_p]
        model, mu, lam = func_particle_lame(i_mat, Jp, mpm_info)
        U, S, V = gu.qd_svd(F_trial)
        sigma = func_diagonal(S)
        _psi, g, A = func_elastic_principal(
            model,
            sigma,
            mu,
            lam,
            implicit_info.hencky_sigma_min[None],
            implicit_info.liquid_band[None],
            implicit_info.extension_sigma_min[None],
            implicit_info.extension_stiffness[None],
            compute_derivatives=True,
        )
        P = U @ func_diagonal_matrix(g) @ V.transpose()
        dP = func_isotropic_first_piola_differential(U, V, sigma, g, A, lam_grad_F, implicit_info.pair_sigma_eps[None])
        Jp_grad = gs.qd_float(0.0)
        if model == MPM_MODEL.SNOW:
            Jp_grad = 10.0 * scale * (P * lam_grad_F).sum()

        m_dir = mpm_info.particles.muscle_direction[i_p]
        fiber_k = mpm_info.materials.muscle_stiffness[i_mat]
        actu = mpm_state.particles.actu[i_p, i_b]
        active_k = fiber_k * qd.max(actu, 0.0)
        F_fiber = F_trial @ m_dir
        lam_grad_F_fiber = lam_grad_F @ m_dir
        P = P + active_k * F_fiber.outer_product(m_dir)
        dP = dP + active_k * lam_grad_F_fiber.outer_product(m_dir)
        actu_grad = -scale * fiber_k * gs.qd_float(actu > 0.0) * F_fiber.dot(lam_grad_F_fiber)

        F_grad = -scale * (F_inc.transpose() @ dP + lam_grad.transpose() @ P)
        PFt = P @ F.transpose()
        dPFt = dP @ F.transpose()
        x_grad = qd.Vector.zero(gs.qd_float, 3)
        for i_n_ in qd.static(range(8)):
            grad_w_grad = -scale * (PFt.transpose() @ lam_nodes[i_n_, :] + dPFt.transpose() @ u_nodes[i_n_, :])
            x_grad = x_grad + func_q1_weight_hessian(i_n_, fx, inv_dx) @ grad_w_grad

        mpm_state.particles.pos.grad[i_p, i_b] = mpm_state.particles.pos.grad[i_p, i_b] + x_grad
        mpm_state.particles.F.grad[i_p, i_b] = mpm_state.particles.F.grad[i_p, i_b] + F_grad
        mpm_state.particles.Jp.grad[i_p, i_b] = mpm_state.particles.Jp.grad[i_p, i_b] + Jp_grad
        mpm_state.particles.actu.grad[i_p, i_b] = mpm_state.particles.actu.grad[i_p, i_b] + actu_grad


@qd.kernel
def kernel_mpm_stage_polar_R(
    adjoint_loss: qd.Tensor,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    newton_config: qd.template(),
):
    """Stage start-of-substep polar rotation `U @ V^T` for particles with wall or rigid contacts and seed loss."""
    n_particles = mpm_state.particles.pos.shape[0]
    for i_b in range(adjoint_loss.shape[0]):
        adjoint_loss[i_b] = 0.0
        adjoint_loss.grad[i_b] = 1.0
    for i_p_ in range(implicit_state.sorted_particles.n_valid[None]):
        is_needed = implicit_state.sorted_particles.walls_stiffness[i_p_].norm_sqr() > 0.0
        if qd.static(newton_config.has_rigid_contact):
            is_needed = is_needed or implicit_state.rigid_contacts.geom_idx[i_p_] >= 0
        if is_needed:
            i_p, i_b, _ = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
            U, _S, V = gu.qd_svd(mpm_state.particles.F[i_p, i_b])
            implicit_state.sorted_particles.polar_R[i_p_] = U @ V.transpose()
            implicit_state.sorted_particles.polar_R.grad[i_p_] = qd.Matrix.zero(gs.qd_float, 3, 3)


@qd.kernel
def kernel_mpm_wall_spring_residual(
    adjoint_loss: qd.Tensor,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    links_state: LinksState,
    particle_constraints: MPMParticleConstraints,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    newton_config: qd.template(),
    is_constrained: qd.template(),
):
    """Evaluate `-lambda . grad E_wall_spring` so Quadrants autodiff reverses walls and particle springs."""
    for i_p_ in range(implicit_state.sorted_particles.keys.shape[0]):
        if i_p_ < implicit_state.sorted_particles.n_valid[None]:
            n_particles = mpm_state.particles.pos.shape[0]
            inv_dx = mpm_info.inv_dx[None]
            dt = mpm_info.substep_dt[None]
            eps = mpm_info.EPS[None]
            lower = mpm_info.boundary.lower[None]
            upper = mpm_info.boundary.upper[None]
            i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
            has_walls = implicit_state.sorted_particles.walls_stiffness[i_p_].norm_sqr() > 0.0
            has_spring = False
            if qd.static(is_constrained):
                has_spring = particle_constraints.is_constrained[i_p, i_b] != 0
            if has_walls or has_spring:
                x_p = mpm_state.particles.pos[i_p, i_b]
                v_p = mpm_state.particles.vel[i_p, i_b]
                fx = x_p * inv_dx - cell.cast(gs.qd_float)
                w, _ = func_q1_stencil(fx, inv_dx)
                slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
                u_nodes = func_gather_stencil(slots, sparse_grid.nodes_u)
                lam_nodes = func_gather_stencil(slots, newton_rows.solution)
                disp = u_nodes.transpose() @ w
                lam_p = lam_nodes.transpose() @ w
                loss_p = gs.qd_float(0.0)
                if has_walls:
                    R = implicit_state.sorted_particles.polar_R[i_p_]
                    signs = implicit_state.sorted_particles.walls_sign[i_p_]
                    walls_k = implicit_state.sorted_particles.walls_stiffness[i_p_]
                    for i in qd.static(range(3)):
                        if walls_k[i] > 0.0:
                            sign_i = signs[i]
                            gap_i = upper[i] - x_p[i] if sign_i < 0.0 else x_p[i] - lower[i]
                            normal = sign_i * qd.Vector(
                                [gs.qd_float(i == j) for j in qd.static(range(3))], dt=gs.qd_float
                            )
                            n_rest = R.transpose() @ normal
                            invweight = n_rest.dot(implicit_info.contact_invweight[i_p] @ n_rest)
                            stiffness_i, target_i = func_band_row(
                                implicit_info.wall_sol_params[None], gap_i, sign_i * v_p[i], invweight, dt, eps
                            )
                            gap_u = sign_i * disp[i] - target_i
                            if gap_u < 0.0:
                                loss_p = loss_p - lam_p[i] * (stiffness_i * gap_u * sign_i)
                if qd.static(is_constrained):
                    if has_spring:
                        target_pos = particle_constraints.target_pos[i_p, i_b]
                        target_disp = qd.Vector.zero(gs.qd_float, 3)
                        i_l = particle_constraints.link_idx[i_p, i_b]
                        if i_l >= 0:
                            target_pos = gu.qd_transform_by_trans_quat(
                                particle_constraints.link_local_pos[i_p, i_b],
                                links_state.pos[i_l, i_b],
                                links_state.quat[i_l, i_b],
                            )
                            target_disp = dt * func_vel_at_point(i_l, i_b, target_pos, links_state)
                        if qd.static(newton_config.has_rigid_dofs):
                            target_pos = target_pos + target_disp
                        _energy_s, grad_spring, _curv_s = func_spring_terms(
                            implicit_state.sorted_particles.constraint_spring[i_p_],
                            implicit_state.sorted_particles.constraint_damping[i_p_],
                            target_pos,
                            target_disp,
                            x_p,
                            disp,
                        )
                        loss_p = loss_p - lam_p.dot(grad_spring)
                qd.atomic_add(adjoint_loss[i_b], loss_p)


@qd.kernel
def kernel_mpm_finish_polar_R_grad(
    adjoint_loss: qd.Tensor,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    mpm_info: MPMInfo,
    newton_config: qd.template(),
):
    """Pull staged polar rotation adjoints back to the start-of-substep deformation gradient and clear scratch grads."""
    n_particles = mpm_state.particles.pos.shape[0]
    for i_b in range(adjoint_loss.shape[0]):
        adjoint_loss.grad[i_b] = 0.0
    for i_n in range(sparse_grid.n_blocks[None] * 64):
        sparse_grid.nodes_mass.grad[i_n] = 0.0
        sparse_grid.nodes_momentum.grad[i_n] = qd.Vector.zero(gs.qd_float, 3)
        sparse_grid.nodes_vel_free.grad[i_n] = qd.Vector.zero(gs.qd_float, 3)
    for i_p_ in range(implicit_state.sorted_particles.n_valid[None]):
        is_needed = implicit_state.sorted_particles.walls_stiffness[i_p_].norm_sqr() > 0.0
        if qd.static(newton_config.has_rigid_contact):
            is_needed = is_needed or implicit_state.rigid_contacts.geom_idx[i_p_] >= 0
        if is_needed:
            R_grad = implicit_state.sorted_particles.polar_R.grad[i_p_]
            if R_grad.norm_sqr() > 0.0:
                i_p, i_b, _ = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
                U, S, V = gu.qd_svd(mpm_state.particles.F[i_p, i_b])
                mpm_state.particles.F.grad[i_p, i_b] = mpm_state.particles.F.grad[
                    i_p, i_b
                ] + func_polar_rotation_backward(U, S, V, R_grad, mpm_info.EPS[None])
            implicit_state.sorted_particles.polar_R.grad[i_p_] = qd.Matrix.zero(gs.qd_float, 3, 3)
