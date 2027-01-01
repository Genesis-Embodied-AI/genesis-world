import functools
import math
import textwrap
from collections.abc import Iterator, Mapping
from enum import auto
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

import igl

import quadrants as qd
from quadrants.algorithms import sort as radix_sort
from quadrants.algorithms import sort_scratch_slots

import genesis as gs
import genesis.utils.element as eu
import genesis.utils.geom as gu
import genesis.utils.simt as su
from genesis.constants import IntEnum
from genesis.engine.bvh import (
    BVH_NODES,
    BoxQuery,
    BVHLeaves,
    BVHQueryResults,
    BVHState,
    InstancesQuery,
    build_packed_instances,
    func_aabb_intersects_aabb,
    func_bvh_query_leaves,
    func_bvh_traverse,
    get_bvh_data,
    get_meshes_trees,
    kernel_build_bvh,
    kernel_build_instances_tree,
)
from genesis.engine.solvers.base_solver import ERROR_CODE
from genesis.engine.solvers.fem_solver import (
    ELEMENTS,
    FEM_STAGE,
    SURFACE_ELEMENTS,
    VERTICES,
    FEMInfo,
    FEMSolver,
    FEMState,
    FEMVertexConstraints,
    func_accumulate_vertices,
    func_elastic_product,
    func_element_energy_gradient_damped,
    func_element_mapping_matrix,
    func_is_vertex_free,
)
from genesis.engine.solvers.rigid.abd.forward_kinematics import kernel_update_all_verts
from genesis.engine.solvers.rigid.collider.broadphase import func_is_link_pair_bound
from genesis.engine.solvers.rigid.constraint.solver import func_equality_link_rows, func_mark_link_constrained
from genesis.engine.solvers.rigid.data import (
    DOFS,
    GEOMS,
    LINKS,
    DofsState,
    DynInfo,
    DynState,
    EntitiesInfo,
    EqualitiesInfo,
    FacesInfo,
    GeomsInfo,
    GeomsState,
    JointsInfo,
    LinksInfo,
    LinksState,
    RigidInfo,
    VertsInfo,
    VertsState,
)
from genesis.engine.solvers.rigid.rigid_solver import RIGID_STAGE, RigidSolver
from genesis.options.solvers import SAPCouplerOptions
from genesis.repr_base import RBC
from genesis.utils.data import (
    ENVS,
    Config,
    Data,
    DataItem,
    DataKind,
    Size,
    eoa,
    field,
    iter_data,
)
from genesis.utils.misc import (
    get_gpu_block_shared_memory_bytes,
    qd_to_numpy,
    tensor_to_array,
)

from .base_coupler import Coupler

if TYPE_CHECKING:
    from genesis.engine.simulator import Simulator
    from genesis.engine.solvers.base_solver import Solver


class SAP_ERROR_CODE(ERROR_CODE):
    """The error flags the SAP coupler writes in its errno (see 'ErrnoMixin.register_errors')."""

    OVERFLOW_CONTACT_CANDIDATES = auto()
    OVERFLOW_CONTACTS = auto()
    INVALID_SOLVE = auto()
    # The broad pairs a query keeps before its plane test, past their share in an environment
    OVERFLOW_BROAD_PAIRS = auto()


MARCHING_TETS_EDGE_TABLE = (
    (-1, -1, -1, -1),
    (0, 3, 2, -1),
    (0, 1, 4, -1),
    (4, 3, 2, 1),
    (1, 2, 5, -1),
    (0, 3, 5, 1),
    (0, 2, 5, 4),
    (3, 5, 4, -1),
    (3, 4, 5, -1),
    (4, 5, 2, 0),
    (1, 5, 3, 0),
    (1, 5, 2, -1),
    (1, 2, 3, 4),
    (0, 4, 1, -1),
    (0, 2, 3, -1),
    (-1, -1, -1, -1),
)

TET_EDGES = (
    (0, 1),
    (1, 2),
    (2, 0),
    (0, 3),
    (1, 3),
    (2, 3),
)

# Slope of the cost along a Newton step below which the line search takes the full step, at the round-off level of the
# cost: the relative bound of double precision, scaled to the precision of the simulation. A looser bound takes full
# steps that increase the cost, and the Newton iterations cycle.
LINESEARCH_COST_ATOL = 1e-30
LINESEARCH_COST_RTOL = 1e-15

# Smallest component of the pressure gradient of a tet along the normal of its contact, towards the inside of its body,
# relative to the norm of that gradient and in units of the precision of the simulation, below which the component is
# round-off. The stiffness of a contact is its area times this component, harmonically averaged over both sides, so
# that a contact without a pressure increasing into a side has no stiffness.
CONTACT_GRAD_RTOL = 4.0

# Smallest pivot of the Cholesky factorization of the Hessian restricted to the rigid motions of a FEM entity, relative
# to its diagonal entry and in units of the precision of the simulation, below which the pivot is round-off and its
# rigid motion depends on the previous ones (see func_inverse_psd6). The rounding of an n x n factorization perturbs each
# diagonal entry by up to n + 1 units of the precision times that entry, 7 here, which the bound multiplies by 4 for the
# growth of the factors of the previous pivots.
COARSE_PIVOT_RTOL = 28.0

# Smallest area of a contact polygon, stiffness of a contact and largest signed distance of a contact, in SI units,
# below which (above which for the distance) a contact transmits no force a solve resolves. These are physical floors,
# the same in both precisions, whereas the round-off bounds above scale with the precision. In single precision, the
# separation floor lies below the resolution of a position, so that it reads as any separation at all.
CONTACT_AREA_MIN = 1e-10
CONTACT_STIFFNESS_MIN = 1e-10
CONTACT_SEPARATION_MAX = 1e-10

# Stiffness of the contact of each vertex of a rigid geom with the floor, in N/m, whatever the mass of its link and its
# number of vertices. The softer of it and the near-rigid regularization of the contact (see 'sap_beta' in
# SAPCouplerOptions) sets the compliance of the contact, this stiffness for heavy links.
RIGID_FLOOR_VERT_STIFFNESS = 1.0e6

# Near-rigid threshold of the equality constraints: the regularization keeps the period of a constraint above
# EQUALITY_BETA substeps, so that the solve resolves it as rigid as it can, and the stiffness of a joint equality (see
# func_compute_regularization of JointEqualityHandler and func_regularize of LinkEqualityHandler).
EQUALITY_BETA = 0.1
EQUALITY_STIFFNESS = 1.0e8

# Largest residual of a SAP solve stopped at its Newton iteration cap, relative to the momentum and the impulses of each
# of its bodies (see func_update_envs_active): a momentum left unbalanced above a tenth of them leaves velocities off by
# as much, which inject energy into the contacts, while a solve stopped below it, as on a rare spike of the iterations,
# keeps a meaningful output.
CAP_RESIDUAL_MAX = 0.1

# Default tolerance of a SAP solve on its gradient relative to the momentum of its environment, by precision: double
# precision solves for accuracy, single precision for speed (see SAPCouplerOptions).
CONVERGENCE_RTOL_DEFAULT = {np.float64: 1e-4, np.float32: 1e-3}

# The items of a unit, the share of work whose sums every per-environment total adds up in a fixed order, so that the
# solve is reproducible bitwise: the lanes of a GPU subgroup take one item each and sum them along a fixed tree, a CPU
# thread takes them in a row. The vertices, dofs, elements and constraints of each environment split into units.
UNIT_SIZE = 32
# The sums a unit of FEM vertices or rigid dofs holds, and a unit of constraints (see VERTEX_DOF_SUM, CONSTRAINT_SUM).
N_VERTEX_DOF_SUMS = 8
N_CONSTRAINT_SUMS = 3
# The shares of the contacts of a rigid link that the subgroups of a link sum apart on GPU, so that a link with many
# contacts takes several subgroups, and that each dof adds up in order (see func_compute_link_wrench).
N_LINK_WRENCH_SHARES = 2
# The most dofs of the kinematic chain of a contact the kernels hold in registers, by scene (see SAPConfig)
CHAIN_DOFS_SIZES = (16, 64)


class CONSTRAINT_OP(IntEnum):
    """Enum for the operations of the SAP solve on its constraints, the contact pairs and the equality constraints."""

    GRADIENT_HESSIAN = auto()
    """Impulse and Hessian of each constraint at the current velocities."""
    MATRIX_VECTOR_PRODUCT = auto()
    """Product of the Hessian of each constraint with the Jacobian of the search direction."""
    SEARCH_DIRECTION = auto()
    """Change of the constraint velocities along the Newton step."""
    LINE_DERIVATIVES = auto()
    """First and second derivatives of the cost along the Newton step."""
    ENERGY = auto()
    """Cost of the constraints at the start of the line search."""


class VERTEX_DOF_OP(IntEnum):
    """Enum for the operations of the SAP solve on the FEM vertices and the rigid dofs."""

    GRADIENT = auto()
    """Gradient with the impulses of the constraints, preconditioner, and the squared norms of convergence."""
    PCG_INIT = auto()
    """Residual and preconditioned residual at the start of the conjugate gradient, and their product."""
    PCG_SEARCH_DIRECTION = auto()
    """Search direction, and the product of the mass matrix with it."""
    PCG_PTAP = auto()
    """Product of the Hessian with the search direction, and of the search direction with it."""
    PCG_UPDATE = auto()
    """Solution, residual and preconditioned residual stepped along the search direction."""
    LINESEARCH_INIT = auto()
    """Velocities at the start of the line search, and the slope of the cost along the Newton step."""
    ENERGY = auto()
    """Free motion part of the cost at the start of the line search."""
    LINESEARCH_D2_ELLA_D_ALPHA2 = auto()
    """Second derivative of the free motion part of the cost along the Newton step."""
    LINESEARCH_VELOCITY = auto()
    """Velocities at the current step size, and the free motion part of the slope of the cost."""


class VERTEX_DOF_SUM(IntEnum):
    """
    The sums of the units of vertices and dofs (see func_compute_vertices_dofs).

    Each operation writes its own, which the operations that read them consume before another operation writes them
    again: the squared norms of convergence, then r^T z and the residual restricted to the rigid motions of the entity
    of the unit, p^T A p, then the slope, energy and second derivative of the free motion part of the cost along the
    Newton step at its start, and its first derivative.
    """

    GRAD_NORM_SQ = 0
    MOMENTUM_NORM_SQ = 1
    IMPULSE_NORM_SQ = 2
    RTZ = 0
    COARSE_RHS = 1
    PTAP = 7
    SLOPE = 0
    ENERGY = 1
    ENERGY_SCALE = 4
    D2_ELLA_D_ALPHA2 = 2
    D_ELL_D_ALPHA = 3

    @staticmethod
    def of_op(op: VERTEX_DOF_OP) -> tuple[int, ...]:
        """Return the sums an operation writes (see VERTEX_DOF_OP)."""
        coarse_rhs = tuple(range(VERTEX_DOF_SUM.COARSE_RHS, VERTEX_DOF_SUM.COARSE_RHS + 6))
        match op:
            case VERTEX_DOF_OP.GRADIENT:
                return (VERTEX_DOF_SUM.GRAD_NORM_SQ, VERTEX_DOF_SUM.MOMENTUM_NORM_SQ, VERTEX_DOF_SUM.IMPULSE_NORM_SQ)
            case VERTEX_DOF_OP.PCG_INIT | VERTEX_DOF_OP.PCG_UPDATE:
                return (VERTEX_DOF_SUM.RTZ, *coarse_rhs)
            case VERTEX_DOF_OP.PCG_SEARCH_DIRECTION:
                return ()
            case VERTEX_DOF_OP.PCG_PTAP:
                return (VERTEX_DOF_SUM.PTAP,)
            case VERTEX_DOF_OP.LINESEARCH_INIT:
                return (VERTEX_DOF_SUM.SLOPE,)
            case VERTEX_DOF_OP.ENERGY:
                return (VERTEX_DOF_SUM.ENERGY, VERTEX_DOF_SUM.ENERGY_SCALE)
            case VERTEX_DOF_OP.LINESEARCH_D2_ELLA_D_ALPHA2:
                return (VERTEX_DOF_SUM.D2_ELLA_D_ALPHA2,)
            case VERTEX_DOF_OP.LINESEARCH_VELOCITY:
                return (VERTEX_DOF_SUM.D_ELL_D_ALPHA,)


class CONSTRAINT_SUM(IntEnum):
    """
    The sums of the units of constraints (see func_compute_constraints): the first and second derivatives of their cost
    along the Newton step, and their cost at its start.
    """

    D_ELL_D_ALPHA = 0
    D2_ELL_D_ALPHA2 = 1
    ENERGY = 2

    @staticmethod
    def of_op(op: CONSTRAINT_OP) -> tuple[int, ...]:
        """Return the sums an operation writes (see CONSTRAINT_OP)."""
        match op:
            case CONSTRAINT_OP.LINE_DERIVATIVES:
                return (CONSTRAINT_SUM.D_ELL_D_ALPHA, CONSTRAINT_SUM.D2_ELL_D_ALPHA2)
            case CONSTRAINT_OP.ENERGY:
                return (CONSTRAINT_SUM.ENERGY,)
            case CONSTRAINT_OP.GRADIENT_HESSIAN | CONSTRAINT_OP.MATRIX_VECTOR_PRODUCT | CONSTRAINT_OP.SEARCH_DIRECTION:
                return ()


# The vertices and elements of the tetrahedral volume meshes of the rigid geoms
RIGID_VOLUME_VERTS = Size("rigid_volume_verts")
RIGID_VOLUME_ELEMS = Size("rigid_volume_elems")
# The FEM entities, the units of the FEM vertices then of the rigid dofs, and of the FEM elements (see UNIT_SIZE)
FEM_ENTITIES = Size("fem_entities")
VERTEX_UNITS = Size("vertex_units")
VERTEX_DOF_UNITS = Size("vertex_dof_units")
ELEMENT_UNITS = Size("element_units")
# The constraint handlers, the slots of their constraints over all environments, the units of the sorted constraints of
# every environment, and the scratch of the device radix sort of their keys.
CONSTRAINT_HANDLERS = Size("constraint_handlers")
CONSTRAINT_SLOTS_BATCH = Size("constraint_slots_batch")
CONSTRAINT_UNITS_BATCH = Size("constraint_units_batch")
CONSTRAINT_SORT_SLOTS = Size("constraint_sort_slots")
# The entries of the lists of the contacts of the FEM vertices and of the rigid links, and the wrench shares of a link
FEM_INCIDENCE_BATCH = Size("fem_incidence_batch")
LINK_INCIDENCE_BATCH = Size("link_incidence_batch")
LINK_WRENCH_SHARES = Size("link_wrench_shares")
# The contact pairs of each environment over every kind of contact
SAP_CONTACTS = Size("sap_contacts")
# The entries of the mass blocks of the rigid dofs, each block holding the square of its dofs
MASS_BLOCK_ENTRIES = Size("mass_block_entries")
# The slots of the two kinematic chains of a contact of every CPU thread (see func_link_point_delassus)
CHAIN_SLOTS = Size("chain_slots")

# Labels of the arrays that the solvers and the contact types of a scene leave unused
FEM = "fem"
RIGID = "rigid"
FEM_PRESSURE = "fem_pressure"
RIGID_VOLUME = "rigid_volume"
TET_CONTACT = "tet_contact"
LINK_CONSTRAINTS = "link_constraints"
HOST_SORT = "host_sort"
DEVICE_SORT = "device_sort"
LAGGED_FRICTION = "lagged_friction"
SCRATCH_CHAIN_STORAGE = "scratch_chain_storage"


class SAPFEMVertices(Data, kind=DataKind.SCRATCH, shape=(VERTICES, ENVS)):
    """The velocities of the FEM vertices that the SAP solve iterates on, with the vectors of its solves."""

    v: qd.Tensor = field((float, 3))
    # Difference of the velocity with the reference one (see kernel_init_sap_solve)
    v_delta: qd.Tensor = field((float, 3))
    grad: qd.Tensor = field((float, 3))
    impulse: qd.Tensor = field((float, 3))
    # Gradient of the cost at the reference velocity (see kernel_init_sap_solve)
    grad_ref: qd.Tensor = field((float, 3))
    # Diagonal 3x3 block of the Hessian, whose inverse `prec` is the preconditioner
    diag3x3: qd.Tensor = field((float, (3, 3)))
    prec: qd.Tensor = field((float, (3, 3)))
    # The vectors of the preconditioned conjugate gradient (PCG) solve
    x: qd.Tensor = field((float, 3))
    r: qd.Tensor = field((float, 3))
    z: qd.Tensor = field((float, 3))
    p: qd.Tensor = field((float, 3))
    Ap: qd.Tensor = field((float, 3))
    # Velocity the line search starts from
    v_prev: qd.Tensor = field((float, 3))
    # Product of the Hessian of the free motion with the Newton step
    Ax: qd.Tensor = field((float, 3))


class SAPRigidDofs(Data, kind=DataKind.SCRATCH, shape=(DOFS, ENVS)):
    """The velocities of the rigid dofs that the SAP solve iterates on, with the vectors of its solves."""

    v: qd.Tensor = field(float)
    # Difference of the velocity with the free-motion one, and its product with the mass matrix
    v_delta: qd.Tensor = field(float)
    Mv_delta: qd.Tensor = field(float)
    grad: qd.Tensor = field(float)
    impulse: qd.Tensor = field(float)
    # The vectors of the preconditioned conjugate gradient (PCG) solve, `Mp` the product of the mass matrix with `p`
    x: qd.Tensor = field(float)
    r: qd.Tensor = field(float)
    z: qd.Tensor = field(float)
    p: qd.Tensor = field(float)
    Mp: qd.Tensor = field(float)
    Ap: qd.Tensor = field(float)
    # Velocity the line search starts from
    v_prev: qd.Tensor = field(float)
    # Product of the mass matrix with the Newton step
    Mx: qd.Tensor = field(float)


class SAPEnvs(Data, kind=DataKind.SCRATCH, shape=(ENVS,)):
    """The convergence state of the SAP solve of each environment, with the scalars of its solves."""

    is_active: qd.Tensor = field(bool)
    is_pcg_active: qd.Tensor = field(bool)
    is_linesearch_active: qd.Tensor = field(bool)
    # Largest residual of the bodies at the last convergence check, each relative to its momentum and its impulses
    relative_residual: qd.Tensor = field(float)
    # The scalars of the preconditioned conjugate gradient (PCG) solve, those of the FEM vertices when it solves the
    # rigid dofs apart (see is_pcg_coupled)
    rTz: qd.Tensor = field(float)
    rTz_fem_threshold: qd.Tensor = field(float)
    rTz_rigid_threshold: qd.Tensor = field(float)
    beta: qd.Tensor = field(float)
    # Cost scale at the start of the line search, then the cost at the start of that of the previous Newton iteration
    energy_scale: qd.Tensor = field(float)
    energy_newton_prev: qd.Tensor = field(float)
    # Step size, and slope of the cost along the Newton step
    step_size: qd.Tensor = field(float)
    slope: qd.Tensor = field(float)
    # First and second derivatives of the cost along the step, the latter of its free motion alone too
    d_ell_d_alpha: qd.Tensor = field(float)
    d2_ellA_d_alpha2: qd.Tensor = field(float)
    d2_ell_d_alpha2: qd.Tensor = field(float)
    d_ell_d_alpha_scale: qd.Tensor = field(float)
    # Bracket of the step size and its tolerance
    alpha_lo: qd.Tensor = field(float)
    alpha_hi: qd.Tensor = field(float)
    alpha_tol: qd.Tensor = field(float)
    # Scaled derivative of the cost at the bounds of the bracket and at the step, the derivative of the latter along the
    # step, and the last two bracket widths
    f_lo: qd.Tensor = field(float)
    f_hi: qd.Tensor = field(float)
    f: qd.Tensor = field(float)
    d_f_d_alpha: qd.Tensor = field(float)
    minus_dalpha: qd.Tensor = field(float)
    minus_dalpha_prev: qd.Tensor = field(float)
    # Whether a constraint couples the FEM vertices with the rigid dofs, the conjugate gradient solving them together.
    # Otherwise it solves each part apart, with the scalars of the rigid dofs below (see func_init_pcg_solve).
    is_pcg_coupled: qd.Tensor = field(bool)
    is_pcg_fem_active: qd.Tensor = field(bool)
    is_pcg_rigid_active: qd.Tensor = field(bool)
    rTz_rigid: qd.Tensor = field(float)
    beta_rigid: qd.Tensor = field(float)


class SAPFEMCoarse(Data, kind=DataKind.SCRATCH, shape=(FEM_ENTITIES, ENVS)):
    """The rigid motions of each FEM entity, the coarse space that solves at once what a stiff contact couples."""

    # Point the rotations of the entity are about
    x_ref: qd.Tensor = field((float, 3))
    # Moments of order 0, 1 and 2 of the inertia of the vertices about `x_ref`
    mass: qd.Tensor = field(float)
    mass_first: qd.Tensor = field((float, 3))
    mass_second: qd.Tensor = field((float, (3, 3)))
    # Generalized inverse of the Hessian of the cost restricted to the rigid motions, which is singular when the free
    # vertices of the entity do not span them, as when all of them but one are constrained (see func_inverse_psd6).
    A_inv: qd.Tensor = field((float, (6, 6)))
    # Rigid motion solving the residual restricted to the rigid motions
    sol: qd.Tensor = field((float, 6))


class SAPConstraintOrder(Data, kind=DataKind.SCRATCH):
    """The sorted constraints of every environment, their units, and the contacts of each vertex and link."""

    # Start of the constraints of each handler in their concatenation, then their total
    handlers_constraint_start: qd.Tensor = field(int, shape=(CONSTRAINT_HANDLERS + 1,))
    # Sort key of each constraint, and the slot of each sorted one in `sort_idx` (see kernel_order_constraints)
    key: qd.Tensor = field(qd.u64, shape=(CONSTRAINT_SLOTS_BATCH,))
    key_scratch: qd.Tensor = field(qd.u64, shape=(CONSTRAINT_SLOTS_BATCH,))
    sort_idx: qd.Tensor = field(int, shape=(CONSTRAINT_SLOTS_BATCH,))
    sort_idx_scratch: qd.Tensor = field(int, shape=(CONSTRAINT_SLOTS_BATCH,))
    # Scratch of the device radix sort, then of the host one
    sort_scratch: qd.Tensor = field(qd.u32, shape=(CONSTRAINT_SORT_SLOTS,), labels=DEVICE_SORT)
    sort_histogram: qd.Tensor = field(int, shape=(256, ENVS), labels=HOST_SORT)
    envs_next_idx: qd.Tensor = field(int, shape=(ENVS,), labels=HOST_SORT)
    n_constraints_batch: qd.Tensor = field(int, shape=())
    # Start of the sorted constraints of each environment
    envs_constraint_start: qd.Tensor = field(int, shape=(ENVS + 1,))
    # Environment and start of each unit of UNIT_SIZE sorted constraints, and those of each environment
    units_env_idx: qd.Tensor = field(int, shape=(CONSTRAINT_UNITS_BATCH,))
    units_start: qd.Tensor = field(int, shape=(CONSTRAINT_UNITS_BATCH,))
    n_units_batch: qd.Tensor = field(int, shape=())
    envs_unit_start: qd.Tensor = field(int, shape=(ENVS + 1,))
    # Start of the list of the contacts of each FEM vertex, then of each rigid link
    fem_vertices_incidence_start: qd.Tensor = field(int, shape=(VERTICES + 1, ENVS), labels=FEM)
    fem_incidence_idx: qd.Tensor = field(int, shape=(FEM_INCIDENCE_BATCH,), labels=FEM)
    links_incidence_start: qd.Tensor = field(int, shape=(LINKS + 1, ENVS), labels=LINK_CONSTRAINTS)
    link_incidence_idx: qd.Tensor = field(int, shape=(LINK_INCIDENCE_BATCH,), labels=LINK_CONSTRAINTS)
    # Wrench of each share of the contacts of each link (see func_compute_link_wrench)
    links_wrench_force: qd.Tensor = field((float, 3), shape=(LINK_WRENCH_SHARES, ENVS), labels=LINK_CONSTRAINTS)
    links_wrench_torque: qd.Tensor = field((float, 3), shape=(LINK_WRENCH_SHARES, ENVS), labels=LINK_CONSTRAINTS)
    # Patch key of each sorted constraint, and the rank of each one sorted by it in the sorted constraints (see
    # kernel_sum_contact_patches)
    patch_key: qd.Tensor = field(qd.u64, shape=(CONSTRAINT_SLOTS_BATCH,))
    patch_sort_idx: qd.Tensor = field(int, shape=(CONSTRAINT_SLOTS_BATCH,))
    # Hessian of the cost of the contacts of each share of each link with respect to its spatial velocity, about the
    # root of its kinematic tree (see func_compute_link_wrench)
    links_wrench_hessian: qd.Tensor = field((float, (6, 6)), shape=(LINK_WRENCH_SHARES, ENVS), labels=LINK_CONSTRAINTS)


class SAPSolveLoops(Data, kind=DataKind.SCRATCH, shape=()):
    """The iterations left to each loop of the SAP solve, which runs on the device (see kernel_sap_solve)."""

    # Iterations left past the current one, resumed once an environment iterates on. The first thread of the first loop
    # of each pass saves them here from `n_*_left` (see kernel_sap_solve).
    n_newton_left_next: qd.Tensor = field(int)
    n_pcg_left_next: qd.Tensor = field(int)
    n_linesearch_left_next: qd.Tensor = field(int)
    # Ndarrays on every backend, since graph.do_while takes the same ndarray on every call
    n_newton_left: qd.Tensor = field(qd.i32, ndarray=True)
    n_pcg_left: qd.Tensor = field(qd.i32, ndarray=True)
    n_linesearch_left: qd.Tensor = field(qd.i32, ndarray=True)


class SAPState(Data, kind=DataKind.SCRATCH):
    """The data of the SAP coupler that a substep writes: the iterates of its solve and the posed pressure fields."""

    fem_vertices: SAPFEMVertices = field(labels=FEM)
    rigid_dofs: SAPRigidDofs = field(labels=RIGID)
    envs: SAPEnvs
    fem_coarse: SAPFEMCoarse = field(labels=FEM)
    constraint_order: SAPConstraintOrder
    loops: SAPSolveLoops
    # Sums of each unit of the vertices then of the dofs, of the elements, and of the constraints, added up in order
    vertices_dofs_partials: qd.Tensor = field(float, shape=(VERTEX_DOF_UNITS, N_VERTEX_DOF_SUMS, ENVS))
    elements_partials: qd.Tensor = field(float, shape=(ELEMENT_UNITS, ENVS), labels=FEM)
    constraints_partials: qd.Tensor = field(float, shape=(CONSTRAINT_UNITS_BATCH, N_CONSTRAINT_SUMS))
    # Force of each element at each corner, by vertex (see func_compute_fem_corner_force)
    fem_corners_force: qd.Tensor = field((float, 3), shape=(4 * ELEMENTS, ENVS), labels=FEM)
    fem_pressure_grad: qd.Tensor = field((float, 3), shape=(ELEMENTS, ENVS), kind=DataKind.DERIVED, labels=FEM_PRESSURE)
    rigid_volume_verts: qd.Tensor = field(
        (float, 3), shape=(RIGID_VOLUME_VERTS, ENVS), kind=DataKind.DERIVED, labels=RIGID_VOLUME
    )
    rigid_pressure_grad: qd.Tensor = field(
        (float, 3), shape=(RIGID_VOLUME_ELEMS, ENVS), kind=DataKind.DERIVED, labels=RIGID_VOLUME
    )
    # Inverse of the Hessian of the cost of each mass block of the rigid dofs, and that Hessian, factored in place into
    # its LDL^T factor, column by column (see dofs_hessian_inv_start in SAPInfo and func_invert_rigid_hessian)
    rigid_hessian_inv: qd.Tensor = field(float, shape=(MASS_BLOCK_ENTRIES, ENVS), labels=RIGID)
    rigid_hessian: qd.Tensor = field(float, shape=(MASS_BLOCK_ENTRIES, ENVS), labels=RIGID)
    # The dofs of the two kinematic chains of the contact each CPU thread takes, and their rows of L^-T J^T (see
    # func_link_point_delassus)
    chains_dof_idx: qd.Tensor = field(int, shape=(CHAIN_SLOTS,), labels=SCRATCH_CHAIN_STORAGE)
    chains_LinvTJT: qd.Tensor = field(float, shape=(3 * CHAIN_SLOTS,), labels=SCRATCH_CHAIN_STORAGE)


class SAPLaggedFriction(Data, kind=DataKind.STATE):
    """The contact pairs of the last SAP solve of each environment, whose normal impulses scale the next friction."""

    n_contacts: qd.Tensor = field(int, shape=(ENVS,))
    # Sorted keys of the contact pairs, and the normal impulse of each
    # FIXME: quadrants#1288 - Use u64 once Quadrants can expose it to Torch by zero-copy. Casting to i64 on write
    # and lookup preserves the sort order because all keys in an environment share their high bit.
    key: qd.Tensor = field(qd.i64, shape=(SAP_CONTACTS, ENVS))
    normal_impulse: qd.Tensor = field(float, shape=(SAP_CONTACTS, ENVS))


class SAPInfo(Data, kind=DataKind.CONSTANT):
    """The model of the SAP coupler: hydroelastic pressure fields, rigid volume meshes, solve layout and constants."""

    fem_pressure: qd.Tensor = field(float, shape=(VERTICES,), labels=FEM_PRESSURE)
    rigid_volume_verts0: qd.Tensor = field((float, 3), shape=(RIGID_VOLUME_VERTS,), labels=RIGID_VOLUME)
    rigid_volume_verts_geom_idx: qd.Tensor = field(int, shape=(RIGID_VOLUME_VERTS,), labels=RIGID_VOLUME)
    rigid_pressure: qd.Tensor = field(float, shape=(RIGID_VOLUME_VERTS,), labels=RIGID_VOLUME)
    rigid_volume_el2v_idx: qd.Tensor = field((int, 4), shape=(RIGID_VOLUME_ELEMS,), labels=RIGID_VOLUME)
    rigid_volume_elems_geom_idx: qd.Tensor = field(int, shape=(RIGID_VOLUME_ELEMS,), labels=RIGID_VOLUME)
    rigid_pressure_grad0: qd.Tensor = field((float, 3), shape=(RIGID_VOLUME_ELEMS,), labels=RIGID_VOLUME)
    # The edges of a tet cut by a plane, by the code of the vertices above it, and the vertices of the edges of a tet
    marching_tets_edges_idx: qd.Tensor = field((int, 4), shape=(len(MARCHING_TETS_EDGE_TABLE),), labels=TET_CONTACT)
    tet_edges_idx: qd.Tensor = field((int, 2), shape=(len(TET_EDGES),), labels=TET_CONTACT)
    # Range of each unit of the FEM vertices, and the first unit of each entity
    units_vertex_start: qd.Tensor = field(int, shape=(VERTEX_UNITS,), labels=FEM)
    units_vertex_end: qd.Tensor = field(int, shape=(VERTEX_UNITS,), labels=FEM)
    entities_unit_start: qd.Tensor = field(int, shape=(FEM_ENTITIES + 1,), labels=FEM)
    # Entity of each FEM vertex, and rank of each element corner in the corners of the vertices
    fem_vertices_entity_idx: qd.Tensor = field(int, shape=(VERTICES,), labels=FEM)
    fem_corners_rank_idx: qd.Tensor = field(int, shape=(4 * ELEMENTS,), labels=FEM)
    # End of the subtree of each link in depth-first order, and the link and tree root of each dof
    links_subtree_end: qd.Tensor = field(int, shape=(LINKS,), labels=LINK_CONSTRAINTS)
    dofs_link_idx: qd.Tensor = field(int, shape=(DOFS,), labels=LINK_CONSTRAINTS)
    dofs_root_link_idx: qd.Tensor = field(int, shape=(DOFS,), labels=LINK_CONSTRAINTS)
    # First constraint slot of each handler
    handlers_slot_start: qd.Tensor = field(int, shape=(CONSTRAINT_HANDLERS + 1,))
    n_vertex_units: qd.Tensor = field(int, shape=())
    n_element_units: qd.Tensor = field(int, shape=())
    max_fem_incidence: qd.Tensor = field(int, shape=())
    max_link_incidence: qd.Tensor = field(int, shape=())
    # Bits where the handler then the environment start in a constraint key (see kernel_order_constraints)
    constraints_handler_shift: qd.Tensor = field(int, shape=())
    constraints_env_shift: qd.Tensor = field(int, shape=())
    # The kinematic trees of the rigid solver, the bits of a body, and the bits where the handler then the environment
    # start in a patch key (see kernel_sum_contact_patches)
    n_rigid_trees: qd.Tensor = field(int, shape=())
    patches_body_bits: qd.Tensor = field(int, shape=())
    patches_handler_shift: qd.Tensor = field(int, shape=())
    patches_env_shift: qd.Tensor = field(int, shape=())
    # The most dofs a link and its ancestors hold, the slots of a kinematic chain of the scratch (see CHAIN_SLOTS)
    n_chain_dofs_max: qd.Tensor = field(int, shape=())
    # The rigid ground plane, -1 without one (see 'SAPCoupler.build')
    ground_geom_idx: qd.Tensor = field(int, shape=())
    substep_dt: qd.Tensor = field(float, shape=())
    dt_sq: qd.Tensor = field(float, shape=())
    n_newton_iterations: qd.Tensor = field(int, shape=())
    n_pcg_iterations: qd.Tensor = field(int, shape=())
    n_linesearch_iterations: qd.Tensor = field(int, shape=())
    convergence_atol: qd.Tensor = field(float, shape=())
    convergence_rtol: qd.Tensor = field(float, shape=())
    taud: qd.Tensor = field(float, shape=())
    sigma: qd.Tensor = field(float, shape=())
    # The near-rigid factor of the contact regularization, beta^2 / (4 pi^2)
    beta_factor: qd.Tensor = field(float, shape=())
    pcg_threshold: qd.Tensor = field(float, shape=())
    linesearch_ftol: qd.Tensor = field(float, shape=())
    linesearch_max_step_size: qd.Tensor = field(float, shape=())
    LINESEARCH_COST_ATOL: qd.Tensor = field(float, shape=())
    LINESEARCH_COST_RTOL: qd.Tensor = field(float, shape=())
    hydroelastic_stiffness: qd.Tensor = field(float, shape=())
    RIGID_FLOOR_VERT_STIFFNESS: qd.Tensor = field(float, shape=())
    # See CONTACT_GRAD_RTOL, COARSE_PIVOT_RTOL, CONTACT_AREA_MIN and CAP_RESIDUAL_MAX
    CONTACT_GRAD_RTOL: qd.Tensor = field(float, shape=())
    COARSE_PIVOT_RTOL: qd.Tensor = field(float, shape=())
    CONTACT_AREA_MIN: qd.Tensor = field(float, shape=())
    CONTACT_STIFFNESS_MIN: qd.Tensor = field(float, shape=())
    CONTACT_SEPARATION_MAX: qd.Tensor = field(float, shape=())
    CAP_RESIDUAL_MAX: qd.Tensor = field(float, shape=())
    stiction_tolerance: qd.Tensor = field(float, shape=())
    # Relative precision of the simulation, below which a ratio of lengths or a norm is round-off
    PRECISION: qd.Tensor = field(float, shape=())
    # Offset of the column of each rigid dof in the matrices of its mass block, its entry at the row of dof i lying at the
    # offset plus i, the blocks following each other (see rigid_hessian_inv in SAPState)
    dofs_hessian_inv_start: qd.Tensor = field(int, shape=(DOFS,), labels=RIGID)


# The contact pairs and the contact candidates of a contact handler over every environment, the joint equalities of an
# environment and of every environment, and the equalities coupling two links of every environment.
CONTACT_PAIRS_BATCH = Size("contact_pairs_batch")
CONTACT_CANDIDATES_BATCH = Size("contact_candidates_batch")
JOINT_EQUALITIES = Size("joint_equalities")
JOINT_EQUALITIES_BATCH = Size("joint_equalities_batch")
LINK_EQUALITIES_BATCH = Size("link_equalities_batch")
# The tets of the geoms of the rigid-rigid contacts
RIGID_RIGID_TETS = Size("rigid_rigid_tets")


class SAPContactInfo(Data, kind=DataKind.SCRATCH):
    """The regularized model of each contact pair, and the iterates of the solve at it."""

    # Stiffness and signed distance at the start of the substep
    stiffness: qd.Tensor = field(float)
    phi0: qd.Tensor = field(float)
    # Regularization of the normal and of the tangential impulses, and their inverses
    Rn: qd.Tensor = field(float)
    Rt: qd.Tensor = field(float)
    Rn_inv: qd.Tensor = field(float)
    Rt_inv: qd.Tensor = field(float)
    # Stabilization velocity of the normal
    vn_hat: qd.Tensor = field(float)
    # Friction coefficient, its regularized value, and 1 / (1 + mu * mu_hat)
    mu: qd.Tensor = field(float)
    mu_hat: qd.Tensor = field(float)
    mu_factor: qd.Tensor = field(float)
    # Friction coefficient times the lagged normal impulse, and the stiction velocity of the lagged friction (see
    # func_compute_contact_cost_gamma_G)
    mu_n_prev: qd.Tensor = field(float)
    vs: qd.Tensor = field(float)
    # Impulse, its Hessian, the product of the Hessian with the Jacobian of the search direction, and the change of the
    # contact velocity along the Newton step.
    gamma: qd.Tensor = field((float, 3))
    G: qd.Tensor = field((float, (3, 3)))
    GJp: qd.Tensor = field((float, 3))
    dvc: qd.Tensor = field((float, 3))
    # Total stiffness of the patch of the pair (see kernel_sum_contact_patches)
    patch_k: qd.Tensor = field(float)


class SAPContactPairs(Data, kind=DataKind.SCRATCH, shape=(CONTACT_PAIRS_BATCH,)):
    """The contact pairs of a contact handler over every environment, each handler appending its own fields."""

    # Pairs in use, in total and by environment, the latter past its share of the capacity on overflow (see
    # func_add_slot)
    n_pairs_batch: qd.Tensor = field(int, shape=())
    n_pairs: qd.Tensor = field(int, shape=(ENVS,))
    # Environment of each pair, and its key, unique among the pairs of the environment (see kernel_order_constraints)
    env_idx: qd.Tensor = field(int)
    key: qd.Tensor = field(qd.u64)
    contact_pos: qd.Tensor = field((float, 3))
    contact_info: SAPContactInfo


class SAPContactCandidates(Data, kind=DataKind.SCRATCH, shape=(CONTACT_CANDIDATES_BATCH,)):
    """The contact candidates of a contact handler over every environment, each handler appending its own fields."""

    # Candidates in use, in total and by environment (see func_add_slot)
    n_candidates_batch: qd.Tensor = field(int, shape=())
    n_candidates: qd.Tensor = field(int, shape=(ENVS,))
    env_idx: qd.Tensor = field(int)


class SAPFramedContactPairs(SAPContactPairs):
    """The contact pairs whose contact plane has its own normal, with the tangents completing its frame."""

    normal: qd.Tensor = field((float, 3))
    tangent_1: qd.Tensor = field((float, 3))
    tangent_2: qd.Tensor = field((float, 3))


class SAPTetTetCandidates(SAPContactCandidates):
    """The pairs of tets crossing their equal-pressure plane."""

    # Tets, and the code of the vertices of the first one above the plane
    tet_a_idx: qd.Tensor = field(int)
    tet_b_idx: qd.Tensor = field(int)
    intersection_code_a: qd.Tensor = field(int)
    # Normal of the equal-pressure plane and a point of it, and the signed distances of the vertices of the first tet
    normal: qd.Tensor = field((float, 3))
    x: qd.Tensor = field((float, 3))
    distance_a: qd.Tensor = field((float, 4))


class FEMSelfPairs(SAPFramedContactPairs):
    """The contact pairs of two FEM tets."""

    # Tets, and the barycentric coordinates of the contact point in each
    tet_a_idx: qd.Tensor = field(int)
    tet_b_idx: qd.Tensor = field(int)
    barycentric_a: qd.Tensor = field((float, 4))
    barycentric_b: qd.Tensor = field((float, 4))


class FEMSelfCandidates(SAPTetTetCandidates):
    """The pairs of FEM tets crossing their equal-pressure plane."""


class FEMFloorPairs(SAPContactPairs):
    """The contact pairs of the FEM surface vertices below the floor."""

    # Vertex
    vertex_idx: qd.Tensor = field(int)


class FEMFloorEntities(Data, kind=DataKind.CONSTANT):
    """The stiffness of the contact of each FEM entity with the floor, per unit area under its surface vertices."""

    stiffness: qd.Tensor = field(float, shape=(FEM_ENTITIES,))


class RigidFloorPairs(SAPContactPairs):
    """The contact pairs of the rigid vertices below the floor."""

    # Link of the vertex
    link_idx: qd.Tensor = field(int)


class RigidFEMPairs(SAPFramedContactPairs):
    """The contact pairs of a rigid triangle and a FEM tet."""

    # Tet, the barycentric coordinates of the contact point in it, and the link of the triangle
    tet_a_idx: qd.Tensor = field(int)
    barycentric_a: qd.Tensor = field((float, 4))
    link_idx: qd.Tensor = field(int)


class RigidFEMCandidates(SAPContactCandidates):
    """The pairs of a FEM tet and a rigid triangle crossing it."""

    # Tet, then the triangle and its vertices
    tet_a_idx: qd.Tensor = field(int)
    face_b_idx: qd.Tensor = field(int)
    verts_b_idx: qd.Tensor = field((int, 3))
    # Normal of the contact plane and a point of it
    normal: qd.Tensor = field((float, 3))
    x: qd.Tensor = field((float, 3))


class RigidRigidPairs(SAPFramedContactPairs):
    """The contact pairs of two rigid tets."""

    # Links of the two tets
    link_a_idx: qd.Tensor = field(int)
    link_b_idx: qd.Tensor = field(int)


class RigidRigidCandidates(SAPTetTetCandidates):
    """The pairs of rigid tets crossing their equal-pressure plane."""


class FEMSurfaceTets(Data, kind=DataKind.CONSTANT):
    """The entity of each surface tet of the FEM entities, and its box in the rest configuration."""

    entity_idx: qd.Tensor = field(int, shape=(SURFACE_ELEMENTS,))
    # Bounds of the box of each surface tet over the rest positions of its vertices (see FEMSurfaceTetsQuery)
    aabb0_min: qd.Tensor = field((float, 3), shape=(SURFACE_ELEMENTS,))
    aabb0_max: qd.Tensor = field((float, 3), shape=(SURFACE_ELEMENTS,))
    # Whether the pairs of tets of one entity are kept, all of them with 'has_neutral_collision' and otherwise those
    # whose boxes are apart in the rest configuration (see FEMSurfaceTetsQuery)
    has_self_collision: qd.Tensor = field(bool, shape=())
    has_neutral_collision: qd.Tensor = field(bool, shape=())


class FEMSurfaceTetNodes(Data, kind=DataKind.SCRATCH, shape=(BVH_NODES, ENVS)):
    """The bounds of the surface tets under each node of the tree of the FEM surface tets of each environment."""

    # The entity of the surface tets of each node, -1 for several
    entity_idx: qd.Tensor = field(int)
    # The largest lower bound and the smallest upper bound of the rest boxes of its surface tets, so that every one of
    # them meets a box exactly when the box meets these two bounds as a box (see func_aabb_intersects_aabb)
    aabb0_min_max: qd.Tensor = field((float, 3))
    aabb0_max_min: qd.Tensor = field((float, 3))
    # The smallest index of its surface tets
    surface_tet_min_idx: qd.Tensor = field(int)


class RigidRigidGeoms(Data, kind=DataKind.CONSTANT):
    """The geoms of the tets of the rigid-rigid contacts, and the pairs of geoms that may collide."""

    tets_geom_idx: qd.Tensor = field(int, shape=(RIGID_RIGID_TETS,))
    # From the valid geom pairs of the rigid collider at build (see ColliderInfo)
    geoms_is_pair: qd.Tensor = field(bool, shape=(GEOMS, GEOMS))


class SAPConstraintInfo(Data, kind=DataKind.SCRATCH):
    """The regularized model of each joint equality constraint, and the iterates of the solve at it."""

    # Regularization and its inverse, and the stabilization velocity
    R: qd.Tensor = field(float)
    R_inv: qd.Tensor = field(float)
    v_hat: qd.Tensor = field(float)
    # Impulse, its Hessian, the product of the Hessian with the Jacobian of the search direction, and the change of the
    # constraint velocity along the Newton step.
    gamma: qd.Tensor = field(float)
    G: qd.Tensor = field(float)
    GJp: qd.Tensor = field(float)
    dvc: qd.Tensor = field(float)


class SAPJointEqualityConstraints(Data, kind=DataKind.CONSTANT, shape=(JOINT_EQUALITIES_BATCH,)):
    """The joint equality constraints of every environment, the same in all of them."""

    # Environment of each constraint, its equality, and the dofs and the joint positions it binds, the second ones being
    # -1 for an equality without second joint.
    env_idx: qd.Tensor = field(int)
    equality_idx: qd.Tensor = field(int)
    dof1_idx: qd.Tensor = field(int)
    dof2_idx: qd.Tensor = field(int)
    qpos1_idx: qd.Tensor = field(int)
    qpos2_idx: qd.Tensor = field(int)
    # Jacobian entry of the second dof, the first one being 1, at the current joint positions
    jac_dof2: qd.Tensor = field(float, kind=DataKind.SCRATCH)
    constraint_info: SAPConstraintInfo


class SAPJointEqualities(Data, kind=DataKind.CONSTANT):
    """The joint equality constraints of the rigid solver, which the SAP coupler solves with the contacts."""

    # See EQUALITY_STIFFNESS and EQUALITY_BETA
    EQUALITY_STIFFNESS: qd.Tensor = field(float, shape=())
    EQUALITY_BETA: qd.Tensor = field(float, shape=())
    # Joint equalities of the rigid solver that each environment holds
    joint_equalities_idx: qd.Tensor = field(int, shape=(JOINT_EQUALITIES,))
    constraints: SAPJointEqualityConstraints
    # Mass matrix solved against the transposed Jacobian of every constraint
    MinvJT: qd.Tensor = field(float, shape=(JOINT_EQUALITIES_BATCH, DOFS), kind=DataKind.SCRATCH)


class SAPLinkEqualityConstraints(Data, kind=DataKind.SCRATCH, shape=(LINK_EQUALITIES_BATCH,)):
    """The equality constraints coupling two links of every environment, with their rows (see func_equality_link_rows).

    The rows past those of a constraint are zero.
    """

    # Environment of each constraint, its equality, and the links it couples, the second one being -1 for the world
    env_idx: qd.Tensor = field(int)
    equality_idx: qd.Tensor = field(int)
    link1_idx: qd.Tensor = field(int)
    link2_idx: qd.Tensor = field(int)
    # Point of each link the rows constrain, and the directions of the rows in the linear and angular velocities
    point1: qd.Tensor = field((float, 3))
    point2: qd.Tensor = field((float, 3))
    lin_dirs: qd.Tensor = field((float, (6, 3)))
    ang_dirs: qd.Tensor = field((float, (6, 3)))
    # Stabilization velocity of the rows, the Hessian of the cost of the rows, the inverse of their regularization, and
    # that Hessian mapped to the velocity of the point and the angular velocity of the links, D^T G D for the directions
    # D of the rows (see func_side_hessian)
    v_hat: qd.Tensor = field((float, 6))
    G: qd.Tensor = field((float, (6, 6)))
    K: qd.Tensor = field((float, (6, 6)))
    # Impulse of the rows, the product of the Hessian with the Jacobian of the search direction, the change of the
    # velocity of the rows along the Newton step, and the product of the Hessian with it
    gamma: qd.Tensor = field((float, 6))
    GJp: qd.Tensor = field((float, 6))
    dvc: qd.Tensor = field((float, 6))
    Gdvc: qd.Tensor = field((float, 6))


class SAPLinkEqualities(Data, kind=DataKind.SCRATCH):
    """The equality constraints coupling two links that the environments hold, solved with the contacts."""

    # See EQUALITY_BETA
    EQUALITY_BETA: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    # Constraints in use, in total and by environment
    n_constraints_batch: qd.Tensor = field(int, shape=())
    n_constraints: qd.Tensor = field(int, shape=(ENVS,))
    constraints: SAPLinkEqualityConstraints


class SAPData(Data):
    """Every array of the SAP coupler, allocated once its scene is built (see 'SAPCoupler.build')."""

    sap_info: SAPInfo
    sap_state: SAPState
    lagged_friction: SAPLaggedFriction = field(labels=LAGGED_FRICTION)
    errno: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.STATE)


class RigidVolume(NamedTuple):
    """The tetrahedral volume of a rigid geom, in the frame of the geom."""

    geom_idx: int
    verts: np.ndarray
    elems: np.ndarray


# FIXME: quadrants#1039 - the fastcache key misses what the qd.func methods of a handler and of its query read through
# self, so these read the counts and options of the scene from arrays at runtime, keeping class constants alone static.
# FIXME: quadrants#1040 - a tuple argument hides the ndarrays of its items, so every kernel takes one named parameter
# per handler and rebuilds this tuple statically, back to a single handlers argument once the issue is fixed.
class SAPHandlers(NamedTuple):
    """The handlers of the constraints of the SAP coupler in the order the kernels run them, None for an absent one."""

    fem_floor: "FEMFloorContactHandler | None"
    fem_self: "FEMSelfContactHandler | None"
    rigid_floor: "RigidFloorContactHandler | None"
    rigid_rigid: "RigidRigidContactHandler | None"
    rigid_fem: "RigidFEMContactHandler | None"
    link_equality: "LinkEqualityHandler | None"
    joint_equality: "JointEqualityHandler | None"

    @property
    def contacts(self) -> tuple["BaseContactHandler", ...]:
        """The contact handlers that are present, in order."""
        return tuple([handler for handler in self if isinstance(handler, BaseContactHandler)])

    @property
    def constraints(self) -> tuple["BaseContactHandler | LinkEqualityHandler | JointEqualityHandler", ...]:
        """The handlers that are present, in order, the contact handlers first."""
        return tuple([handler for handler in self if handler is not None])


class ContactIncidence(NamedTuple):
    """The lists of the contacts of the FEM vertices or of the rigid links (see kernel_order_constraints)."""

    starts: qd.Tensor
    entries: qd.Tensor
    # Capacity of the lists of an environment
    max_entries: qd.Tensor
    # Most entries of a contact, its corners at the FEM vertices or its sides on the rigid links
    max_entries_per_contact: int
    is_fem: bool


class CHAIN_STORAGE(IntEnum):
    """
    Enum for where the kinematic chains of a contact live while its Delassus operator is computed.
    """

    REGISTERS = 0  # Registers of the thread of the contact
    SHARED = 1  # Shared memory of a group of lanes per contact
    SCRATCH = 2  # Scratch of the CPU thread of the contact


class SAPConfig(Config):
    """The compile-time configuration of the kernels of the SAP coupler."""

    has_fem: bool
    has_rigid: bool
    has_link_equalities: bool
    has_joint_equalities: bool
    has_fem_contacts: bool
    has_link_constraints: bool
    enable_lagged_friction: bool
    batch_links_info: bool
    # Whether the lanes of a GPU subgroup take the items of a unit together (see UNIT_SIZE), a link summing the wrench
    # of its contacts in several shares (see N_LINK_WRENCH_SHARES), where one CPU thread takes them in a row.
    enable_cooperative_kernels: bool
    # Where the kinematic chains of a contact live while its Delassus operator is computed, and the most dofs a chain
    # holds in registers or in shared memory (see func_link_point_delassus)
    chain_storage: CHAIN_STORAGE
    max_chain_dofs: int
    # Key bits the device radix sort orders, and the base-256 logarithm of the key count
    constraints_sort_end_bit: int
    constraints_sort_log256: int
    # Key bits the device radix sort orders in a patch key (see kernel_sum_contact_patches)
    patches_sort_end_bit: int


@qd.data_oriented
class FEMSurfaceTetsQuery(BoxQuery):
    """The visitor of the box query of the FEM surface tets against their own tree, keeping each unordered pair once.

    It keeps the pairs of tets of distinct entities. Without self-collision, it drops every pair of tets of one entity.
    With it, it keeps the pairs of distant parts of one entity folding onto each other, and drops the pairs whose boxes
    overlap in the rest configuration of the entity, tets sharing a vertex included, as the rigid collider drops the
    pairs of links colliding in their neutral configuration, unless neutral collision keeps them too. It reads the
    surface tets of the FEM entities and these options (see FEMSurfaceTets).

    It fits the bounds of the surface tets under each node as the tree is built (see FEMSurfaceTetNodes), and skips the
    nodes whose every pair it drops, a leaf node bounding its single tet, so that the walk never reaches the tets of
    the entity of the query it drops.
    """

    def __init__(
        self,
        results: BVHQueryResults,
        surface_tets: FEMSurfaceTets,
        nodes: FEMSurfaceTetNodes,
    ) -> None:
        super().__init__(results)
        self.surface_tets = surface_tets
        self.nodes = nodes

    @qd.func
    def func_fit_leaf(self, i_b: int, i_node: int, i_leaf: int):
        self.nodes.entity_idx[i_node, i_b] = self.surface_tets.entity_idx[i_leaf]
        self.nodes.aabb0_min_max[i_node, i_b] = self.surface_tets.aabb0_min[i_leaf]
        self.nodes.aabb0_max_min[i_node, i_b] = self.surface_tets.aabb0_max[i_leaf]
        self.nodes.surface_tet_min_idx[i_node, i_b] = i_leaf

    @qd.func
    def func_fit_node(self, i_b: int, i_node: int, i_node_left: int, i_node_right: int):
        i_e = self.nodes.entity_idx[i_node_left, i_b]
        if i_e != self.nodes.entity_idx[i_node_right, i_b]:
            i_e = -1
        self.nodes.entity_idx[i_node, i_b] = i_e
        self.nodes.aabb0_min_max[i_node, i_b] = qd.max(
            self.nodes.aabb0_min_max[i_node_left, i_b], self.nodes.aabb0_min_max[i_node_right, i_b]
        )
        self.nodes.aabb0_max_min[i_node, i_b] = qd.min(
            self.nodes.aabb0_max_min[i_node_left, i_b], self.nodes.aabb0_max_min[i_node_right, i_b]
        )
        self.nodes.surface_tet_min_idx[i_node, i_b] = qd.min(
            self.nodes.surface_tet_min_idx[i_node_left, i_b], self.nodes.surface_tet_min_idx[i_node_right, i_b]
        )

    @qd.func
    def func_is_node_hit(
        self,
        i_b: int,
        i_query: int,
        i_node: int,
        node_min: qd.types.vector(3),
        node_max: qd.types.vector(3),
        query,
        bound: float,
    ) -> bool:
        # Each unordered pair is kept once, by the tet of higher index
        is_hit = self.nodes.surface_tet_min_idx[i_node, i_b] < i_query
        if is_hit:
            is_hit = func_aabb_intersects_aabb(node_min, node_max, query.aabb_min, query.aabb_max)
        if is_hit and self.nodes.entity_idx[i_node, i_b] == self.surface_tets.entity_idx[i_query]:
            is_dropped = True
            if self.surface_tets.has_neutral_collision[None]:
                is_dropped = False
            elif self.surface_tets.has_self_collision[None]:
                is_dropped = func_aabb_intersects_aabb(
                    self.nodes.aabb0_min_max[i_node, i_b],
                    self.nodes.aabb0_max_min[i_node, i_b],
                    self.surface_tets.aabb0_min[i_query],
                    self.surface_tets.aabb0_max[i_query],
                )
            if is_dropped:
                is_hit = False
        return is_hit


@qd.data_oriented
class RigidTetsQuery(BoxQuery):
    """The visitor of the box query of a rigid tet against the tets of the other geoms of the rigid-rigid contacts.

    Each pair of geoms that may collide is found once, the tet of the higher geom querying the tree of the lower one.
    The query is the four vertices of the tet, one per row, and their box, which tests the nodes. It reads the geom of
    each queried tet and the pairs of geoms that may collide (see RigidRigidGeoms), less those of the links a dynamic
    weld or screw holds in the environment (see func_is_link_pair_bound), as the collider drops them.
    """

    def __init__(
        self,
        results: BVHQueryResults,
        rigid_geoms: RigidRigidGeoms,
        geoms_info: GeomsInfo,
        equalities_info: EqualitiesInfo,
        rigid_info: RigidInfo,
    ) -> None:
        super().__init__(results)
        self.rigid_geoms = rigid_geoms
        self.geoms_info = geoms_info
        self.equalities_info = equalities_info
        self.rigid_info = rigid_info
        self.Query = qd.types.struct(
            verts=qd.types.matrix(4, 3, gs.qd_float),
            aabb_min=qd.types.vector(3, gs.qd_float),
            aabb_max=qd.types.vector(3, gs.qd_float),
        )

    @qd.func
    def func_is_instance_kept(self, i_b: int, i_query: int, i_inst: int) -> bool:
        i_gb = self.rigid_geoms.tets_geom_idx[i_query]
        is_kept = i_inst < i_gb and self.rigid_geoms.geoms_is_pair[i_inst, i_gb]
        if is_kept:
            i_la = self.geoms_info.link_idx[i_inst]
            i_lb = self.geoms_info.link_idx[i_gb]
            is_kept = not func_is_link_pair_bound(i_la, i_lb, i_b, self.equalities_info, self.rigid_info)
        return is_kept

    @qd.func
    def func_to_frame(self, query, pos: qd.types.vector(3), quat: qd.types.vector(4)):
        verts = qd.Matrix.zero(gs.qd_float, 4, 3)
        aabb_min = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
        aabb_max = -aabb_min
        for i_v in qd.static(range(4)):
            vert = gu.qd_inv_transform_by_trans_quat(query.verts[i_v, :], pos, quat)
            verts[i_v, :] = vert
            aabb_min = qd.min(aabb_min, vert)
            aabb_max = qd.max(aabb_max, vert)
        return self.Query(verts=verts, aabb_min=aabb_min, aabb_max=aabb_max)


@qd.data_oriented
class RigidFacesQuery(BoxQuery):
    """The visitor of the box query of a FEM surface tet against the triangles of the meshes of the rigid geoms, keeping
    the pairs whose tet crosses the plane of the triangle.

    The test is the one the contact candidates repeat (see RigidFEMContactHandler), so that a large triangle keeps no
    broad pair with the tets far from its plane. It reads the FEM vertices and the rigid mesh vertices.
    """

    def __init__(
        self,
        results: BVHQueryResults,
        fem_state: FEMState,
        free_verts_state: VertsState,
        fixed_verts_state: VertsState,
        fem_info: FEMInfo,
        verts_info: VertsInfo,
        faces_info: FacesInfo,
    ) -> None:
        super().__init__(results)
        self.fem_state = fem_state
        self.free_verts_state = free_verts_state
        self.fixed_verts_state = fixed_verts_state
        self.fem_info = fem_info
        self.verts_info = verts_info
        self.faces_info = faces_info

    @qd.func
    def func_is_kept(self, i_b: int, i_query: int, i_inst: int, i_elem: int) -> bool:
        tri_vertices = qd.Matrix.zero(gs.qd_float, 3, 3)
        for i_v_ in qd.static(range(3)):
            i_vb = self.faces_info.verts_idx[i_elem][i_v_]
            i_vb_state = self.verts_info.verts_state_idx[i_vb]
            if self.verts_info.is_fixed[i_vb]:
                tri_vertices[:, i_v_] = self.fixed_verts_state.pos[i_vb_state]
            else:
                tri_vertices[:, i_v_] = self.free_verts_state.pos[i_vb_state, i_b]
        pos_v1 = tri_vertices[:, 0]
        # The side of each vertex of the tet, which the length of the normal leaves unchanged
        normal = (tri_vertices[:, 1] - pos_v1).cross(tri_vertices[:, 2] - pos_v1)
        i_el = self.fem_info.surface_elements_idx[i_query]
        intersection_code = qd.int32(0)
        for i_v_ in qd.static(range(4)):
            i_va = self.fem_info.elements.el2v_idx[i_el][i_v_]
            if (self.fem_state.vertices.pos[i_va, i_b] - pos_v1).dot(normal) > 0.0:
                intersection_code |= 1 << i_v_
        return intersection_code != 0 and intersection_code != 15


def get_contact_capacities(options: SAPCouplerOptions, n_contacts_max: int, n_candidates_max: int) -> tuple[int, int]:
    """
    Return the contacts and the candidate contacts a contact handler holds in each environment.

    Each is the capacity option of the coupler ('max_contacts' and 'max_collision_pairs'), capped by the most the scene
    can produce, `n_contacts_max` and `n_candidates_max`.
    """
    return min(options.max_contacts, n_contacts_max), min(options.max_collision_pairs, n_candidates_max)


@qd.func
def func_inverse_psd6(A: qd.types.matrix(6, 6), pivot_rtol: float):
    """Return a generalized inverse of a 6x6 symmetric positive semi-definite matrix, by Cholesky factorization.

    A pivot at most `pivot_rtol` times its diagonal entry marks a direction that depends on the previous ones, which the
    factorization drops. The result inverts the matrix on its range, and is its inverse when no pivot is dropped.
    """
    L = qd.Matrix.zero(gs.qd_float, 6, 6)
    for j in qd.static(range(6)):
        pivot = A[j, j]
        for k in qd.static(range(j)):
            pivot = pivot - L[j, k] ** 2
        if pivot > pivot_rtol * A[j, j]:
            L[j, j] = qd.sqrt(pivot)
            for i in qd.static(range(j + 1, 6)):
                entry = A[i, j]
                for k in qd.static(range(j)):
                    entry = entry - L[i, k] * L[j, k]
                L[i, j] = entry / L[j, j]
    # The inverse of L by forward substitution, then L^-T L^-1, the rows of the dropped directions being zero
    L_inv = qd.Matrix.zero(gs.qd_float, 6, 6)
    for j in qd.static(range(6)):
        for i in qd.static(range(j, 6)):
            if L[i, i] > 0.0:
                entry = gs.qd_float(qd.static(float(i == j)))
                for k in qd.static(range(j, i)):
                    entry = entry - L[i, k] * L_inv[k, j]
                L_inv[i, j] = entry / L[i, i]
    return L_inv.transpose() @ L_inv


@qd.func
def func_add_slot(
    i_b: int, n_items: qd.Tensor, n_items_batch: qd.Tensor, max_slots: int, code: qd.template(), errno: qd.Tensor
) -> int:
    """
    Return the slot of a new item of an environment in a list of items of all environments, -1 once it is full.

    The environment is i_b. `n_items` counts the items of each environment and `n_items_batch` those of the list. Each
    environment owns `max_slots` slots of the list, so that an environment past its share drops its new items
    alone, which flags `code` in its errors, while the list stays within its capacity.
    """
    i_item = -1
    if qd.atomic_add(n_items[i_b], 1) < max_slots:
        i_item = qd.atomic_add(n_items_batch[None], 1)
    else:
        errno[i_b] = errno[i_b] | code
    return i_item


@qd.func
def func_flag_broad_pairs_overflow(broad_pairs: BVHQueryResults, errno: qd.Tensor):
    """Flag the environments whose tree outgrew its share of the broad pairs (see func_bvh_query_leaves)."""
    max_broad_pairs_per_tree = broad_pairs.triplets_idx.shape[0] // broad_pairs.trees_n_results.shape[0]
    for i_b in range(broad_pairs.trees_n_results.shape[0]):
        if broad_pairs.trees_n_results[i_b] > max_broad_pairs_per_tree:
            errno[i_b] = errno[i_b] | SAP_ERROR_CODE.OVERFLOW_BROAD_PAIRS


@qd.func
def func_tet_barycentric(p, tet_vertices):
    """
    Compute the barycentric coordinates of the point `p` with respect to the tetrahedron defined by tet_vertices.
    tet_vertices is a matrix of shape (3, 4) where each column is a vertex of the tetrahedron.
    """
    v0 = tet_vertices[:, 0]
    v1 = tet_vertices[:, 1]
    v2 = tet_vertices[:, 2]
    v3 = tet_vertices[:, 3]

    # Compute the volumes of the tetrahedra formed by the point and the vertices
    vol_tet_inv = 1.0 / ((v1 - v0).dot((v2 - v0).cross(v3 - v0)))

    # Compute the barycentric coordinates
    b0 = (p - v1).dot((v3 - v1).cross(v2 - v1)) * vol_tet_inv
    b1 = (p - v2).dot((v3 - v2).cross(v0 - v2)) * vol_tet_inv
    b2 = (p - v3).dot((v1 - v3).cross(v0 - v3)) * vol_tet_inv
    b3 = 1.0 - b0 - b1 - b2

    return qd.Vector([b0, b1, b2, b3], dt=gs.qd_float)


def compute_surface_depth(verts: np.ndarray, surface_verts: np.ndarray, surface_faces: np.ndarray) -> np.ndarray:
    """Return the unsigned distance from each vertex of `verts` to the surface mesh `surface_verts`, `surface_faces`."""
    depth, *_ = igl.signed_distance(verts, surface_verts, surface_faces, sign_type=igl.SIGNED_DISTANCE_TYPE_UNSIGNED)
    return depth.astype(gs.np_float, copy=False)


def compute_pressure_field(depth: np.ndarray, modulus: float) -> np.ndarray:
    """Return the hydroelastic pressure field of a volume mesh at its vertices, from their depth below its surface.

    The field grows linearly with the depth, from zero on the surface to `modulus` at the deepest vertex. See
    https://drake.mit.edu/doxygen_cxx/group__hydroelastic__user__guide.html
    """
    depth_max = np.max(depth)
    if depth_max < gs.EPS:
        gs.raise_exception(
            textwrap.dedent(
                f"""\
                Pressure field max distance is too small: {depth_max}. This might be due to a mesh having no internal
                vertices."""
            )
        )
    return depth / depth_max * modulus


class SAPCoupler(Coupler[SAPCouplerOptions]):
    """
    This class handles all the coupling between different solvers using the
    Semi-Analytic Primal (SAP) contact solver used in Drake.

    Note
    ----
    For now all environments have the same constraints, such as joint equality constraints are consistent among them.
    Paper reference: https://arxiv.org/abs/2110.10107
    Drake reference: https://drake.mit.edu/release_notes/v1.5.0.html
    Code reference: https://github.com/RobotLocomotion/drake/blob/d7a5096c6d0f131705c374390202ad95d0607fd4/multibody/plant/sap_driver.cc
    """

    # Its whole state lives in the arrays 'data' yields (see 'CheckpointMixin')
    is_checkpointable = True

    def resolve_handover(self) -> Mapping[type["Solver"], IntEnum]:
        # Every FEM vertex is solved from its momentum residual, which the quadratic energy of the models of the
        # implicit solver makes exact (see grad_ref in kernel_init_sap_solve)
        return {RigidSolver: RIGID_STAGE.CONSTRAINT_ASSEMBLY, FEMSolver: FEM_STAGE.FREE_SOLVE}

    # ------------------------------------------------------------------------------------
    # --------------------------------- Initialization -----------------------------------
    # ------------------------------------------------------------------------------------

    def __init__(self, simulator: "Simulator", options: "SAPCouplerOptions") -> None:
        super().__init__(simulator, options)
        self.rigid_solver = self.sim.rigid_solver
        self.fem_solver = self.sim.fem_solver
        self._sap_convergence_atol = 0.0 if options.sap_convergence_atol is None else options.sap_convergence_atol
        self._sap_convergence_rtol = options.sap_convergence_rtol
        if self._sap_convergence_rtol is None:
            self._sap_convergence_rtol = CONVERGENCE_RTOL_DEFAULT[gs.np_float]
        self._enable_lagged_friction = options.enable_lagged_friction
        self._has_rigid_fem_contact = False

        self._has_rigid_rigid_contact = False
        self._has_fem_pressure = False
        self._has_joint_equalities = False
        self._has_link_equalities = False
        self.sap_data: SAPData | None = None
        self.sap_state: SAPState | None = None
        self.sap_info: SAPInfo | None = None
        self.sap_config: SAPConfig | None = None
        # The handlers as the kernels take them, one argument each (see SAPHandlers)
        self.handlers: SAPHandlers | None = None

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        # Distinct FEM entities always collide, an entity with itself on demand
        self._has_fem_tet_contact = self.fem_solver.is_active and (
            len(self.fem_solver.entities) > 1 or self.options.enable_fem_self_collision
        )

        # The floor contacts model a horizontal floor at the current height of the rigid ground plane of each
        # environment, whose orientation is checked at build only, and every other contact leaves that plane out. A
        # scene without one has no floor contact.
        ground_geom_idx = -1
        ground_geoms = [
            geom for geom in self.rigid_solver.geoms if geom.type in (gs.GEOM_TYPE.PLANE, gs.GEOM_TYPE.TERRAIN)
        ]
        if ground_geoms:
            ground_geom, *other_ground_geoms = ground_geoms
            ground_quat = self.rigid_solver.get_geoms_quat(ground_geom.idx)[..., 0, :]
            ground_normal = gu.transform_by_quat(ground_quat.new_tensor(ground_geom.data[:3]), ground_quat)
            if (
                other_ground_geoms
                or ground_geom.type == gs.GEOM_TYPE.TERRAIN
                or not ground_geom.is_fixed
                or not (ground_normal[..., 2] > 1.0 - gs.EPS).all()
            ):
                gs.raise_exception(
                    textwrap.dedent(
                        f"""\
                        {type(self).__name__} supports a single fixed plane facing up in every environment as
                        ground, got {[(type(geom.entity.morph).__name__, geom.type) for geom in ground_geoms]}."""
                    )
                )
            ground_geom_idx = ground_geom.idx

        # The rigid geoms touching FEM leave the ground plane out (see 'ground_geom_idx' above)
        self._has_rigid_fem_contact = (
            self.rigid_solver.is_active
            and self.fem_solver.is_active
            and any([geom.idx != ground_geom_idx and geom.n_faces > 0 for geom in self.rigid_solver.geoms])
        )

        has_tet_contact = False
        if self.fem_solver.is_active:
            if self.fem_solver._use_implicit_solver is False:
                gs.raise_exception(
                    textwrap.dedent(
                        f"""\
                        {type(self).__name__} requires FEM to use implicit solver. Please set
                        `use_implicit_solver=True` in FEM options."""
                    )
                )
            has_tet_contact = self._has_fem_tet_contact
            # The rigid-FEM handler reads the FEM pressure field and gradient as the hydroelastic FEM handlers do
            self._has_fem_pressure = has_tet_contact or self._has_rigid_fem_contact

        volume_geoms, rigid_rigid_geoms, geom_pair_idx = [], [], None
        if self.rigid_solver.is_active:
            # Every geom with a collision mask touches the floor, the ground excepted, and those colliding with another
            # geom take the volume meshes of the rigid-rigid contacts. A handler left without geoms is dropped, so that
            # no buffer is sized for contacts that cannot occur.
            volume_geoms = [
                geom
                for geom in self.rigid_solver.geoms
                if (geom.contype or geom.conaffinity) and geom.idx != ground_geom_idx
            ]
            geom_pair_idx = self.rigid_solver.collider.geom_pair_idx
            # An empty selection keeps its integer type to index the table
            geoms_idx = np.array([geom.idx for geom in volume_geoms], dtype=gs.np_int)
            pairs_idx = geom_pair_idx[np.ix_(geoms_idx, geoms_idx)]
            assert (np.diagonal(pairs_idx) == -1).all()
            is_paired = (pairs_idx >= 0).any(axis=-1)
            rigid_rigid_geoms = [geom for geom, is_geom_paired in zip(volume_geoms, is_paired) if is_geom_paired]
            self._has_rigid_rigid_contact = len(rigid_rigid_geoms) > 0
            has_rigid_floor_contact = ground_geom_idx >= 0 and any(
                (geom.contype & self.rigid_solver.geoms[ground_geom_idx].conaffinity) != 0
                or (self.rigid_solver.geoms[ground_geom_idx].contype & geom.conaffinity) != 0
                for geom in volume_geoms
            )
            if (self._has_rigid_rigid_contact or has_rigid_floor_contact) and self.rigid_solver.material_pairs:
                gs.raise_exception(
                    "The SAP coupler does not support material pairs for the contacts of rigid entities."
                )
            has_tet_contact |= self._has_rigid_rigid_contact
            # The rigid solver leaves its equality constraints to this coupler, unless constraints are disabled. The
            # joint equalities are those of the scene, while the slots of the equalities coupling two links also take
            # the ones added after the build (see 'RigidSolver.add_weld_constraint').
            if not self.rigid_solver.options.disable_constraint:
                equalities_type = [equality.type for equality in self.rigid_solver.equalities]
                self._has_joint_equalities = gs.EQUALITY_TYPE.JOINT in equalities_type
                self._has_link_equalities = (
                    any([eq_type != gs.EQUALITY_TYPE.JOINT for eq_type in equalities_type])
                    or self.rigid_solver.options.max_dynamic_constraints > 0
                )

        # The floor holds each FEM entity as a rigid half-space holds it in hydroelastic contact, the pressure growing
        # with depth at the rate of its pressure field (the modulus over its deepest vertex), which the hydroelastic
        # stiffness bounds. An entity without inner vertex takes the bound alone.
        fem_pressure, fem_floor_stiffness = [], []
        if self._has_fem_pressure or (self.fem_solver.is_active and ground_geom_idx >= 0):
            for fem_entity in self.fem_solver.entities:
                init_positions = tensor_to_array(fem_entity.init_positions)
                depth = compute_surface_depth(init_positions, init_positions, fem_entity.surface_triangles)
                modulus = fem_entity.material.hydroelastic_modulus
                if self._has_fem_pressure:
                    fem_pressure.append(compute_pressure_field(depth, modulus))
                fem_floor_stiffness.append(1.0 / (1.0 / self.options.hydroelastic_stiffness + np.max(depth) / modulus))

        # The geoms of the rigid-rigid contacts come first, their tets spanning the first elements
        rigid_volume = dict(verts=[], elems=[], verts_geom_idx=[], elems_geom_idx=[], pressure_field=[])
        rigid_rigid_volumes = []
        n_rigid_volume_verts = n_rigid_volume_elems = 0
        if self._has_rigid_rigid_contact:
            for geom in rigid_rigid_geoms:
                volume = geom.trimesh.volume
                tet_cfg = {"nobisect": False, "maxvolume": volume / 100}
                mesh_verts, mesh_elems = eu.mesh_to_elements(geom.trimesh, tet_cfg=tet_cfg)
                verts, elems = eu.split_all_surface_tets(mesh_verts, mesh_elems)
                rigid_volume["verts"].append(verts)
                rigid_volume["elems"].append(elems + n_rigid_volume_verts)
                rigid_volume["verts_geom_idx"].append(np.full(len(verts), geom.idx, dtype=gs.np_int))
                rigid_volume["elems_geom_idx"].append(np.full(len(elems), geom.idx, dtype=gs.np_int))
                depth = compute_surface_depth(verts, geom.init_verts, geom.init_faces)
                rigid_volume["pressure_field"].append(
                    compute_pressure_field(depth, self.options.hydroelastic_stiffness)
                )
                rigid_rigid_volumes.append(RigidVolume(geom.idx, verts, elems))
                n_rigid_volume_verts += len(verts)
                n_rigid_volume_elems += len(elems)
        rigid_volume_elems_geom_idx = np.concatenate([np.zeros(0, dtype=gs.np_int), *rigid_volume["elems_geom_idx"]])

        # The contact handlers accumulate into the same gradients, so their order sets the rounding of the solve
        options = self.options
        fem_floor = fem_self = rigid_floor = rigid_rigid = rigid_fem = link_equality = joint_equality = None
        if self.fem_solver.is_active:
            if ground_geom_idx >= 0:
                fem_floor = FEMFloorContactHandler(self.sim, options, fem_floor_stiffness)
            if self._has_fem_tet_contact:
                fem_self = FEMSelfContactHandler(self.sim, options)
        if self.rigid_solver.is_active:
            if ground_geom_idx >= 0 and volume_geoms:
                rigid_floor = RigidFloorContactHandler(self.sim, options)
            if rigid_rigid_geoms:
                rigid_rigid = RigidRigidContactHandler(
                    self.sim, options, n_rigid_volume_elems, rigid_rigid_volumes, geom_pair_idx
                )
        if self._has_rigid_fem_contact:
            rigid_fem = RigidFEMContactHandler(self.sim, options, ground_geom_idx)
        if self._has_link_equalities:
            link_equality = LinkEqualityHandler(self.sim)
        if self._has_joint_equalities:
            joint_equality = JointEqualityHandler(self.sim)
        self.handlers = SAPHandlers(
            fem_floor, fem_self, rigid_floor, rigid_rigid, rigid_fem, link_equality, joint_equality
        )

        # The units of the FEM vertices of each entity, then of the rigid dofs and the FEM elements (see UNIT_SIZE)
        units_vertex_start, units_vertex_end, entities_unit_start = [], [], [0]
        entities_n_vertices = [entity.n_vertices for entity in self.fem_solver.entities]
        if self.fem_solver.is_active:
            entities_vertex_start = np.cumsum([0, *entities_n_vertices])
            for i_v_start, i_v_end in zip(entities_vertex_start[:-1], entities_vertex_start[1:]):
                for i_v in range(i_v_start, i_v_end, UNIT_SIZE):
                    units_vertex_start.append(i_v)
                    units_vertex_end.append(min(i_v + UNIT_SIZE, i_v_end))
                entities_unit_start.append(len(units_vertex_start))
        n_vertex_units = len(units_vertex_start)
        n_dof_units = math.ceil(self.rigid_solver.n_dofs / UNIT_SIZE) if self.rigid_solver.is_active else 0
        n_element_units = math.ceil(self.fem_solver.n_elements / UNIT_SIZE) if self.fem_solver.is_active else 0

        # The slots of the constraints of each handler start at the total capacity of the handlers before it. The key of
        # a constraint is its environment, then its handler, then its key in the handler. The radix sort orders a
        # positive even multiple of 8 bits.
        # A scene without constraint handlers, such as a single FEM entity without floor, keeps the single slot every
        # array holds at least (see 'Size' in data.py), here one handler without constraint.
        handlers_max_constraints_batch = [handler.max_constraints_batch for handler in self.handlers.constraints]
        handlers_slot_start = np.cumsum([0, *(handlers_max_constraints_batch or [0])])
        n_slots_batch = int(handlers_slot_start[-1])
        key_bits = max([handler.key_bits for handler in self.handlers.constraints] + [1])
        handler_bits = max(1, len(self.handlers.constraints) - 1).bit_length()
        env_bits = max(1, self.n_envs_ - 1).bit_length()
        assert env_bits + handler_bits + key_bits <= 64
        # Outside performance mode, the device radix sort orders the widest keys, with a scan depth reaching any count
        # of them a device holds, so that its kernels serve every scene.
        constraints_sort_end_bit = 16 * math.ceil((env_bits + handler_bits + key_bits) / 16)
        constraints_sort_log256 = max(1, math.ceil(math.log(max(n_slots_batch, 2), 256)))
        # A patch key is the environment, then the handler, then the two bodies of its pairs: the kinematic trees of the
        # rigid solver, then the FEM entities, then the floor (see kernel_sum_contact_patches)
        n_rigid_trees = self.rigid_solver.n_trees_ if self.rigid_solver.is_active else 0
        patches_body_bits = (n_rigid_trees + len(self.fem_solver.entities)).bit_length()
        assert env_bits + handler_bits + 2 * patches_body_bits <= 64
        patches_sort_end_bit = 16 * math.ceil((env_bits + handler_bits + 2 * patches_body_bits) / 16)
        if gs.use_ndarray:
            constraints_sort_end_bit = patches_sort_end_bit = 64
            constraints_sort_log256 = max(constraints_sort_log256, 4)
        is_device_sort = gs.backend != gs.cpu
        # The units of the sorted constraints of each environment
        max_units_batch = (
            self.n_envs_ * math.ceil(n_slots_batch // self.n_envs_ / UNIT_SIZE) if n_slots_batch >= self.n_envs_ else 1
        )
        # The contacts of each FEM vertex and rigid link, each environment owning the capacity of its contacts
        max_fem_incidence = sum(
            [
                handler.max_constraints_batch // self.n_envs_ * handler.n_fem_corners
                for handler in self.handlers.constraints
            ]
        )
        max_link_incidence = sum(
            [
                handler.max_constraints_batch // self.n_envs_ * handler.n_rigid_sides
                for handler in self.handlers.constraints
            ]
        )
        # A contact moves rigid dofs only when the rigid solver holds any, a link without dofs being fixed
        has_link_constraints = max_link_incidence > 0 and self.rigid_solver.n_dofs > 0
        # The most dofs a link and its ancestors hold, which bounds the kinematic chain of a contact. A CPU thread keeps
        # the chains in a scratch of its own, sized by it. A GPU thread keeps them in registers up to the largest size
        # of CHAIN_DOFS_SIZES, snapped up to a size of it (the largest outside performance mode, whose kernels serve
        # every scene), and a group of lanes beyond in the shared memory of its block, which the device bounds.
        n_chain_dofs_max = 1
        for link in self.rigid_solver.links if self.rigid_solver.is_active else ():
            n_chain_dofs, i_l = link.n_dofs, link.parent_idx
            while i_l > -1:
                n_chain_dofs += self.rigid_solver.links[i_l].n_dofs
                i_l = self.rigid_solver.links[i_l].parent_idx
            n_chain_dofs_max = max(n_chain_dofs_max, n_chain_dofs)
        max_chain_dofs = CHAIN_DOFS_SIZES[-1]
        if gs.backend == gs.cpu:
            chain_storage = CHAIN_STORAGE.SCRATCH
        elif n_chain_dofs_max <= CHAIN_DOFS_SIZES[-1]:
            chain_storage = CHAIN_STORAGE.REGISTERS
            if not gs.use_ndarray:
                max_chain_dofs = min([size for size in CHAIN_DOFS_SIZES if size >= n_chain_dofs_max])
        else:
            chain_storage = CHAIN_STORAGE.SHARED
            # Each dof of the two chains takes its index and its row of L^-T J^T
            n_bytes_chain_dof = 2 * (np.dtype(gs.np_int).itemsize + 3 * np.dtype(gs.np_float).itemsize)
            max_chain_dofs = get_gpu_block_shared_memory_bytes() // n_bytes_chain_dof
            if n_chain_dofs_max > max_chain_dofs:
                gs.raise_exception(
                    f"{type(self).__name__} supports kinematic chains of {max_chain_dofs} dofs at most on this "
                    f"device, a link of the scene and its ancestors holding {n_chain_dofs_max}."
                )
        enable_cooperative_kernels = gs.backend != gs.cpu
        n_link_wrench_shares = N_LINK_WRENCH_SHARES if enable_cooperative_kernels else 1

        # The subtree of each link spans the links up to its end, every link following its parent in a depth-first
        # order, and each dof sums the wrenches of the subtree of its link (see func_gather_rigid_dof).
        n_links = self.rigid_solver.n_links if self.rigid_solver.is_active else 0
        n_dofs = self.rigid_solver.n_dofs if self.rigid_solver.is_active else 0
        links_subtree_end = np.arange(1, n_links + 1, dtype=gs.np_int)
        dofs_link_idx = np.zeros(n_dofs, dtype=gs.np_int)
        dofs_root_link_idx = np.zeros(n_dofs, dtype=gs.np_int)
        if self.rigid_solver.is_active:
            for link in reversed(self.rigid_solver.links):
                if link.parent_idx >= 0:
                    links_subtree_end[link.parent_idx] = max(
                        links_subtree_end[link.parent_idx], links_subtree_end[link.idx]
                    )
            for link in self.rigid_solver.links:
                dofs_link_idx[link.dof_start : link.dof_end] = link.idx
                i_root = link.idx
                while self.rigid_solver.links[i_root].parent_idx >= 0:
                    i_root = self.rigid_solver.links[i_root].parent_idx
                dofs_root_link_idx[link.dof_start : link.dof_end] = i_root

        # The column of each dof in the matrices of its mass block, each block holding the columns of its dofs in a row
        dofs_hessian_inv_start = np.zeros(n_dofs, dtype=gs.np_int)
        n_mass_block_entries = 0
        if n_dofs > 0:
            dofs_mass_block_start = qd_to_numpy(self.rigid_solver.rigid_info.dofs_mass_block_start, transpose=True)
            dofs_mass_block_end = qd_to_numpy(self.rigid_solver.rigid_info.dofs_mass_block_end, transpose=True)
            for i_d in range(n_dofs):
                if dofs_mass_block_start[i_d] == i_d:
                    n_block_dofs = dofs_mass_block_end[i_d] - i_d
                    dofs_hessian_inv_start[i_d : i_d + n_block_dofs] = (
                        n_mass_block_entries + n_block_dofs * np.arange(n_block_dofs) - i_d
                    )
                    n_mass_block_entries += n_block_dofs**2

        sizes = dict(
            envs=self.n_envs_,
            mass_block_entries=n_mass_block_entries,
            vertices=self.fem_solver.n_vertices,
            elements=self.fem_solver.n_elements,
            dofs=self.rigid_solver.n_dofs,
            links=self.rigid_solver.n_links,
            rigid_volume_verts=n_rigid_volume_verts,
            rigid_volume_elems=n_rigid_volume_elems,
            fem_entities=len(entities_n_vertices),
            vertex_units=n_vertex_units,
            vertex_dof_units=n_vertex_units + n_dof_units,
            element_units=n_element_units,
            constraint_handlers=len(self.handlers.constraints),
            constraint_slots_batch=n_slots_batch,
            constraint_units_batch=max_units_batch,
            constraint_sort_slots=sort_scratch_slots(n_slots_batch, constraints_sort_log256) if is_device_sort else 0,
            fem_incidence_batch=self.n_envs_ * max_fem_incidence,
            link_incidence_batch=self.n_envs_ * max_link_incidence,
            link_wrench_shares=n_links * n_link_wrench_shares,
            sap_contacts=sum([handler.max_contact_pairs_batch // self.n_envs_ for handler in self.handlers.contacts]),
            chain_slots=qd.cfg.cpu_max_num_threads * 2 * n_chain_dofs_max,
        )
        precision = np.finfo(gs.np_float).eps
        self.sap_data = SAPData(
            sizes=sizes,
            values=dict(
                sap_info=dict(
                    n_vertex_units=n_vertex_units,
                    n_element_units=n_element_units,
                    max_fem_incidence=max_fem_incidence,
                    max_link_incidence=max_link_incidence,
                    constraints_handler_shift=key_bits,
                    constraints_env_shift=key_bits + handler_bits,
                    n_rigid_trees=n_rigid_trees,
                    patches_body_bits=patches_body_bits,
                    patches_handler_shift=2 * patches_body_bits,
                    patches_env_shift=2 * patches_body_bits + handler_bits,
                    n_chain_dofs_max=n_chain_dofs_max,
                    ground_geom_idx=ground_geom_idx,
                    substep_dt=self.sim.substep_dt,
                    dt_sq=self.sim.substep_dt**2,
                    n_newton_iterations=options.n_sap_iterations,
                    n_pcg_iterations=options.n_pcg_iterations,
                    n_linesearch_iterations=options.n_linesearch_iterations,
                    convergence_atol=self._sap_convergence_atol,
                    convergence_rtol=self._sap_convergence_rtol,
                    taud=options.sap_taud,
                    sigma=options.sap_sigma,
                    beta_factor=options.sap_beta**2 / (4.0 * math.pi**2),
                    # A residual of the conjugate gradient below the precision of the simulation is round-off, iterating
                    # on which makes its products underflow.
                    pcg_threshold=max(options.pcg_threshold, precision**2),
                    linesearch_ftol=options.linesearch_ftol,
                    linesearch_max_step_size=options.linesearch_max_step_size,
                    LINESEARCH_COST_ATOL=LINESEARCH_COST_ATOL,
                    LINESEARCH_COST_RTOL=LINESEARCH_COST_RTOL * precision / np.finfo(np.float64).eps,
                    hydroelastic_stiffness=options.hydroelastic_stiffness,
                    RIGID_FLOOR_VERT_STIFFNESS=RIGID_FLOOR_VERT_STIFFNESS,
                    CONTACT_GRAD_RTOL=CONTACT_GRAD_RTOL * precision,
                    COARSE_PIVOT_RTOL=COARSE_PIVOT_RTOL * precision,
                    CONTACT_AREA_MIN=CONTACT_AREA_MIN,
                    CONTACT_STIFFNESS_MIN=CONTACT_STIFFNESS_MIN,
                    CONTACT_SEPARATION_MAX=CONTACT_SEPARATION_MAX,
                    CAP_RESIDUAL_MAX=CAP_RESIDUAL_MAX,
                    stiction_tolerance=options.stiction_tolerance,
                    PRECISION=precision,
                )
            ),
            env_first={
                (
                    SAPData.sap_state.fem_vertices,
                    SAPData.sap_state.vertices_dofs_partials,
                    SAPData.sap_state.elements_partials,
                    SAPData.sap_state.fem_corners_force,
                    SAPData.sap_state.constraint_order.fem_vertices_incidence_start,
                    SAPData.sap_state.constraint_order.links_incidence_start,
                    SAPData.sap_state.rigid_hessian_inv,
                    SAPData.sap_state.rigid_hessian,
                ): True,
            },
            unused=dict(
                fem=not self.fem_solver.is_active,
                rigid=not self.rigid_solver.is_active,
                fem_pressure=not self._has_fem_pressure,
                rigid_volume=not self._has_rigid_rigid_contact,
                tet_contact=not has_tet_contact,
                link_constraints=not has_link_constraints,
                host_sort=is_device_sort,
                device_sort=not is_device_sort,
                lagged_friction=not self._enable_lagged_friction,
                scratch_chain_storage=chain_storage != CHAIN_STORAGE.SCRATCH,
            ),
        )
        self.sap_state, self.sap_info = self.sap_data.sap_state, self.sap_data.sap_info
        sap_info = self.sap_info
        if self._has_fem_pressure:
            sap_info.fem_pressure.from_numpy(np.concatenate(fem_pressure, dtype=gs.np_float))
        if self._has_rigid_rigid_contact:
            sap_info.rigid_volume_verts0.from_numpy(np.concatenate(rigid_volume["verts"], dtype=gs.np_float))
            sap_info.rigid_volume_verts_geom_idx.from_numpy(np.concatenate(rigid_volume["verts_geom_idx"]))
            sap_info.rigid_pressure.from_numpy(np.concatenate(rigid_volume["pressure_field"], dtype=gs.np_float))
            sap_info.rigid_volume_el2v_idx.from_numpy(np.concatenate(rigid_volume["elems"], dtype=gs.np_int))
            sap_info.rigid_volume_elems_geom_idx.from_numpy(rigid_volume_elems_geom_idx)
            kernel_compute_rigid_pressure_grad0(sap_info)
        if has_tet_contact:
            sap_info.marching_tets_edges_idx.from_numpy(np.array(MARCHING_TETS_EDGE_TABLE, dtype=gs.np_int))
            sap_info.tet_edges_idx.from_numpy(np.array(TET_EDGES, dtype=gs.np_int))
        if self.fem_solver.is_active:
            sap_info.units_vertex_start.from_numpy(np.array(units_vertex_start, dtype=gs.np_int))
            sap_info.units_vertex_end.from_numpy(np.array(units_vertex_end, dtype=gs.np_int))
            sap_info.entities_unit_start.from_numpy(np.array(entities_unit_start, dtype=gs.np_int))
            sap_info.fem_vertices_entity_idx.from_numpy(
                np.repeat(np.arange(len(entities_n_vertices), dtype=gs.np_int), entities_n_vertices)
            )
            sap_info.fem_corners_rank_idx.from_numpy(
                np.argsort(qd_to_numpy(self.fem_solver.fem_info.vertices_corners_idx), kind="stable").astype(
                    gs.np_int, copy=False
                )
            )
        if n_dofs > 0:
            sap_info.dofs_hessian_inv_start.from_numpy(dofs_hessian_inv_start)
        if has_link_constraints:
            sap_info.links_subtree_end.from_numpy(links_subtree_end)
            sap_info.dofs_link_idx.from_numpy(dofs_link_idx)
            sap_info.dofs_root_link_idx.from_numpy(dofs_root_link_idx)
        sap_info.handlers_slot_start.from_numpy(handlers_slot_start.astype(gs.np_int))
        self.sap_config = SAPConfig(
            has_fem=self.fem_solver.is_active,
            has_rigid=self.rigid_solver.is_active and self.rigid_solver.n_dofs > 0,
            has_link_equalities=self._has_link_equalities,
            has_joint_equalities=self._has_joint_equalities,
            has_fem_contacts=max_fem_incidence > 0,
            has_link_constraints=has_link_constraints,
            enable_lagged_friction=self._enable_lagged_friction,
            batch_links_info=self.rigid_solver.options.batch_links_info,
            enable_cooperative_kernels=enable_cooperative_kernels,
            chain_storage=chain_storage,
            max_chain_dofs=max_chain_dofs,
            constraints_sort_end_bit=constraints_sort_end_bit,
            constraints_sort_log256=constraints_sort_log256,
            patches_sort_end_bit=patches_sort_end_bit,
        )

        # The errors of each env, raised at the beginning of the next step (see 'ErrnoMixin.register_errors')
        def report_overflow(code: SAP_ERROR_CODE) -> str:
            # One error flag serves every handler of a kind of contact, so the message reads the counts of the last
            # detection to name the handler and the environment past their capacity.
            option = "max_contacts" if code == SAP_ERROR_CODE.OVERFLOW_CONTACTS else "max_collision_pairs"
            for handler in self.handlers.contacts:
                if code == SAP_ERROR_CODE.OVERFLOW_BROAD_PAIRS:
                    if not handler.has_query:
                        continue
                    envs_n = handler.broad_pairs.trees_n_results
                    n_max = handler.broad_pairs.triplets_idx.shape[0] // self.n_envs_
                    what = "box overlaps in its query before testing them as collision pairs"
                elif code == SAP_ERROR_CODE.OVERFLOW_CONTACT_CANDIDATES:
                    if not handler.has_candidates:
                        continue
                    envs_n, n_max = (
                        handler.contact_candidates.n_candidates,
                        handler.max_contact_candidates_batch // self.n_envs_,
                    )
                    what = "collision pairs"
                else:
                    envs_n, n_max = handler.contact_pairs.n_pairs, handler.max_contact_pairs_batch // self.n_envs_
                    what = "contacts"
                envs_n = qd_to_numpy(envs_n)
                (envs_idx,) = np.nonzero(envs_n > n_max)
                if envs_idx.size > 0:
                    return (
                        f"SAP {type(handler).__name__} needs {envs_n[envs_idx[0]]} {what} in environment "
                        f"{envs_idx[0]}, beyond its capacity of {n_max}. Please increase the value of "
                        f"{type(self).__name__}'s option '{option}'."
                    )
            return (
                "Exceeding a capacity of the SAP contacts in an environment. Please increase the value of "
                f"{type(self).__name__}'s option '{option}'."
            )

        self.register_errors(
            self.sap_data.errno,
            {
                SAP_ERROR_CODE.OVERFLOW_BROAD_PAIRS: functools.partial(
                    report_overflow, SAP_ERROR_CODE.OVERFLOW_BROAD_PAIRS
                ),
                SAP_ERROR_CODE.OVERFLOW_CONTACT_CANDIDATES: functools.partial(
                    report_overflow, SAP_ERROR_CODE.OVERFLOW_CONTACT_CANDIDATES
                ),
                SAP_ERROR_CODE.OVERFLOW_CONTACTS: functools.partial(report_overflow, SAP_ERROR_CODE.OVERFLOW_CONTACTS),
                SAP_ERROR_CODE.INVALID_SOLVE: lambda: (
                    "SAP solve stopped at its Newton iteration cap with a residual |gradient| / max(|momentum|, "
                    f"|impulse|) of {CAP_RESIDUAL_MAX} or more on a kinematic tree or FEM entity, which leaves its "
                    f"velocities meaningless. Please increase the value of {type(self).__name__}'s option "
                    "'n_sap_iterations'."
                ),
            },
        )

        # The tree of the FEM surface tets, which the FEM self contacts and the rigid-FEM contacts query, the contact
        # kernel taking it as an argument, so a scene without these contacts holds placeholders.
        has_fem_tet_tree = self._has_fem_tet_contact or self._has_rigid_fem_contact
        n_tets = self.fem_solver.n_surface_elements if has_fem_tet_tree else 0
        self.fem_surface_tet_bvh_state, self.fem_surface_tet_bvh_config = get_bvh_data(
            self.n_envs_, n_tets, is_active=has_fem_tet_tree
        )
        self._is_built = True

    @property
    def data(self) -> Iterator[DataItem]:
        """Yield every array the coupler holds, under the dotted name a checkpoint uses for it (see 'Solver.data')."""
        # A coupler whose build failed holds no array
        if self.sap_data is None:
            return
        yield from iter_data(self.sap_data, "errno", DataKind.STATE, envs_axis=0)
        if self._enable_lagged_friction:
            yield from iter_data(self.sap_data, "lagged_friction")

    # ------------------------------------------------------------------------------------
    # -------------------------------------- Main ----------------------------------------
    # ------------------------------------------------------------------------------------

    def preprocess(self, i_substep: int):
        rigid_solver, fem_solver = self.rigid_solver, self.fem_solver
        if self._has_fem_pressure:
            kernel_compute_fem_pressure_grad(fem_solver.fem_state, self.sap_state, fem_solver.fem_info, self.sap_info)
        if rigid_solver.is_active:
            kernel_update_all_verts(rigid_solver.dyn_state, rigid_solver.dyn_info, rigid_solver.rigid_config)
        if self._has_rigid_rigid_contact:
            kernel_update_rigid_volume_verts_pressure_grad(rigid_solver.dyn_state.geoms, self.sap_state, self.sap_info)

        if self._has_fem_tet_contact or self._has_rigid_fem_contact:
            kernel_compute_fem_surface_tet_aabb(
                fem_solver.fem_state, self.fem_surface_tet_bvh_state.leaves, fem_solver.fem_info
            )
        if self._has_fem_tet_contact:
            kernel_build_bvh(
                self.fem_surface_tet_bvh_state,
                self.fem_surface_tet_bvh_config,
                eps=gs.EPS,
                node_fit=self.handlers.fem_self.query,
            )
        for handler in (self.handlers.rigid_rigid, self.handlers.rigid_fem):
            if handler is not None:
                handler.update_geoms_tree(rigid_solver.dyn_state.geoms)

        # The constraints of the equalities coupling two links come first, as the count of every handler closes the
        # detection of the contacts (see kernel_update_contact)
        if self._has_link_equalities:
            kernel_update_link_equalities(
                rigid_solver.dyn_state,
                rigid_solver.dyn_info,
                rigid_solver.rigid_info,
                self.sap_info,
                rigid_solver.rigid_config,
                self.handlers.link_equality,
            )
        kernel_update_contact(
            fem_solver.fem_state,
            rigid_solver.dyn_state.geoms,
            rigid_solver.dyn_state.free_verts,
            rigid_solver.dyn_state.fixed_verts,
            self.sap_state,
            self.fem_surface_tet_bvh_state,
            fem_solver.fem_info,
            fem_solver.vertex_constraints,
            rigid_solver.dyn_info.links,
            rigid_solver.dyn_info.faces,
            rigid_solver.dyn_info.verts,
            rigid_solver.dyn_info.geoms,
            self.sap_info,
            rigid_solver.rigid_config,
            self.sap_config,
            *self.handlers,
            self.sap_data.errno,
        )
        kernel_order_constraints(self.sap_state, fem_solver.fem_info, self.sap_info, self.sap_config, *self.handlers)
        kernel_sum_contact_patches(
            self.sap_state, fem_solver.fem_info, rigid_solver.rigid_info, self.sap_info, self.sap_config, *self.handlers
        )

    def couple(self, i_substep: int):
        # The solve runs at every substep, the environments without constraint leaving it at once (see
        # kernel_init_sap_solve), so that whether anything is in contact never goes back to the host.
        fem_solver, rigid_solver = self.fem_solver, self.rigid_solver
        fem_state, fem_info = fem_solver.fem_state, fem_solver.fem_info
        vertex_constraints, fem_config = fem_solver.vertex_constraints, fem_solver.fem_config
        dofs_state, links_state = rigid_solver.dyn_state.dofs, rigid_solver.dyn_state.links
        entities_info, links_info = rigid_solver.dyn_info.entities, rigid_solver.dyn_info.links
        rigid_info, rigid_config = rigid_solver.rigid_info, rigid_solver.rigid_config
        loops = self.sap_state.loops
        kernel_init_sap_solve(
            loops.n_newton_left,
            loops.n_pcg_left,
            fem_state,
            dofs_state,
            self.sap_state,
            fem_info,
            vertex_constraints,
            self.sap_info,
            fem_config,
            self.sap_config,
        )
        # The regularization reads the preconditioner of the FEM vertices (see kernel_init_sap_solve), the factor of the
        # rigid mass matrix of this substep, which the rigid solver computes after the detection of the contacts, and the
        # velocities the solve starts from.
        kernel_compute_regularization(
            fem_state,
            dofs_state,
            links_state,
            self.sap_state,
            self.sap_data.lagged_friction,
            fem_info,
            vertex_constraints,
            entities_info,
            links_info,
            rigid_solver.dyn_info.equalities,
            rigid_info,
            self.sap_info,
            rigid_config,
            self.sap_config,
            *self.handlers,
        )
        # Without FEM vertex nor rigid dof there is nothing to solve, and no loop of the solve would take its counter
        # (see SAPSolveLoops)
        if self.sap_config.has_fem or self.sap_config.has_rigid:
            kernel_sap_solve(
                loops.n_newton_left,
                loops.n_pcg_left,
                loops.n_linesearch_left,
                fem_state,
                dofs_state,
                links_state,
                self.sap_state,
                fem_info,
                vertex_constraints,
                links_info,
                rigid_info,
                self.sap_info,
                fem_config,
                rigid_config,
                self.sap_config,
                *self.handlers,
            )
        kernel_update_vel(
            fem_state,
            dofs_state,
            links_state,
            self.sap_state,
            self.sap_data.lagged_friction,
            self.sap_info,
            self.sap_config,
            *self.handlers,
            self.sap_data.errno,
        )


# ------------------------------------------------------------------------------------
# ---------------------------------- Pressure fields ---------------------------------
# ------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def kernel_compute_rigid_pressure_grad0(sap_info: SAPInfo):
    """Compute the gradient of the pressure field of every rigid volume element in the frame of its geom."""
    for i_el in range(sap_info.rigid_volume_el2v_idx.shape[0]):
        sap_info.rigid_pressure_grad0[i_el] = qd.Vector.zero(gs.qd_float, 3)
        for i_v_ in qd.static(range(4)):
            i_v1 = sap_info.rigid_volume_el2v_idx[i_el][i_v_]
            i_v2 = sap_info.rigid_volume_el2v_idx[i_el][(i_v_ + 1) % 4]
            i_v3 = sap_info.rigid_volume_el2v_idx[i_el][(i_v_ + 2) % 4]
            i_v4 = sap_info.rigid_volume_el2v_idx[i_el][(i_v_ + 3) % 4]
            pos_v1 = sap_info.rigid_volume_verts0[i_v1]
            pos_v2 = sap_info.rigid_volume_verts0[i_v2]
            pos_v3 = sap_info.rigid_volume_verts0[i_v3]
            pos_v4 = sap_info.rigid_volume_verts0[i_v4]

            edge_21 = pos_v1 - pos_v2
            edge_23 = pos_v3 - pos_v2
            edge_24 = pos_v4 - pos_v2

            area_vector = edge_23.cross(edge_24)
            signed_volume = area_vector.dot(edge_21)
            if qd.abs(signed_volume) > sap_info.PRECISION[None] * edge_21.norm() * edge_23.norm() * edge_24.norm():
                grad_v1 = area_vector / signed_volume
                sap_info.rigid_pressure_grad0[i_el] = (
                    sap_info.rigid_pressure_grad0[i_el] + grad_v1 * sap_info.rigid_pressure[i_v1]
                )


@qd.kernel(fastcache=True)
def kernel_update_rigid_volume_verts_pressure_grad(geoms_state: GeomsState, sap_state: SAPState, sap_info: SAPInfo):
    """Pose the vertices and the pressure gradients of the rigid volume meshes with their geoms."""
    for i_v, i_b in qd.ndrange(
        sap_info.rigid_volume_verts0.shape[0],
        sap_state.rigid_volume_verts.shape[1],
        axes=qd.static(eoa(sap_state.rigid_volume_verts)),
    ):
        i_g = sap_info.rigid_volume_verts_geom_idx[i_v]
        pos = geoms_state.pos[i_g, i_b]
        quat = geoms_state.quat[i_g, i_b]
        rot = gu.qd_quat_to_R(quat, sap_info.PRECISION[None])
        sap_state.rigid_volume_verts[i_v, i_b] = rot @ sap_info.rigid_volume_verts0[i_v] + pos

    for i_el, i_b in qd.ndrange(
        sap_info.rigid_volume_el2v_idx.shape[0],
        sap_state.rigid_pressure_grad.shape[1],
        axes=qd.static(eoa(sap_state.rigid_pressure_grad)),
    ):
        i_g = sap_info.rigid_volume_elems_geom_idx[i_el]
        quat = geoms_state.quat[i_g, i_b]
        rot = gu.qd_quat_to_R(quat, sap_info.PRECISION[None])
        sap_state.rigid_pressure_grad[i_el, i_b] = rot @ sap_info.rigid_pressure_grad0[i_el]


@qd.kernel(fastcache=True)
def kernel_compute_fem_pressure_grad(fem_state: FEMState, sap_state: SAPState, fem_info: FEMInfo, sap_info: SAPInfo):
    """Compute the gradient of the pressure field of every FEM element at its current shape."""
    for i_el, i_b in qd.ndrange(
        fem_info.elements.V.shape[0],
        sap_state.fem_pressure_grad.shape[1],
        axes=qd.static(eoa(sap_state.fem_pressure_grad)),
    ):
        sap_state.fem_pressure_grad[i_el, i_b] = qd.Vector.zero(gs.qd_float, 3)

        for i_v_ in qd.static(range(4)):
            i_v1 = fem_info.elements.el2v_idx[i_el][i_v_]
            i_v2 = fem_info.elements.el2v_idx[i_el][(i_v_ + 1) % 4]
            i_v3 = fem_info.elements.el2v_idx[i_el][(i_v_ + 2) % 4]
            i_v4 = fem_info.elements.el2v_idx[i_el][(i_v_ + 3) % 4]
            pos_v1 = fem_state.vertices.pos[i_v1, i_b]
            pos_v2 = fem_state.vertices.pos[i_v2, i_b]
            pos_v3 = fem_state.vertices.pos[i_v3, i_b]
            pos_v4 = fem_state.vertices.pos[i_v4, i_b]

            edge_21 = pos_v1 - pos_v2
            edge_23 = pos_v3 - pos_v2
            edge_24 = pos_v4 - pos_v2

            area_vector = edge_23.cross(edge_24)
            signed_volume = area_vector.dot(edge_21)
            if qd.abs(signed_volume) > sap_info.PRECISION[None] * edge_21.norm() * edge_23.norm() * edge_24.norm():
                grad_v1 = area_vector / signed_volume
                sap_state.fem_pressure_grad[i_el, i_b] = (
                    sap_state.fem_pressure_grad[i_el, i_b] + grad_v1 * sap_info.fem_pressure[i_v1]
                )


# ------------------------------------------------------------------------------------
# -------------------------------------- BVH -----------------------------------------
# ------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def kernel_compute_fem_surface_tet_aabb(fem_state: FEMState, bvh_leaves: BVHLeaves, fem_info: FEMInfo):
    """Fit the box of every FEM surface tet, the leaves of the trees of the FEM contacts."""
    for i_el_, i_b in qd.ndrange(
        fem_info.surface_elements_idx.shape[0],
        bvh_leaves.aabbs_min.shape[0],
        axes=qd.static(eoa(fem_state.vertices.pos)),
    ):
        i_el = fem_info.surface_elements_idx[i_el_]
        el2v_idx = fem_info.elements.el2v_idx[i_el]

        leaf_min = qd.Vector([np.inf, np.inf, np.inf], dt=gs.qd_float)
        leaf_max = -leaf_min
        for i_v_ in qd.static(range(4)):
            pos_v = fem_state.vertices.pos[el2v_idx[i_v_], i_b]
            leaf_min = qd.min(leaf_min, pos_v)
            leaf_max = qd.max(leaf_max, pos_v)
        bvh_leaves.aabbs_min[i_b, i_el_] = leaf_min
        bvh_leaves.aabbs_max[i_b, i_el_] = leaf_max


# ------------------------------------------------------------------------------------
# ------------------------------------ Contacts --------------------------------------
# ------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def kernel_update_link_equalities(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    rigid_config: qd.template(),
    link_equality_handler: qd.template(),
):
    """Build the constraints of the equalities coupling two links of every environment (see LinkEqualityHandler)."""
    link_equality_handler.func_update(dyn_state, dyn_info, rigid_info, sap_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_update_contact(
    fem_state: FEMState,
    geoms_state: GeomsState,
    free_verts_state: VertsState,
    fixed_verts_state: VertsState,
    sap_state: SAPState,
    fem_surface_tet_bvh_state: BVHState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    links_info: LinksInfo,
    faces_info: FacesInfo,
    verts_info: VertsInfo,
    geoms_info: GeomsInfo,
    sap_info: SAPInfo,
    rigid_config: qd.template(),
    sap_config: qd.template(),
    fem_floor_handler: qd.template(),
    fem_self_handler: qd.template(),
    rigid_floor_handler: qd.template(),
    rigid_rigid_handler: qd.template(),
    rigid_fem_handler: qd.template(),
    link_equality_handler: qd.template(),
    joint_equality_handler: qd.template(),
    errno: qd.Tensor,
):
    """Detect the contacts of every handler.

    A handler past the share of the capacity of an environment drops its new contacts and flags its errors.
    """
    handlers = qd.static(
        SAPHandlers(
            fem_floor_handler,
            fem_self_handler,
            rigid_floor_handler,
            rigid_rigid_handler,
            rigid_fem_handler,
            link_equality_handler,
            joint_equality_handler,
        )
    )
    constraint_handlers = qd.static(handlers.constraints)
    contact_handlers = qd.static(handlers.contacts)
    for i_b in range(errno.shape[0]):
        for handler in qd.static(contact_handlers):
            handler.func_clear_contacts_per_env(i_b)
    for handler in qd.static(contact_handlers):
        handler.func_detection(
            fem_state,
            free_verts_state,
            fixed_verts_state,
            geoms_state,
            sap_state,
            fem_surface_tet_bvh_state,
            fem_info,
            vertex_constraints,
            links_info,
            verts_info,
            faces_info,
            geoms_info,
            sap_info,
            rigid_config,
            sap_config,
            errno,
        )
    for i_h, handler in qd.static(enumerate(constraint_handlers)):
        sap_state.constraint_order.handlers_constraint_start[i_h + 1] = (
            sap_state.constraint_order.handlers_constraint_start[i_h] + handler.func_count_constraints_batch()
        )


@qd.func
def func_sort_keys_per_env(
    i_b: int, key: qd.Tensor, sort_idx: qd.Tensor, constraint_order: SAPConstraintOrder, n_passes: int
):
    """Sort the keys of the constraints of an environment with the slots they carry.

    The radix sort is stable and orders 8 bits per pass over the n_passes lowest bytes of the keys.
    """
    i_key_start = constraint_order.envs_constraint_start[i_b]
    i_key_end = constraint_order.envs_constraint_start[i_b + 1]
    for i_pass in range(n_passes):
        for i_digit in range(256):
            constraint_order.sort_histogram[i_digit, i_b] = 0
        for i_key in range(i_key_start, i_key_end):
            i_digit = qd.cast((key[i_key] >> qd.u64(8 * i_pass)) & qd.u64(255), gs.qd_int)
            constraint_order.sort_histogram[i_digit, i_b] = constraint_order.sort_histogram[i_digit, i_b] + 1
        i_key_digit_start = i_key_start
        for i_digit in range(256):
            n_keys_digit = constraint_order.sort_histogram[i_digit, i_b]
            constraint_order.sort_histogram[i_digit, i_b] = i_key_digit_start
            i_key_digit_start = i_key_digit_start + n_keys_digit
        for i_key in range(i_key_start, i_key_end):
            i_digit = qd.cast((key[i_key] >> qd.u64(8 * i_pass)) & qd.u64(255), gs.qd_int)
            i_key_next = constraint_order.sort_histogram[i_digit, i_b]
            constraint_order.key_scratch[i_key_next] = key[i_key]
            constraint_order.sort_idx_scratch[i_key_next] = sort_idx[i_key]
            constraint_order.sort_histogram[i_digit, i_b] = i_key_next + 1
        for i_key in range(i_key_start, i_key_end):
            key[i_key] = constraint_order.key_scratch[i_key]
            sort_idx[i_key] = constraint_order.sort_idx_scratch[i_key]


@qd.kernel(fastcache=True)
def kernel_order_constraints(
    sap_state: SAPState,
    fem_info: FEMInfo,
    sap_info: SAPInfo,
    sap_config: qd.template(),
    fem_floor_handler: qd.template(),
    fem_self_handler: qd.template(),
    rigid_floor_handler: qd.template(),
    rigid_rigid_handler: qd.template(),
    rigid_fem_handler: qd.template(),
    link_equality_handler: qd.template(),
    joint_equality_handler: qd.template(),
):
    """
    Sort the constraints of every environment, split them into units, and list the contacts of each vertex and link.

    The constraints of each environment sort by their key, and the lists follow that order. The detection gives the
    contacts their slots in the order the threads find them, which changes from a run to another. Every sum of the solve
    runs over the constraints in their sorted order (see func_compute_constraints), and every FEM vertex and rigid link
    gathers its contacts in that order (see func_gather_fem_vertex and func_compute_link_wrench), so that the solve is
    reproducible bitwise. An entry of the list of a vertex packs the slot of its contact with the corner of the contact
    at the vertex, and of a link with the side of the contact on the link. The entries of each vertex and link are
    counted as the keys are laid out, the counts summed into the start of each list, then the lanes of a block place the
    entries of an environment in their sorted order by tiles.
    """
    handlers = qd.static(
        SAPHandlers(
            fem_floor_handler,
            fem_self_handler,
            rigid_floor_handler,
            rigid_rigid_handler,
            rigid_fem_handler,
            link_equality_handler,
            joint_equality_handler,
        )
    )
    constraint_handlers = qd.static(handlers.constraints)
    # The FEM vertices a contact acts on at most, the corners of its two tets, and the links, its two sides. An entry of
    # the lists of the contacts of each vertex and link packs the slot of the contact with its corner or its side, which
    # spares the gathers a lookup of the slot of each sorted constraint.
    MAX_CORNERS_PER_CONTACT = qd.static(8)
    MAX_SIDES_PER_CONTACT = qd.static(2)
    # The items of a unit of the sorted constraints (see UNIT_SIZE)
    UNIT_DIM = qd.static(32)
    N_HANDLERS = qd.static(len(constraint_handlers))
    N_LANES = qd.static(32 if sap_config.enable_cooperative_kernels else 1)
    # The lists of the contacts of the FEM vertices then of the rigid links
    INCIDENCES = qd.static(
        (
            ContactIncidence(
                sap_state.constraint_order.fem_vertices_incidence_start,
                sap_state.constraint_order.fem_incidence_idx,
                sap_info.max_fem_incidence,
                max_entries_per_contact=MAX_CORNERS_PER_CONTACT,
                is_fem=True,
            ),
        )
        * sap_config.has_fem_contacts
        + (
            ContactIncidence(
                sap_state.constraint_order.links_incidence_start,
                sap_state.constraint_order.link_incidence_idx,
                sap_info.max_link_incidence,
                max_entries_per_contact=MAX_SIDES_PER_CONTACT,
                is_fem=False,
            ),
        )
        * sap_config.has_link_constraints
    )
    n_envs = sap_state.constraint_order.envs_constraint_start.shape[0] - 1
    handler_shift = qd.u64(sap_info.constraints_handler_shift[None])
    env_shift = qd.u64(sap_info.constraints_env_shift[None])

    # The constraints of each environment follow those of the environments before it, in units
    for _ in range(1):
        i_key_start = 0
        i_u_next = 0
        for i_b in range(n_envs):
            sap_state.constraint_order.envs_constraint_start[i_b] = i_key_start
            sap_state.constraint_order.envs_unit_start[i_b] = i_u_next
            n_constraints = 0
            for handler in qd.static(constraint_handlers):
                n_constraints = n_constraints + handler.func_count_constraints_per_env(i_b)
            for i_u_ in range((n_constraints + UNIT_DIM - 1) // UNIT_DIM):
                sap_state.constraint_order.units_env_idx[i_u_next] = i_b
                sap_state.constraint_order.units_start[i_u_next] = i_key_start + i_u_ * UNIT_DIM
                i_u_next = i_u_next + 1
            i_key_start = i_key_start + n_constraints
            if qd.static(gs.backend == gs.cpu):
                sap_state.constraint_order.envs_next_idx[i_b] = sap_state.constraint_order.envs_constraint_start[i_b]
        sap_state.constraint_order.envs_constraint_start[n_envs] = i_key_start
        sap_state.constraint_order.envs_unit_start[n_envs] = i_u_next
        sap_state.constraint_order.n_units_batch[None] = i_u_next

    # The entries of each target of an incidence are counted at the next target
    for i_b, i_lane in qd.ndrange(n_envs, N_LANES):
        for incidence in qd.static(INCIDENCES):
            for i_chunk_ in range((incidence.starts.shape[0] + N_LANES - 1) // N_LANES):
                i_target = i_chunk_ * N_LANES + i_lane
                if i_target < incidence.starts.shape[0]:
                    incidence.starts[i_target, i_b] = 0

    # The key of every constraint, laid out by environment on CPU, then sorted. The device radix sort runs on GPU alone,
    # while on CPU each environment sorts its own constraints by a radix sort of 8 bits per pass.
    sap_state.constraint_order.n_constraints_batch[None] = sap_state.constraint_order.handlers_constraint_start[
        N_HANDLERS
    ]
    for i_con_dense in range(sap_state.constraint_order.handlers_constraint_start[N_HANDLERS]):
        for i_h, handler in qd.static(enumerate(constraint_handlers)):
            if (
                sap_state.constraint_order.handlers_constraint_start[i_h] <= i_con_dense
                and i_con_dense < sap_state.constraint_order.handlers_constraint_start[i_h + 1]
            ):
                i_con_ = i_con_dense - sap_state.constraint_order.handlers_constraint_start[i_h]
                i_b = handler.func_constraint_env(i_con_)
                i_key = i_con_dense
                if qd.static(gs.backend == gs.cpu):
                    i_key = qd.atomic_add(sap_state.constraint_order.envs_next_idx[i_b], 1)
                sap_state.constraint_order.key[i_key] = (
                    (qd.u64(i_b) << env_shift) | (qd.u64(i_h) << handler_shift) | handler.func_constraint_key(i_con_)
                )
                sap_state.constraint_order.sort_idx[i_key] = sap_info.handlers_slot_start[i_h] + i_con_
                for incidence in qd.static(INCIDENCES):
                    for i_entry_ in range(incidence.max_entries_per_contact):
                        i_target = func_contact_target(i_con_, i_entry_, fem_info, handler, is_fem=incidence.is_fem)
                        if i_target >= 0:
                            qd.atomic_add(incidence.starts[i_target + 1, i_b], 1)
    if qd.static(gs.backend == gs.cpu):
        for i_b in range(n_envs):
            func_sort_keys_per_env(
                i_b,
                sap_state.constraint_order.key,
                sap_state.constraint_order.sort_idx,
                sap_state.constraint_order,
                n_passes=(sap_info.constraints_env_shift[None] + 7) // 8,
            )
    else:
        # FIXME: quadrants#1098 - the device-resident count launches every phase of the sort with a saturating grid,
        # whatever the number of constraints, which costs a few microseconds per phase at a single environment.
        radix_sort(
            sap_state.constraint_order.key,
            sap_state.constraint_order.key_scratch,
            sap_state.constraint_order.sort_idx,
            sap_state.constraint_order.sort_idx_scratch,
            sap_state.constraint_order.sort_scratch,
            sap_state.constraint_order.n_constraints_batch,
            key_dtype=qd.u64,
            has_values=True,
            end_bit=qd.static(sap_config.constraints_sort_end_bit),
            log256_max_n=qd.static(sap_config.constraints_sort_log256),
        )

    # The counts of each environment summed into the start of the list of each target, which the slot of the next target
    # holds, the first slot holding the start of the lists of the environment.
    for i_b, i_lane in qd.ndrange(n_envs, N_LANES):
        for incidence in qd.static(INCIDENCES):
            n_targets = incidence.starts.shape[0] - 1
            i_entry_start = i_b * incidence.max_entries[None]
            if i_lane == 0:
                incidence.starts[0, i_b] = i_entry_start
            for i_chunk_ in range((n_targets + N_LANES - 1) // N_LANES):
                i_target = i_chunk_ * N_LANES + i_lane
                n_entries = 0
                if i_target < n_targets:
                    n_entries = incidence.starts[i_target + 1, i_b]
                n_entries_incl = n_entries
                n_entries_chunk = n_entries
                if qd.static(N_LANES > 1):
                    n_entries_incl, n_entries_chunk = su.qd_block_scan(n_entries)
                if i_target < n_targets:
                    incidence.starts[i_target + 1, i_b] = i_entry_start + n_entries_incl - n_entries
                i_entry_start = i_entry_start + n_entries_chunk

    # The entries of each environment, placed by tiles in the sorted order of their constraints, each tile moving the
    # start of the list of each target it holds to the next one, so that the lists end at the start of the next target.
    # A lane ranks its entry among the entries of the same target in the tile, the first of them reserving their slots.
    for i_b, i_lane in qd.ndrange(n_envs, N_LANES):
        i_key_start = sap_state.constraint_order.envs_constraint_start[i_b]
        n_constraints = sap_state.constraint_order.envs_constraint_start[i_b + 1] - i_key_start
        for incidence in qd.static(INCIDENCES):
            MAX_ENTRIES_PER_CONTACT = qd.static(incidence.max_entries_per_contact)
            for i_chunk_ in range((n_constraints * MAX_ENTRIES_PER_CONTACT + N_LANES - 1) // N_LANES):
                i_item = i_chunk_ * N_LANES + i_lane
                i_key = i_key_start + i_item // MAX_ENTRIES_PER_CONTACT
                i_target = -1
                i_con = -1
                if i_item < n_constraints * MAX_ENTRIES_PER_CONTACT:
                    i_con = sap_state.constraint_order.sort_idx[i_key]
                    for i_h, handler in qd.static(enumerate(constraint_handlers)):
                        if sap_info.handlers_slot_start[i_h] <= i_con and i_con < sap_info.handlers_slot_start[i_h + 1]:
                            i_con_ = i_con - sap_info.handlers_slot_start[i_h]
                            i_target = func_contact_target(
                                i_con_, i_item % MAX_ENTRIES_PER_CONTACT, fem_info, handler, is_fem=incidence.is_fem
                            )
                i_rank = 0
                i_lane_first = i_lane
                n_entries_tile = 1
                if qd.static(N_LANES > 1):
                    i_lane_first = N_LANES
                    n_entries_tile = 0
                    for j_lane in range(N_LANES):
                        if su.qd_block_shuffle(i_target, j_lane) == i_target:
                            i_lane_first = qd.min(i_lane_first, j_lane)
                            n_entries_tile = n_entries_tile + 1
                            if j_lane < i_lane:
                                i_rank = i_rank + 1
                i_entry_start = 0
                if i_target >= 0 and i_lane == i_lane_first:
                    i_entry_start = qd.atomic_add(incidence.starts[i_target + 1, i_b], n_entries_tile)
                if qd.static(N_LANES > 1):
                    i_entry_start = su.qd_block_shuffle(i_entry_start, i_lane_first)
                if i_target >= 0:
                    incidence.entries[i_entry_start + i_rank] = (
                        i_con * MAX_ENTRIES_PER_CONTACT + i_item % MAX_ENTRIES_PER_CONTACT
                    )


@qd.func
def func_contact_target(i_con: int, i_entry_: int, fem_info: FEMInfo, handler: qd.template(), is_fem: qd.template()):
    """Return the FEM vertex at a corner of a constraint, or the rigid link at its side, -1 past those of its handler.

    The constraint is i_con of `handler`, and i_entry_ its corner, or its side when `is_fem` is off.
    """
    i_target = -1
    if qd.static(is_fem):
        if qd.static(handler.n_fem_corners > 0):
            if i_entry_ < handler.n_fem_corners:
                i_target = handler.func_fem_corner_vertex(i_con, i_entry_, fem_info)
    else:
        if qd.static(handler.n_rigid_sides > 0):
            if i_entry_ < handler.n_rigid_sides:
                i_target = handler.func_rigid_side_link(i_con, i_entry_)
    return i_target


@qd.kernel(fastcache=True)
def kernel_sum_contact_patches(
    sap_state: SAPState,
    fem_info: FEMInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    sap_config: qd.template(),
    fem_floor_handler: qd.template(),
    fem_self_handler: qd.template(),
    rigid_floor_handler: qd.template(),
    rigid_rigid_handler: qd.template(),
    rigid_fem_handler: qd.template(),
    link_equality_handler: qd.template(),
    joint_equality_handler: qd.template(),
):
    """
    Sum the stiffness of the contact pairs of every patch into each of its pairs.

    A patch gathers the pairs of one handler between the same two bodies of one environment, a body being a kinematic
    tree of the rigid solver, an FEM entity, or the floor. The constraints sort by their patch key from their sorted
    order (see kernel_order_constraints), which the radix sort keeps among equal keys, so that each patch sums its pairs
    in an order the detection leaves unchanged and the sum is reproducible bitwise.
    """
    handlers = qd.static(
        SAPHandlers(
            fem_floor_handler,
            fem_self_handler,
            rigid_floor_handler,
            rigid_rigid_handler,
            rigid_fem_handler,
            link_equality_handler,
            joint_equality_handler,
        )
    )
    constraint_handlers = qd.static(handlers.constraints)
    n_envs = sap_state.constraint_order.envs_constraint_start.shape[0] - 1
    n_constraints_batch = sap_state.constraint_order.n_constraints_batch[None]
    body_shift = qd.u64(sap_info.patches_body_bits[None])
    handler_shift = qd.u64(sap_info.patches_handler_shift[None])
    env_shift = qd.u64(sap_info.patches_env_shift[None])

    # The patch key of every sorted constraint, an equality constraint keeping the null pair of bodies
    for i_key in range(n_constraints_batch):
        i_con = sap_state.constraint_order.sort_idx[i_key]
        i_b = qd.cast(sap_state.constraint_order.key[i_key] >> qd.u64(sap_info.constraints_env_shift[None]), gs.qd_int)
        patch_key = qd.u64(i_b) << env_shift
        for i_h, handler in qd.static(enumerate(constraint_handlers)):
            if sap_info.handlers_slot_start[i_h] <= i_con and i_con < sap_info.handlers_slot_start[i_h + 1]:
                patch_key = patch_key | (qd.u64(i_h) << handler_shift)
                if qd.static(isinstance(handler, BaseContactHandler)):
                    i_con_ = i_con - sap_info.handlers_slot_start[i_h]
                    i_body_a, i_body_b = handler.func_patch_bodies(i_con_, fem_info, rigid_info, sap_info)
                    patch_key = patch_key | (qd.u64(i_body_a) << body_shift) | qd.u64(i_body_b)
        sap_state.constraint_order.patch_key[i_key] = patch_key
        sap_state.constraint_order.patch_sort_idx[i_key] = i_key
    if qd.static(gs.backend == gs.cpu):
        for i_b in range(n_envs):
            func_sort_keys_per_env(
                i_b,
                sap_state.constraint_order.patch_key,
                sap_state.constraint_order.patch_sort_idx,
                sap_state.constraint_order,
                n_passes=(sap_info.patches_env_shift[None] + 7) // 8,
            )
    else:
        radix_sort(
            sap_state.constraint_order.patch_key,
            sap_state.constraint_order.key_scratch,
            sap_state.constraint_order.patch_sort_idx,
            sap_state.constraint_order.sort_idx_scratch,
            sap_state.constraint_order.sort_scratch,
            sap_state.constraint_order.n_constraints_batch,
            key_dtype=qd.u64,
            has_values=True,
            end_bit=qd.static(sap_config.patches_sort_end_bit),
            log256_max_n=qd.static(sap_config.constraints_sort_log256),
        )

    # The first constraint of each patch sums the stiffness of its pairs in their order, then gives it to each of them.
    # The first pass sums, the second one writes.
    for i_key_ in range(n_constraints_batch):
        if (
            i_key_ == 0
            or sap_state.constraint_order.patch_key[i_key_] != sap_state.constraint_order.patch_key[i_key_ - 1]
        ):
            patch_k = gs.qd_float(0.0)
            for i_pass in range(2):
                for j_key_ in range(i_key_, n_constraints_batch):
                    if (
                        j_key_ > i_key_
                        and sap_state.constraint_order.patch_key[j_key_] != sap_state.constraint_order.patch_key[i_key_]
                    ):
                        break
                    i_key = sap_state.constraint_order.patch_sort_idx[j_key_]
                    i_con = sap_state.constraint_order.sort_idx[i_key]
                    for i_h, handler in qd.static(enumerate(constraint_handlers)):
                        if qd.static(isinstance(handler, BaseContactHandler)):
                            if (
                                sap_info.handlers_slot_start[i_h] <= i_con
                                and i_con < sap_info.handlers_slot_start[i_h + 1]
                            ):
                                i_con_ = i_con - sap_info.handlers_slot_start[i_h]
                                if i_pass == 0:
                                    patch_k = patch_k + handler.contact_pairs.contact_info.stiffness[i_con_]
                                else:
                                    handler.contact_pairs.contact_info.patch_k[i_con_] = patch_k


@qd.kernel(fastcache=True)
def kernel_build_equality_constraints(
    equalities_info: EqualitiesInfo,
    joints_info: JointsInfo,
    joint_equalities: SAPJointEqualities,
    rigid_config: qd.template(),
):
    """Build the joint equality constraints of every environment, the same in all of them.

    The joint equalities of environment i_b take the slots from i_b times their number, so that their order is the same
    on every run.
    """
    n_constraints = joint_equalities.joint_equalities_idx.shape[0]
    n_envs = joint_equalities.constraints.env_idx.shape[0] // n_constraints
    for i_b, i_con_ in qd.ndrange(n_envs, n_constraints):
        i_eq = joint_equalities.joint_equalities_idx[i_con_]
        i_con = i_b * n_constraints + i_con_
        i_j1 = equalities_info.eq_obj1id[i_eq, i_b]
        i_j2 = equalities_info.eq_obj2id[i_eq, i_b]
        I_j1 = [i_j1, i_b] if qd.static(rigid_config.batch_joints_info) else i_j1
        joint_equalities.constraints.env_idx[i_con] = i_b
        joint_equalities.constraints.equality_idx[i_con] = i_eq
        joint_equalities.constraints.dof1_idx[i_con] = joints_info.dof_start[I_j1]
        joint_equalities.constraints.qpos1_idx[i_con] = joints_info.q_start[I_j1]
        i_d2 = -1
        i_q2 = -1
        if i_j2 >= 0:
            I_j2 = [i_j2, i_b] if qd.static(rigid_config.batch_joints_info) else i_j2
            i_d2 = joints_info.dof_start[I_j2]
            i_q2 = joints_info.q_start[I_j2]
        joint_equalities.constraints.dof2_idx[i_con] = i_d2
        joint_equalities.constraints.qpos2_idx[i_con] = i_q2


# ------------------------------------------------------------------------------------
# ------------------------------------- Solve ----------------------------------------
# ------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def kernel_compute_regularization(
    fem_state: FEMState,
    dofs_state: DofsState,
    links_state: LinksState,
    sap_state: SAPState,
    lagged_friction: SAPLaggedFriction,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    entities_info: EntitiesInfo,
    links_info: LinksInfo,
    equalities_info: EqualitiesInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    rigid_config: qd.template(),
    sap_config: qd.template(),
    fem_floor_handler: qd.template(),
    fem_self_handler: qd.template(),
    rigid_floor_handler: qd.template(),
    rigid_rigid_handler: qd.template(),
    rigid_fem_handler: qd.template(),
    link_equality_handler: qd.template(),
    joint_equality_handler: qd.template(),
):
    """Compute the regularization of every contact and equality constraint from its Delassus operator.

    With lagged friction, the friction of each contact pair scales with the normal impulse the last solve gave the pair
    of the same key, a pair without match keeping the estimate of its handler (see func_compute_regularization of
    BaseContactHandler).
    """
    handlers = qd.static(
        SAPHandlers(
            fem_floor_handler,
            fem_self_handler,
            rigid_floor_handler,
            rigid_rigid_handler,
            rigid_fem_handler,
            link_equality_handler,
            joint_equality_handler,
        )
    )
    constraint_handlers = qd.static(handlers.constraints)
    contact_handlers = qd.static(handlers.contacts)
    for handler in qd.static(constraint_handlers):
        if qd.static(isinstance(handler, DelassusRegularizationMixin)):
            handler.func_compute_regularization(
                fem_state,
                dofs_state,
                links_state,
                sap_state,
                fem_info,
                vertex_constraints,
                links_info,
                rigid_info,
                sap_info,
                sap_config,
            )
    if qd.static(sap_config.has_joint_equalities):
        joint_equality_handler.func_compute_regularization(entities_info, equalities_info, rigid_info, sap_info)
    if qd.static(sap_config.enable_lagged_friction):
        # The normal impulse of a near-rigid contact is so stiff in the normal velocity that no function of the
        # start-of-step state predicts it, where the last solve gives it within its change over a substep. The pairs of
        # the last solve of each environment sort by key (see kernel_update_vel), which a binary search looks up.
        env_shift = qd.u64(sap_info.constraints_env_shift[None])
        for i_key in range(sap_state.constraint_order.n_constraints_batch[None]):
            batch_key = sap_state.constraint_order.key[i_key]
            i_b = qd.cast(batch_key >> env_shift, gs.qd_int)
            key = qd.i64(batch_key)
            j_key_lo = 0
            j_key_hi = lagged_friction.n_contacts[i_b]
            for _ in range(32):
                if j_key_lo < j_key_hi:
                    j_key_mid = (j_key_lo + j_key_hi) // 2
                    if lagged_friction.key[j_key_mid, i_b] < key:
                        j_key_lo = j_key_mid + 1
                    else:
                        j_key_hi = j_key_mid
            is_found = False
            if j_key_lo < lagged_friction.n_contacts[i_b]:
                is_found = lagged_friction.key[j_key_lo, i_b] == key
            i_con = sap_state.constraint_order.sort_idx[i_key]
            for i_h, handler in qd.static(enumerate(contact_handlers)):
                if sap_info.handlers_slot_start[i_h] <= i_con and i_con < sap_info.handlers_slot_start[i_h + 1]:
                    i_con_ = i_con - sap_info.handlers_slot_start[i_h]
                    handler.func_lag_normal_impulse(
                        i_con_,
                        lagged_friction.normal_impulse[j_key_lo, i_b],
                        sap_info.stiction_tolerance[None],
                        is_found,
                    )


@qd.kernel(fastcache=True)
def kernel_update_vel(
    fem_state: FEMState,
    dofs_state: DofsState,
    links_state: LinksState,
    sap_state: SAPState,
    lagged_friction: SAPLaggedFriction,
    sap_info: SAPInfo,
    sap_config: qd.template(),
    fem_floor_handler: qd.template(),
    fem_self_handler: qd.template(),
    rigid_floor_handler: qd.template(),
    rigid_rigid_handler: qd.template(),
    rigid_fem_handler: qd.template(),
    link_equality_handler: qd.template(),
    joint_equality_handler: qd.template(),
    errno: qd.Tensor,
):
    """
    Write the velocities of the solve back to the solvers, flagging the environments whose solve stopped at its Newton
    iteration cap with a residual above CAP_RESIDUAL_MAX.

    The environments still active at the end of the solve are those whose last convergence check failed. The links
    in contact are marked constrained, as the constraint assembly of the rigid solver marks its own. With lagged
    friction, the normal impulses of the contact pairs are stored for the next substep.
    """
    handlers = qd.static(
        SAPHandlers(
            fem_floor_handler,
            fem_self_handler,
            rigid_floor_handler,
            rigid_rigid_handler,
            rigid_fem_handler,
            link_equality_handler,
            joint_equality_handler,
        )
    )
    constraint_handlers = qd.static(handlers.constraints)
    contact_handlers = qd.static(handlers.contacts)
    for i_b in range(errno.shape[0]):
        if sap_state.envs.is_active[i_b] and sap_state.envs.relative_residual[i_b] >= sap_info.CAP_RESIDUAL_MAX[None]:
            errno[i_b] = errno[i_b] | SAP_ERROR_CODE.INVALID_SOLVE
    if qd.static(sap_config.has_fem):
        for i_v, i_b in qd.ndrange(*sap_state.fem_vertices.v.shape, axes=qd.static(eoa(fem_state.vertices.vel))):
            fem_state.vertices.vel_next[i_v, i_b] = sap_state.fem_vertices.v[i_v, i_b]
    if qd.static(sap_config.has_rigid):
        for i_d, i_b in qd.ndrange(
            sap_state.rigid_dofs.v.shape[0], errno.shape[0], axes=qd.static(eoa(dofs_state.vel))
        ):
            dofs_state.vel[i_d, i_b] = sap_state.rigid_dofs.v[i_d, i_b]
    if qd.static(sap_config.has_link_constraints):
        # A free-joint link in contact or constrained keeps the update carrying the impulse (see
        # func_is_midpoint_eligible)
        for handler in qd.static(constraint_handlers):
            if qd.static(handler.n_rigid_sides > 0):
                for i_con_ in range(handler.func_count_constraints_batch()):
                    i_b = handler.func_constraint_env(i_con_)
                    for i_side in qd.static(range(handler.n_rigid_sides)):
                        i_l = handler.func_rigid_side_link(i_con_, i_side)
                        if i_l >= 0:
                            func_mark_link_constrained(i_l, i_b, links_state)
    if qd.static(sap_config.enable_lagged_friction):
        # The key and the normal impulse of the contact pairs of every environment, in their sorted order, which the
        # next substep looks up. The contact handlers precede the equality constraints, so that the contact pairs of an
        # environment come first in its sorted constraints (see kernel_order_constraints).
        env_shift = qd.u64(sap_info.constraints_env_shift[None])
        for i_b in range(lagged_friction.n_contacts.shape[0]):
            n_contacts = 0
            for handler in qd.static(contact_handlers):
                n_contacts = n_contacts + handler.func_count_constraints_per_env(i_b)
            lagged_friction.n_contacts[i_b] = n_contacts
        for i_key in range(sap_state.constraint_order.n_constraints_batch[None]):
            key = sap_state.constraint_order.key[i_key]
            i_b = qd.cast(key >> env_shift, gs.qd_int)
            i_key_ = i_key - sap_state.constraint_order.envs_constraint_start[i_b]
            i_con = sap_state.constraint_order.sort_idx[i_key]
            for i_h, handler in qd.static(enumerate(contact_handlers)):
                if sap_info.handlers_slot_start[i_h] <= i_con and i_con < sap_info.handlers_slot_start[i_h + 1]:
                    i_con_ = i_con - sap_info.handlers_slot_start[i_h]
                    lagged_friction.key[i_key_, i_b] = qd.i64(key)
                    lagged_friction.normal_impulse[i_key_, i_b] = handler.func_normal_impulse(i_con_)


@qd.kernel(fastcache=True)
def kernel_init_sap_solve(
    n_newton_left: qd.types.ndarray(qd.i32, ndim=0),
    n_pcg_left: qd.types.ndarray(qd.i32, ndim=0),
    fem_state: FEMState,
    dofs_state: DofsState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    sap_info: SAPInfo,
    fem_config: qd.template(),
    sap_config: qd.template(),
):
    """
    Start the SAP solve of every environment from the start-of-substep velocities, with its Newton iterations left.

    The entities in contact start from their velocities at the start of the substep, the solution of the previous one,
    which the contacts of a resting or slowly changing scene leave close to the solution of this one, where the free
    velocities are far from it. The rigid entities without contact start from their free velocities, which solve their
    share of the cost exactly. FEM entities without contacts or constrained vertices start from their inertia guess.
    With constrained vertices gravity can be balanced by the elastic forces, so start from the previous velocity.
    """
    N_LANES = qd.static(32 if sap_config.enable_cooperative_kernels else 1)
    n_newton_left[()] = sap_info.n_newton_iterations[None]
    if qd.static(sap_config.has_fem):
        # The velocities of the FEM vertices of each entity, which are also the reference of its cost, and the inertia
        # of the rigid motions of the entity, which their Hessian starts from at every Newton iteration. A free vertex
        # of an entity with contacts or constraints starts from its velocity at the start of the substep, and otherwise
        # from the inertia guess, which gravity alone moves. A constrained vertex starts from the velocity that follows
        # its constraint. The rigid motion (c_lin, c_ang) moves a vertex at c_lin + c_ang x offset, offset its position
        # relative to x_ref, whose inertia sums the inertia of each vertex in the cost times offset^T offset over the
        # vertices that move. The lanes of a unit take an environment and an entity, striding its vertices.
        dt = sap_info.substep_dt[None]
        inertia_factor = fem_info.dt_sq[None] * (fem_info.damping_alpha_dt[None] + 1.0)
        for i_b, i_e, i_lane in qd.ndrange(
            sap_state.fem_coarse.mass.shape[1], sap_state.fem_coarse.mass.shape[0], N_LANES
        ):
            i_u_start = sap_info.entities_unit_start[i_e]
            i_u_end = sap_info.entities_unit_start[i_e + 1]
            i_v_start = sap_info.units_vertex_start[i_u_start]
            i_v_end = sap_info.units_vertex_end[i_u_end - 1]
            # The vertices of the entity holding a contact, summed over the lanes
            n_contact_verts = 0
            if qd.static(sap_config.has_fem_contacts):
                for i_chunk_ in range((i_v_end - i_v_start + N_LANES - 1) // N_LANES):
                    i_v = i_v_start + i_chunk_ * N_LANES + i_lane
                    if i_v < i_v_end:
                        if (
                            sap_state.constraint_order.fem_vertices_incidence_start[i_v + 1, i_b]
                            > sap_state.constraint_order.fem_vertices_incidence_start[i_v, i_b]
                        ):
                            n_contact_verts = n_contact_verts + 1
                if qd.static(N_LANES > 1):
                    n_contact_verts = su.qd_block_sum(n_contact_verts)
            # Check only this entity's pins. Other entities in the environment may be falling freely.
            has_pin = False
            for i_chunk in range((vertex_constraints.n_constraints[i_b] + N_LANES - 1) // N_LANES):
                i_con = i_chunk * N_LANES + i_lane
                if i_con >= vertex_constraints.n_constraints[i_b]:
                    continue
                i_pin = vertex_constraints.vertex_idx[i_con, i_b]
                if i_v_start <= i_pin and i_pin < i_v_end:
                    has_pin = True
            if qd.static(N_LANES > 1):
                has_pin = su.qd_block_any(has_pin)
            x_ref = fem_state.vertices.pos[i_v_start, i_b]
            # The mass, then its first and second moments
            mass = gs.qd_float(0.0)
            mass_first = qd.Vector.zero(gs.qd_float, 3)
            mass_second = qd.Matrix.zero(gs.qd_float, 3, 3)
            has_constraints = vertex_constraints.n_constraints[i_b] > 0
            for i_chunk_ in range((i_v_end - i_v_start + N_LANES - 1) // N_LANES):
                i_v = i_v_start + i_chunk_ * N_LANES + i_lane
                if i_v < i_v_end:
                    v = fem_state.vertices.vel_next[i_v, i_b]
                    if func_is_vertex_free(i_v, i_b, has_constraints, vertex_constraints):
                        v = fem_state.vertices.vel[i_v, i_b]
                        if n_contact_verts == 0 and not has_pin:
                            v = v + fem_info.gravity[i_b] * dt
                        fem_state.vertices.vel_next[i_v, i_b] = v
                        fem_state.vertices.pos_next[i_v, i_b] = fem_state.vertices.pos[i_v, i_b] + v * dt
                        inertia = fem_info.vertices.mass_over_dt_sq[i_v] * inertia_factor
                        offset = fem_state.vertices.pos[i_v, i_b] - x_ref
                        mass = mass + inertia
                        mass_first = mass_first + inertia * offset
                        mass_second = mass_second + inertia * (
                            offset.norm_sqr() * qd.Matrix.identity(gs.qd_float, 3) - offset.outer_product(offset)
                        )
                    sap_state.fem_vertices.v[i_v, i_b] = v
            if qd.static(N_LANES > 1):
                # The lanes sum scalars alone
                mass = su.qd_block_sum(mass)
                for i in qd.static(range(3)):
                    mass_first[i] = su.qd_block_sum(mass_first[i])
                    for j in qd.static(range(3)):
                        mass_second[i, j] = su.qd_block_sum(mass_second[i, j])
            if i_lane == 0:
                sap_state.fem_coarse.x_ref[i_e, i_b] = x_ref
                sap_state.fem_coarse.mass[i_e, i_b] = mass
                sap_state.fem_coarse.mass_first[i_e, i_b] = mass_first
                sap_state.fem_coarse.mass_second[i_e, i_b] = mass_second
    if qd.static(sap_config.has_rigid):
        # The rigid dofs of each kinematic tree, in contact when the contact lists of the links of the subtree of its
        # root hold any contact.
        for i_d, i_b in qd.ndrange(
            sap_state.rigid_dofs.v.shape[0],
            sap_state.envs.is_active.shape[0],
            axes=qd.static(eoa(sap_state.rigid_dofs.v)),
        ):
            is_in_contact = False
            if qd.static(sap_config.has_link_constraints):
                i_rl = sap_info.dofs_root_link_idx[i_d]
                i_l_end = sap_info.links_subtree_end[i_rl]
                is_in_contact = (
                    sap_state.constraint_order.links_incidence_start[i_l_end, i_b]
                    > sap_state.constraint_order.links_incidence_start[i_rl, i_b]
                )
            v = dofs_state.vel[i_d, i_b]
            if is_in_contact:
                v = dofs_state.vel_prev[i_d, i_b]
            sap_state.rigid_dofs.v[i_d, i_b] = v
    # An environment without constraint nor FEM vertex starts at the minimum of its cost, its free velocities, which its
    # solve keeps without iterating.
    for i_b in range(sap_state.envs.is_active.shape[0]):
        is_active = (
            sap_state.constraint_order.envs_constraint_start[i_b + 1]
            > sap_state.constraint_order.envs_constraint_start[i_b]
        )
        if qd.static(sap_config.has_fem):
            is_active = True
        sap_state.envs.is_active[i_b] = is_active
        sap_state.envs.energy_newton_prev[i_b] = qd.math.inf
    if qd.static(sap_config.has_fem):
        # The gradient of the cost of the FEM vertices at their reference velocity, and its diagonal Hessian blocks. The
        # energy of every material of the implicit solver is quadratic in the positions at the end of the substep, so
        # that the cost of the vertices at v is 1/2 (v - v_ref)^T A (v - v_ref) + grad_ref^T (v - v_ref) up to a
        # constant, A being its Hessian and grad_ref = -dt f(x + dt v_ref) its gradient at the reference velocity, f
        # the forces of the implicit solver at the end positions. This spares solving the free velocities.
        for i_el, i_b in qd.ndrange(
            *fem_state.elements_energy.energy.shape, axes=qd.static(eoa(fem_state.elements_energy.energy))
        ):
            energy, grad = func_element_energy_gradient_damped(i_el, i_b, fem_state, fem_info, fem_config)
            fem_state.elements_energy.energy[i_el, i_b] = energy
            fem_state.elements_energy.stress[i_el, i_b] = -fem_info.elements.V[i_el] * grad
        func_accumulate_vertices(
            fem_state.envs_solve.is_active,
            n_pcg_left,
            fem_state,
            fem_info,
            vertex_constraints,
            fem_config,
            gather_Ap=False,
            update_loop_flag=False,
        )
        for i_v, i_b in qd.ndrange(*sap_state.fem_vertices.v.shape, axes=qd.static(eoa(sap_state.fem_vertices.v))):
            grad_ref = qd.Vector.zero(gs.qd_float, 3)
            has_constraints = vertex_constraints.n_constraints[i_b] > 0
            if func_is_vertex_free(i_v, i_b, has_constraints, vertex_constraints):
                grad_ref = -fem_info.substep_dt[None] * fem_state.vertices_energy.force[i_v, i_b]
            sap_state.fem_vertices.grad_ref[i_v, i_b] = grad_ref


@qd.func
def func_is_fem_element_free(i_el: int, i_b: int, fem_info: FEMInfo, vertex_constraints: FEMVertexConstraints):
    """Whether any vertex of a FEM element moves in the solve, unconstrained.

    The element is i_el of the environment i_b. A contact of elements whose vertices are all constrained against the
    floor, a static link or other such elements moves nothing, its Delassus operator being zero, so that the detection
    drops it.
    """
    is_free = False
    has_constraints = vertex_constraints.n_constraints[i_b] > 0
    for i_v_ in qd.static(range(4)):
        i_v = fem_info.elements.el2v_idx[i_el][i_v_]
        is_free = is_free or func_is_vertex_free(i_v, i_b, has_constraints, vertex_constraints)
    return is_free


# ------------------------------------------------------------------------------------
# ------------------------------ Fixed-order accumulation ------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def func_units_total_per_env(
    i_b: int,
    i_u_start: int,
    i_u_end: int,
    i_sum_start: int,
    i_lane: int,
    sap_state: SAPState,
    n_lanes: qd.template(),
    n_sums: qd.template(),
):
    """
    Return sums over a range of units of an environment, each added up over the units in order.

    The `n_sums` sums from i_sum_start of the environment i_b run over the units [i_u_start, i_u_end) of the vertices
    then the dofs (see func_compute_vertices_dofs). With `n_lanes` above one, every lane of a unit calls it with the
    same arguments but its own lane i_lane, and gets the same bits: the lanes stride the units, then sum their shares
    along a fixed tree. A single thread sums them in a row.
    """
    total = qd.Vector.zero(gs.qd_float, n_sums)
    for i_chunk_ in range((i_u_end - i_u_start + n_lanes - 1) // n_lanes):
        i_u = i_u_start + i_chunk_ * n_lanes + i_lane
        if i_u < i_u_end:
            for i_sum_ in qd.static(range(n_sums)):
                total[i_sum_] = total[i_sum_] + sap_state.vertices_dofs_partials[i_u, i_sum_start + i_sum_, i_b]
    if qd.static(n_lanes > 1):
        for i_sum_ in qd.static(range(n_sums)):
            total[i_sum_] = su.qd_block_sum(total[i_sum_])
    return total


@qd.func
def func_constraints_total_per_env(i_b: int, i_sum: int, sap_state: SAPState):
    """Return a sum of the constraints of an environment, added up over their units in order."""
    total = gs.qd_float(0.0)
    for i_u in range(
        sap_state.constraint_order.envs_unit_start[i_b], sap_state.constraint_order.envs_unit_start[i_b + 1]
    ):
        total = total + sap_state.constraints_partials[i_u, i_sum]
    return total


@qd.func
def func_gather_fem_vertex(
    i_flat: int,
    envs_is_active: qd.Tensor,
    sap_state: SAPState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    sap_info: SAPInfo,
    sap_config: qd.template(),
    constraint_handlers: qd.template(),
    op: qd.template(),
):
    """
    Add the elastic forces and the contact terms of a FEM vertex to it, in a fixed order.

    The elastic forces are those of the elements at the corners of the vertex (see func_compute_fem_corner_force), and
    the contact terms J^T x and, for the gradient operation `op`, J^T G J, summed over the contacts at the vertex in
    their sorted order. x is the impulse of each contact for the gradient, and the product of its Hessian with the
    Jacobian of the search direction for the conjugate gradient. The thread i_flat takes a lane of a vertex of an
    environment. On GPU the lanes of a tile stride the corners then the contacts of a vertex and sum their shares along
    a fixed tree, on CPU one thread takes them in a row. The gradient takes the elastic forces and the contact impulses,
    the product with the search direction both, and the product with the Newton step of the line search the elastic
    forces alone.
    """
    # The corners an entry packs (see kernel_order_constraints), and the lanes of a GPU subgroup tile that gather
    # together the element corners and the contacts of a vertex.
    MAX_CORNERS_PER_CONTACT = qd.static(8)
    LOG2_GATHER_LANES = qd.static(3)
    N_LANES = qd.static(2**LOG2_GATHER_LANES if sap_config.enable_cooperative_kernels else 1)
    n_vertices = sap_state.fem_vertices.v.shape[0]
    i_lane = i_flat % N_LANES
    i_v = i_flat // N_LANES % n_vertices
    i_b = i_flat // (N_LANES * n_vertices)
    elastic_force = qd.Vector.zero(gs.qd_float, 3)
    Jtx = qd.Vector.zero(gs.qd_float, 3)
    JtGJ = qd.Matrix.zero(gs.qd_float, 3, 3)
    # A constrained vertex follows its target, the elastic forces and the contacts on it dropped
    has_constraints = vertex_constraints.n_constraints[i_b] > 0
    is_free = func_is_vertex_free(i_v, i_b, has_constraints, vertex_constraints)
    if envs_is_active[i_b]:
        i_corner_start = fem_info.vertices_corners_start[i_v]
        n_corners = fem_info.vertices_corners_start[i_v + 1] - i_corner_start
        n_contacts = 0
        i_entry_start = 0
        if qd.static(sap_config.has_fem_contacts and op != VERTEX_DOF_OP.LINESEARCH_D2_ELLA_D_ALPHA2):
            i_entry_start = sap_state.constraint_order.fem_vertices_incidence_start[i_v, i_b]
            if is_free:
                n_contacts = sap_state.constraint_order.fem_vertices_incidence_start[i_v + 1, i_b] - i_entry_start
        for i_chunk_ in range((n_corners + n_contacts + N_LANES - 1) // N_LANES):
            i_item_ = i_chunk_ * N_LANES + i_lane
            if i_item_ < n_corners:
                elastic_force = elastic_force + sap_state.fem_corners_force[i_corner_start + i_item_, i_b]
            elif i_item_ < n_corners + n_contacts:
                entry = sap_state.constraint_order.fem_incidence_idx[i_entry_start + i_item_ - n_corners]
                i_con = entry // MAX_CORNERS_PER_CONTACT
                i_corner_ = entry % MAX_CORNERS_PER_CONTACT
                for i_h, handler in qd.static(enumerate(constraint_handlers)):
                    if qd.static(handler.n_fem_corners > 0):
                        if sap_info.handlers_slot_start[i_h] <= i_con and i_con < sap_info.handlers_slot_start[i_h + 1]:
                            i_con_ = i_con - sap_info.handlers_slot_start[i_h]
                            w = handler.func_fem_corner_weight(i_con_, i_corner_)
                            Jtx = Jtx + w * handler.func_contact_impulse(i_con_, op=op)
                            if qd.static(op == VERTEX_DOF_OP.GRADIENT):
                                JtGJ = JtGJ + w**2 * handler.func_contact_hessian(i_con_)
    if qd.static(N_LANES > 1):
        for i in qd.static(range(3)):
            elastic_force[i] = su.qd_block_sum(elastic_force[i], LOG2_GATHER_LANES)
            if qd.static(op != VERTEX_DOF_OP.LINESEARCH_D2_ELLA_D_ALPHA2):
                Jtx[i] = su.qd_block_sum(Jtx[i], LOG2_GATHER_LANES)
            if qd.static(op == VERTEX_DOF_OP.GRADIENT):
                for j in qd.static(range(3)):
                    JtGJ[i, j] = su.qd_block_sum(JtGJ[i, j], LOG2_GATHER_LANES)
    if not is_free:
        elastic_force = qd.Vector.zero(gs.qd_float, 3)
    if i_lane == 0 and envs_is_active[i_b]:
        if qd.static(op == VERTEX_DOF_OP.GRADIENT):
            sap_state.fem_vertices.grad[i_v, i_b] = (
                sap_state.fem_vertices.grad[i_v, i_b] + sap_state.fem_vertices.grad_ref[i_v, i_b] + elastic_force - Jtx
            )
            sap_state.fem_vertices.impulse[i_v, i_b] = Jtx
            diag3x3 = sap_state.fem_vertices.diag3x3[i_v, i_b] + JtGJ
            sap_state.fem_vertices.diag3x3[i_v, i_b] = diag3x3
            sap_state.fem_vertices.prec[i_v, i_b] = diag3x3.inverse()
        if qd.static(op == VERTEX_DOF_OP.PCG_PTAP):
            sap_state.fem_vertices.Ap[i_v, i_b] = sap_state.fem_vertices.Ap[i_v, i_b] + elastic_force + Jtx
        if qd.static(op == VERTEX_DOF_OP.LINESEARCH_D2_ELLA_D_ALPHA2):
            sap_state.fem_vertices.Ax[i_v, i_b] = sap_state.fem_vertices.Ax[i_v, i_b] + elastic_force


@qd.func
def func_compute_link_wrench(
    i_flat: int,
    envs_is_active: qd.Tensor,
    links_state: LinksState,
    sap_state: SAPState,
    sap_info: SAPInfo,
    sap_config: qd.template(),
    constraint_handlers: qd.template(),
    op: qd.template(),
):
    """
    Sum the wrench that the constraints of a link apply to it, in the sorted order of the constraints.

    The thread i_flat takes a lane of a share of a link of an environment. The wrench holds the force and the torque
    about the root of the kinematic tree. The shares of a link (see N_LINK_WRENCH_SHARES) take its constraints in turn
    by units (see UNIT_SIZE), the lanes of each summing theirs along a fixed tree into one wrench per share. The force
    of a constraint is its impulse for the gradient (VERTEX_DOF_OP.GRADIENT), and the product of its Hessian with the
    Jacobian of the search direction for the conjugate gradient (VERTEX_DOF_OP.PCG_PTAP). The dofs add up the wrenches
    of the links of their subtree (see func_gather_rigid_dof). The gradient also sums the Hessians of the constraints
    with respect to the spatial velocity of the link, which precondition the rigid dofs (see func_invert_rigid_hessian).
    """
    # The sides an entry packs (see kernel_order_constraints)
    MAX_SIDES_PER_CONTACT = qd.static(2)
    N_LANES = qd.static(32 if sap_config.enable_cooperative_kernels else 1)
    N_SHARES = qd.static(2 if sap_config.enable_cooperative_kernels else 1)
    n_links = sap_state.constraint_order.links_wrench_force.shape[0] // N_SHARES
    i_lane = i_flat % N_LANES
    i_share_ = i_flat // N_LANES % N_SHARES
    i_l = i_flat // (N_LANES * N_SHARES) % n_links
    i_b = i_flat // (N_LANES * N_SHARES * n_links)
    wrench = qd.Vector.zero(gs.qd_float, 6)
    hessian = qd.Matrix.zero(gs.qd_float, 6, 6)
    if envs_is_active[i_b]:
        i_entry_start = sap_state.constraint_order.links_incidence_start[i_l, i_b]
        i_entry_end = sap_state.constraint_order.links_incidence_start[i_l + 1, i_b]
        for i_chunk_ in range((i_entry_end - i_entry_start + N_SHARES * N_LANES - 1) // (N_SHARES * N_LANES)):
            i_entry = i_entry_start + (i_chunk_ * N_SHARES + i_share_) * N_LANES + i_lane
            if i_entry < i_entry_end:
                entry = sap_state.constraint_order.link_incidence_idx[i_entry]
                i_con = entry // MAX_SIDES_PER_CONTACT
                i_side = entry % MAX_SIDES_PER_CONTACT
                for i_h, handler in qd.static(enumerate(constraint_handlers)):
                    if qd.static(handler.n_rigid_sides > 0):
                        if sap_info.handlers_slot_start[i_h] <= i_con and i_con < sap_info.handlers_slot_start[i_h + 1]:
                            i_con_ = i_con - sap_info.handlers_slot_start[i_h]
                            f, torque = handler.func_side_wrench(i_con_, i_side, links_state.root_COM[i_l, i_b], op=op)
                            wrench[:3] = wrench[:3] + f
                            wrench[3:] = wrench[3:] + torque
                            if qd.static(op == VERTEX_DOF_OP.GRADIENT):
                                hessian = hessian + handler.func_side_hessian(i_con_, links_state.root_COM[i_l, i_b])
    if qd.static(N_LANES > 1):
        for i in qd.static(range(6)):
            wrench[i] = su.qd_block_sum(wrench[i])
        if qd.static(op == VERTEX_DOF_OP.GRADIENT):
            for i in qd.static(range(6)):
                for j in qd.static(range(i, 6)):
                    hessian[i, j] = su.qd_block_sum(hessian[i, j])
                    if qd.static(j > i):
                        hessian[j, i] = hessian[i, j]
    if qd.static(op == VERTEX_DOF_OP.GRADIENT):
        if i_lane == 0 and envs_is_active[i_b]:
            sap_state.constraint_order.links_wrench_hessian[i_l * N_SHARES + i_share_, i_b] = hessian
    if i_lane == 0 and envs_is_active[i_b]:
        sap_state.constraint_order.links_wrench_force[i_l * N_SHARES + i_share_, i_b] = qd.Vector(
            [wrench[0], wrench[1], wrench[2]]
        )
        sap_state.constraint_order.links_wrench_torque[i_l * N_SHARES + i_share_, i_b] = qd.Vector(
            [wrench[3], wrench[4], wrench[5]]
        )


@qd.func
def func_gather_rigid_dof(
    i_d: int,
    i_b: int,
    dofs_state: DofsState,
    sap_state: SAPState,
    sap_info: SAPInfo,
    sap_config: qd.template(),
    joint_equality_handler: qd.template(),
    op: qd.template(),
):
    """
    Return J^T x at a rigid dof, summed over the constraints acting on it in a fixed order.

    The contacts act on the dof i_d of the environment i_b through the wrench shares of the links of the subtree of the
    dof, in order (see func_compute_link_wrench), then the joint equalities on it.
    """
    N_SHARES = qd.static(2 if sap_config.enable_cooperative_kernels else 1)
    Jtx = gs.qd_float(0.0)
    if qd.static(sap_config.has_link_constraints):
        i_l = sap_info.dofs_link_idx[i_d]
        for i_share in range(i_l * N_SHARES, sap_info.links_subtree_end[i_l] * N_SHARES):
            Jtx = Jtx + dofs_state.cdof_vel[i_d, i_b].dot(sap_state.constraint_order.links_wrench_force[i_share, i_b])
            Jtx = Jtx + dofs_state.cdof_ang[i_d, i_b].dot(sap_state.constraint_order.links_wrench_torque[i_share, i_b])
    if qd.static(sap_config.has_joint_equalities):
        Jtx = Jtx + joint_equality_handler.func_gather_dof(i_d, i_b, op=op)
    return Jtx


@qd.func
def func_update_envs_active(
    n_newton_left: qd.Tensor,
    sap_state: SAPState,
    fem_info: FEMInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    sap_config: qd.template(),
    constraint_handlers: qd.template(),
):
    """
    Stop the environments whose gradient is small enough, the others adding up the coarse Hessians of the contacts.

    An environment stops once its gradient is small relative to its momentum, and the gradient of each of its bodies,
    the kinematic trees of the rigid solver then the FEM entities, is small relative to the momentum and the impulses of
    that body. The lanes of a unit (see UNIT_SIZE) take an environment, striding its bodies and adding up the Hessians
    of its contacts restricted to the rigid motions of each FEM entity, which they stride in their sorted order.
    """
    N_LANES = qd.static(32 if sap_config.enable_cooperative_kernels else 1)
    for i_b, i_lane in qd.ndrange(sap_state.envs.is_active.shape[0], N_LANES):
        is_active = sap_state.envs.is_active[i_b]
        if qd.static(N_LANES > 1):
            # The first lane overwrites the flag below, which nothing orders after the reads of the other lanes, so they
            # take the flag it read: lanes disagreeing on it would sum the coarse Hessians in divergent flow.
            is_active = su.qd_block_shuffle(qd.cast(is_active, qd.i32), 0) != 0
        if is_active:
            atol = sap_info.convergence_atol[None]
            rtol = sap_info.convergence_rtol[None]
            n_trees = 0
            if qd.static(sap_config.has_rigid):
                n_trees = sap_info.n_rigid_trees[None]
            n_entities = 0
            if qd.static(sap_config.has_fem):
                n_entities = sap_state.fem_coarse.mass.shape[0]
            # Each lane sums the dofs of its own trees, then the lanes sum the vertex units of each FEM entity together,
            # so that a large entity spreads over the lanes. The norms of the environment add up those of its bodies,
            # each in a fixed order.
            n_tree_rounds = (n_trees + N_LANES - 1) // N_LANES
            norms_sq = qd.Vector.zero(gs.qd_float, 3)
            residual_max = gs.qd_float(0.0)
            is_body_active = False
            for i_round in range(n_tree_rounds + n_entities):
                body_norms_sq = qd.Vector.zero(gs.qd_float, 3)
                if i_round < n_tree_rounds:
                    if qd.static(sap_config.has_rigid):
                        i_t = i_round * N_LANES + i_lane
                        if i_t < n_trees:
                            i_d_start = rigid_info.trees_dof_start[i_t]
                            for i_d in range(i_d_start, i_d_start + rigid_info.trees_n_dofs[i_t]):
                                mass = rigid_info.mass_mat[i_d, i_d, i_b]
                                grad = sap_state.rigid_dofs.grad[i_d, i_b]
                                v = sap_state.rigid_dofs.v[i_d, i_b]
                                impulse = sap_state.rigid_dofs.impulse[i_d, i_b]
                                body_norms_sq = body_norms_sq + qd.Vector(
                                    [grad**2 / mass, v**2 * mass, impulse**2 / mass]
                                )
                        norms_sq = norms_sq + body_norms_sq
                else:
                    if qd.static(sap_config.has_fem):
                        i_e = i_round - n_tree_rounds
                        body_norms_sq = func_units_total_per_env(
                            i_b,
                            sap_info.entities_unit_start[i_e],
                            sap_info.entities_unit_start[i_e + 1],
                            VERTEX_DOF_SUM.GRAD_NORM_SQ,
                            i_lane,
                            sap_state,
                            n_lanes=N_LANES,
                            n_sums=3,
                        )
                        # Every lane holds the sums of the entity, which the first one alone adds to those of the lanes
                        if i_lane == 0:
                            norms_sq = norms_sq + body_norms_sq
                # The momentum and the impulses of a body scale its own tolerance, so that a light body next to a large
                # correction converges as well. The sums are squared norms, compared as norms like the tolerances.
                grad_norm_sq = body_norms_sq[VERTEX_DOF_SUM.GRAD_NORM_SQ]
                scale_norm_sq = qd.max(
                    body_norms_sq[VERTEX_DOF_SUM.MOMENTUM_NORM_SQ], body_norms_sq[VERTEX_DOF_SUM.IMPULSE_NORM_SQ]
                )
                if qd.sqrt(grad_norm_sq) > atol + rtol * qd.sqrt(scale_norm_sq):
                    is_body_active = True
                residual_max = qd.max(
                    residual_max, qd.sqrt(grad_norm_sq / qd.max(scale_norm_sq, sap_info.PRECISION[None]))
                )
            if qd.static(N_LANES > 1):
                for i in qd.static(range(3)):
                    norms_sq[i] = su.qd_block_sum(norms_sq[i])
                is_body_active = su.qd_block_any(is_body_active)
                residual_max = su.qd_block_max(residual_max)
            # The tolerance of the environment scales with its momentum alone: the impulses holding a resting body
            # against gravity would otherwise dominate it, leaving the slow motions of that body under the threshold so
            # that they never damp out.
            norm_threshold = atol + rtol * qd.sqrt(norms_sq[VERTEX_DOF_SUM.MOMENTUM_NORM_SQ])
            is_active = is_body_active or qd.sqrt(norms_sq[VERTEX_DOF_SUM.GRAD_NORM_SQ]) >= norm_threshold
            if i_lane == 0:
                sap_state.envs.is_active[i_b] = is_active
                sap_state.envs.relative_residual[i_b] = residual_max
                if is_active:
                    n_newton_left[()] = sap_state.loops.n_newton_left_next[()]
        if qd.static(sap_config.has_fem):
            if is_active:
                i_key_start = sap_state.constraint_order.envs_constraint_start[i_b]
                i_key_end = sap_state.constraint_order.envs_constraint_start[i_b + 1]
                for i_e in range(sap_state.fem_coarse.mass.shape[0]):
                    A = qd.Matrix.zero(gs.qd_float, 6, 6)
                    for i_chunk_ in range((i_key_end - i_key_start + N_LANES - 1) // N_LANES):
                        i_key = i_key_start + i_chunk_ * N_LANES + i_lane
                        if i_key < i_key_end:
                            i_con = sap_state.constraint_order.sort_idx[i_key]
                            for i_h, handler in qd.static(enumerate(constraint_handlers)):
                                if qd.static(handler.n_fem_corners > 0):
                                    if (
                                        sap_info.handlers_slot_start[i_h] <= i_con
                                        and i_con < sap_info.handlers_slot_start[i_h + 1]
                                    ):
                                        i_con_ = i_con - sap_info.handlers_slot_start[i_h]
                                        for i_side in range(handler.n_coarse_sides):
                                            i_e_side, H = handler.func_coarse_hessian(
                                                i_con_, i_side, sap_state, fem_info, sap_info
                                            )
                                            if i_e_side == i_e:
                                                A = A + H
                    if qd.static(N_LANES > 1):
                        for i in qd.static(range(6)):
                            for j in qd.static(range(i, 6)):
                                A[i, j] = su.qd_block_sum(A[i, j])
                                if qd.static(j > i):
                                    A[j, i] = A[i, j]
                    if i_lane == 0:
                        # The inertia of the rigid motions, from the moments of the vertices about x_ref
                        mass = sap_state.fem_coarse.mass[i_e, i_b]
                        mass_first_skew = gu.qd_vec_to_skew(sap_state.fem_coarse.mass_first[i_e, i_b])
                        A[:3, :3] = A[:3, :3] + mass * qd.Matrix.identity(gs.qd_float, 3)
                        A[:3, 3:] = A[:3, 3:] - mass_first_skew
                        A[3:, :3] = A[3:, :3] + mass_first_skew
                        A[3:, 3:] = A[3:, 3:] + sap_state.fem_coarse.mass_second[i_e, i_b]
                        sap_state.fem_coarse.A_inv[i_e, i_b] = func_inverse_psd6(A, sap_info.COARSE_PIVOT_RTOL[None])


@qd.func
def func_fem_coarse_contact_hessian(
    i_v: int,
    i_b: int,
    contact_pos: qd.types.vector(3),
    frame: qd.types.matrix(3, 3),
    G: qd.types.matrix(3, 3),
    sap_state: SAPState,
    sap_info: SAPInfo,
):
    """
    Return a FEM entity and the Hessian of one of its contacts restricted to its rigid motions.

    The entity is the one of the vertex i_v of the environment i_b. `frame` holds the axes of the contact frame in its
    columns, and `G` is the Hessian of the contact in that frame. The rigid motion (c_lin, c_ang) moves the contact
    point at c_lin + c_ang x offset, offset its position relative to x_ref.
    """
    i_e = sap_info.fem_vertices_entity_idx[i_v]
    pos_skew = gu.qd_vec_to_skew(contact_pos - sap_state.fem_coarse.x_ref[i_e, i_b])
    # The contact velocity in the contact frame is J (c_lin, c_ang) with J = [frame^T, -frame^T pos_skew], so that
    # J^T G J holds the blocks of the Hessian of the contact in world axes, pos_skew^T being -pos_skew.
    G_world = frame @ G @ frame.transpose()
    G_world_pos_skew = G_world @ pos_skew
    H = qd.Matrix.zero(gs.qd_float, 6, 6)
    H[:3, :3] = G_world
    H[:3, 3:] = -G_world_pos_skew
    H[3:, :3] = pos_skew @ G_world
    H[3:, 3:] = -pos_skew @ G_world_pos_skew
    return i_e, H


@qd.func
def func_compute_fem_matrix_vector_product(
    src: qd.Tensor,
    dst: qd.Tensor,
    envs_is_active: qd.Tensor,
    fem_state: FEMState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    sap_info: SAPInfo,
    fem_config: qd.template(),
):
    """
    Compute the inertial part of a FEM Hessian product with a vector, and the corner forces of the elements.

    The product of `src` goes to `dst`, and the vertices add the corner forces (see func_gather_fem_vertex).
    """
    inertia_factor = fem_info.dt_sq[None] * (fem_info.damping_alpha_dt[None] + 1.0)
    for i_v, i_b in qd.ndrange(*dst.shape, axes=qd.static(eoa(dst))):
        if envs_is_active[i_b]:
            dst[i_v, i_b] = fem_info.vertices.mass_over_dt_sq[i_v] * src[i_v, i_b] * inertia_factor
    for i_el, i_b in qd.ndrange(fem_info.elements.V.shape[0], dst.shape[1], axes=qd.static(eoa(dst))):
        if envs_is_active[i_b]:
            func_compute_fem_corner_force(i_el, i_b, src, fem_state, sap_state, fem_info, sap_info, fem_config)


@qd.func
def func_compute_fem_corner_force(
    i_el: int,
    i_b: int,
    src: qd.Tensor,
    fem_state: FEMState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    sap_info: SAPInfo,
    fem_config: qd.template(),
):
    """
    Compute the force of a FEM element at each of its corners along a displacement of the vertices.

    The displacement is `src`, and the element is i_el of the environment i_b. The forces are the product of its elastic
    Hessian with the displacement, computed once per element, which func_gather_fem_vertex sums at each vertex.
    """
    el2v_idx = fem_info.elements.el2v_idx[i_el]
    S = func_element_mapping_matrix(i_el, fem_info)
    x = qd.Matrix.cols([src[el2v_idx[i_v_], i_b] for i_v_ in qd.static(range(4))])
    _, HdF = func_elastic_product(i_el, i_b, S, x, fem_state, fem_info, fem_config)
    forces = fem_info.elements.V[i_el] * fem_info.dt_sq[None] * fem_info.damping_beta_factor[None] * HdF @ S.transpose()
    for i_v_ in qd.static(range(4)):
        i_corner = sap_info.fem_corners_rank_idx[4 * i_el + i_v_]
        sap_state.fem_corners_force[i_corner, i_b] = forces[:, i_v_]


@qd.func
def func_compute_rigid_matrix_vector_product(
    src: qd.Tensor, dst: qd.Tensor, envs_is_active: qd.Tensor, rigid_info: RigidInfo
):
    """Compute the product of the rigid mass matrix with a vector of the dofs, for the active environments."""
    for i_d, i_b in qd.ndrange(*dst.shape, axes=qd.static(eoa(rigid_info.mass_mat))):
        if envs_is_active[i_b]:
            prod = gs.qd_float(0.0)
            for j_d in range(src.shape[0]):
                prod = prod + rigid_info.mass_mat[i_d, j_d, i_b] * src[j_d, i_b]
            dst[i_d, i_b] = prod


@qd.func
def func_link_point_jacobian_product(
    i_l: int,
    i_b: int,
    pos: qd.types.vector(3),
    x: qd.Tensor,
    dofs_state: DofsState,
    links_state: LinksState,
    links_info: LinksInfo,
    sap_config: qd.template(),
):
    """
    Return the products of the Jacobians of the velocity of a point attached to a link and of the angular velocity of
    the link with a vector of the rigid dofs.

    The point is `pos`, the link i_l and the vector `x`. The Jacobians are nonzero at the dofs of the link and of its
    ancestors alone, which this func walks up to the root, so that no constraint stores a row of the Jacobian over every
    dof.
    """
    Jx_lin = qd.Vector.zero(gs.qd_float, 3)
    Jx_ang = qd.Vector.zero(gs.qd_float, 3)
    j_l = i_l
    while j_l > -1:
        I_l = [j_l, i_b] if qd.static(sap_config.batch_links_info) else j_l
        offset = pos - links_state.root_COM[j_l, i_b]
        for i_d in range(links_info.dof_start[I_l], links_info.dof_end[I_l]):
            _, jac_lin = gu.qd_transform_motion_by_trans_quat(
                dofs_state.cdof_ang[i_d, i_b], dofs_state.cdof_vel[i_d, i_b], offset, gu.qd_identity_quat()
            )
            Jx_lin = Jx_lin + jac_lin * x[i_d, i_b]
            Jx_ang = Jx_ang + dofs_state.cdof_ang[i_d, i_b] * x[i_d, i_b]
        j_l = links_info.parent_idx[I_l]
    return Jx_lin, Jx_ang


@qd.func
def func_link_point_delassus(
    i_l1: int,
    i_l2: int,
    i_b: int,
    i_lane: int,
    i_d_start: int,
    pos: qd.types.vector(3),
    chains_dof_idx: qd.Tensor,
    chains_LinvTJT: qd.Tensor,
    dofs_state: DofsState,
    links_state: LinksState,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    sap_config: qd.template(),
    max_dofs: int,
    mode: int,
):
    """
    Return the Delassus operator J M^-1 J^T in the world frame of a point attached to two links.

    J is the Jacobian of the velocity of the point `pos` attached to the link i_l1 minus the one of the same point
    attached to the link i_l2 (-1 for none) for `mode` 0, of their angular velocities for `mode` 1, and for `mode` 2 + s
    of the sum of the velocity and of the angular velocity shifted by s rows, row k summing the linear row k and the
    angular row (k + s) % 3. The diagonal of the last three gives the operator coupling the two velocities (see
    LinkEqualityHandler.func_compute_delassus). With the factorization M = L^T D L of the mass matrix, J M^-1 J^T =
    (L^-T J^T)^T D^-1 L^-T J^T. The rows of L only couple a dof to its ancestors, so that L^-T J^T is nonzero at the
    dofs of the two kinematic chains alone. The func walks each chain from its link to the root, the dofs in decreasing
    order, computing the rows of each chain apart and their cross terms at the dofs both chains share.

    The dofs of the chains and their rows of L^-T J^T take the `max_dofs` slots of each chain from i_d_start in
    `chains_dof_idx` and `chains_LinvTJT`: registers of the thread, shared memory of its block, or the scratch of its
    CPU thread (see CHAIN_STORAGE). The rows are flat, three entries each, as a local matrix of the registers takes no
    row access. In shared memory, the i_lane-th lane of the block sums its share of each row and of the cross terms,
    which the block then adds up.
    """
    N_LANES = qd.static(32 if sap_config.chain_storage == CHAIN_STORAGE.SHARED else 1)
    W = qd.Matrix.zero(gs.qd_float, 3, 3)
    n_dofs_1 = 0
    n_dofs_2 = 0
    for i_side in range(2):
        i_l = i_l1
        if i_side == 1:
            i_l = i_l2
        n_dofs = 0
        while i_l > -1:
            I_l = [i_l, i_b] if qd.static(sap_config.batch_links_info) else i_l
            offset = pos - links_state.root_COM[i_l, i_b]
            for j_d_ in range(links_info.n_dofs[I_l]):
                j_d = links_info.dof_end[I_l] - 1 - j_d_
                jac_ang, jac_lin = gu.qd_transform_motion_by_trans_quat(
                    dofs_state.cdof_ang[j_d, i_b], dofs_state.cdof_vel[j_d, i_b], offset, gu.qd_identity_quat()
                )
                jac = jac_lin
                if mode == 1:
                    jac = jac_ang
                elif mode == 2:
                    jac = jac_lin + jac_ang
                elif mode == 3:
                    jac = jac_lin + qd.Vector([jac_ang[1], jac_ang[2], jac_ang[0]])
                elif mode == 4:
                    jac = jac_lin + qd.Vector([jac_ang[2], jac_ang[0], jac_ang[1]])
                # The first lane starts from the row and every lane subtracts its share, so that a single lane
                # subtracts the terms in the order of the chain
                LinvTJT_lane = qd.Vector.zero(gs.qd_float, 3)
                if i_lane == 0:
                    LinvTJT_lane = jac
                for i_chunk_ in range((n_dofs + N_LANES - 1) // N_LANES):
                    i_d_ = i_chunk_ * N_LANES + i_lane
                    if i_d_ < n_dofs:
                        i_d = chains_dof_idx[i_d_start + i_side * max_dofs + i_d_]
                        L_ij = rigid_info.mass_mat_L[i_d, j_d, i_b]
                        for i in qd.static(range(3)):
                            LinvTJT_lane[i] = (
                                LinvTJT_lane[i] - L_ij * chains_LinvTJT[3 * (i_d_start + i_side * max_dofs + i_d_) + i]
                            )
                LinvTJT = LinvTJT_lane
                if qd.static(N_LANES > 1):
                    for i in qd.static(range(3)):
                        LinvTJT[i] = su.qd_block_sum(LinvTJT_lane[i])
                    qd.simt.block.sync()
                if i_lane == 0:
                    chains_dof_idx[i_d_start + i_side * max_dofs + n_dofs] = j_d
                    for i in qd.static(range(3)):
                        chains_LinvTJT[3 * (i_d_start + i_side * max_dofs + n_dofs) + i] = LinvTJT[i]
                if qd.static(N_LANES > 1):
                    qd.simt.block.sync()
                n_dofs = n_dofs + 1
                W = W + rigid_info.mass_mat_D_inv[j_d, i_b] * LinvTJT.outer_product(LinvTJT)
            i_l = links_info.parent_idx[I_l]
        if i_side == 0:
            n_dofs_1 = n_dofs
        else:
            n_dofs_2 = n_dofs
    # The cross terms follow the same split over the lanes as the rows of L^-T J^T
    W_lane = qd.Matrix.zero(gs.qd_float, 3, 3)
    if i_lane == 0:
        W_lane = W
    for i_chunk_ in range((n_dofs_1 + N_LANES - 1) // N_LANES):
        i_d_ = i_chunk_ * N_LANES + i_lane
        if i_d_ < n_dofs_1:
            i_d = chains_dof_idx[i_d_start + i_d_]
            for j_d_ in range(n_dofs_2):
                if i_d == chains_dof_idx[i_d_start + max_dofs + j_d_]:
                    LinvTJT_1 = qd.Vector([chains_LinvTJT[3 * (i_d_start + i_d_) + i] for i in qd.static(range(3))])
                    LinvTJT_2 = qd.Vector(
                        [chains_LinvTJT[3 * (i_d_start + max_dofs + j_d_) + i] for i in qd.static(range(3))]
                    )
                    W_lane = W_lane - rigid_info.mass_mat_D_inv[i_d, i_b] * (
                        LinvTJT_1.outer_product(LinvTJT_2) + LinvTJT_2.outer_product(LinvTJT_1)
                    )
    W = W_lane
    if qd.static(N_LANES > 1):
        for i, j in qd.static(qd.ndrange(3, 3)):
            W[i, j] = su.qd_block_sum(W_lane[i, j])
    return W


@qd.func
def func_fem_delassus_vertex(
    i_v: int,
    i_b: int,
    w: float,
    fem_state: FEMState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
):
    """Return the share of a weighted FEM vertex in the Delassus operator of a contact, J A^-1 J^T.

    The vertex is i_v of the environment i_b, and its weight `w`. A constrained vertex follows its target whatever the
    contact impulse, so that it has no share.
    """
    W = qd.Matrix.zero(gs.qd_float, 3, 3)
    has_constraints = vertex_constraints.n_constraints[i_b] > 0
    if func_is_vertex_free(i_v, i_b, has_constraints, vertex_constraints):
        W = w**2 * fem_info.dt_sq_inv[None] * fem_state.vertices_solve.prec[i_v, i_b]
    return W


# ------------------------------------------------------------------------------------
# ----------------------------------- Newton solve -----------------------------------
# ------------------------------------------------------------------------------------
# The funcs of the solve take the same arguments after their own, the states, infos and configs of the solvers and of
# the coupler, then the constraint handlers.


@qd.kernel(graph=True, fastcache=True)
def kernel_sap_solve(
    n_newton_left: qd.types.ndarray(qd.i32, ndim=0),
    n_pcg_left: qd.types.ndarray(qd.i32, ndim=0),
    n_linesearch_left: qd.types.ndarray(qd.i32, ndim=0),
    fem_state: FEMState,
    dofs_state: DofsState,
    links_state: LinksState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    fem_config: qd.template(),
    rigid_config: qd.template(),
    sap_config: qd.template(),
    fem_floor_handler: qd.template(),
    fem_self_handler: qd.template(),
    rigid_floor_handler: qd.template(),
    rigid_rigid_handler: qd.template(),
    rigid_fem_handler: qd.template(),
    link_equality_handler: qd.template(),
    joint_equality_handler: qd.template(),
):
    """
    Run the Newton iterations of the SAP solve, each solving its step by preconditioned conjugate gradient and searching
    the step size along it by an exact line search.

    Each loop stops once no environment iterates on, or after the iterations its `n_*_left` starts from. Each pass
    saves the iterations left past the current one into its `n_*_left_next` member (see SAPSolveLoops), and restores
    them into `n_*_left` as soon as an environment iterates on. The loops run on the device as a graph, without a
    round-trip to the host per iteration.
    """
    handlers = qd.static(
        SAPHandlers(
            fem_floor_handler,
            fem_self_handler,
            rigid_floor_handler,
            rigid_rigid_handler,
            rigid_fem_handler,
            link_equality_handler,
            joint_equality_handler,
        )
    )
    constraint_handlers = qd.static(handlers.constraints)
    # FIXME: quadrants#1083 - statements before a nested graph do_while rerun on every pass when its body opens with bare
    # statements, so the first thread of the first loop of each body takes its counter (see SAPSolveLoops).
    while qd.graph.do_while(n_newton_left):
        # The gradient of the cost, then the convergence check
        func_init_unconstrained_grad(
            fem_state,
            dofs_state,
            links_state,
            sap_state,
            fem_info,
            vertex_constraints,
            links_info,
            rigid_info,
            sap_info,
            fem_config,
            rigid_config,
            sap_config,
            constraint_handlers,
            joint_equality_handler,
        )
        func_compute_constraints(
            sap_state.envs.is_active,
            fem_state,
            dofs_state,
            links_state,
            sap_state,
            fem_info,
            vertex_constraints,
            links_info,
            rigid_info,
            sap_info,
            fem_config,
            rigid_config,
            sap_config,
            constraint_handlers,
            joint_equality_handler,
            op=CONSTRAINT_OP.GRADIENT_HESSIAN,
        )
        func_gather_constraints(
            sap_state.envs.is_active,
            fem_state,
            dofs_state,
            links_state,
            sap_state,
            fem_info,
            vertex_constraints,
            links_info,
            rigid_info,
            sap_info,
            fem_config,
            rigid_config,
            sap_config,
            constraint_handlers,
            joint_equality_handler,
            op=VERTEX_DOF_OP.GRADIENT,
        )
        func_compute_vertices_dofs(
            sap_state.envs.is_active,
            fem_state,
            dofs_state,
            links_state,
            sap_state,
            fem_info,
            vertex_constraints,
            links_info,
            rigid_info,
            sap_info,
            fem_config,
            sap_config,
            constraint_handlers,
            joint_equality_handler,
            op=VERTEX_DOF_OP.GRADIENT,
        )
        func_update_envs_active(
            n_newton_left, sap_state, fem_info, rigid_info, sap_info, sap_config, constraint_handlers
        )
        if qd.static(sap_config.has_rigid):
            func_invert_rigid_hessian(dofs_state, sap_state, rigid_info, sap_info, sap_config)

        # The Newton step
        func_init_pcg_solve(
            fem_state,
            dofs_state,
            links_state,
            sap_state,
            fem_info,
            vertex_constraints,
            links_info,
            rigid_info,
            sap_info,
            fem_config,
            rigid_config,
            sap_config,
            constraint_handlers,
            joint_equality_handler,
        )
        while qd.graph.do_while(n_pcg_left):
            func_one_pcg_iter(
                n_pcg_left,
                fem_state,
                dofs_state,
                links_state,
                sap_state,
                fem_info,
                vertex_constraints,
                links_info,
                rigid_info,
                sap_info,
                fem_config,
                rigid_config,
                sap_config,
                constraint_handlers,
                joint_equality_handler,
            )

        # The step size
        func_init_exact_linesearch(
            fem_state,
            dofs_state,
            links_state,
            sap_state,
            fem_info,
            vertex_constraints,
            links_info,
            rigid_info,
            sap_info,
            fem_config,
            rigid_config,
            sap_config,
            constraint_handlers,
            joint_equality_handler,
        )
        while qd.graph.do_while(n_linesearch_left):
            func_one_exact_linesearch_iter(
                n_linesearch_left,
                fem_state,
                dofs_state,
                links_state,
                sap_state,
                fem_info,
                vertex_constraints,
                links_info,
                rigid_info,
                sap_info,
                fem_config,
                rigid_config,
                sap_config,
                constraint_handlers,
                joint_equality_handler,
            )


@qd.func
def func_init_unconstrained_grad(
    fem_state: FEMState,
    dofs_state: DofsState,
    links_state: LinksState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    fem_config: qd.template(),
    rigid_config: qd.template(),
    sap_config: qd.template(),
    constraint_handlers: qd.template(),
    joint_equality_handler: qd.template(),
):
    """
    Set the diagonal blocks of the Hessian of the FEM vertices to their free motion ones, and compute the part of the
    gradient the reference velocities set, A (v - v_ref) (see kernel_init_sap_solve).
    """
    if qd.static(sap_config.has_fem):
        for i_v, i_b in qd.ndrange(*sap_state.fem_vertices.v.shape, axes=qd.static(eoa(sap_state.fem_vertices.v))):
            if i_v == 0 and i_b == 0:
                sap_state.loops.n_newton_left_next[()] = sap_state.loops.n_newton_left[()] - 1
                sap_state.loops.n_newton_left[()] = 0
            # The FEM solver solves for positions and SAP for velocities, so the Hessian scales by dt^2
            sap_state.fem_vertices.diag3x3[i_v, i_b] = fem_state.vertices_solve.diag3x3[i_v, i_b] * fem_info.dt_sq[None]
            sap_state.fem_vertices.v_delta[i_v, i_b] = (
                sap_state.fem_vertices.v[i_v, i_b] - fem_state.vertices.vel_next[i_v, i_b]
            )
        func_compute_fem_matrix_vector_product(
            sap_state.fem_vertices.v_delta,
            sap_state.fem_vertices.grad,
            sap_state.envs.is_active,
            fem_state,
            sap_state,
            fem_info,
            sap_info,
            fem_config,
        )
    if qd.static(sap_config.has_rigid):
        for i_d, i_b in qd.ndrange(
            sap_state.rigid_dofs.v.shape[0],
            sap_state.envs.is_active.shape[0],
            axes=qd.static(eoa(sap_state.rigid_dofs.v)),
        ):
            if qd.static(not sap_config.has_fem):
                if i_d == 0 and i_b == 0:
                    sap_state.loops.n_newton_left_next[()] = sap_state.loops.n_newton_left[()] - 1
                    sap_state.loops.n_newton_left[()] = 0
            sap_state.rigid_dofs.v_delta[i_d, i_b] = sap_state.rigid_dofs.v[i_d, i_b] - dofs_state.vel[i_d, i_b]
        func_compute_rigid_matrix_vector_product(
            sap_state.rigid_dofs.v_delta, sap_state.rigid_dofs.grad, sap_state.envs.is_active, rigid_info
        )


@qd.func
def func_compute_vertices_dofs(
    envs_is_active: qd.Tensor,
    fem_state: FEMState,
    dofs_state: DofsState,
    links_state: LinksState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    fem_config: qd.template(),
    sap_config: qd.template(),
    constraint_handlers: qd.template(),
    joint_equality_handler: qd.template(),
    op: qd.template(),
):
    """
    Run an operation of the solve on the FEM vertices and the rigid dofs of the active environments, in one loop.

    `envs_is_active` holds the flags of the environments it runs on, and `op` is the operation, see VERTEX_DOF_OP. Each
    unit of the vertices of an entity or of the dofs (see UNIT_SIZE) sums the values of its items into its partials,
    in a fixed order. The step size of the conjugate gradient update reads p^T A p from the partials of the previous
    operation, which every lane of a unit adds up alike (see func_units_total_per_env).
    """
    # The sums of a unit of vertices or dofs (see N_VERTEX_DOF_SUMS)
    N_SUMS = qd.static(8)
    # The items of a unit (see UNIT_SIZE)
    UNIT_DIM = qd.static(32)
    N_LANES = qd.static(32 if sap_config.enable_cooperative_kernels else 1)
    SUMS_IDX = qd.static(VERTEX_DOF_SUM.of_op(op))
    for i_b, i_u, i_lane in qd.ndrange(
        sap_state.vertices_dofs_partials.shape[2], sap_state.vertices_dofs_partials.shape[0], N_LANES
    ):
        n_vertex_units = sap_info.n_vertex_units[None]
        n_vertex_dof_units = sap_state.vertices_dofs_partials.shape[0]
        if qd.static(op == VERTEX_DOF_OP.PCG_SEARCH_DIRECTION):
            if i_b == 0 and i_u == 0 and i_lane == 0:
                sap_state.loops.n_pcg_left_next[()] = sap_state.loops.n_pcg_left[()] - 1
                sap_state.loops.n_pcg_left[()] = 0
        if qd.static(op == VERTEX_DOF_OP.LINESEARCH_VELOCITY):
            if i_b == 0 and i_u == 0 and i_lane == 0:
                sap_state.loops.n_linesearch_left_next[()] = sap_state.loops.n_linesearch_left[()] - 1
                sap_state.loops.n_linesearch_left[()] = 0
        alpha = gs.qd_float(0.0)
        if qd.static(op == VERTEX_DOF_OP.PCG_UPDATE):
            # p^T A p of the FEM vertices then of the rigid dofs
            pTAp_fem = gs.qd_float(0.0)
            pTAp_rigid = gs.qd_float(0.0)
            for i_part in range(2):
                i_u_start, i_u_end = 0, n_vertex_units
                if i_part == 1:
                    i_u_start, i_u_end = n_vertex_units, n_vertex_dof_units
                pTAp_part = func_units_total_per_env(
                    i_b,
                    i_u_start,
                    i_u_end,
                    qd.static(VERTEX_DOF_SUM.PTAP),
                    i_lane,
                    sap_state,
                    n_lanes=N_LANES,
                    n_sums=1,
                )[0]
                if i_part == 0:
                    pTAp_fem = pTAp_part
                else:
                    pTAp_rigid = pTAp_part
            rTz = sap_state.envs.rTz[i_b]
            pTAp = pTAp_fem
            is_part_active = sap_state.envs.is_pcg_fem_active[i_b]
            if sap_state.envs.is_pcg_coupled[i_b]:
                rTz = rTz + sap_state.envs.rTz_rigid[i_b]
                pTAp = pTAp_fem + pTAp_rigid
            elif i_u >= n_vertex_units:
                rTz = sap_state.envs.rTz_rigid[i_b]
                pTAp = pTAp_rigid
                is_part_active = sap_state.envs.is_pcg_rigid_active[i_b]
            # A direction along which the cost has no curvature, p^T A p underflowing, takes no step
            if envs_is_active[i_b] and is_part_active and pTAp > 0.0:
                alpha = rTz / pTAp
        sums = qd.Vector.zero(gs.qd_float, N_SUMS)
        if envs_is_active[i_b]:
            # A scene without FEM entity holds a placeholder for their constraints
            has_constraints = False
            if qd.static(sap_config.has_fem):
                has_constraints = vertex_constraints.n_constraints[i_b] > 0
            for i_chunk_ in range(UNIT_DIM // N_LANES):
                if qd.static(sap_config.has_fem):
                    if i_u < n_vertex_units:
                        i_v_ = i_chunk_ * N_LANES + i_lane
                        i_v = sap_info.units_vertex_start[i_u] + i_v_
                        if i_v < sap_info.units_vertex_end[i_u]:
                            sums = sums + func_compute_fem_vertex(
                                i_v,
                                i_b,
                                has_constraints,
                                alpha,
                                fem_state,
                                sap_state,
                                fem_info,
                                vertex_constraints,
                                sap_info,
                                op=op,
                            )
                if qd.static(sap_config.has_rigid):
                    if i_u >= n_vertex_units:
                        i_d_ = i_chunk_ * N_LANES + i_lane
                        i_d = (i_u - n_vertex_units) * UNIT_DIM + i_d_
                        if i_d < sap_state.rigid_dofs.v.shape[0]:
                            sums = sums + func_compute_rigid_dof(
                                i_d,
                                i_b,
                                alpha,
                                dofs_state,
                                sap_state,
                                rigid_info,
                                sap_info,
                                sap_config,
                                joint_equality_handler,
                                op=op,
                            )
        for i_sum in qd.static(SUMS_IDX):
            if qd.static(N_LANES > 1):
                sums[i_sum] = su.qd_block_sum(sums[i_sum])
            if i_lane == 0 and envs_is_active[i_b]:
                sap_state.vertices_dofs_partials[i_u, i_sum, i_b] = sums[i_sum]


@qd.func
def func_compute_constraint_unit(
    i_flat: int,
    envs_is_active: qd.Tensor,
    dofs_state: DofsState,
    links_state: LinksState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    links_info: LinksInfo,
    sap_info: SAPInfo,
    sap_config: qd.template(),
    constraint_handlers: qd.template(),
    op: qd.template(),
):
    """
    Run an operation of the solve on a unit of the sorted constraints, and sum its values into the partials of the unit.

    The thread i_flat takes a lane of a unit (see UNIT_SIZE), the lanes of each summing theirs along a fixed tree. See
    func_compute_constraints.
    """
    # The sums of a unit of constraints (see N_CONSTRAINT_SUMS)
    N_SUMS = qd.static(3)
    # The items of a unit (see UNIT_SIZE)
    UNIT_DIM = qd.static(32)
    N_LANES = qd.static(32 if sap_config.enable_cooperative_kernels else 1)
    i_lane = i_flat % N_LANES
    i_u = i_flat // N_LANES
    i_b = sap_state.constraint_order.units_env_idx[i_u]
    is_active = i_u < sap_state.constraint_order.n_units_batch[None] and envs_is_active[i_b]
    sums = qd.Vector.zero(gs.qd_float, N_SUMS)
    if is_active:
        i_key_end = sap_state.constraint_order.envs_constraint_start[i_b + 1]
        for i_chunk_ in range(UNIT_DIM // N_LANES):
            i_key = sap_state.constraint_order.units_start[i_u] + i_chunk_ * N_LANES + i_lane
            if i_key < i_key_end:
                i_con = sap_state.constraint_order.sort_idx[i_key]
                for i_h, handler in qd.static(enumerate(constraint_handlers)):
                    if sap_info.handlers_slot_start[i_h] <= i_con and i_con < sap_info.handlers_slot_start[i_h + 1]:
                        i_con_ = i_con - sap_info.handlers_slot_start[i_h]
                        d_ell_d_alpha, d2_ell_d_alpha2, energy = handler.func_compute_solve_op(
                            i_con_,
                            dofs_state,
                            links_state,
                            sap_state,
                            fem_info,
                            links_info,
                            sap_info,
                            sap_config,
                            op=op,
                        )
                        if qd.static(op == CONSTRAINT_OP.LINE_DERIVATIVES):
                            sums[CONSTRAINT_SUM.D_ELL_D_ALPHA] = sums[CONSTRAINT_SUM.D_ELL_D_ALPHA] + d_ell_d_alpha
                            sums[CONSTRAINT_SUM.D2_ELL_D_ALPHA2] = (
                                sums[CONSTRAINT_SUM.D2_ELL_D_ALPHA2] + d2_ell_d_alpha2
                            )
                        if qd.static(op == CONSTRAINT_OP.ENERGY):
                            sums[CONSTRAINT_SUM.ENERGY] = sums[CONSTRAINT_SUM.ENERGY] + energy
    for i_sum in qd.static(CONSTRAINT_SUM.of_op(op)):
        if qd.static(N_LANES > 1):
            sums[i_sum] = su.qd_block_sum(sums[i_sum])
        if i_lane == 0 and is_active:
            sap_state.constraints_partials[i_u, i_sum] = sums[i_sum]


@qd.func
def func_compute_constraints(
    envs_is_active: qd.Tensor,
    fem_state: FEMState,
    dofs_state: DofsState,
    links_state: LinksState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    fem_config: qd.template(),
    rigid_config: qd.template(),
    sap_config: qd.template(),
    constraint_handlers: qd.template(),
    joint_equality_handler: qd.template(),
    op: qd.template(),
):
    """
    Run an operation of the solve on the constraints of every handler whose environment is active.

    `envs_is_active` holds the flags of the environments it runs on, and `op` is the operation, see CONSTRAINT_OP. The
    constraints of each environment run in their sorted order (see kernel_order_constraints) by units, each summing the
    values of its constraints into its partials in a fixed order, and each handler running its own branch, so that the
    operation takes one launch whatever the number of handlers. The matrix-vector product also computes the elastic
    corner forces along the search direction in the same launch (see func_compute_fem_corner_force), their threads
    rounded up to whole subgroup tiles so that the lanes of each unit of constraints stay converged. On GPU, the
    capacity of the units bounds the loop, since a bound read on the device launches a full grid at every call, while on
    CPU the threads take the units in use alone.
    """
    N_LANES = qd.static(32 if sap_config.enable_cooperative_kernels else 1)
    n_units_batch = sap_state.constraint_order.units_env_idx.shape[0]
    if qd.static(gs.backend == gs.cpu):
        n_units_batch = sap_state.constraint_order.n_units_batch[None]
    # A loop bound reassigned under a static condition is read on the device, which launches a full grid, where a bound
    # assigned once is a compile-time constant on fields, so that each static branch takes a loop of its own.
    if qd.static(op == CONSTRAINT_OP.MATRIX_VECTOR_PRODUCT and sap_config.has_fem):
        n_elements = fem_info.elements.V.shape[0]
        n_corner_threads = (envs_is_active.shape[0] * n_elements + N_LANES - 1) // N_LANES * N_LANES
        for i_flat in range(n_corner_threads + n_units_batch * N_LANES):
            if i_flat < n_corner_threads:
                i_b = i_flat // n_elements
                if i_b < envs_is_active.shape[0]:
                    if envs_is_active[i_b]:
                        func_compute_fem_corner_force(
                            i_flat % n_elements,
                            i_b,
                            sap_state.fem_vertices.p,
                            fem_state,
                            sap_state,
                            fem_info,
                            sap_info,
                            fem_config,
                        )
            else:
                func_compute_constraint_unit(
                    i_flat - n_corner_threads,
                    envs_is_active,
                    dofs_state,
                    links_state,
                    sap_state,
                    fem_info,
                    links_info,
                    sap_info,
                    sap_config,
                    constraint_handlers,
                    op=op,
                )
    else:
        for i_flat in range(n_units_batch * N_LANES):
            func_compute_constraint_unit(
                i_flat,
                envs_is_active,
                dofs_state,
                links_state,
                sap_state,
                fem_info,
                links_info,
                sap_info,
                sap_config,
                constraint_handlers,
                op=op,
            )


@qd.func
def func_gather_constraints(
    envs_is_active: qd.Tensor,
    fem_state: FEMState,
    dofs_state: DofsState,
    links_state: LinksState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    fem_config: qd.template(),
    rigid_config: qd.template(),
    sap_config: qd.template(),
    constraint_handlers: qd.template(),
    joint_equality_handler: qd.template(),
    op: qd.template(),
):
    """
    Gather the constraints into the wrench of each rigid link and into each FEM vertex.

    See func_compute_link_wrench and func_gather_fem_vertex. `op` is the operation, see VERTEX_DOF_OP.
    """
    # The lanes gathering a vertex (see func_gather_fem_vertex)
    LOG2_GATHER_LANES = qd.static(3)
    has_links = qd.static(sap_config.has_link_constraints and op != VERTEX_DOF_OP.LINESEARCH_D2_ELLA_D_ALPHA2)
    # The wrenches hold a row per share of each link, which the lanes of a unit take together
    N_LINK_LANES = qd.static(32 if sap_config.enable_cooperative_kernels else 1)
    N_VERTEX_LANES = qd.static(2**LOG2_GATHER_LANES if sap_config.enable_cooperative_kernels else 1)
    n_envs = envs_is_active.shape[0]
    # The links then the vertices take one launch, the threads of the links filling whole subgroup tiles. Each static
    # branch takes a loop of its own (see func_compute_constraints).
    if qd.static(has_links and sap_config.has_fem):
        n_link_threads = sap_state.constraint_order.links_wrench_force.shape[0] * n_envs * N_LINK_LANES
        for i_flat in range(n_link_threads + n_envs * sap_state.fem_vertices.v.shape[0] * N_VERTEX_LANES):
            if i_flat < n_link_threads:
                func_compute_link_wrench(
                    i_flat, envs_is_active, links_state, sap_state, sap_info, sap_config, constraint_handlers, op=op
                )
            else:
                func_gather_fem_vertex(
                    i_flat - n_link_threads,
                    envs_is_active,
                    sap_state,
                    fem_info,
                    vertex_constraints,
                    sap_info,
                    sap_config,
                    constraint_handlers,
                    op=op,
                )
    elif qd.static(has_links):
        for i_flat in range(sap_state.constraint_order.links_wrench_force.shape[0] * n_envs * N_LINK_LANES):
            func_compute_link_wrench(
                i_flat, envs_is_active, links_state, sap_state, sap_info, sap_config, constraint_handlers, op=op
            )
    elif qd.static(sap_config.has_fem):
        for i_flat in range(n_envs * sap_state.fem_vertices.v.shape[0] * N_VERTEX_LANES):
            func_gather_fem_vertex(
                i_flat,
                envs_is_active,
                sap_state,
                fem_info,
                vertex_constraints,
                sap_info,
                sap_config,
                constraint_handlers,
                op=op,
            )


@qd.func
def func_compute_fem_vertex(
    i_v: int,
    i_b: int,
    has_constraints: bool,
    alpha: float,
    fem_state: FEMState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    sap_info: SAPInfo,
    op: qd.template(),
):
    """
    Run an operation of the solve on a FEM vertex, and return its share of the sums of the operation.

    The vertex is i_v of the environment i_b, and the sums those of func_compute_vertices_dofs (see VERTEX_DOF_SUM). The
    preconditioned residual z adds the rigid motion of the entity of each free vertex solving the residual restricted to
    the rigid motions (see SAPFEMCoarse), which the per-environment loops solve between the loops computing r and those
    using z. `alpha` is the step size of the conjugate gradient update.
    """
    # The sums of a unit of vertices or dofs (see N_VERTEX_DOF_SUMS)
    N_SUMS = qd.static(8)
    sums = qd.Vector.zero(gs.qd_float, N_SUMS)
    i_e = sap_info.fem_vertices_entity_idx[i_v]
    is_free = func_is_vertex_free(i_v, i_b, has_constraints, vertex_constraints)
    offset = fem_state.vertices.pos[i_v, i_b] - sap_state.fem_coarse.x_ref[i_e, i_b]
    dt_sq = fem_info.dt_sq[None]
    inertia = fem_info.vertices.mass_over_dt_sq[i_v] * dt_sq * (fem_info.damping_alpha_dt[None] + 1.0)
    if qd.static(op == VERTEX_DOF_OP.GRADIENT):
        # The norms weigh each vertex by the diagonal block diag3x3 of the Hessian of its free motion, so that the
        # residual left on a stiff entity counts by the velocity error it leaves.
        diag3x3_free = fem_state.vertices_solve.diag3x3[i_v, i_b] * dt_sq
        prec_free = fem_state.vertices_solve.prec[i_v, i_b] / dt_sq
        grad = sap_state.fem_vertices.grad[i_v, i_b]
        impulse = sap_state.fem_vertices.impulse[i_v, i_b]
        v = sap_state.fem_vertices.v[i_v, i_b]
        sums[VERTEX_DOF_SUM.GRAD_NORM_SQ] = grad.dot(prec_free @ grad)
        # The diagonal omits the cancellations between neighbouring vertices moving together. In a stiff
        # mesh it can overestimate the momentum scale enough to accept the initial guess while the elastic
        # forces are unbalanced. Use the geometric mean of the inertial and block scales, equal in free fall
        # without stiffness. Take the roots separately to avoid squaring the range of the two energies.
        inertia_norm = qd.sqrt(inertia * v.norm_sqr())
        block_norm = qd.sqrt(qd.max(0.0, v.dot(diag3x3_free @ v)))
        sums[VERTEX_DOF_SUM.MOMENTUM_NORM_SQ] = inertia_norm * block_norm
        sums[VERTEX_DOF_SUM.IMPULSE_NORM_SQ] = impulse.dot(prec_free @ impulse)
    if qd.static(op == VERTEX_DOF_OP.PCG_INIT):
        r = -sap_state.fem_vertices.grad[i_v, i_b]
        z = sap_state.fem_vertices.prec[i_v, i_b] @ r
        sap_state.fem_vertices.x[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
        sap_state.fem_vertices.r[i_v, i_b] = r
        sap_state.fem_vertices.z[i_v, i_b] = z
        sap_state.fem_vertices.p[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
        sums[VERTEX_DOF_SUM.RTZ] = r.dot(z)
    if qd.static(op == VERTEX_DOF_OP.PCG_SEARCH_DIRECTION):
        z = sap_state.fem_vertices.z[i_v, i_b]
        if is_free:
            sol = sap_state.fem_coarse.sol[i_e, i_b]
            c_lin, c_ang = sol[:3], sol[3:]
            z = z + c_lin + c_ang.cross(offset)
        p = z + sap_state.envs.beta[i_b] * sap_state.fem_vertices.p[i_v, i_b]
        sap_state.fem_vertices.p[i_v, i_b] = p
        sap_state.fem_vertices.Ap[i_v, i_b] = inertia * p
    if qd.static(op == VERTEX_DOF_OP.PCG_PTAP):
        sums[VERTEX_DOF_SUM.PTAP] = sap_state.fem_vertices.p[i_v, i_b].dot(sap_state.fem_vertices.Ap[i_v, i_b])
    if qd.static(op == VERTEX_DOF_OP.PCG_UPDATE):
        r = sap_state.fem_vertices.r[i_v, i_b] - alpha * sap_state.fem_vertices.Ap[i_v, i_b]
        z = sap_state.fem_vertices.prec[i_v, i_b] @ r
        sap_state.fem_vertices.x[i_v, i_b] = (
            sap_state.fem_vertices.x[i_v, i_b] + alpha * sap_state.fem_vertices.p[i_v, i_b]
        )
        sap_state.fem_vertices.r[i_v, i_b] = r
        sap_state.fem_vertices.z[i_v, i_b] = z
        sums[VERTEX_DOF_SUM.RTZ] = r.dot(z)
    if qd.static(op == VERTEX_DOF_OP.PCG_INIT or op == VERTEX_DOF_OP.PCG_UPDATE):
        # The residual restricted to the rigid motions, P^T r = (sum r, sum offset x r) over the free vertices
        if is_free:
            r = sap_state.fem_vertices.r[i_v, i_b]
            moment = offset.cross(r)
            for i in qd.static(range(3)):
                sums[VERTEX_DOF_SUM.COARSE_RHS + i] = r[i]
                sums[VERTEX_DOF_SUM.COARSE_RHS + 3 + i] = moment[i]
    if qd.static(op == VERTEX_DOF_OP.LINESEARCH_INIT):
        sums[VERTEX_DOF_SUM.SLOPE] = sap_state.fem_vertices.x[i_v, i_b].dot(sap_state.fem_vertices.grad[i_v, i_b])
        sap_state.fem_vertices.v_prev[i_v, i_b] = sap_state.fem_vertices.v[i_v, i_b]
    if qd.static(op == VERTEX_DOF_OP.ENERGY):
        v_delta = sap_state.fem_vertices.v[i_v, i_b] - fem_state.vertices.vel_next[i_v, i_b]
        sap_state.fem_vertices.v_delta[i_v, i_b] = v_delta
        grad_ref = sap_state.fem_vertices.grad_ref[i_v, i_b]
        sums[VERTEX_DOF_SUM.ENERGY] = 0.5 * inertia * v_delta.norm_sqr() + grad_ref.dot(v_delta)
        sums[VERTEX_DOF_SUM.ENERGY_SCALE] = 0.5 * inertia * v_delta.norm_sqr() + qd.abs(grad_ref.dot(v_delta))
    if qd.static(op == VERTEX_DOF_OP.LINESEARCH_D2_ELLA_D_ALPHA2):
        sums[VERTEX_DOF_SUM.D2_ELLA_D_ALPHA2] = sap_state.fem_vertices.x[i_v, i_b].dot(
            sap_state.fem_vertices.Ax[i_v, i_b]
        )
    if qd.static(op == VERTEX_DOF_OP.LINESEARCH_VELOCITY):
        v = sap_state.fem_vertices.v_prev[i_v, i_b] + sap_state.envs.step_size[i_b] * sap_state.fem_vertices.x[i_v, i_b]
        sap_state.fem_vertices.v[i_v, i_b] = v
        v_ref = fem_state.vertices.vel_next[i_v, i_b]
        sums[VERTEX_DOF_SUM.D_ELL_D_ALPHA] = sap_state.fem_vertices.Ax[i_v, i_b].dot(
            v - v_ref
        ) + sap_state.fem_vertices.x[i_v, i_b].dot(sap_state.fem_vertices.grad_ref[i_v, i_b])
    return sums


@qd.func
def func_invert_rigid_hessian(
    dofs_state: DofsState, sap_state: SAPState, rigid_info: RigidInfo, sap_info: SAPInfo, sap_config: qd.template()
):
    """
    Invert the Hessian of the cost of every mass block of the rigid dofs of the active environments.

    The Hessian of a block is its mass matrix plus J^T G J, the Hessians G of the constraints mapped to the dofs by
    their Jacobians J. The constraints act on a dof through the links of its subtree, so that two dofs of a chain couple
    through the constraints of the subtree of the deeper one, S_i^T K S_j, S the motion of a dof and K the Hessians of
    the constraints of the links of that subtree with respect to their spatial velocity, summed in a fixed order (see
    func_compute_link_wrench). Each block takes an LDL^T factor on its first dof, then each dof solves its unit vector,
    its column of the inverse, which preconditions the conjugate gradient (see func_compute_rigid_dof).
    """
    N_SHARES = qd.static(2 if sap_config.enable_cooperative_kernels else 1)
    # The Hessian, column by column: the entry of the dofs i_d and j_d lies at the start of the column of j_d plus i_d
    for j_d, i_b in qd.ndrange(
        sap_state.rigid_dofs.v.shape[0], sap_state.envs.is_active.shape[0], axes=qd.static(eoa(sap_state.rigid_dofs.v))
    ):
        if sap_state.envs.is_active[i_b]:
            i_inv_j = sap_info.dofs_hessian_inv_start[j_d]
            for i_d in range(rigid_info.dofs_mass_block_start[j_d], rigid_info.dofs_mass_block_end[j_d]):
                H_ij = rigid_info.mass_mat[i_d, j_d, i_b]
                if qd.static(sap_config.has_link_constraints):
                    # The deeper of the two dofs, whose subtree holds the constraints acting on both of them
                    i_l_i = sap_info.dofs_link_idx[i_d]
                    i_l_j = sap_info.dofs_link_idx[j_d]
                    i_l_deep = qd.max(i_l_i, i_l_j)
                    i_l_top = qd.min(i_l_i, i_l_j)
                    if i_l_deep < sap_info.links_subtree_end[i_l_top]:
                        motion_i = qd.Vector.zero(gs.qd_float, 6)
                        motion_i[:3] = dofs_state.cdof_vel[i_d, i_b]
                        motion_i[3:] = dofs_state.cdof_ang[i_d, i_b]
                        motion_j = qd.Vector.zero(gs.qd_float, 6)
                        motion_j[:3] = dofs_state.cdof_vel[j_d, i_b]
                        motion_j[3:] = dofs_state.cdof_ang[j_d, i_b]
                        hessian_motion = qd.Vector.zero(gs.qd_float, 6)
                        for i_share in range(i_l_deep * N_SHARES, sap_info.links_subtree_end[i_l_deep] * N_SHARES):
                            hessian_motion = (
                                hessian_motion
                                + sap_state.constraint_order.links_wrench_hessian[i_share, i_b] @ motion_j
                            )
                        H_ij = H_ij + motion_i.dot(hessian_motion)
                sap_state.rigid_hessian[i_inv_j + i_d, i_b] = H_ij

    # The LDL^T factor of each block in place, L unit lower triangular below the diagonal of D
    for i_d_start, i_b in qd.ndrange(
        sap_state.rigid_dofs.v.shape[0], sap_state.envs.is_active.shape[0], axes=qd.static(eoa(sap_state.rigid_dofs.v))
    ):
        if sap_state.envs.is_active[i_b] and rigid_info.dofs_mass_block_start[i_d_start] == i_d_start:
            i_d_end = rigid_info.dofs_mass_block_end[i_d_start]
            for j_d in range(i_d_start, i_d_end):
                i_inv_j = sap_info.dofs_hessian_inv_start[j_d]
                pivot = sap_state.rigid_hessian[i_inv_j + j_d, i_b]
                for k_d in range(i_d_start, j_d):
                    i_inv_k = sap_info.dofs_hessian_inv_start[k_d]
                    L_jk = sap_state.rigid_hessian[i_inv_k + j_d, i_b]
                    pivot = pivot - L_jk**2 * sap_state.rigid_hessian[i_inv_k + k_d, i_b]
                sap_state.rigid_hessian[i_inv_j + j_d, i_b] = pivot
                for i_d in range(j_d + 1, i_d_end):
                    L_ij = sap_state.rigid_hessian[i_inv_j + i_d, i_b]
                    for k_d in range(i_d_start, j_d):
                        i_inv_k = sap_info.dofs_hessian_inv_start[k_d]
                        L_ij = L_ij - (
                            sap_state.rigid_hessian[i_inv_k + i_d, i_b]
                            * sap_state.rigid_hessian[i_inv_k + j_d, i_b]
                            * sap_state.rigid_hessian[i_inv_k + k_d, i_b]
                        )
                    sap_state.rigid_hessian[i_inv_j + i_d, i_b] = L_ij / pivot

    # The column of the inverse of each dof, its unit vector solved by the substitutions of the factor
    for j_d, i_b in qd.ndrange(
        sap_state.rigid_dofs.v.shape[0], sap_state.envs.is_active.shape[0], axes=qd.static(eoa(sap_state.rigid_dofs.v))
    ):
        if sap_state.envs.is_active[i_b]:
            i_d_start = rigid_info.dofs_mass_block_start[j_d]
            i_d_end = rigid_info.dofs_mass_block_end[j_d]
            i_inv_j = sap_info.dofs_hessian_inv_start[j_d]
            for i_d in range(i_d_start, i_d_end):
                x = gs.qd_float(0.0)
                if i_d == j_d:
                    x = 1.0
                for k_d in range(i_d_start, i_d):
                    i_inv_k = sap_info.dofs_hessian_inv_start[k_d]
                    x = (
                        x
                        - sap_state.rigid_hessian[i_inv_k + i_d, i_b] * sap_state.rigid_hessian_inv[i_inv_j + k_d, i_b]
                    )
                sap_state.rigid_hessian_inv[i_inv_j + i_d, i_b] = x
            for i_d in range(i_d_start, i_d_end):
                i_inv_i = sap_info.dofs_hessian_inv_start[i_d]
                sap_state.rigid_hessian_inv[i_inv_j + i_d, i_b] = (
                    sap_state.rigid_hessian_inv[i_inv_j + i_d, i_b] / sap_state.rigid_hessian[i_inv_i + i_d, i_b]
                )
            for i_d_ in range(i_d_end - i_d_start):
                i_d = i_d_end - i_d_ - 1
                i_inv_i = sap_info.dofs_hessian_inv_start[i_d]
                x = sap_state.rigid_hessian_inv[i_inv_j + i_d, i_b]
                for k_d in range(i_d + 1, i_d_end):
                    x = (
                        x
                        - sap_state.rigid_hessian[i_inv_i + k_d, i_b] * sap_state.rigid_hessian_inv[i_inv_j + k_d, i_b]
                    )
                sap_state.rigid_hessian_inv[i_inv_j + i_d, i_b] = x


@qd.func
def func_compute_rigid_dof(
    i_d: int,
    i_b: int,
    alpha: float,
    dofs_state: DofsState,
    sap_state: SAPState,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    sap_config: qd.template(),
    joint_equality_handler: qd.template(),
    op: qd.template(),
):
    """
    Run an operation of the solve on a rigid dof, and return its share of the sums of the operation.

    The dof is i_d of the environment i_b, and the sums those of func_compute_vertices_dofs (see VERTEX_DOF_SUM). The
    inverse of the Hessian of each mass block, the mass matrix plus the Hessians of its constraints, preconditions the
    dofs (see func_invert_rigid_hessian). The Hessian applies the mass matrix itself, as M p = M z + beta M p_prev: the
    product reads z, which no dof writes there, so that each dof updates its own share of M p without the search
    direction of the others.
    """
    # The sums of a unit of vertices or dofs (see N_VERTEX_DOF_SUMS)
    N_SUMS = qd.static(8)
    sums = qd.Vector.zero(gs.qd_float, N_SUMS)
    if qd.static(op == VERTEX_DOF_OP.GRADIENT):
        Jt_gamma = func_gather_rigid_dof(
            i_d, i_b, dofs_state, sap_state, sap_info, sap_config, joint_equality_handler, op=op
        )
        grad = sap_state.rigid_dofs.grad[i_d, i_b] - Jt_gamma
        sap_state.rigid_dofs.grad[i_d, i_b] = grad
        sap_state.rigid_dofs.impulse[i_d, i_b] = Jt_gamma
    if qd.static(op == VERTEX_DOF_OP.PCG_INIT or op == VERTEX_DOF_OP.PCG_UPDATE):
        # z = H^-1 r takes the row of the dof in the inverse of its mass block, which multiplies vectors that no dof
        # writes in this loop: the gradient, the opposite of r, then A p, along which the update steps r and z alike.
        hessian_inv_vec = gs.qd_float(0.0)
        for j_d in range(rigid_info.dofs_mass_block_start[i_d], rigid_info.dofs_mass_block_end[i_d]):
            vec = sap_state.rigid_dofs.Ap[j_d, i_b]
            if qd.static(op == VERTEX_DOF_OP.PCG_INIT):
                vec = sap_state.rigid_dofs.grad[j_d, i_b]
            i_inv_j = sap_info.dofs_hessian_inv_start[j_d]
            hessian_inv_vec = hessian_inv_vec + sap_state.rigid_hessian_inv[i_inv_j + i_d, i_b] * vec
        if qd.static(op == VERTEX_DOF_OP.PCG_INIT):
            sap_state.rigid_dofs.r[i_d, i_b] = -sap_state.rigid_dofs.grad[i_d, i_b]
            sap_state.rigid_dofs.z[i_d, i_b] = -hessian_inv_vec
            sap_state.rigid_dofs.x[i_d, i_b] = 0.0
            sap_state.rigid_dofs.p[i_d, i_b] = 0.0
            sap_state.rigid_dofs.Mp[i_d, i_b] = 0.0
        else:
            sap_state.rigid_dofs.r[i_d, i_b] = (
                sap_state.rigid_dofs.r[i_d, i_b] - alpha * sap_state.rigid_dofs.Ap[i_d, i_b]
            )
            sap_state.rigid_dofs.z[i_d, i_b] = sap_state.rigid_dofs.z[i_d, i_b] - alpha * hessian_inv_vec
            sap_state.rigid_dofs.x[i_d, i_b] = (
                sap_state.rigid_dofs.x[i_d, i_b] + alpha * sap_state.rigid_dofs.p[i_d, i_b]
            )
        sums[VERTEX_DOF_SUM.RTZ] = sap_state.rigid_dofs.r[i_d, i_b] * sap_state.rigid_dofs.z[i_d, i_b]
    if qd.static(op == VERTEX_DOF_OP.PCG_SEARCH_DIRECTION):
        beta = sap_state.envs.beta_rigid[i_b]
        Mz = gs.qd_float(0.0)
        for j_d in range(rigid_info.dofs_mass_block_start[i_d], rigid_info.dofs_mass_block_end[i_d]):
            Mz = Mz + rigid_info.mass_mat[i_d, j_d, i_b] * sap_state.rigid_dofs.z[j_d, i_b]
        sap_state.rigid_dofs.p[i_d, i_b] = sap_state.rigid_dofs.z[i_d, i_b] + beta * sap_state.rigid_dofs.p[i_d, i_b]
        sap_state.rigid_dofs.Mp[i_d, i_b] = Mz + beta * sap_state.rigid_dofs.Mp[i_d, i_b]
    if qd.static(op == VERTEX_DOF_OP.PCG_PTAP):
        Ap = sap_state.rigid_dofs.Mp[i_d, i_b] + func_gather_rigid_dof(
            i_d, i_b, dofs_state, sap_state, sap_info, sap_config, joint_equality_handler, op=op
        )
        sap_state.rigid_dofs.Ap[i_d, i_b] = Ap
        sums[VERTEX_DOF_SUM.PTAP] = sap_state.rigid_dofs.p[i_d, i_b] * Ap
    if qd.static(op == VERTEX_DOF_OP.LINESEARCH_INIT):
        sums[VERTEX_DOF_SUM.SLOPE] = sap_state.rigid_dofs.x[i_d, i_b] * sap_state.rigid_dofs.grad[i_d, i_b]
        sap_state.rigid_dofs.v_prev[i_d, i_b] = sap_state.rigid_dofs.v[i_d, i_b]
    if qd.static(op == VERTEX_DOF_OP.ENERGY):
        sums[VERTEX_DOF_SUM.ENERGY] = (
            0.5 * sap_state.rigid_dofs.v_delta[i_d, i_b] * sap_state.rigid_dofs.Mv_delta[i_d, i_b]
        )
        sums[VERTEX_DOF_SUM.ENERGY_SCALE] = sums[VERTEX_DOF_SUM.ENERGY]
    if qd.static(op == VERTEX_DOF_OP.LINESEARCH_D2_ELLA_D_ALPHA2):
        sums[VERTEX_DOF_SUM.D2_ELLA_D_ALPHA2] = sap_state.rigid_dofs.x[i_d, i_b] * sap_state.rigid_dofs.Mx[i_d, i_b]
    if qd.static(op == VERTEX_DOF_OP.LINESEARCH_VELOCITY):
        v = sap_state.rigid_dofs.v_prev[i_d, i_b] + sap_state.envs.step_size[i_b] * sap_state.rigid_dofs.x[i_d, i_b]
        sap_state.rigid_dofs.v[i_d, i_b] = v
        sums[VERTEX_DOF_SUM.D_ELL_D_ALPHA] = sap_state.rigid_dofs.Mx[i_d, i_b] * (v - dofs_state.vel[i_d, i_b])
    return sums


@qd.func
def func_init_pcg_solve(
    fem_state: FEMState,
    dofs_state: DofsState,
    links_state: LinksState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    fem_config: qd.template(),
    rigid_config: qd.template(),
    sap_config: qd.template(),
    constraint_handlers: qd.template(),
    joint_equality_handler: qd.template(),
):
    """
    Start the conjugate gradient of the active environments from the sums of their residuals.

    The lanes of a unit (see UNIT_SIZE) take an environment. The Newton step only needs to be accurate relative to the
    gradient it reduces. An absolute bound on the residual stops the solve before it moves the light vertices, whose
    residual impulses are small while their velocity errors are large, and the Newton iterations stall above their
    convergence threshold. The FEM vertices and the rigid dofs reduce their own residual each, since the exact
    preconditioner of the rigid dofs solves their share of r^T z within an iteration, which would stop a solve on the
    sum early. Without constraint coupling them, they are two independent systems, which run a conjugate gradient each:
    the step size of a joint solve tracks the larger share alone, so that the residual of a share orders of magnitude
    smaller swings by orders of magnitude around its own threshold, running the solve to its iteration cap.
    """
    N_LANES = qd.static(32 if sap_config.enable_cooperative_kernels else 1)
    for i_b in range(sap_state.envs.is_active.shape[0]):
        if i_b == 0:
            sap_state.loops.n_pcg_left[()] = sap_info.n_pcg_iterations[None]
        sap_state.envs.is_pcg_active[i_b] = sap_state.envs.is_active[i_b]
        # The first search direction is the preconditioned residual, which the first iteration sets from p = 0
        sap_state.envs.beta[i_b] = 0.0
        sap_state.envs.beta_rigid[i_b] = 0.0
        is_coupled = False
        for handler in qd.static(constraint_handlers):
            if qd.static(handler.n_fem_corners > 0 and handler.n_rigid_sides > 0):
                is_coupled = is_coupled or handler.func_count_constraints_per_env(i_b) > 0
        sap_state.envs.is_pcg_coupled[i_b] = is_coupled
    func_compute_vertices_dofs(
        sap_state.envs.is_pcg_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=VERTEX_DOF_OP.PCG_INIT,
    )
    for i_b, i_lane in qd.ndrange(sap_state.envs.is_active.shape[0], N_LANES):
        is_active = sap_state.envs.is_pcg_active[i_b]
        rTz_fem, rTz_rigid = func_pcg_residuals_per_env(i_b, i_lane, is_active, sap_state, sap_info, sap_config)
        if is_active and i_lane == 0:
            sap_state.envs.rTz[i_b] = rTz_fem
            sap_state.envs.rTz_rigid[i_b] = rTz_rigid
            sap_state.envs.rTz_fem_threshold[i_b] = sap_info.pcg_threshold[None] * rTz_fem
            sap_state.envs.rTz_rigid_threshold[i_b] = sap_info.pcg_threshold[None] * rTz_rigid
            is_fem_active = rTz_fem > 0.0
            is_rigid_active = rTz_rigid > 0.0
            if sap_state.envs.is_pcg_coupled[i_b]:
                is_fem_active = rTz_fem + rTz_rigid > 0.0
                is_rigid_active = is_fem_active
            sap_state.envs.is_pcg_fem_active[i_b] = is_fem_active
            sap_state.envs.is_pcg_rigid_active[i_b] = is_rigid_active
            sap_state.envs.is_pcg_active[i_b] = is_fem_active or is_rigid_active


@qd.func
def func_pcg_residuals_per_env(
    i_b: int, i_lane: int, is_active: bool, sap_state: SAPState, sap_info: SAPInfo, sap_config: qd.template()
):
    """
    Return the products r^T z of the FEM vertices and of the rigid dofs of an environment.

    The product of the vertices holds the share of the rigid motions of the FEM entities, whose solutions the first lane
    stores for an active environment. Every lane of a unit calls it for the environment i_b, adding up the residuals as
    in func_units_total_per_env. The residual of each FEM entity restricted to its rigid motions is solved by the
    inverse of its coarse Hessian (see SAPFEMCoarse).
    """
    N_LANES = qd.static(32 if sap_config.enable_cooperative_kernels else 1)
    rTz_fem = func_units_total_per_env(
        i_b,
        0,
        sap_info.n_vertex_units[None],
        qd.static(VERTEX_DOF_SUM.RTZ),
        i_lane,
        sap_state,
        n_lanes=N_LANES,
        n_sums=1,
    )[0]
    if qd.static(sap_config.has_fem):
        for i_e in range(sap_state.fem_coarse.mass.shape[0]):
            rhs = func_units_total_per_env(
                i_b,
                sap_info.entities_unit_start[i_e],
                sap_info.entities_unit_start[i_e + 1],
                qd.static(VERTEX_DOF_SUM.COARSE_RHS),
                i_lane,
                sap_state,
                n_lanes=N_LANES,
                n_sums=6,
            )
            if is_active:
                sol = sap_state.fem_coarse.A_inv[i_e, i_b] @ rhs
                if i_lane == 0:
                    sap_state.fem_coarse.sol[i_e, i_b] = sol
                rTz_fem = rTz_fem + rhs.dot(sol)
    rTz_rigid = func_units_total_per_env(
        i_b,
        sap_info.n_vertex_units[None],
        sap_state.vertices_dofs_partials.shape[0],
        qd.static(VERTEX_DOF_SUM.RTZ),
        i_lane,
        sap_state,
        n_lanes=N_LANES,
        n_sums=1,
    )[0]
    return rTz_fem, rTz_rigid


@qd.func
def func_one_pcg_iter(
    n_pcg_left: qd.Tensor,
    fem_state: FEMState,
    dofs_state: DofsState,
    links_state: LinksState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    fem_config: qd.template(),
    rigid_config: qd.template(),
    sap_config: qd.template(),
    constraint_handlers: qd.template(),
    joint_equality_handler: qd.template(),
):
    """
    Run one iteration of the preconditioned conjugate gradient solve of the Newton step.

    The search direction p of the iteration is updated in the loop computing the inertial part of A p, the vertices and
    the dofs gather the elastic and the constraint parts, then p^T A p, and the step size is computed in the loop
    stepping the solution, so that the iteration takes the fewest loops. The environments whose residual is small enough
    stop, the others taking beta.

    See https://en.wikipedia.org/wiki/Conjugate_gradient_method#The_preconditioned_conjugate_gradient_method
    """
    N_LANES = qd.static(32 if sap_config.enable_cooperative_kernels else 1)
    func_compute_vertices_dofs(
        sap_state.envs.is_pcg_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=VERTEX_DOF_OP.PCG_SEARCH_DIRECTION,
    )
    func_compute_constraints(
        sap_state.envs.is_pcg_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        rigid_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=CONSTRAINT_OP.MATRIX_VECTOR_PRODUCT,
    )
    func_gather_constraints(
        sap_state.envs.is_pcg_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        rigid_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=VERTEX_DOF_OP.PCG_PTAP,
    )
    func_compute_vertices_dofs(
        sap_state.envs.is_pcg_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=VERTEX_DOF_OP.PCG_PTAP,
    )
    func_compute_vertices_dofs(
        sap_state.envs.is_pcg_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=VERTEX_DOF_OP.PCG_UPDATE,
    )
    for i_b, i_lane in qd.ndrange(sap_state.envs.is_active.shape[0], N_LANES):
        is_active = sap_state.envs.is_pcg_active[i_b]
        rTz_fem, rTz_rigid = func_pcg_residuals_per_env(i_b, i_lane, is_active, sap_state, sap_info, sap_config)
        if is_active and i_lane == 0:
            rTz_fem_prev = sap_state.envs.rTz[i_b]
            rTz_rigid_prev = sap_state.envs.rTz_rigid[i_b]
            is_fem_active = sap_state.envs.is_pcg_fem_active[i_b] and rTz_fem > sap_state.envs.rTz_fem_threshold[i_b]
            is_rigid_active = (
                sap_state.envs.is_pcg_rigid_active[i_b] and rTz_rigid > sap_state.envs.rTz_rigid_threshold[i_b]
            )
            beta_fem = gs.qd_float(0.0)
            beta_rigid = gs.qd_float(0.0)
            if sap_state.envs.is_pcg_coupled[i_b]:
                is_fem_active = (
                    rTz_fem > sap_state.envs.rTz_fem_threshold[i_b]
                    or rTz_rigid > sap_state.envs.rTz_rigid_threshold[i_b]
                )
                is_rigid_active = is_fem_active
                beta_fem = (rTz_fem + rTz_rigid) / (rTz_fem_prev + rTz_rigid_prev)
                beta_rigid = beta_fem
            else:
                # A part still iterating had r^T z above its threshold, which is non-negative
                if is_fem_active:
                    beta_fem = rTz_fem / rTz_fem_prev
                if is_rigid_active:
                    beta_rigid = rTz_rigid / rTz_rigid_prev
            is_active = is_fem_active or is_rigid_active
            sap_state.envs.is_pcg_fem_active[i_b] = is_fem_active
            sap_state.envs.is_pcg_rigid_active[i_b] = is_rigid_active
            sap_state.envs.is_pcg_active[i_b] = is_active
            if is_active:
                n_pcg_left[()] = sap_state.loops.n_pcg_left_next[()]
                sap_state.envs.beta[i_b] = beta_fem
                sap_state.envs.beta_rigid[i_b] = beta_rigid
                sap_state.envs.rTz[i_b] = rTz_fem
                sap_state.envs.rTz_rigid[i_b] = rTz_rigid


@qd.func
def func_init_exact_linesearch(
    fem_state: FEMState,
    dofs_state: DofsState,
    links_state: LinksState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    fem_config: qd.template(),
    rigid_config: qd.template(),
    sap_config: qd.template(),
    constraint_handlers: qd.template(),
    joint_equality_handler: qd.template(),
):
    """
    Start the exact line search of the active environments along the Newton step, from the largest step size.

    The slope, the cost and the second derivative of the free motion part of the cost along the step are computed at
    its start, for the first pass of the line search (see func_one_exact_linesearch_iter).
    """
    # The items of a unit (see UNIT_SIZE)
    UNIT_DIM = qd.static(32)
    N_LANES = qd.static(32 if sap_config.enable_cooperative_kernels else 1)
    for i_b in range(sap_state.envs.is_active.shape[0]):
        if i_b == 0:
            sap_state.loops.n_linesearch_left[()] = sap_info.n_linesearch_iterations[None] + 1
        sap_state.envs.is_linesearch_active[i_b] = sap_state.envs.is_active[i_b]
        if sap_state.envs.is_linesearch_active[i_b]:
            sap_state.envs.step_size[i_b] = sap_info.linesearch_max_step_size[None]
    func_compute_vertices_dofs(
        sap_state.envs.is_linesearch_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=VERTEX_DOF_OP.LINESEARCH_INIT,
    )
    # The shares of the cost of the solve at the start of the line search
    if qd.static(sap_config.has_rigid):
        for i_d, i_b in qd.ndrange(
            sap_state.rigid_dofs.v.shape[0],
            sap_state.envs.is_active.shape[0],
            axes=qd.static(eoa(sap_state.rigid_dofs.v)),
        ):
            if sap_state.envs.is_linesearch_active[i_b]:
                sap_state.rigid_dofs.v_delta[i_d, i_b] = sap_state.rigid_dofs.v[i_d, i_b] - dofs_state.vel[i_d, i_b]
        func_compute_rigid_matrix_vector_product(
            sap_state.rigid_dofs.v_delta,
            sap_state.rigid_dofs.Mv_delta,
            sap_state.envs.is_linesearch_active,
            rigid_info,
        )
    func_compute_vertices_dofs(
        sap_state.envs.is_linesearch_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=VERTEX_DOF_OP.ENERGY,
    )
    if qd.static(sap_config.has_fem):
        # The elastic energy of the FEM elements of each environment, summed by units in a fixed order
        for i_b, i_u, i_lane in qd.ndrange(
            sap_state.elements_partials.shape[1], sap_state.elements_partials.shape[0], N_LANES
        ):
            n_elements = fem_info.elements.V.shape[0]
            energy = gs.qd_float(0.0)
            if sap_state.envs.is_linesearch_active[i_b]:
                for i_chunk_ in range(UNIT_DIM // N_LANES):
                    i_el = i_u * UNIT_DIM + i_chunk_ * N_LANES + i_lane
                    if i_el < n_elements:
                        S = func_element_mapping_matrix(i_el, fem_info)
                        el2v_idx = fem_info.elements.el2v_idx[i_el]
                        x = qd.Matrix.cols(
                            [sap_state.fem_vertices.v_delta[el2v_idx[i_v_], i_b] for i_v_ in qd.static(range(4))]
                        )
                        dF, HdF = func_elastic_product(i_el, i_b, S, x, fem_state, fem_info, fem_config)
                        V_dt_sq = fem_info.elements.V[i_el] * fem_info.dt_sq[None]
                        energy = energy + 0.5 * (dF * HdF).sum() * fem_info.damping_beta_factor[None] * V_dt_sq
            if qd.static(N_LANES > 1):
                energy = su.qd_block_sum(energy)
            if i_lane == 0 and sap_state.envs.is_linesearch_active[i_b]:
                sap_state.elements_partials[i_u, i_b] = energy
    func_compute_constraints(
        sap_state.envs.is_linesearch_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        rigid_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=CONSTRAINT_OP.ENERGY,
    )
    # The product of the Hessian of the free motion with the Newton step
    if qd.static(sap_config.has_fem):
        func_compute_fem_matrix_vector_product(
            sap_state.fem_vertices.x,
            sap_state.fem_vertices.Ax,
            sap_state.envs.is_linesearch_active,
            fem_state,
            sap_state,
            fem_info,
            sap_info,
            fem_config,
        )
    if qd.static(sap_config.has_rigid):
        func_compute_rigid_matrix_vector_product(
            sap_state.rigid_dofs.x, sap_state.rigid_dofs.Mx, sap_state.envs.is_linesearch_active, rigid_info
        )
    func_compute_constraints(
        sap_state.envs.is_linesearch_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        rigid_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=CONSTRAINT_OP.SEARCH_DIRECTION,
    )
    func_gather_constraints(
        sap_state.envs.is_linesearch_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        rigid_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=VERTEX_DOF_OP.LINESEARCH_D2_ELLA_D_ALPHA2,
    )
    func_compute_vertices_dofs(
        sap_state.envs.is_linesearch_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=VERTEX_DOF_OP.LINESEARCH_D2_ELLA_D_ALPHA2,
    )


@qd.func
def func_one_exact_linesearch_iter(
    n_linesearch_left: qd.Tensor,
    fem_state: FEMState,
    dofs_state: DofsState,
    links_state: LinksState,
    sap_state: SAPState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    sap_info: SAPInfo,
    fem_config: qd.template(),
    rigid_config: qd.template(),
    sap_config: qd.template(),
    constraint_handlers: qd.template(),
    joint_equality_handler: qd.template(),
):
    """
    Run one pass of the exact line search using rtsafe, a Newton-Raphson iteration safeguarded by bisection.

    Each pass steps the velocities by the current step size and evaluates the derivative of the cost along the Newton
    step f and its own derivative d_f_d_alpha there. The first pass evaluates the largest step size. An environment
    whose slope along the Newton step is round-off takes the full step, or the largest step size where its cost still
    decreases, and stops its solve when its last Newton iteration decreased its cost by no more than its round-off too.
    One whose cost still decreases at the largest step size takes it, and the others start the bracket
    [alpha_lo, alpha_hi] holding the root of f. The next passes shrink the bracket to the step size on the side where f
    has the sign it has at that end, and the next step size takes a Newton step on f, or bisects the bracket when the
    Newton step leaves it or reduces f too slowly.
    """
    func_compute_vertices_dofs(
        sap_state.envs.is_linesearch_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=VERTEX_DOF_OP.LINESEARCH_VELOCITY,
    )
    func_compute_constraints(
        sap_state.envs.is_linesearch_active,
        fem_state,
        dofs_state,
        links_state,
        sap_state,
        fem_info,
        vertex_constraints,
        links_info,
        rigid_info,
        sap_info,
        fem_config,
        rigid_config,
        sap_config,
        constraint_handlers,
        joint_equality_handler,
        op=CONSTRAINT_OP.LINE_DERIVATIVES,
    )
    for i_b in range(sap_state.envs.is_active.shape[0]):
        if not sap_state.envs.is_linesearch_active[i_b]:
            continue
        # The first pass evaluates the largest step size, which the kernel counts as an extra iteration
        is_first_pass = sap_state.loops.n_linesearch_left_next[()] == sap_info.n_linesearch_iterations[None]
        cost_tol = gs.qd_float(0.0)
        is_stagnating = False
        if is_first_pass:
            totals = func_units_total_per_env(
                i_b,
                0,
                sap_state.vertices_dofs_partials.shape[0],
                qd.static(VERTEX_DOF_SUM.SLOPE),
                0,
                sap_state,
                n_lanes=1,
                n_sums=3,
            )
            sap_state.envs.slope[i_b] = totals[VERTEX_DOF_SUM.SLOPE]
            # The cost and the magnitude of its terms, whose round-off its changes are compared to, the cost of the
            # FEM vertices being known up to a constant (see kernel_init_sap_solve).
            energy_elastic = gs.qd_float(0.0)
            if qd.static(sap_config.has_fem):
                for i_u in range(sap_info.n_element_units[None]):
                    energy_elastic = energy_elastic + sap_state.elements_partials[i_u, i_b]
            energy_constraints = func_constraints_total_per_env(i_b, qd.static(CONSTRAINT_SUM.ENERGY), sap_state)
            energy = totals[VERTEX_DOF_SUM.ENERGY] + energy_elastic + energy_constraints
            energy_scale = (
                func_units_total_per_env(
                    i_b,
                    0,
                    sap_state.vertices_dofs_partials.shape[0],
                    qd.static(VERTEX_DOF_SUM.ENERGY_SCALE),
                    0,
                    sap_state,
                    n_lanes=1,
                    n_sums=1,
                )[0]
                + energy_elastic
                + energy_constraints
            )
            sap_state.envs.energy_scale[i_b] = energy_scale
            # The solve stops once the last Newton iteration decreased its cost by no more than its round-off and the
            # slope of this one is round-off too (see below): a tolerance on its gradient below what the precision of
            # the simulation resolves would otherwise run it to the cap. The slope keeps an inexact Newton step that
            # left a light body aside from stopping the step that resolves it.
            energy_decrease = sap_state.envs.energy_newton_prev[i_b] - energy
            sap_state.envs.energy_newton_prev[i_b] = energy
            cost_tol = sap_info.LINESEARCH_COST_ATOL[None] + sap_info.LINESEARCH_COST_RTOL[None] * energy_scale
            is_stagnating = energy_decrease < cost_tol
            sap_state.envs.d2_ellA_d_alpha2[i_b] = totals[VERTEX_DOF_SUM.D2_ELLA_D_ALPHA2]
        d_ell_d_alpha = func_units_total_per_env(
            i_b,
            0,
            sap_state.vertices_dofs_partials.shape[0],
            qd.static(VERTEX_DOF_SUM.D_ELL_D_ALPHA),
            0,
            sap_state,
            n_lanes=1,
            n_sums=1,
        )[0]
        sap_state.envs.d_ell_d_alpha[i_b] = d_ell_d_alpha + func_constraints_total_per_env(
            i_b, qd.static(CONSTRAINT_SUM.D_ELL_D_ALPHA), sap_state
        )
        sap_state.envs.d2_ell_d_alpha2[i_b] = sap_state.envs.d2_ellA_d_alpha2[i_b] + func_constraints_total_per_env(
            i_b, qd.static(CONSTRAINT_SUM.D2_ELL_D_ALPHA2), sap_state
        )
        if is_first_pass:
            sap_state.envs.is_linesearch_active[i_b] = sap_state.envs.d_ell_d_alpha[i_b] > 0.0
            is_slope_roundoff = -sap_state.envs.slope[i_b] < cost_tol
            # When the slope is round-off, the full step is taken and the line search ends
            if sap_state.envs.is_linesearch_active[i_b] and is_slope_roundoff:
                sap_state.envs.is_linesearch_active[i_b] = False
                sap_state.envs.step_size[i_b] = 1.0
                if qd.static(sap_config.has_fem):
                    for i_v in range(sap_state.fem_vertices.v.shape[0]):
                        sap_state.fem_vertices.v[i_v, i_b] = (
                            sap_state.fem_vertices.v_prev[i_v, i_b] + sap_state.fem_vertices.x[i_v, i_b]
                        )
                if qd.static(sap_config.has_rigid):
                    for i_d in range(sap_state.rigid_dofs.v.shape[0]):
                        sap_state.rigid_dofs.v[i_d, i_b] = (
                            sap_state.rigid_dofs.v_prev[i_d, i_b] + sap_state.rigid_dofs.x[i_d, i_b]
                        )
            if is_slope_roundoff and is_stagnating:
                # A large contact cost can hide progress in the FEM residual. If the accepted step
                # changed a velocity, let the next Newton iteration check the gradient at that velocity.
                changed = False
                if qd.static(sap_config.has_fem):
                    for i_v in range(sap_state.fem_vertices.v.shape[0]):
                        v = sap_state.fem_vertices.v[i_v, i_b]
                        if (v != sap_state.fem_vertices.v_prev[i_v, i_b]).any():
                            changed = True
                            break
                    if qd.static(sap_config.has_rigid):
                        if not changed:
                            for i_d in range(sap_state.rigid_dofs.v.shape[0]):
                                if sap_state.rigid_dofs.v[i_d, i_b] != sap_state.rigid_dofs.v_prev[i_d, i_b]:
                                    changed = True
                                    break
                if not changed:
                    sap_state.envs.is_active[i_b] = False
            if sap_state.envs.is_linesearch_active[i_b]:
                max_step_size = sap_info.linesearch_max_step_size[None]
                sap_state.envs.d_ell_d_alpha_scale[i_b] = -sap_state.envs.slope[i_b]
                sap_state.envs.step_size[i_b] = qd.min(
                    -sap_state.envs.slope[i_b] / sap_state.envs.d2_ell_d_alpha2[i_b], max_step_size
                )
                sap_state.envs.alpha_lo[i_b] = 0.0
                sap_state.envs.alpha_hi[i_b] = max_step_size
                sap_state.envs.f_lo[i_b] = -1.0
                sap_state.envs.f_hi[i_b] = sap_state.envs.d_ell_d_alpha[i_b] / sap_state.envs.d_ell_d_alpha_scale[i_b]
                sap_state.envs.alpha_tol[i_b] = sap_info.linesearch_ftol[None] * sap_state.envs.step_size[i_b]
                sap_state.envs.minus_dalpha[i_b] = sap_state.envs.alpha_lo[i_b] - sap_state.envs.alpha_hi[i_b]
                sap_state.envs.minus_dalpha_prev[i_b] = sap_state.envs.minus_dalpha[i_b]
                if qd.abs(sap_state.envs.f_lo[i_b]) < sap_info.linesearch_ftol[None]:
                    sap_state.envs.is_linesearch_active[i_b] = False
                    sap_state.envs.step_size[i_b] = sap_state.envs.alpha_lo[i_b]
                if qd.abs(sap_state.envs.f_hi[i_b]) < sap_info.linesearch_ftol[None]:
                    sap_state.envs.is_linesearch_active[i_b] = False
                    sap_state.envs.step_size[i_b] = sap_state.envs.alpha_hi[i_b]
        else:
            sap_state.envs.f[i_b] = sap_state.envs.d_ell_d_alpha[i_b] / sap_state.envs.d_ell_d_alpha_scale[i_b]
            sap_state.envs.d_f_d_alpha[i_b] = (
                sap_state.envs.d2_ell_d_alpha2[i_b] / sap_state.envs.d_ell_d_alpha_scale[i_b]
            )
            if qd.math.sign(sap_state.envs.f[i_b]) != qd.math.sign(sap_state.envs.f_hi[i_b]):
                sap_state.envs.alpha_lo[i_b] = sap_state.envs.step_size[i_b]
                sap_state.envs.f_lo[i_b] = sap_state.envs.f[i_b]
            else:
                sap_state.envs.alpha_hi[i_b] = sap_state.envs.step_size[i_b]
                sap_state.envs.f_hi[i_b] = sap_state.envs.f[i_b]
            if qd.abs(sap_state.envs.f[i_b]) < sap_info.linesearch_ftol[None]:
                sap_state.envs.is_linesearch_active[i_b] = False
                continue

            is_newton_slow = 2.0 * qd.abs(sap_state.envs.f[i_b]) > qd.abs(
                sap_state.envs.minus_dalpha_prev[i_b] * sap_state.envs.d_f_d_alpha[i_b]
            )
            sap_state.envs.minus_dalpha_prev[i_b] = sap_state.envs.minus_dalpha[i_b]
            is_bisected = is_newton_slow
            if not is_newton_slow:
                # Newton
                sap_state.envs.minus_dalpha[i_b] = sap_state.envs.f[i_b] / sap_state.envs.d_f_d_alpha[i_b]
                sap_state.envs.step_size[i_b] = sap_state.envs.step_size[i_b] - sap_state.envs.minus_dalpha[i_b]
                is_bisected = (
                    sap_state.envs.step_size[i_b] <= sap_state.envs.alpha_lo[i_b]
                    or sap_state.envs.step_size[i_b] >= sap_state.envs.alpha_hi[i_b]
                )
            if is_bisected:
                sap_state.envs.minus_dalpha[i_b] = 0.5 * (sap_state.envs.alpha_lo[i_b] - sap_state.envs.alpha_hi[i_b])
                sap_state.envs.step_size[i_b] = sap_state.envs.alpha_lo[i_b] - sap_state.envs.minus_dalpha[i_b]
            if qd.abs(sap_state.envs.minus_dalpha[i_b]) < sap_state.envs.alpha_tol[i_b]:
                sap_state.envs.is_linesearch_active[i_b] = False
        if sap_state.envs.is_linesearch_active[i_b]:
            n_linesearch_left[()] = sap_state.loops.n_linesearch_left_next[()]


# ------------------------------------------------------------------------------------
# ------------------------------------ Handlers --------------------------------------
# ------------------------------------------------------------------------------------
# Every constraint of the solve, a contact pair or an equality constraint, runs the operations of the solve through the
# 'func_compute_solve_op' of its handler (see func_compute_constraints), the FEM vertices and the rigid links it acts on
# gathering its impulse in their fixed order (see func_gather_fem_vertex and func_compute_link_wrench).


class DelassusRegularizationMixin:
    """The regularization of the constraints of a handler from their Delassus operator.

    The handler computes the Delassus operator of a constraint with `func_compute_delassus`, the kinematic chains of its
    rigid sides in the storage the configuration picks (see CHAIN_STORAGE), and sets the regularization of the
    constraint from it with `func_regularize`.
    """

    @qd.func
    def func_compute_regularization(
        self,
        fem_state: FEMState,
        dofs_state: DofsState,
        links_state: LinksState,
        sap_state: SAPState,
        fem_info: FEMInfo,
        vertex_constraints: FEMVertexConstraints,
        links_info: LinksInfo,
        rigid_info: RigidInfo,
        sap_info: SAPInfo,
        sap_config: qd.template(),
    ):
        """Compute the regularization of every constraint of the handler from its Delassus operator."""
        # A handler without rigid side reads no chain, and keeps a chain of a single slot in registers
        MAX_CHAIN_DOFS = qd.static(sap_config.max_chain_dofs if self.n_rigid_sides > 0 else 1)
        # The chains of a contact of a rigid handler in shared memory take a group of lanes, one block per contact (see
        # func_link_point_delassus)
        N_LANES = qd.static(32 if sap_config.chain_storage == CHAIN_STORAGE.SHARED and self.n_rigid_sides > 0 else 1)
        N_ROWS = qd.static(self.n_delassus_rows)
        if qd.static(N_LANES > 1):
            qd.loop_config(block_dim=N_LANES)
        for i_con, i_lane in qd.ndrange(self.func_count_constraints_batch(), N_LANES):
            W = qd.Matrix.zero(gs.qd_float, N_ROWS, N_ROWS)
            if qd.static(N_LANES > 1):
                sh_chains_dof_idx = qd.simt.block.SharedArray((2 * MAX_CHAIN_DOFS,), gs.qd_int)
                sh_chains_LinvTJT = qd.simt.block.SharedArray((6 * MAX_CHAIN_DOFS,), gs.qd_float)
                W = self.func_compute_delassus(
                    i_con,
                    i_lane,
                    i_d_start=0,
                    chains_dof_idx=sh_chains_dof_idx,
                    chains_LinvTJT=sh_chains_LinvTJT,
                    fem_state=fem_state,
                    dofs_state=dofs_state,
                    links_state=links_state,
                    fem_info=fem_info,
                    vertex_constraints=vertex_constraints,
                    links_info=links_info,
                    rigid_info=rigid_info,
                    sap_config=sap_config,
                    max_chain_dofs=MAX_CHAIN_DOFS,
                )
            elif qd.static(sap_config.chain_storage == CHAIN_STORAGE.SCRATCH):
                n_chain_dofs_max = sap_info.n_chain_dofs_max[None]
                # FIXME: quadrants#1097 - the thread index is a raw expression until bound to a local, which costs
                # nothing but this extra line.
                i_thread = qd.global_thread_idx()
                i_d_start = i_thread * 2 * n_chain_dofs_max
                W = self.func_compute_delassus(
                    i_con,
                    i_lane,
                    i_d_start,
                    sap_state.chains_dof_idx,
                    sap_state.chains_LinvTJT,
                    fem_state,
                    dofs_state,
                    links_state,
                    fem_info,
                    vertex_constraints,
                    links_info,
                    rigid_info,
                    sap_config,
                    n_chain_dofs_max,
                )
            else:
                chains_dof_idx = qd.Vector([0] * (2 * MAX_CHAIN_DOFS), dt=gs.qd_int)
                chains_LinvTJT = qd.Vector.zero(gs.qd_float, 6 * MAX_CHAIN_DOFS)
                W = self.func_compute_delassus(
                    i_con,
                    i_lane,
                    i_d_start=0,
                    chains_dof_idx=chains_dof_idx,
                    chains_LinvTJT=chains_LinvTJT,
                    fem_state=fem_state,
                    dofs_state=dofs_state,
                    links_state=links_state,
                    fem_info=fem_info,
                    vertex_constraints=vertex_constraints,
                    links_info=links_info,
                    rigid_info=rigid_info,
                    sap_config=sap_config,
                    max_chain_dofs=MAX_CHAIN_DOFS,
                )
            # The lanes of a block hold the same operator, which the first applies
            if i_lane == 0:
                self.func_regularize(
                    i_con, W, fem_state, dofs_state, links_state, sap_state, fem_info, links_info, sap_info, sap_config
                )


@qd.data_oriented
class JointEqualityHandler(RBC):
    """
    The joint equality constraints of the rigid solver in the SAP coupler.

    The joint equalities of every environment take the same slots, those of environment i_b starting at i_b times their
    number, so that their order is the same on every run.
    """

    # The FEM vertices and the rigid links each constraint acts on, through the corners of its tets and its sides (see
    # func_fem_corner_vertex and func_rigid_side_link of the handlers).
    n_fem_corners = 0
    n_rigid_sides = 0

    def __init__(self, simulator: "Simulator") -> None:
        rigid_solver = simulator.rigid_solver
        # The joint equalities are the same in every environment
        joint_equalities_idx = [
            i_eq for i_eq, equality in enumerate(rigid_solver.equalities) if equality.type == gs.EQUALITY_TYPE.JOINT
        ]
        n_env_constraints = len(joint_equalities_idx)
        self.max_constraints_batch = n_env_constraints * rigid_solver.n_envs_
        self.key_bits = max(1, (max(self.max_constraints_batch, 1) - 1).bit_length())
        self.joint_equalities = SAPJointEqualities(
            sizes=dict(
                joint_equalities=n_env_constraints,
                joint_equalities_batch=self.max_constraints_batch,
                dofs=rigid_solver.n_dofs,
            ),
            values=dict(EQUALITY_STIFFNESS=EQUALITY_STIFFNESS, EQUALITY_BETA=EQUALITY_BETA),
        )
        self.joint_equalities.joint_equalities_idx.from_numpy(np.array(joint_equalities_idx, dtype=gs.np_int))
        kernel_build_equality_constraints(
            rigid_solver.dyn_info.equalities,
            rigid_solver.dyn_info.joints,
            self.joint_equalities,
            rigid_solver.rigid_config,
        )

    @qd.func
    def func_count_constraints_batch(self):
        """Return the number of joint equality constraints over all environments."""
        return self.joint_equalities.constraints.env_idx.shape[0]

    @qd.func
    def func_count_constraints_per_env(self, i_b: int):
        """Return the number of constraints of an environment."""
        return self.joint_equalities.joint_equalities_idx.shape[0]

    @qd.func
    def func_constraint_env(self, i_con: int):
        """Return the environment of a constraint."""
        return self.joint_equalities.constraints.env_idx[i_con]

    @qd.func
    def func_constraint_key(self, i_con: int):
        """Return the key of a constraint, unique among those of its environment (see kernel_order_constraints)."""
        return qd.u64(i_con)

    @qd.func
    def func_compute_regularization(
        self, entities_info: EntitiesInfo, equalities_info: EqualitiesInfo, rigid_info: RigidInfo, sap_info: SAPInfo
    ):
        # The constraint q1 - q1_0 = poly(q2 - q2_0) of the polynomial coefficients 'eq_data', linearized at the current
        # joint positions as the rigid constraint solver does, so its Jacobian is [1, -poly'(q2 - q2_0)]. Without second
        # joint, the constraint is q1 - q1_0 = poly(0).
        dt_inv = 1.0 / sap_info.substep_dt[None]
        for i_con in range(self.func_count_constraints_batch()):
            i_b = self.joint_equalities.constraints.env_idx[i_con]
            i_eq = self.joint_equalities.constraints.equality_idx[i_con]
            i_q1 = self.joint_equalities.constraints.qpos1_idx[i_con]
            i_q2 = self.joint_equalities.constraints.qpos2_idx[i_con]
            qpos1_delta = rigid_info.qpos[i_q1, i_b] - rigid_info.qpos0[i_q1, i_b]
            qpos2_delta = gs.qd_float(0.0)
            if i_q2 >= 0:
                qpos2_delta = rigid_info.qpos[i_q2, i_b] - rigid_info.qpos0[i_q2, i_b]
            residual, deriv = gu.func_joint_equality_residual(
                qpos1_delta, qpos2_delta, equalities_info.eq_data[i_eq, i_b]
            )
            self.joint_equalities.constraints.jac_dof2[i_con] = -deriv
            self.joint_equalities.constraints.constraint_info.v_hat[i_con] = -residual * dt_inv

        # The mass matrix solved against the transposed Jacobian of every constraint, through its factor L D L^T
        for i_con, i_e in qd.ndrange(self.func_count_constraints_batch(), entities_info.dof_start.shape[0]):
            i_b = self.joint_equalities.constraints.env_idx[i_con]
            i_d1 = self.joint_equalities.constraints.dof1_idx[i_con]
            i_d2 = self.joint_equalities.constraints.dof2_idx[i_con]
            i_d_end = entities_info.dof_end[i_e]
            for i_d_ in range(entities_info.n_dofs[i_e]):
                i_d = i_d_end - i_d_ - 1
                # The transposed Jacobian of the constraint, 1 at its first dof and jac_dof2 at its second
                jac = gs.qd_float(0.0)
                if i_d == i_d1:
                    jac = 1.0
                if i_d == i_d2:
                    jac = self.joint_equalities.constraints.jac_dof2[i_con]
                self.joint_equalities.MinvJT[i_con, i_d] = jac
                for j_d in range(i_d + 1, i_d_end):
                    self.joint_equalities.MinvJT[i_con, i_d] = (
                        self.joint_equalities.MinvJT[i_con, i_d]
                        - rigid_info.mass_mat_L[j_d, i_d, i_b] * self.joint_equalities.MinvJT[i_con, j_d]
                    )
        for i_con, i_d in qd.ndrange(self.func_count_constraints_batch(), self.joint_equalities.MinvJT.shape[1]):
            i_b = self.joint_equalities.constraints.env_idx[i_con]
            self.joint_equalities.MinvJT[i_con, i_d] = (
                self.joint_equalities.MinvJT[i_con, i_d] * rigid_info.mass_mat_D_inv[i_d, i_b]
            )
        for i_con, i_e in qd.ndrange(self.func_count_constraints_batch(), entities_info.dof_start.shape[0]):
            i_b = self.joint_equalities.constraints.env_idx[i_con]
            i_d_start = entities_info.dof_start[i_e]
            i_d_end = entities_info.dof_end[i_e]
            for i_d in range(i_d_start, i_d_end):
                for j_d in range(i_d_start, i_d):
                    self.joint_equalities.MinvJT[i_con, i_d] = (
                        self.joint_equalities.MinvJT[i_con, i_d]
                        - rigid_info.mass_mat_L[i_d, j_d, i_b] * self.joint_equalities.MinvJT[i_con, j_d]
                    )

        beta_factor = self.joint_equalities.EQUALITY_BETA[None] ** 2 / (4.0 * qd.math.pi**2)
        for i_con in range(self.func_count_constraints_batch()):
            # Delassus operator J @ M^-1 @ J^T
            i_d1 = self.joint_equalities.constraints.dof1_idx[i_con]
            i_d2 = self.joint_equalities.constraints.dof2_idx[i_con]
            W = self.joint_equalities.MinvJT[i_con, i_d1]
            if i_d2 >= 0:
                W = W + self.joint_equalities.constraints.jac_dof2[i_con] * self.joint_equalities.MinvJT[i_con, i_d2]
            R = qd.max(beta_factor * W, 1.0 / (sap_info.dt_sq[None] * self.joint_equalities.EQUALITY_STIFFNESS[None]))
            self.joint_equalities.constraints.constraint_info.R[i_con] = R
            self.joint_equalities.constraints.constraint_info.R_inv[i_con] = 1.0 / R

    @qd.func
    def func_gather_dof(self, i_d: int, i_b: int, op: qd.template()):
        """
        Return the share of a rigid dof of the impulses of the constraints of an environment, J^T gamma.

        Past the gradient, the impulses are the products of the Hessians of the constraints with the Jacobian of the
        search direction (see VERTEX_DOF_OP).
        """
        n_equalities = self.joint_equalities.joint_equalities_idx.shape[0]
        Jtx = gs.qd_float(0.0)
        for i_con_ in range(n_equalities):
            i_con = i_b * n_equalities + i_con_
            x = self.joint_equalities.constraints.constraint_info.gamma[i_con]
            if qd.static(op != VERTEX_DOF_OP.GRADIENT):
                x = self.joint_equalities.constraints.constraint_info.GJp[i_con]
            if self.joint_equalities.constraints.dof1_idx[i_con] == i_d:
                Jtx = Jtx + x
            if self.joint_equalities.constraints.dof2_idx[i_con] == i_d:
                Jtx = Jtx + self.joint_equalities.constraints.jac_dof2[i_con] * x
        return Jtx

    @qd.func
    def func_compute_Jx(self, i_con: int, x: qd.Tensor):
        i_b = self.joint_equalities.constraints.env_idx[i_con]
        i_d1 = self.joint_equalities.constraints.dof1_idx[i_con]
        i_d2 = self.joint_equalities.constraints.dof2_idx[i_con]
        Jx = x[i_d1, i_b]
        if i_d2 >= 0:
            Jx = Jx + self.joint_equalities.constraints.jac_dof2[i_con] * x[i_d2, i_b]
        return Jx

    @qd.func
    def func_compute_solve_op(
        self,
        i_con: int,
        dofs_state: DofsState,
        links_state: LinksState,
        sap_state: SAPState,
        fem_info: FEMInfo,
        links_info: LinksInfo,
        sap_info: SAPInfo,
        sap_config: qd.template(),
        op: qd.template(),
    ):
        """Run an operation of the solve on a constraint, and return its share of the sums of the operation.

        The shares are the cost and its first and second derivatives along the Newton step (see CONSTRAINT_OP).
        """
        d_ell_d_alpha = gs.qd_float(0.0)
        d2_ell_d_alpha2 = gs.qd_float(0.0)
        energy = gs.qd_float(0.0)
        if qd.static(op == CONSTRAINT_OP.MATRIX_VECTOR_PRODUCT):
            self.joint_equalities.constraints.constraint_info.GJp[i_con] = (
                self.joint_equalities.constraints.constraint_info.G[i_con]
                * self.func_compute_Jx(i_con, sap_state.rigid_dofs.p)
            )
        elif qd.static(op == CONSTRAINT_OP.SEARCH_DIRECTION):
            self.joint_equalities.constraints.constraint_info.dvc[i_con] = self.func_compute_Jx(
                i_con, sap_state.rigid_dofs.x
            )
        else:
            y = (
                self.joint_equalities.constraints.constraint_info.v_hat[i_con]
                - self.func_compute_Jx(i_con, sap_state.rigid_dofs.v)
            ) * self.joint_equalities.constraints.constraint_info.R_inv[i_con]
            if qd.static(op == CONSTRAINT_OP.ENERGY):
                energy = 0.5 * y**2 * self.joint_equalities.constraints.constraint_info.R[i_con]
            else:
                self.joint_equalities.constraints.constraint_info.gamma[i_con] = y
                self.joint_equalities.constraints.constraint_info.G[i_con] = (
                    self.joint_equalities.constraints.constraint_info.R_inv[i_con]
                )
                if qd.static(op == CONSTRAINT_OP.LINE_DERIVATIVES):
                    dvc = self.joint_equalities.constraints.constraint_info.dvc[i_con]
                    d_ell_d_alpha = -dvc * y
                    d2_ell_d_alpha2 = dvc**2 * self.joint_equalities.constraints.constraint_info.R_inv[i_con]
        return d_ell_d_alpha, d2_ell_d_alpha2, energy


@qd.data_oriented
class LinkEqualityHandler(DelassusRegularizationMixin, RBC):
    """
    The equality constraints coupling two rigid links in the SAP coupler: the connects, the welds and the screws.

    The constraints follow the equalities each environment holds at every substep, those added after the build
    included, with the rows of the rigid constraint solver (see func_equality_link_rows). A constraint acts on the links
    at its two sides through their wrenches, as a contact pair does. The slots of an environment are its slots of
    equalities, so that no environment runs out of them.
    """

    # The FEM vertices and the rigid links each constraint acts on (see BaseContactHandler)
    n_fem_corners = 0
    n_rigid_sides = 2
    # The rows of the Delassus operator of the links, the linear velocity of a point then the angular velocity (see
    # func_compute_delassus)
    n_delassus_rows = 6

    def __init__(self, simulator: "Simulator") -> None:
        rigid_solver = simulator.rigid_solver
        n_env_constraints = rigid_solver.max_equalities_
        self.max_constraints_batch = n_env_constraints * rigid_solver.n_envs_
        # The key of a constraint is its equality
        self.key_bits = max(1, n_env_constraints - 1).bit_length()
        self.link_equalities = SAPLinkEqualities(
            sizes=dict(envs=rigid_solver.n_envs_, link_equalities_batch=self.max_constraints_batch),
            values=dict(EQUALITY_BETA=EQUALITY_BETA),
        )

    @qd.func
    def func_count_constraints_batch(self):
        """Return the number of constraints over all environments."""
        return self.link_equalities.n_constraints_batch[None]

    @qd.func
    def func_count_constraints_per_env(self, i_b: int):
        """Return the number of constraints of an environment."""
        return self.link_equalities.n_constraints[i_b]

    @qd.func
    def func_constraint_env(self, i_con: int):
        """Return the environment of a constraint."""
        return self.link_equalities.constraints.env_idx[i_con]

    @qd.func
    def func_constraint_key(self, i_con: int):
        """Return the key of a constraint, unique among those of its environment (see kernel_order_constraints)."""
        return qd.u64(self.link_equalities.constraints.equality_idx[i_con])

    @qd.func
    def func_rigid_side_link(self, i_con: int, i_side: int):
        """Return the link at a side of a constraint, -1 for the world."""
        i_l = self.link_equalities.constraints.link1_idx[i_con]
        if i_side == 1:
            i_l = self.link_equalities.constraints.link2_idx[i_con]
        return i_l

    @qd.func
    def func_update(
        self,
        dyn_state: DynState,
        dyn_info: DynInfo,
        rigid_info: RigidInfo,
        sap_info: SAPInfo,
        rigid_config: qd.template(),
    ):
        """Build the constraints of the equalities coupling two links that each environment holds."""
        n_envs = self.link_equalities.n_constraints.shape[0]
        dt_inv = 1.0 / sap_info.substep_dt[None]
        self.link_equalities.n_constraints_batch[None] = 0
        for i_b in range(n_envs):
            self.link_equalities.n_constraints[i_b] = 0
        for i_b, i_eq in qd.ndrange(n_envs, self.link_equalities.constraints.env_idx.shape[0] // n_envs):
            n_equalities = rigid_info.n_equalities[None] + dyn_info.equalities.n_dynamic_constraints[i_b]
            if i_eq < n_equalities and dyn_info.equalities.eq_type[i_eq, i_b] != gs.EQUALITY_TYPE.JOINT:
                qd.atomic_add(self.link_equalities.n_constraints[i_b], 1)
                i_con = qd.atomic_add(self.link_equalities.n_constraints_batch[None], 1)
                eq_rows = func_equality_link_rows(i_b, i_eq, dyn_state, dyn_info, rigid_info, rigid_config)
                self.link_equalities.constraints.env_idx[i_con] = i_b
                self.link_equalities.constraints.equality_idx[i_con] = i_eq
                self.link_equalities.constraints.link1_idx[i_con] = dyn_info.equalities.eq_obj1id[i_eq, i_b]
                self.link_equalities.constraints.link2_idx[i_con] = dyn_info.equalities.eq_obj2id[i_eq, i_b]
                self.link_equalities.constraints.point1[i_con] = eq_rows.point1
                self.link_equalities.constraints.point2[i_con] = eq_rows.point2
                self.link_equalities.constraints.lin_dirs[i_con] = eq_rows.lin_dirs
                self.link_equalities.constraints.ang_dirs[i_con] = eq_rows.ang_dirs
                # The stabilization velocity brings the error of each row to zero over a substep
                self.link_equalities.constraints.v_hat[i_con] = -eq_rows.errors * dt_inv

    @qd.func
    def func_compute_delassus(
        self,
        i_con: int,
        i_lane: int,
        i_d_start: int,
        chains_dof_idx: qd.Tensor,
        chains_LinvTJT: qd.Tensor,
        fem_state: FEMState,
        dofs_state: DofsState,
        links_state: LinksState,
        fem_info: FEMInfo,
        vertex_constraints: FEMVertexConstraints,
        links_info: LinksInfo,
        rigid_info: RigidInfo,
        sap_config: qd.template(),
        max_chain_dofs: int,
    ):
        """Return the Delassus operator of the links of a constraint, its linear velocity then its angular velocity.

        The linear velocity is that of the middle of the two points of the constraint, which the stabilization keeps
        together. The chains of the links take three rows, as those of a contact do: the linear and the angular blocks
        come from a walk each, and the block coupling them from the diagonals of three more, each summing the linear
        rows with the angular ones shifted by s rows, whose diagonal entry i is W_ll[i, i] + W_aa[j, j] + 2 W_la[i, j]
        for j = (i + s) % 3.
        """
        pos = 0.5 * (self.link_equalities.constraints.point1[i_con] + self.link_equalities.constraints.point2[i_con])
        W_ll = qd.Matrix.zero(gs.qd_float, 3, 3)
        W_aa = qd.Matrix.zero(gs.qd_float, 3, 3)
        W_mixed = qd.Matrix.zero(gs.qd_float, 3, 3)
        for mode in range(5):
            W_mode = func_link_point_delassus(
                self.link_equalities.constraints.link1_idx[i_con],
                self.link_equalities.constraints.link2_idx[i_con],
                self.link_equalities.constraints.env_idx[i_con],
                i_lane,
                i_d_start,
                pos,
                chains_dof_idx,
                chains_LinvTJT,
                dofs_state,
                links_state,
                links_info,
                rigid_info,
                sap_config,
                max_chain_dofs,
                mode,
            )
            if mode == 0:
                W_ll = W_mode
            elif mode == 1:
                W_aa = W_mode
            else:
                # Row s of the mixed diagonals holds the diagonal of the walk shifted by s rows
                for i in qd.static(range(3)):
                    if mode == 2:
                        W_mixed[0, i] = W_mode[i, i]
                    elif mode == 3:
                        W_mixed[1, i] = W_mode[i, i]
                    else:
                        W_mixed[2, i] = W_mode[i, i]
        W = qd.Matrix.zero(gs.qd_float, 6, 6)
        W[:3, :3] = W_ll
        W[3:, 3:] = W_aa
        for i, shift in qd.static(qd.ndrange(3, 3)):
            j = (i + shift) % 3
            W[i, 3 + j] = 0.5 * (W_mixed[shift, i] - W_ll[i, i] - W_aa[j, j])
            W[3 + j, i] = W[i, 3 + j]
        return W

    @qd.func
    def func_regularize(
        self,
        i_con: int,
        W: qd.types.matrix(6, 6),
        fem_state: FEMState,
        dofs_state: DofsState,
        links_state: LinksState,
        sap_state: SAPState,
        fem_info: FEMInfo,
        links_info: LinksInfo,
        sap_info: SAPInfo,
        sap_config: qd.template(),
    ):
        """Set the regularization of the rows of a constraint from their Delassus operator.

        The regularization is the near-rigid share of the whole Delassus operator of the rows, so that the rows of a
        weld held far from its links, which their Delassus operator couples, stay near-rigid in every direction. Its
        inverse is taken on its range, which leaves out the unused rows.
        """
        beta_factor = self.link_equalities.EQUALITY_BETA[None] ** 2 / (4.0 * qd.math.pi**2)
        # The products with the directions D of the rows take one entry per iteration, so that they compile once. G
        # holds D W D^T until its inverse replaces it.
        for i_row_, j_row_ in qd.ndrange(6, 6):
            d_i = qd.Vector.zero(gs.qd_float, 6)
            d_j = qd.Vector.zero(gs.qd_float, 6)
            for k in qd.static(range(3)):
                d_i[k] = self.link_equalities.constraints.lin_dirs[i_con][i_row_, k]
                d_i[k + 3] = self.link_equalities.constraints.ang_dirs[i_con][i_row_, k]
                d_j[k] = self.link_equalities.constraints.lin_dirs[i_con][j_row_, k]
                d_j[k + 3] = self.link_equalities.constraints.ang_dirs[i_con][j_row_, k]
            self.link_equalities.constraints.G[i_con][i_row_, j_row_] = beta_factor * d_i.dot(W @ d_j)
        # The regularization has no stiffness floor: the rows of a weld mix linear and angular units, so that one
        # stiffness floors the direction that their coupling leaves soft, letting a weld held far from its links sag.
        G = func_inverse_psd6(self.link_equalities.constraints.G[i_con], sap_info.COARSE_PIVOT_RTOL[None])
        self.link_equalities.constraints.G[i_con] = G
        # K = D^T G D, the columns of D being the linear directions then the angular ones
        for i, j in qd.ndrange(6, 6):
            i_axis = i % 3
            j_axis = j % 3
            d_i = qd.Vector.zero(gs.qd_float, 6)
            d_j = qd.Vector.zero(gs.qd_float, 6)
            for k in qd.static(range(6)):
                d_i[k] = self.link_equalities.constraints.lin_dirs[i_con][k, i_axis]
                d_j[k] = self.link_equalities.constraints.lin_dirs[i_con][k, j_axis]
                if i >= 3:
                    d_i[k] = self.link_equalities.constraints.ang_dirs[i_con][k, i_axis]
                if j >= 3:
                    d_j[k] = self.link_equalities.constraints.ang_dirs[i_con][k, j_axis]
            self.link_equalities.constraints.K[i_con][i, j] = d_i.dot(G @ d_j)

    @qd.func
    def func_compute_Jx(
        self,
        i_con: int,
        x: qd.Tensor,
        dofs_state: DofsState,
        links_state: LinksState,
        links_info: LinksInfo,
        sap_config: qd.template(),
    ):
        """Return the velocities of the rows of a constraint for a vector of the rigid dofs."""
        i_b = self.link_equalities.constraints.env_idx[i_con]
        vel_lin = qd.Vector.zero(gs.qd_float, 3)
        vel_ang = qd.Vector.zero(gs.qd_float, 3)
        for i_side in range(2):
            i_l = self.link_equalities.constraints.link1_idx[i_con]
            pos = self.link_equalities.constraints.point1[i_con]
            sign = 1.0
            if i_side == 1:
                i_l = self.link_equalities.constraints.link2_idx[i_con]
                pos = self.link_equalities.constraints.point2[i_con]
                sign = -1.0
            Jx_lin, Jx_ang = func_link_point_jacobian_product(
                i_l, i_b, pos, x, dofs_state, links_state, links_info, sap_config
            )
            vel_lin = vel_lin + sign * Jx_lin
            vel_ang = vel_ang + sign * Jx_ang
        return (
            self.link_equalities.constraints.lin_dirs[i_con] @ vel_lin
            + self.link_equalities.constraints.ang_dirs[i_con] @ vel_ang
        )

    @qd.func
    def func_side_wrench(self, i_con: int, i_side: int, pos_ref: qd.types.vector(3), op: qd.template()):
        """Return the force and the torque about a point that a constraint applies to the link at one of its sides.

        The impulse of the rows is gamma, or past the gradient the product of their Hessian with the Jacobian of the
        search direction (see VERTEX_DOF_OP).
        """
        x = self.link_equalities.constraints.gamma[i_con]
        if qd.static(op != VERTEX_DOF_OP.GRADIENT):
            x = self.link_equalities.constraints.GJp[i_con]
        f = self.link_equalities.constraints.lin_dirs[i_con].transpose() @ x
        torque = self.link_equalities.constraints.ang_dirs[i_con].transpose() @ x
        pos = self.link_equalities.constraints.point1[i_con]
        if i_side == 1:
            pos = self.link_equalities.constraints.point2[i_con]
            f = -f
            torque = -torque
        return f, (pos - pos_ref).cross(f) + torque

    @qd.func
    def func_side_hessian(self, i_con: int, pos_ref: qd.types.vector(3)):
        """Return the Hessian of the cost of a constraint with respect to the spatial velocity of a link at a side.

        The spatial velocity stacks the linear velocity of the link at the point pos_ref and its angular velocity. The
        velocity of the point and the angular velocity are T times it, T = [[I, -[r]x], [0, I]], r the position of the
        middle of the two points of the constraint relative to pos_ref, so that the Hessian is T^T K T, K the Hessian
        with respect to them (see SAPLinkEqualityConstraints), taken by blocks. The sign of the side cancels out, and
        the middle point serves both sides, whose points the stabilization keeps together, the Hessian preconditioning
        the solve alone.
        """
        K = self.link_equalities.constraints.K[i_con]
        pos_skew = gu.qd_vec_to_skew(
            0.5 * (self.link_equalities.constraints.point1[i_con] + self.link_equalities.constraints.point2[i_con])
            - pos_ref
        )
        K_ll = qd.Matrix([[K[i, j] for j in qd.static(range(3))] for i in qd.static(range(3))])
        K_la = qd.Matrix([[K[i, j + 3] for j in qd.static(range(3))] for i in qd.static(range(3))])
        K_aa = qd.Matrix([[K[i + 3, j + 3] for j in qd.static(range(3))] for i in qd.static(range(3))])
        # K T = [[K_ll, K_la - K_ll [r]x], [K_al, K_aa - K_al [r]x]], then T^T adds [r]x times its first block row
        H_la = K_la - K_ll @ pos_skew
        H_aa = K_aa - K_la.transpose() @ pos_skew + pos_skew @ H_la
        hessian = qd.Matrix.zero(gs.qd_float, 6, 6)
        hessian[:3, :3] = K_ll
        hessian[:3, 3:] = H_la
        hessian[3:, :3] = H_la.transpose()
        hessian[3:, 3:] = H_aa
        return hessian

    @qd.func
    def func_compute_solve_op(
        self,
        i_con: int,
        dofs_state: DofsState,
        links_state: LinksState,
        sap_state: SAPState,
        fem_info: FEMInfo,
        links_info: LinksInfo,
        sap_info: SAPInfo,
        sap_config: qd.template(),
        op: qd.template(),
    ):
        """Run an operation of the solve on a constraint, and return its share of the sums of the operation.

        The shares are the cost and its first and second derivatives along the Newton step (see CONSTRAINT_OP).
        """
        d_ell_d_alpha = gs.qd_float(0.0)
        d2_ell_d_alpha2 = gs.qd_float(0.0)
        energy = gs.qd_float(0.0)
        # Each operation takes one product with the Hessian, the line search reading the one of the search direction
        if qd.static(op == CONSTRAINT_OP.MATRIX_VECTOR_PRODUCT):
            Jp = self.func_compute_Jx(i_con, sap_state.rigid_dofs.p, dofs_state, links_state, links_info, sap_config)
            self.link_equalities.constraints.GJp[i_con] = self.link_equalities.constraints.G[i_con] @ Jp
        elif qd.static(op == CONSTRAINT_OP.SEARCH_DIRECTION):
            dvc = self.func_compute_Jx(i_con, sap_state.rigid_dofs.x, dofs_state, links_state, links_info, sap_config)
            self.link_equalities.constraints.dvc[i_con] = dvc
            self.link_equalities.constraints.Gdvc[i_con] = self.link_equalities.constraints.G[i_con] @ dvc
        else:
            vc = self.func_compute_Jx(i_con, sap_state.rigid_dofs.v, dofs_state, links_state, links_info, sap_config)
            dv_hat = self.link_equalities.constraints.v_hat[i_con] - vc
            y = self.link_equalities.constraints.G[i_con] @ dv_hat
            if qd.static(op == CONSTRAINT_OP.ENERGY):
                # 0.5 y^T R y with R y = dv_hat on the range of the regularization
                energy = 0.5 * y.dot(dv_hat)
            else:
                self.link_equalities.constraints.gamma[i_con] = y
                if qd.static(op == CONSTRAINT_OP.LINE_DERIVATIVES):
                    dvc = self.link_equalities.constraints.dvc[i_con]
                    d_ell_d_alpha = -dvc.dot(y)
                    d2_ell_d_alpha2 = dvc.dot(self.link_equalities.constraints.Gdvc[i_con])
        return d_ell_d_alpha, d2_ell_d_alpha2, energy


class CONTACT_MODE(IntEnum):
    STICK = 0
    SLIDE = 1
    NO_CONTACT = 2


@qd.data_oriented
class BaseContactHandler(DelassusRegularizationMixin, RBC):
    """
    Base class for contact handling in SAPCoupler.

    This class provides a framework for managing contact pairs, computing gradients,
    and handling contact-related computations.
    """

    # Whether the handler collects contact candidates before its contact pairs
    has_candidates = False
    # Whether the handler queries a tree, its results cleared with its contacts
    has_query = False
    # The FEM vertices and the rigid links each contact pair acts on, see JointEqualityHandler, and the FEM entities
    # whose rigid motions it acts on (see func_coarse_hessian).
    n_fem_corners = 0
    n_rigid_sides = 0
    n_coarse_sides = 1
    # The rows of the Delassus operator of a contact pair (see func_compute_delassus)
    n_delassus_rows = 3

    @qd.func
    def func_count_constraints_batch(self):
        """Return the number of contact pairs, each one constraint of the solve."""
        return self.contact_pairs.n_pairs_batch[None]

    @property
    def max_constraints_batch(self):
        """The capacity of the contact pairs over all environments."""
        return self.max_contact_pairs_batch

    @qd.func
    def func_count_constraints_per_env(self, i_b: int):
        """Return the number of contact pairs of an environment, within its share of the capacity."""
        return qd.min(
            self.contact_pairs.n_pairs[i_b], self.contact_pairs.env_idx.shape[0] // self.contact_pairs.n_pairs.shape[0]
        )

    @qd.func
    def func_constraint_env(self, i_con: int):
        """Return the environment of a contact pair."""
        return self.contact_pairs.env_idx[i_con]

    @qd.func
    def func_constraint_key(self, i_con: int):
        """Return the key of a contact pair, unique among those of its environment (see kernel_order_constraints)."""
        return self.contact_pairs.key[i_con]

    @qd.func
    def func_patch_bodies(self, i_con: int, fem_info: FEMInfo, rigid_info: RigidInfo, sap_info: SAPInfo):
        """Return the two bodies a contact pair acts on, the lower one first (see kernel_sum_contact_patches)."""
        n_trees = sap_info.n_rigid_trees[None]
        # The floor takes the last body, which follows every tree and FEM entity
        i_body_floor = (1 << sap_info.patches_body_bits[None]) - 1
        i_body_a = i_body_floor
        i_body_b = i_body_floor
        for i_side in qd.static(range(self.n_rigid_sides)):
            i_l = self.func_rigid_side_link(i_con, i_side)
            # A static link belongs to no tree, the floor standing for it
            i_t = rigid_info.links_tree_idx[i_l]
            i_body = i_t if i_t >= 0 else i_body_floor
            if i_side == 0:
                i_body_a = i_body
            else:
                i_body_b = i_body
        # The first corner of each tet, the second tet of a pair of FEM tets taking the last 4 corners
        for i_tet in qd.static(range((self.n_fem_corners + 3) // 4)):
            i_v = self.func_fem_corner_vertex(i_con, 4 * i_tet, fem_info)
            i_e = sap_info.fem_vertices_entity_idx[i_v]
            if qd.static(self.n_rigid_sides + i_tet == 0):
                i_body_a = n_trees + i_e
            else:
                i_body_b = n_trees + i_e
        return qd.min(i_body_a, i_body_b), qd.max(i_body_a, i_body_b)

    @qd.func
    def func_clear_contacts_per_env(self, i_b: int):
        """Forget the contact pairs, contact candidates and broad pairs of an environment before its detection."""
        self.contact_pairs.n_pairs[i_b] = 0
        if qd.static(self.has_candidates):
            self.contact_candidates.n_candidates[i_b] = 0
        if qd.static(self.has_query):
            self.broad_pairs.trees_n_results[i_b] = 0

    @qd.func
    def func_contact_impulse(self, i_con: int, op: qd.template()):
        """
        Return the impulse of a contact pair in the world frame for an operation of the solve.

        Past the gradient, the impulse is the product of the Hessian of the pair with the Jacobian of the search
        direction (see VERTEX_DOF_OP).
        """
        x = self.contact_pairs.contact_info.gamma[i_con]
        if qd.static(op != VERTEX_DOF_OP.GRADIENT):
            x = self.contact_pairs.contact_info.GJp[i_con]
        return self.func_contact_frame(i_con) @ x

    @qd.func
    def func_contact_hessian(self, i_con: int):
        """Return the Hessian of the cost of a contact pair with respect to its velocity in the world frame."""
        frame = self.func_contact_frame(i_con)
        return frame @ self.contact_pairs.contact_info.G[i_con] @ frame.transpose()

    @qd.func
    def func_lag_normal_impulse(self, i_con: int, normal_impulse: float, stiction_tolerance: float, is_found: bool):
        """
        Lag the friction of a contact pair on the last solve, and set the stiction velocity of its regularization.

        The friction scales with the normal impulse the last solve gave the pair of the same key when `is_found`, and
        keeps the estimate of the handler otherwise. The stiction velocity is that friction times the tangential
        regularization, bounded below by `stiction_tolerance`.
        """
        if is_found:
            self.contact_pairs.contact_info.mu_n_prev[i_con] = (
                self.contact_pairs.contact_info.mu[i_con] * normal_impulse
            )
        self.contact_pairs.contact_info.vs[i_con] = qd.max(
            stiction_tolerance,
            self.contact_pairs.contact_info.Rt[i_con] * self.contact_pairs.contact_info.mu_n_prev[i_con],
        )

    @qd.func
    def func_normal_impulse(self, i_con: int):
        """Return the normal impulse of a contact pair."""
        return self.contact_pairs.contact_info.gamma[i_con][2]

    @qd.func
    def func_contact_frame(self, i_con: int):
        """Return the axes of the frame of a contact pair in its columns, the tangents then the normal."""
        return qd.Matrix.cols(
            [self.contact_pairs.tangent_1[i_con], self.contact_pairs.tangent_2[i_con], self.contact_pairs.normal[i_con]]
        )

    @qd.func
    def func_compute_solve_op(
        self,
        i_con: int,
        dofs_state: DofsState,
        links_state: LinksState,
        sap_state: SAPState,
        fem_info: FEMInfo,
        links_info: LinksInfo,
        sap_info: SAPInfo,
        sap_config: qd.template(),
        op: qd.template(),
    ):
        """Run an operation of the solve on a contact pair, and return its share of the sums of the operation.

        The shares are the cost and its first and second derivatives along the Newton step (see CONSTRAINT_OP).
        """
        d_ell_d_alpha = gs.qd_float(0.0)
        d2_ell_d_alpha2 = gs.qd_float(0.0)
        energy = gs.qd_float(0.0)
        if qd.static(op == CONSTRAINT_OP.MATRIX_VECTOR_PRODUCT):
            Jp = self.func_compute_Jx(
                i_con,
                sap_state.fem_vertices.p,
                sap_state.rigid_dofs.p,
                dofs_state,
                links_state,
                fem_info,
                links_info,
                sap_config,
            )
            self.contact_pairs.contact_info.GJp[i_con] = self.contact_pairs.contact_info.G[i_con] @ Jp
        elif qd.static(op == CONSTRAINT_OP.SEARCH_DIRECTION):
            self.contact_pairs.contact_info.dvc[i_con] = self.func_compute_Jx(
                i_con,
                sap_state.fem_vertices.x,
                sap_state.rigid_dofs.x,
                dofs_state,
                links_state,
                fem_info,
                links_info,
                sap_config,
            )
        else:
            vc = self.func_compute_Jx(
                i_con,
                sap_state.fem_vertices.v,
                sap_state.rigid_dofs.v,
                dofs_state,
                links_state,
                fem_info,
                links_info,
                sap_config,
            )
            cost, gamma, G = self.func_compute_contact_cost_gamma_G(i_con, vc, sap_info, sap_config)
            if qd.static(op == CONSTRAINT_OP.ENERGY):
                energy = cost
            else:
                self.contact_pairs.contact_info.gamma[i_con] = gamma
                self.contact_pairs.contact_info.G[i_con] = G
                if qd.static(op == CONSTRAINT_OP.LINE_DERIVATIVES):
                    dvc = self.contact_pairs.contact_info.dvc[i_con]
                    d_ell_d_alpha = -dvc.dot(gamma)
                    d2_ell_d_alpha2 = dvc.dot(G @ dvc)
        return d_ell_d_alpha, d2_ell_d_alpha2, energy

    @qd.func
    def func_regularize(
        self,
        i_con: int,
        W: qd.types.matrix(3, 3),
        fem_state: FEMState,
        dofs_state: DofsState,
        links_state: LinksState,
        sap_state: SAPState,
        fem_info: FEMInfo,
        links_info: LinksInfo,
        sap_info: SAPInfo,
        sap_config: qd.template(),
    ):
        """
        Set the regularization of a contact pair from its Delassus operator, and with lagged friction the normal impulse
        its friction scales with.
        """
        dt = sap_info.substep_dt[None]
        taud = sap_info.taud[None]
        # A near-rigid patch is as stiff as one contact, whatever the number of its pairs: each pair takes the
        # regularization of the patch over its share of the stiffness of the patch.
        stiffness = self.contact_pairs.contact_info.stiffness[i_con]
        W_rms = W.norm() / 3.0 * self.contact_pairs.contact_info.patch_k[i_con] / stiffness
        Rn = qd.max(sap_info.beta_factor[None] * W_rms, 1.0 / (dt * stiffness * (dt + taud)))
        Rt = sap_info.sigma[None] * W_rms
        self.contact_pairs.contact_info.Rn[i_con] = Rn
        self.contact_pairs.contact_info.Rt[i_con] = Rt
        self.contact_pairs.contact_info.Rn_inv[i_con] = 1.0 / Rn
        self.contact_pairs.contact_info.Rt_inv[i_con] = 1.0 / Rt
        self.contact_pairs.contact_info.vn_hat[i_con] = -self.contact_pairs.contact_info.phi0[i_con] / (dt + taud)
        self.contact_pairs.contact_info.mu_hat[i_con] = self.contact_pairs.contact_info.mu[i_con] * Rt / Rn
        self.contact_pairs.contact_info.mu_factor[i_con] = 1.0 / (
            1.0 + self.contact_pairs.contact_info.mu[i_con] * self.contact_pairs.contact_info.mu_hat[i_con]
        )
        if qd.static(sap_config.enable_lagged_friction):
            # The normal impulse at the velocities the solve starts from, the start-of-step ones for the entities in
            # contact (see kernel_init_sap_solve), which a pair the last solve also held replaces with the impulse
            # it gave (see kernel_compute_regularization).
            vc = self.func_compute_Jx(
                i_con,
                sap_state.fem_vertices.v,
                sap_state.rigid_dofs.v,
                dofs_state,
                links_state,
                fem_info,
                links_info,
                sap_config,
            )
            self.contact_pairs.contact_info.mu_n_prev[i_con] = (
                self.contact_pairs.contact_info.mu[i_con]
                * qd.max(self.contact_pairs.contact_info.vn_hat[i_con] - vc[2], 0.0)
                / Rn
            )

    @qd.func
    def func_compute_contact_cost_gamma_G(
        self, i_con: int, vc: qd.types.vector(3), sap_info: SAPInfo, sap_config: qd.template()
    ):
        """
        Return the cost of a contact pair at a contact velocity, its impulse and its Hessian.

        The pair is i_con and the velocity `vc`, which holds the tangential velocities then the normal one, positive
        when the sides move apart. The normal impulse is the projection of the regularized normal velocity error on the
        positive half-line. With lagged friction, the friction impulse is mu * n_prev times the tangential velocity over
        its soft norm sqrt(|vt|^2 + vs^2), n_prev being the normal impulse of the previous substep (see
        kernel_compute_regularization). Otherwise, the impulse is the projection of the regularized velocity error on
        the friction cone, as in SAP.
        """
        cost = gs.qd_float(0.0)
        gamma = qd.Vector.zero(gs.qd_float, 3)
        G = qd.Matrix.zero(gs.qd_float, 3, 3)
        normal = qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float)
        Pn = normal.outer_product(normal)
        if qd.static(sap_config.enable_lagged_friction):
            gn = (
                qd.max(self.contact_pairs.contact_info.vn_hat[i_con] - vc[2], 0.0)
                * self.contact_pairs.contact_info.Rn_inv[i_con]
            )
            if gn > 0.0:
                G = self.contact_pairs.contact_info.Rn_inv[i_con] * Pn
            vt = vc - vc[2] * normal
            vs = self.contact_pairs.contact_info.vs[i_con]
            vt_soft = qd.sqrt(vt.norm_sqr() + vs**2)
            t_hat = vt / vt_soft
            mu_n_prev = self.contact_pairs.contact_info.mu_n_prev[i_con]
            cost = mu_n_prev * (vt_soft - vs) + 0.5 * self.contact_pairs.contact_info.Rn[i_con] * gn**2
            gamma = gn * normal - mu_n_prev * t_hat
            G = G + mu_n_prev / vt_soft * (qd.Matrix.identity(gs.qd_float, 3) - t_hat.outer_product(t_hat) - Pn)
        else:
            R = qd.Vector(
                [
                    self.contact_pairs.contact_info.Rt[i_con],
                    self.contact_pairs.contact_info.Rt[i_con],
                    self.contact_pairs.contact_info.Rn[i_con],
                ]
            )
            R_inv = qd.Vector(
                [
                    self.contact_pairs.contact_info.Rt_inv[i_con],
                    self.contact_pairs.contact_info.Rt_inv[i_con],
                    self.contact_pairs.contact_info.Rn_inv[i_con],
                ]
            )
            y = (qd.Vector([0.0, 0.0, self.contact_pairs.contact_info.vn_hat[i_con]]) - vc) * R_inv
            yr = y[:2].norm(sap_info.PRECISION[None])
            yn = y[2]
            t_hat = y[:2] / yr
            mu = self.contact_pairs.contact_info.mu[i_con]
            mu_hat = self.contact_pairs.contact_info.mu_hat[i_con]
            mu_factor = self.contact_pairs.contact_info.mu_factor[i_con]
            # Stiction, inside the friction cone
            if yr <= mu * yn:
                gamma = y
                G = R_inv[0] * qd.Matrix.identity(gs.qd_float, 3) + (R_inv[2] - R_inv[0]) * Pn
            # Sliding, on the boundary of the friction cone, the other cases being out of contact
            elif -mu_hat * yr < yn and yn < yr / mu:
                gn = (yn + mu_hat * yr) * mu_factor
                gt = mu * gn * t_hat
                gamma = qd.Vector([gt[0], gt[1], gn])
                P = t_hat.outer_product(t_hat)
                Pperp = qd.Matrix.identity(gs.qd_float, 2) - P
                G[:2, :2] = mu * (gn / yr * Pperp + mu_hat * mu_factor * P) * R_inv[0]
                G[:2, 2] = mu * mu_factor * t_hat * R_inv[2]
                G[2, :2] = mu_hat * mu_factor * t_hat * R_inv[0]
                G[2, 2] = mu_factor * R_inv[2]
            cost = 0.5 * gamma.dot(R * gamma)
        return cost, gamma, G


class FloorContactMixin:
    """A contact handler whose pairs touch the floor, whose world axes frame the velocity of its contacts."""

    @qd.func
    def func_contact_frame(self, i_con: int):
        """Return the identity, the normal of the floor being the last world axis."""
        return qd.Matrix.identity(gs.qd_float, 3)


class GeomsTreeMixin:
    """The tree of the rigid geoms of each environment of a contact handler querying the meshes of the geoms.

    The handler holds the tree (`geoms_bvh_state`, `geoms_bvh_config`), the geom it leaves out, -1 for none
    (`excluded_geom_idx`), and its query, an instance query over the geoms (`query`).
    """

    def update_geoms_tree(self, geoms_state: GeomsState) -> None:
        """Build the tree of the geoms of each environment from their boxes."""
        # The forward kinematics of the rigid solver refits the box of each geom with its pose (see
        # func_update_geom_aabb), before the coupler reads it.
        kernel_build_instances_tree(
            self.excluded_geom_idx,
            geoms_state.aabb_min,
            geoms_state.aabb_max,
            self.geoms_bvh_state,
            self.query.instances,
            self.geoms_bvh_config,
            eps=gs.EPS,
        )


@qd.data_oriented
class RigidContactHandler(BaseContactHandler):
    n_rigid_sides = 1
    # The sign of the velocity of the link at each side in the velocity of the contact pairs
    rigid_sides_sign = (1.0,)

    # The shared kernels call it to find the link of each side (contact ordering, link incidence lists, patch keys)
    @qd.func
    def func_rigid_side_link(self, i_con: int, i_side: int):
        """Return the link at a side of a contact pair."""
        return self.contact_pairs.link_idx[i_con]

    @qd.func
    def func_side_wrench(self, i_con: int, i_side: int, pos_ref: qd.types.vector(3), op: qd.template()):
        """Return the force and the torque about a point that a contact pair applies to the link at one of its sides.

        The force is the impulse of the pair, or past the gradient the product of its Hessian with the Jacobian of the
        search direction (see func_contact_impulse).
        """
        sign = 0.0
        for j_side in qd.static(range(self.n_rigid_sides)):
            if i_side == j_side:
                sign = self.rigid_sides_sign[j_side]
        f = sign * self.func_contact_impulse(i_con, op=op)
        return f, (self.contact_pairs.contact_pos[i_con] - pos_ref).cross(f)

    @qd.func
    def func_side_hessian(self, i_con: int, pos_ref: qd.types.vector(3)):
        """Return the Hessian of the cost of a contact pair with respect to the spatial velocity of a link at a side.

        The spatial velocity stacks the linear velocity of the link at the point pos_ref and its angular velocity. The
        velocity of the contact point is T^T times it, T = [I; [r]x] mapping a force to the wrench about pos_ref, r the
        position of the contact relative to it, so that the Hessian is T G T^T, G the Hessian of the pair. The sign of
        the side cancels out.
        """
        G = self.func_contact_hessian(i_con)
        pos_skew = gu.qd_vec_to_skew(self.contact_pairs.contact_pos[i_con] - pos_ref)
        pos_skew_G = pos_skew @ G
        hessian = qd.Matrix.zero(gs.qd_float, 6, 6)
        hessian[:3, :3] = G
        hessian[:3, 3:] = pos_skew_G.transpose()
        hessian[3:, :3] = pos_skew_G
        hessian[3:, 3:] = pos_skew_G @ pos_skew.transpose()
        return hessian

    @qd.func
    def func_compute_delassus(
        self,
        i_con: int,
        i_lane: int,
        i_d_start: int,
        chains_dof_idx: qd.Tensor,
        chains_LinvTJT: qd.Tensor,
        fem_state: FEMState,
        dofs_state: DofsState,
        links_state: LinksState,
        fem_info: FEMInfo,
        vertex_constraints: FEMVertexConstraints,
        links_info: LinksInfo,
        rigid_info: RigidInfo,
        sap_config: qd.template(),
        max_chain_dofs: int,
    ):
        return func_link_point_delassus(
            self.contact_pairs.link_idx[i_con],
            -1,
            self.contact_pairs.env_idx[i_con],
            i_lane,
            i_d_start,
            self.contact_pairs.contact_pos[i_con],
            chains_dof_idx,
            chains_LinvTJT,
            dofs_state,
            links_state,
            links_info,
            rigid_info,
            sap_config,
            max_chain_dofs,
            mode=0,
        )

    @qd.func
    def func_compute_Jx(
        self,
        i_con: int,
        x_fem: qd.Tensor,
        x_rigid: qd.Tensor,
        dofs_state: DofsState,
        links_state: LinksState,
        fem_info: FEMInfo,
        links_info: LinksInfo,
        sap_config: qd.template(),
    ):
        Jx, _ = func_link_point_jacobian_product(
            self.contact_pairs.link_idx[i_con],
            self.contact_pairs.env_idx[i_con],
            self.contact_pairs.contact_pos[i_con],
            x_rigid,
            dofs_state,
            links_state,
            links_info,
            sap_config,
        )
        return Jx


@qd.func
def func_accumulate_area_centroid(
    polygon_vertices, i_v: int, total_area: qd.template(), total_area_weighted_centroid: qd.template()
):
    edge_1 = polygon_vertices[:, i_v - 1] - polygon_vertices[:, 0]
    edge_2 = polygon_vertices[:, i_v] - polygon_vertices[:, 0]
    area = 0.5 * edge_1.cross(edge_2).norm()
    total_area += area
    total_area_weighted_centroid += (
        area * (polygon_vertices[:, 0] + polygon_vertices[:, i_v - 1] + polygon_vertices[:, i_v]) / 3.0
    )


@qd.func
def func_equal_pressure_plane(
    pos_a: qd.types.vector(3),
    pos_b: qd.types.vector(3),
    grad_a: qd.types.vector(3),
    grad_b: qd.types.vector(3),
    pressure_a: float,
    pressure_b: float,
    rtol: float,
):
    """Return whether two tets have a contact plane, its unit normal and its point closest to the origin.

    The pressure field of each tet is linear, pressure_a + grad_a . (x - pos_a) for the first one, `pos_a` being one of
    its vertices, `pressure_a` the pressure there and `grad_a` its gradient. The contact plane is where both pressures
    are equal, its normal pointing into the first tet. The tets have a contact only if the pressure of each increases
    into its own body along the normal by more than `rtol` times the norm of its gradient: a contact stiffness is this
    increase, harmonically averaged over both tets, so that a smaller one transmits no force.
    """
    grad_a_norm = grad_a.norm()
    grad_b_norm = grad_b.norm()
    grad_delta = grad_a - grad_b
    magnitude = grad_delta.norm()
    # Gradients equal up to round-off leave the plane undefined
    is_valid = magnitude > rtol * (grad_a_norm + grad_b_norm)
    normal = qd.Vector.zero(gs.qd_float, 3)
    pos = qd.Vector.zero(gs.qd_float, 3)
    if is_valid:
        normal = grad_delta / magnitude
        pos = (pressure_b - pressure_a - grad_b.dot(pos_b) + grad_a.dot(pos_a)) / magnitude * normal
        is_valid = normal.dot(grad_a) > rtol * grad_a_norm and -normal.dot(grad_b) > rtol * grad_b_norm
    return is_valid, normal, pos


@qd.func
def func_clip_polygon_by_tet(
    polygon_vertices: qd.template(), n_polygon_vertices: qd.template(), tet_vertices: qd.types.matrix(3, 4)
):
    """
    Clip a convex polygon by the four halfspaces of the faces of a tet, in place, and return whether at least three
    vertices are left.

    The faces take the outward normals of a tet of positive orientation. The polygon holds at most as many vertices as
    the columns of `polygon_vertices`.
    """
    normal_signs = qd.Vector([1.0, -1.0, 1.0, -1.0], dt=gs.qd_float)
    clipped_vertices = polygon_vertices * 0.0
    n_clipped_vertices = gs.qd_int(0)
    distances = qd.Vector.zero(gs.qd_float, polygon_vertices.m)
    is_valid = True
    for i_f in range(4):
        if is_valid:
            n_clipped_vertices = 0
            vert = tet_vertices[:, (i_f + 1) % 4]
            normal = (tet_vertices[:, (i_f + 2) % 4] - vert).cross(
                tet_vertices[:, (i_f + 3) % 4] - vert
            ) * normal_signs[i_f]
            normal = normal / normal.norm()
            for i_v in range(n_polygon_vertices):
                distances[i_v] = (polygon_vertices[:, i_v] - vert).dot(normal)
            for i_v in range(n_polygon_vertices):
                i_v_next = (i_v + 1) % n_polygon_vertices
                if distances[i_v] <= 0.0:
                    clipped_vertices[:, n_clipped_vertices] = polygon_vertices[:, i_v]
                    n_clipped_vertices = n_clipped_vertices + 1
                if distances[i_v] * distances[i_v_next] < 0.0:
                    w = distances[i_v_next] / (distances[i_v_next] - distances[i_v])
                    clipped_vertices[:, n_clipped_vertices] = (
                        w * polygon_vertices[:, i_v] + (1.0 - w) * polygon_vertices[:, i_v_next]
                    )
                    n_clipped_vertices = n_clipped_vertices + 1
            n_polygon_vertices = n_clipped_vertices
            polygon_vertices = clipped_vertices
            is_valid = n_polygon_vertices >= 3
    return is_valid


@qd.data_oriented
class FEMSelfContactHandler(BaseContactHandler):
    """
    Class for handling self-contact between tetrahedral elements in a simulation using hydroelastic model.

    It provides methods for detecting self-contact between tetrahedral elements and computing contact pairs.
    """

    has_candidates = True
    has_query = True
    n_fem_corners = 8
    n_coarse_sides = 2

    def __init__(self, simulator: "Simulator", options: SAPCouplerOptions) -> None:
        fem_solver = simulator.fem_solver
        # The key of a pair is its two tets
        self.key_bits = 2 * max(1, fem_solver.n_elements - 1).bit_length()
        # Each pair of surface tets gives one candidate and one contact at most
        n_pairs_max = fem_solver.n_surface_elements * (fem_solver.n_surface_elements - 1) // 2
        max_contacts, max_candidates = get_contact_capacities(options, n_pairs_max, n_pairs_max)
        self.max_contact_candidates_batch = max_candidates * fem_solver.n_envs_
        self.contact_candidates = FEMSelfCandidates(
            sizes=dict(envs=fem_solver.n_envs_, contact_candidates_batch=self.max_contact_candidates_batch)
        )

        self.max_contact_pairs_batch = max_contacts * fem_solver.n_envs_
        self.contact_pairs = FEMSelfPairs(
            sizes=dict(envs=fem_solver.n_envs_, contact_pairs_batch=self.max_contact_pairs_batch)
        )

        # The entity and the rest box of each surface tet, from the rest positions of the vertices of each entity
        entities = fem_solver.entities
        surface_elements_idx = qd_to_numpy(fem_solver.fem_info.surface_elements_idx, transpose=True)
        elements_entity_idx = np.repeat(
            np.arange(len(entities), dtype=gs.np_int), [entity.n_elements for entity in entities]
        )
        el2v_idx = qd_to_numpy(fem_solver.fem_info.elements.el2v_idx, transpose=True)
        rest_pos = np.concatenate([tensor_to_array(entity.init_positions) for entity in entities])
        surface_tets_rest_pos = rest_pos[el2v_idx[surface_elements_idx]]
        self.surface_tets = FEMSurfaceTets(
            sizes=dict(surface_elements=len(surface_elements_idx)),
            values=dict(
                has_self_collision=options.enable_fem_self_collision,
                has_neutral_collision=options.enable_fem_self_collision and options.enable_fem_neutral_collision,
            ),
        )
        self.surface_tets.entity_idx.from_numpy(elements_entity_idx[surface_elements_idx])
        self.surface_tets.aabb0_min.from_numpy(surface_tets_rest_pos.min(axis=1))
        self.surface_tets.aabb0_max.from_numpy(surface_tets_rest_pos.max(axis=1))

        # The pairs of surface tets that the tets of each environment find in their own tree
        self.broad_pairs = BVHQueryResults(
            sizes=dict(query_results=self.max_contact_candidates_batch, bvh_trees=fem_solver.n_envs_)
        )
        # The nodes of one environment are neighbours in memory, as the threads fitting and walking a tree take them
        surface_tet_nodes = FEMSurfaceTetNodes(
            sizes=dict(bvh_nodes=2 * len(surface_elements_idx) - 1, envs=fem_solver.n_envs_), env_first=True
        )
        self.query = FEMSurfaceTetsQuery(
            self.broad_pairs,
            self.surface_tets,
            surface_tet_nodes,
        )

    @qd.func
    def func_detection(
        self,
        fem_state: FEMState,
        free_verts_state: VertsState,
        fixed_verts_state: VertsState,
        geoms_state: GeomsState,
        sap_state: SAPState,
        fem_surface_tet_bvh_state: BVHState,
        fem_info: FEMInfo,
        vertex_constraints: FEMVertexConstraints,
        links_info: LinksInfo,
        verts_info: VertsInfo,
        faces_info: FacesInfo,
        geoms_info: GeomsInfo,
        sap_info: SAPInfo,
        rigid_config: qd.template(),
        sap_config: qd.template(),
        errno: qd.Tensor,
    ):
        n_envs = self.contact_candidates.n_candidates.shape[0]
        self.broad_pairs.n_results[0] = 0
        func_bvh_query_leaves(fem_surface_tet_bvh_state.leaves, fem_surface_tet_bvh_state.tree, self.query)
        func_flag_broad_pairs_overflow(self.broad_pairs, errno)

        # The candidates, the pairs of tets crossing their equal-pressure plane
        self.contact_candidates.n_candidates_batch[None] = 0
        for i_pair in range(self.broad_pairs.n_results[0]):
            i_b, i_ela_, i_elb_ = self.broad_pairs.triplets_idx[i_pair]
            i_ela = fem_info.surface_elements_idx[i_ela_]
            i_elb = fem_info.surface_elements_idx[i_elb_]
            if not (
                func_is_fem_element_free(i_ela, i_b, fem_info, vertex_constraints)
                or func_is_fem_element_free(i_elb, i_b, fem_info, vertex_constraints)
            ):
                continue
            i_va = fem_info.elements.el2v_idx[i_ela][0]
            i_vb = fem_info.elements.el2v_idx[i_elb][0]
            is_valid, normal, pos = func_equal_pressure_plane(
                fem_state.vertices.pos[i_va, i_b],
                fem_state.vertices.pos[i_vb, i_b],
                sap_state.fem_pressure_grad[i_ela, i_b],
                sap_state.fem_pressure_grad[i_elb, i_b],
                sap_info.fem_pressure[i_va],
                sap_info.fem_pressure[i_vb],
                sap_info.CONTACT_GRAD_RTOL[None],
            )
            if not is_valid:
                continue
            intersection_code_a = qd.int32(0)
            distance_a = qd.Vector.zero(gs.qd_float, 4)
            intersection_code_b = qd.int32(0)
            for i_v_ in qd.static(range(4)):
                i_v = fem_info.elements.el2v_idx[i_ela][i_v_]
                distance_a[i_v_] = (fem_state.vertices.pos[i_v, i_b] - pos).dot(normal)  # signed distance
                if distance_a[i_v_] > 0.0:
                    intersection_code_a |= 1 << i_v_
            for i_v_ in qd.static(range(4)):
                i_v = fem_info.elements.el2v_idx[i_elb][i_v_]
                if (fem_state.vertices.pos[i_v, i_b] - pos).dot(normal) > 0.0:
                    intersection_code_b |= 1 << i_v_
            # Fast check for whether both tets intersect with the plane
            if (
                intersection_code_a == 0
                or intersection_code_b == 0
                or intersection_code_a == 15
                or intersection_code_b == 15
            ):
                continue
            i_cand = func_add_slot(
                i_b,
                self.contact_candidates.n_candidates,
                self.contact_candidates.n_candidates_batch,
                max_slots=self.contact_candidates.env_idx.shape[0] // n_envs,
                code=SAP_ERROR_CODE.OVERFLOW_CONTACT_CANDIDATES,
                errno=errno,
            )
            if i_cand >= 0:
                self.contact_candidates.env_idx[i_cand] = i_b
                self.contact_candidates.normal[i_cand] = normal
                self.contact_candidates.x[i_cand] = pos
                self.contact_candidates.tet_a_idx[i_cand] = i_ela
                self.contact_candidates.intersection_code_a[i_cand] = intersection_code_a
                self.contact_candidates.distance_a[i_cand] = distance_a
                self.contact_candidates.tet_b_idx[i_cand] = i_elb

        # The pairs, the polygon of the plane in tet a clipped by tet b. Intersection code reference:
        # https://github.com/RobotLocomotion/drake/blob/8c3a249184ed09f0faab3c678536d66d732809ce/geometry/proximity/field_intersection.cc#L87
        self.contact_pairs.n_pairs_batch[None] = 0
        for i_cand in range(self.contact_candidates.n_candidates_batch[None]):
            i_b = self.contact_candidates.env_idx[i_cand]
            i_ela = self.contact_candidates.tet_a_idx[i_cand]
            i_elb = self.contact_candidates.tet_b_idx[i_cand]
            distance_a = self.contact_candidates.distance_a[i_cand]
            intersection_code_a = self.contact_candidates.intersection_code_a[i_cand]
            intersected_edges_a = sap_info.marching_tets_edges_idx[intersection_code_a]

            tet_vertices_a = qd.Matrix.zero(gs.qd_float, 3, 4)  # 4 vertices of tet a
            tet_pressures_a = qd.Vector.zero(gs.qd_float, 4)  # pressures at the vertices of tet a
            tet_vertices_b = qd.Matrix.zero(gs.qd_float, 3, 4)  # 4 vertices of tet b
            for i_v_ in qd.static(range(4)):
                i_v = fem_info.elements.el2v_idx[i_ela][i_v_]
                tet_vertices_a[:, i_v_] = fem_state.vertices.pos[i_v, i_b]
                tet_pressures_a[i_v_] = sap_info.fem_pressure[i_v]
            for i_v_ in qd.static(range(4)):
                i_v = fem_info.elements.el2v_idx[i_elb][i_v_]
                tet_vertices_b[:, i_v_] = fem_state.vertices.pos[i_v, i_b]

            polygon_vertices = qd.Matrix.zero(gs.qd_float, 3, 8)  # maximum 8 vertices
            n_polygon_vertices = gs.qd_int(0)
            for i_edge_ in range(4):
                if intersected_edges_a[i_edge_] >= 0:
                    edge = sap_info.tet_edges_idx[intersected_edges_a[i_edge_]]
                    pos_v1 = tet_vertices_a[:, edge[0]]
                    pos_v2 = tet_vertices_a[:, edge[1]]
                    t = distance_a[edge[0]] / (distance_a[edge[0]] - distance_a[edge[1]])
                    polygon_vertices[:, n_polygon_vertices] = pos_v1 + t * (pos_v2 - pos_v1)
                    n_polygon_vertices = n_polygon_vertices + 1
            if not func_clip_polygon_by_tet(polygon_vertices, n_polygon_vertices, tet_vertices_b):
                continue

            # compute centroid and area of the polygon
            total_area = gs.qd_float(0.0)
            total_area_weighted_centroid = qd.Vector.zero(gs.qd_float, 3)
            for i_v_ in range(2, n_polygon_vertices):
                func_accumulate_area_centroid(polygon_vertices, i_v_, total_area, total_area_weighted_centroid)
            if total_area < sap_info.CONTACT_AREA_MIN[None]:
                continue
            centroid = total_area_weighted_centroid / total_area
            barycentric_a = func_tet_barycentric(centroid, tet_vertices_a)
            barycentric_b = func_tet_barycentric(centroid, tet_vertices_b)
            normal = self.contact_candidates.normal[i_cand]
            offset_0 = polygon_vertices[:, 0] - centroid
            tangent_1 = offset_0 / offset_0.norm()
            tangent_2 = normal.cross(tangent_1)

            pressure = barycentric_a.dot(tet_pressures_a)
            grad_a = sap_state.fem_pressure_grad[i_ela, i_b]
            grad_b = sap_state.fem_pressure_grad[i_elb, i_b]
            grad_n_a = grad_a.dot(normal)
            grad_n_b = -grad_b.dot(normal)
            CONTACT_GRAD_RTOL = sap_info.CONTACT_GRAD_RTOL[None]
            # The stiffness of a contact is its area times the pressure gradients of both sides along its normal,
            # harmonically averaged, as for the other hydroelastic contacts. A side whose pressure does not increase
            # into its body along the normal has no stiffness to give.
            if grad_n_a <= CONTACT_GRAD_RTOL * grad_a.norm() or grad_n_b <= CONTACT_GRAD_RTOL * grad_b.norm():
                continue
            grad_n = 1.0 / (1.0 / grad_n_a + 1.0 / grad_n_b)  # harmonic average
            # FIXME This is an approximated value, different from Drake, which actually calculates the distance
            phi0 = -pressure / grad_n
            if phi0 > sap_info.CONTACT_SEPARATION_MAX[None]:
                continue

            i_c = func_add_slot(
                i_b,
                self.contact_pairs.n_pairs,
                self.contact_pairs.n_pairs_batch,
                max_slots=self.contact_pairs.env_idx.shape[0] // n_envs,
                code=SAP_ERROR_CODE.OVERFLOW_CONTACTS,
                errno=errno,
            )
            if i_c >= 0:
                self.contact_pairs.env_idx[i_c] = i_b
                self.contact_pairs.normal[i_c] = normal
                self.contact_pairs.tangent_1[i_c] = tangent_1
                self.contact_pairs.tangent_2[i_c] = tangent_2
                n_elements = fem_info.elements.V.shape[0]
                self.contact_pairs.key[i_c] = qd.u64(i_ela) * qd.u64(n_elements) + qd.u64(i_elb)
                self.contact_pairs.tet_a_idx[i_c] = i_ela
                self.contact_pairs.tet_b_idx[i_c] = i_elb
                self.contact_pairs.barycentric_a[i_c] = barycentric_a
                self.contact_pairs.barycentric_b[i_c] = barycentric_b
                self.contact_pairs.contact_pos[i_c] = centroid
                self.contact_pairs.contact_info.stiffness[i_c] = total_area * grad_n
                self.contact_pairs.contact_info.phi0[i_c] = phi0
                self.contact_pairs.contact_info.mu[i_c] = qd.sqrt(
                    fem_info.elements.friction_mu[i_ela] * fem_info.elements.friction_mu[i_elb]
                )

    @qd.func
    def func_fem_corner_vertex(self, i_con: int, i_corner: int, fem_info: FEMInfo):
        """Return the FEM vertex at a corner of a contact pair, the corners of its second tet last."""
        i_el = self.contact_pairs.tet_a_idx[i_con]
        if i_corner >= 4:
            i_el = self.contact_pairs.tet_b_idx[i_con]
        return fem_info.elements.el2v_idx[i_el][i_corner % 4]

    @qd.func
    def func_fem_corner_weight(self, i_con: int, i_corner: int):
        """Return the weight of the velocity of a corner in the velocity of its contact pair."""
        w = gs.qd_float(0.0)
        if i_corner < 4:
            w = self.contact_pairs.barycentric_a[i_con][i_corner]
        else:
            w = -self.contact_pairs.barycentric_b[i_con][i_corner - 4]
        return w

    @qd.func
    def func_compute_Jx(
        self,
        i_con: int,
        x_fem: qd.Tensor,
        x_rigid: qd.Tensor,
        dofs_state: DofsState,
        links_state: LinksState,
        fem_info: FEMInfo,
        links_info: LinksInfo,
        sap_config: qd.template(),
    ):
        i_b = self.contact_pairs.env_idx[i_con]
        i_ela = self.contact_pairs.tet_a_idx[i_con]
        i_elb = self.contact_pairs.tet_b_idx[i_con]
        Jx = qd.Vector.zero(gs.qd_float, 3)
        for i_v_ in qd.static(range(4)):
            i_v = fem_info.elements.el2v_idx[i_ela][i_v_]
            Jx = Jx + self.contact_pairs.barycentric_a[i_con][i_v_] * x_fem[i_v, i_b]
        for i_v_ in qd.static(range(4)):
            i_v = fem_info.elements.el2v_idx[i_elb][i_v_]
            Jx = Jx - self.contact_pairs.barycentric_b[i_con][i_v_] * x_fem[i_v, i_b]
        return self.func_contact_frame(i_con).transpose() @ Jx

    @qd.func
    def func_coarse_hessian(self, i_con: int, i_side: int, sap_state: SAPState, fem_info: FEMInfo, sap_info: SAPInfo):
        """
        Return the FEM entity of a side of a contact pair and the Hessian of the pair restricted to its rigid motions.

        A contact of an entity with itself leaves its rigid motions free, both sides moving with them, which the entity
        -1 stands for.
        """
        i_ela = self.contact_pairs.tet_a_idx[i_con]
        i_elb = self.contact_pairs.tet_b_idx[i_con]
        i_va = fem_info.elements.el2v_idx[i_ela][0]
        i_vb = fem_info.elements.el2v_idx[i_elb][0]
        i_v = qd.select(i_side == 0, i_va, i_vb)
        i_e, H = func_fem_coarse_contact_hessian(
            i_v,
            self.contact_pairs.env_idx[i_con],
            self.contact_pairs.contact_pos[i_con],
            self.func_contact_frame(i_con),
            self.contact_pairs.contact_info.G[i_con],
            sap_state,
            sap_info,
        )
        i_ea = sap_info.fem_vertices_entity_idx[i_va]
        i_eb = sap_info.fem_vertices_entity_idx[i_vb]
        if i_ea == i_eb:
            i_e = -1
        return i_e, H

    @qd.func
    def func_compute_delassus(
        self,
        i_con: int,
        i_lane: int,
        i_d_start: int,
        chains_dof_idx: qd.Tensor,
        chains_LinvTJT: qd.Tensor,
        fem_state: FEMState,
        dofs_state: DofsState,
        links_state: LinksState,
        fem_info: FEMInfo,
        vertex_constraints: FEMVertexConstraints,
        links_info: LinksInfo,
        rigid_info: RigidInfo,
        sap_config: qd.template(),
        max_chain_dofs: int,
    ):
        i_b = self.contact_pairs.env_idx[i_con]
        i_ela = self.contact_pairs.tet_a_idx[i_con]
        i_elb = self.contact_pairs.tet_b_idx[i_con]
        W = qd.Matrix.zero(gs.qd_float, 3, 3)
        for i_v_ in qd.static(range(4)):
            i_v = fem_info.elements.el2v_idx[i_ela][i_v_]
            w = self.contact_pairs.barycentric_a[i_con][i_v_]
            W = W + func_fem_delassus_vertex(i_v, i_b, w, fem_state, fem_info, vertex_constraints)
        for i_v_ in qd.static(range(4)):
            i_v = fem_info.elements.el2v_idx[i_elb][i_v_]
            w = self.contact_pairs.barycentric_b[i_con][i_v_]
            W = W + func_fem_delassus_vertex(i_v, i_b, w, fem_state, fem_info, vertex_constraints)
        frame = self.func_contact_frame(i_con)
        return frame.transpose() @ W @ frame


@qd.data_oriented
class FEMFloorContactHandler(FloorContactMixin, BaseContactHandler):
    """
    Class for handling contact between tetrahedral elements and a floor in a simulation using point contact model.

    It provides methods for detecting contact between tetrahedral elements and the floor and computing contact pairs.
    """

    n_fem_corners = 1

    def __init__(self, simulator: "Simulator", options: SAPCouplerOptions, entities_stiffness: list[float]) -> None:
        fem_solver = simulator.fem_solver
        self.entities = FEMFloorEntities(sizes=dict(fem_entities=len(entities_stiffness)))
        self.entities.stiffness.from_numpy(np.array(entities_stiffness, dtype=gs.np_float))
        # The key of a pair is its vertex
        self.key_bits = max(1, fem_solver.n_vertices - 1).bit_length()
        # Every surface vertex of an entity lying flat may touch the floor
        max_contacts, _ = get_contact_capacities(options, fem_solver.n_surface_elements, 0)
        self.max_contact_pairs_batch = max_contacts * fem_solver.n_envs_
        self.contact_pairs = FEMFloorPairs(
            sizes=dict(envs=fem_solver.n_envs_, contact_pairs_batch=self.max_contact_pairs_batch)
        )

    @qd.func
    def func_detection(
        self,
        fem_state: FEMState,
        free_verts_state: VertsState,
        fixed_verts_state: VertsState,
        geoms_state: GeomsState,
        sap_state: SAPState,
        fem_surface_tet_bvh_state: BVHState,
        fem_info: FEMInfo,
        vertex_constraints: FEMVertexConstraints,
        links_info: LinksInfo,
        verts_info: VertsInfo,
        faces_info: FacesInfo,
        geoms_info: GeomsInfo,
        sap_info: SAPInfo,
        rigid_config: qd.template(),
        sap_config: qd.template(),
        errno: qd.Tensor,
    ):
        n_envs = self.contact_pairs.n_pairs.shape[0]
        self.contact_pairs.n_pairs_batch[None] = 0
        for i_v_, i_b in qd.ndrange(
            fem_info.surface_vertices_idx.shape[0], n_envs, axes=qd.static(eoa(geoms_state.pos))
        ):
            i_v = fem_info.surface_vertices_idx[i_v_]
            pos_v = fem_state.vertices.pos[i_v, i_b]
            i_g = sap_info.ground_geom_idx[None]
            distance = pos_v.z - geoms_state.pos[i_g, i_b].z
            has_constraints = vertex_constraints.n_constraints[i_b] > 0
            if distance > 0.0 or not func_is_vertex_free(i_v, i_b, has_constraints, vertex_constraints):
                continue
            i_c = func_add_slot(
                i_b,
                self.contact_pairs.n_pairs,
                self.contact_pairs.n_pairs_batch,
                max_slots=self.contact_pairs.env_idx.shape[0] // n_envs,
                code=SAP_ERROR_CODE.OVERFLOW_CONTACTS,
                errno=errno,
            )
            if i_c >= 0:
                i_e = sap_info.fem_vertices_entity_idx[i_v]
                self.contact_pairs.env_idx[i_c] = i_b
                self.contact_pairs.key[i_c] = qd.u64(i_v)
                self.contact_pairs.vertex_idx[i_c] = i_v
                self.contact_pairs.contact_pos[i_c] = pos_v
                self.contact_pairs.contact_info.stiffness[i_c] = (
                    self.entities.stiffness[i_e] * fem_info.surface_vertices_mass[i_v_]
                )
                self.contact_pairs.contact_info.phi0[i_c] = distance
                self.contact_pairs.contact_info.mu[i_c] = fem_info.vertices.friction_mu[i_v]

    @qd.func
    def func_fem_corner_vertex(self, i_con: int, i_corner: int, fem_info: FEMInfo):
        """Return the FEM vertex of a contact pair."""
        return self.contact_pairs.vertex_idx[i_con]

    @qd.func
    def func_fem_corner_weight(self, i_con: int, i_corner: int):
        """Return the weight of the velocity of the vertex in the velocity of its contact pair."""
        return gs.qd_float(1.0)

    @qd.func
    def func_compute_Jx(
        self,
        i_con: int,
        x_fem: qd.Tensor,
        x_rigid: qd.Tensor,
        dofs_state: DofsState,
        links_state: LinksState,
        fem_info: FEMInfo,
        links_info: LinksInfo,
        sap_config: qd.template(),
    ):
        i_v = self.contact_pairs.vertex_idx[i_con]
        i_b = self.contact_pairs.env_idx[i_con]
        return x_fem[i_v, i_b]

    @qd.func
    def func_coarse_hessian(self, i_con: int, i_side: int, sap_state: SAPState, fem_info: FEMInfo, sap_info: SAPInfo):
        """Return the FEM entity and the Hessian restricted to its rigid motions of a contact pair."""
        return func_fem_coarse_contact_hessian(
            self.contact_pairs.vertex_idx[i_con],
            self.contact_pairs.env_idx[i_con],
            self.contact_pairs.contact_pos[i_con],
            qd.Matrix.identity(gs.qd_float, 3),
            self.contact_pairs.contact_info.G[i_con],
            sap_state,
            sap_info,
        )

    @qd.func
    def func_compute_delassus(
        self,
        i_con: int,
        i_lane: int,
        i_d_start: int,
        chains_dof_idx: qd.Tensor,
        chains_LinvTJT: qd.Tensor,
        fem_state: FEMState,
        dofs_state: DofsState,
        links_state: LinksState,
        fem_info: FEMInfo,
        vertex_constraints: FEMVertexConstraints,
        links_info: LinksInfo,
        rigid_info: RigidInfo,
        sap_config: qd.template(),
        max_chain_dofs: int,
    ):
        # With floor, J is Identity
        i_v = self.contact_pairs.vertex_idx[i_con]
        i_b = self.contact_pairs.env_idx[i_con]
        return func_fem_delassus_vertex(i_v, i_b, 1.0, fem_state, fem_info, vertex_constraints)


@qd.data_oriented
class RigidFloorContactHandler(FloorContactMixin, RigidContactHandler):
    def __init__(self, simulator: "Simulator", options: SAPCouplerOptions) -> None:
        rigid_solver = simulator.rigid_solver
        # The equalities of the environments, whose dynamic welds and screws to the ground drop the floor contacts of
        # their links, as the collider does (see func_is_link_pair_bound)
        self.equalities_info = rigid_solver.dyn_info.equalities
        self.rigid_info = rigid_solver.rigid_info
        # The key of a pair is its vertex
        self.key_bits = max(1, rigid_solver.n_verts - 1).bit_length()
        # Every vertex of a geom lying flat may touch the floor
        max_contacts, _ = get_contact_capacities(options, rigid_solver.n_free_verts, 0)
        self.max_contact_pairs_batch = max_contacts * rigid_solver.n_envs_
        self.contact_pairs = RigidFloorPairs(
            sizes=dict(envs=rigid_solver.n_envs_, contact_pairs_batch=self.max_contact_pairs_batch)
        )

    @qd.func
    def func_detection(
        self,
        fem_state: FEMState,
        free_verts_state: VertsState,
        fixed_verts_state: VertsState,
        geoms_state: GeomsState,
        sap_state: SAPState,
        fem_surface_tet_bvh_state: BVHState,
        fem_info: FEMInfo,
        vertex_constraints: FEMVertexConstraints,
        links_info: LinksInfo,
        verts_info: VertsInfo,
        faces_info: FacesInfo,
        geoms_info: GeomsInfo,
        sap_info: SAPInfo,
        rigid_config: qd.template(),
        sap_config: qd.template(),
        errno: qd.Tensor,
    ):
        n_envs = self.contact_pairs.n_pairs.shape[0]
        self.contact_pairs.n_pairs_batch[None] = 0
        for i_v, i_b in qd.ndrange(verts_info.is_fixed.shape[0], n_envs, axes=qd.static(eoa(free_verts_state.pos))):
            if verts_info.is_fixed[i_v]:
                continue
            i_g = verts_info.geom_idx[i_v]
            i_l = geoms_info.link_idx[i_g]
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            # Leave out the geoms of the variants the environment does not carry (see func_update_geoms)
            if not (links_info.geom_start[I_l] <= i_g < links_info.geom_end[I_l]):
                continue
            # Leave out the geoms whose collision mask rules out the ground, as the rigid collider does
            i_g_ground = sap_info.ground_geom_idx[None]
            if (geoms_info.contype[i_g] & geoms_info.conaffinity[i_g_ground]) == 0 and (
                geoms_info.contype[i_g_ground] & geoms_info.conaffinity[i_g]
            ) == 0:
                continue
            i_l_ground = geoms_info.link_idx[i_g_ground]
            if func_is_link_pair_bound(i_l, i_l_ground, i_b, self.equalities_info, self.rigid_info):
                continue
            i_v_state = verts_info.verts_state_idx[i_v]
            pos_v = free_verts_state.pos[i_v_state, i_b]
            distance = pos_v.z - geoms_state.pos[i_g_ground, i_b].z
            if distance > 0.0:
                continue
            i_c = func_add_slot(
                i_b,
                self.contact_pairs.n_pairs,
                self.contact_pairs.n_pairs_batch,
                max_slots=self.contact_pairs.env_idx.shape[0] // n_envs,
                code=SAP_ERROR_CODE.OVERFLOW_CONTACTS,
                errno=errno,
            )
            if i_c >= 0:
                self.contact_pairs.env_idx[i_c] = i_b
                self.contact_pairs.key[i_c] = qd.u64(i_v)
                self.contact_pairs.link_idx[i_c] = i_l
                self.contact_pairs.contact_pos[i_c] = pos_v
                self.contact_pairs.contact_info.stiffness[i_c] = sap_info.RIGID_FLOOR_VERT_STIFFNESS[None]
                self.contact_pairs.contact_info.phi0[i_c] = distance
                self.contact_pairs.contact_info.mu[i_c] = geoms_info.coup_friction[i_g]


@qd.data_oriented
class RigidFEMContactHandler(GeomsTreeMixin, RigidContactHandler):
    """
    Class for handling contact between rigid triangles and FEM tets in a simulation using hydroelastic model.

    The velocity of a contact is the one of the FEM side relative to the rigid side.
    """

    has_candidates = True
    has_query = True
    n_fem_corners = 4
    rigid_sides_sign = (-1.0,)

    def __init__(self, simulator: "Simulator", options: SAPCouplerOptions, ground_geom_idx: int) -> None:
        fem_solver = simulator.fem_solver
        rigid_solver = simulator.rigid_solver
        # The key of a pair is its rigid face and its FEM tet
        self.key_bits = max(1, rigid_solver.n_faces - 1).bit_length() + max(1, fem_solver.n_elements - 1).bit_length()
        # Each pair of a triangle of a geom and a surface tet gives one candidate and one contact at most
        n_pairs_max = rigid_solver.n_faces * fem_solver.n_surface_elements
        max_contacts, max_candidates = get_contact_capacities(options, n_pairs_max, n_pairs_max)
        self.max_contact_candidates_batch = max_candidates * fem_solver.n_envs_
        self.contact_candidates = RigidFEMCandidates(
            sizes=dict(envs=fem_solver.n_envs_, contact_candidates_batch=self.max_contact_candidates_batch)
        )
        self.max_contact_pairs_batch = max_contacts * fem_solver.n_envs_
        self.contact_pairs = RigidFEMPairs(
            sizes=dict(envs=fem_solver.n_envs_, contact_pairs_batch=self.max_contact_pairs_batch)
        )

        # The tree of the geoms of each environment but the ground, which the floor contacts hold (see
        # FloorContactMixin), and the pairs of a surface tet and a triangle that the tets of each environment find
        # through it in the tree of the mesh of each geom.
        self.geoms_bvh_state, self.geoms_bvh_config = get_bvh_data(fem_solver.n_envs_, rigid_solver.n_geoms)
        self.excluded_geom_idx = ground_geom_idx
        self.broad_pairs = BVHQueryResults(
            sizes=dict(query_results=self.max_contact_candidates_batch, bvh_trees=fem_solver.n_envs_)
        )
        # The tets crossing the plane of a triangle alone take a result, as the candidates of the pairs require. The
        # triangles of each collision geom make a mesh in the frame of the geom.
        dyn_info = rigid_solver.dyn_info
        faces_range = tuple((geom.face_start, geom.face_end) for geom in rigid_solver.geoms)
        self.query = InstancesQuery(
            RigidFacesQuery(
                self.broad_pairs,
                fem_solver.fem_state,
                rigid_solver.dyn_state.free_verts,
                rigid_solver.dyn_state.fixed_verts,
                fem_solver.fem_info,
                rigid_solver.dyn_info.verts,
                rigid_solver.dyn_info.faces,
            ),
            get_meshes_trees(rigid_solver, dyn_info.verts.init_pos, dyn_info.faces.verts_idx, faces_range),
            rigid_solver.dyn_state.geoms,
        )

    @qd.func
    def func_detection(
        self,
        fem_state: FEMState,
        free_verts_state: VertsState,
        fixed_verts_state: VertsState,
        geoms_state: GeomsState,
        sap_state: SAPState,
        fem_surface_tet_bvh_state: BVHState,
        fem_info: FEMInfo,
        vertex_constraints: FEMVertexConstraints,
        links_info: LinksInfo,
        verts_info: VertsInfo,
        faces_info: FacesInfo,
        geoms_info: GeomsInfo,
        sap_info: SAPInfo,
        rigid_config: qd.template(),
        sap_config: qd.template(),
        errno: qd.Tensor,
    ):
        n_envs = self.contact_candidates.n_candidates.shape[0]
        self.broad_pairs.n_results[0] = 0
        func_bvh_query_leaves(fem_surface_tet_bvh_state.leaves, self.geoms_bvh_state.tree, self.query)
        func_flag_broad_pairs_overflow(self.broad_pairs, errno)

        # The candidates, the pairs of a rigid triangle and a FEM surface tet crossing its plane
        self.contact_candidates.n_candidates_batch[None] = 0
        for i_pair in range(self.broad_pairs.n_results[0]):
            i_b, i_f, i_el_ = self.broad_pairs.triplets_idx[i_pair]
            i_el = fem_info.surface_elements_idx[i_el_]
            i_g = faces_info.geom_idx[i_f]
            i_l = geoms_info.link_idx[i_g]
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            if links_info.is_fixed[I_l] and not func_is_fem_element_free(i_el, i_b, fem_info, vertex_constraints):
                continue

            verts_idx = qd.Vector.zero(gs.qd_int, 3)
            tri_vertices = qd.Matrix.zero(gs.qd_float, 3, 3)
            for i_v_ in qd.static(range(3)):
                i_vb = faces_info.verts_idx[i_f][i_v_]
                i_vb_state = verts_info.verts_state_idx[i_vb]
                if verts_info.is_fixed[i_vb]:
                    tri_vertices[:, i_v_] = fixed_verts_state.pos[i_vb_state]
                else:
                    tri_vertices[:, i_v_] = free_verts_state.pos[i_vb_state, i_b]
                verts_idx[i_v_] = i_vb
            pos_v1, pos_v2, pos_v3 = tri_vertices[:, 0], tri_vertices[:, 1], tri_vertices[:, 2]

            edge_1 = pos_v2 - pos_v1
            edge_2 = pos_v3 - pos_v1
            edges_cross = edge_1.cross(edge_2)
            magnitude = edges_cross.norm()
            # A triangle is degenerate when the sine of its angle at its first vertex is round-off
            if magnitude <= sap_info.PRECISION[None] * edge_1.norm() * edge_2.norm():
                continue
            normal = edges_cross / magnitude
            grad_a = sap_state.fem_pressure_grad[i_el, i_b]
            if grad_a.dot(normal) <= sap_info.CONTACT_GRAD_RTOL[None] * grad_a.norm():
                continue

            intersection_code = qd.int32(0)
            for i_v_ in qd.static(range(4)):
                i_va = fem_info.elements.el2v_idx[i_el][i_v_]
                if (fem_state.vertices.pos[i_va, i_b] - pos_v1).dot(normal) > 0.0:
                    intersection_code |= 1 << i_v_
            if intersection_code == 0 or intersection_code == 15:
                continue

            i_cand = func_add_slot(
                i_b,
                self.contact_candidates.n_candidates,
                self.contact_candidates.n_candidates_batch,
                max_slots=self.contact_candidates.env_idx.shape[0] // n_envs,
                code=SAP_ERROR_CODE.OVERFLOW_CONTACT_CANDIDATES,
                errno=errno,
            )
            if i_cand >= 0:
                self.contact_candidates.env_idx[i_cand] = i_b
                self.contact_candidates.normal[i_cand] = normal
                self.contact_candidates.x[i_cand] = pos_v1
                self.contact_candidates.tet_a_idx[i_cand] = i_el
                self.contact_candidates.face_b_idx[i_cand] = i_f
                self.contact_candidates.verts_b_idx[i_cand] = verts_idx

        # The pairs, the triangle clipped by the tet. Intersection code reference:
        # https://github.com/RobotLocomotion/drake/blob/49ab120ec6f5981484918daa821fc7101e10ebc6/geometry/proximity/mesh_intersection.cc
        self.contact_pairs.n_pairs_batch[None] = 0
        for i_cand in range(self.contact_candidates.n_candidates_batch[None]):
            i_b = self.contact_candidates.env_idx[i_cand]
            i_el = self.contact_candidates.tet_a_idx[i_cand]

            tet_vertices = qd.Matrix.zero(gs.qd_float, 3, 4)  # 4 vertices of the tet
            tet_pressures = qd.Vector.zero(gs.qd_float, 4)  # pressures at the vertices of the tet
            polygon_vertices = qd.Matrix.zero(gs.qd_float, 3, 7)  # maximum 7 vertices
            for i_v_ in qd.static(range(3)):
                i_vb = self.contact_candidates.verts_b_idx[i_cand][i_v_]
                i_vb_state = verts_info.verts_state_idx[i_vb]
                if verts_info.is_fixed[i_vb]:
                    polygon_vertices[:, i_v_] = fixed_verts_state.pos[i_vb_state]
                else:
                    polygon_vertices[:, i_v_] = free_verts_state.pos[i_vb_state, i_b]
            for i_v_ in qd.static(range(4)):
                i_va = fem_info.elements.el2v_idx[i_el][i_v_]
                tet_vertices[:, i_v_] = fem_state.vertices.pos[i_va, i_b]
                tet_pressures[i_v_] = sap_info.fem_pressure[i_va]
            n_polygon_vertices = gs.qd_int(3)
            if not func_clip_polygon_by_tet(polygon_vertices, n_polygon_vertices, tet_vertices):
                continue

            total_area = gs.qd_float(0.0)
            total_area_weighted_centroid = qd.Vector.zero(gs.qd_float, 3)
            for i_v_ in range(2, n_polygon_vertices):
                func_accumulate_area_centroid(polygon_vertices, i_v_, total_area, total_area_weighted_centroid)
            if total_area < sap_info.CONTACT_AREA_MIN[None]:
                continue
            centroid = total_area_weighted_centroid / total_area
            barycentric_a = func_tet_barycentric(centroid, tet_vertices)
            normal = self.contact_candidates.normal[i_cand]
            tangent_1 = (polygon_vertices[:, 0] - centroid).normalized()
            tangent_2 = normal.cross(tangent_1)
            grad_n_b = sap_info.hydroelastic_stiffness[None]
            grad_a = sap_state.fem_pressure_grad[i_el, i_b]
            grad_n_a = grad_a.dot(normal)
            pressure = barycentric_a.dot(tet_pressures)
            if grad_n_a <= sap_info.CONTACT_GRAD_RTOL[None] * grad_a.norm():
                continue
            # TODO: The published hydroelastic model treats the rigid side as infinitely stiff (the FEM gradient alone).
            # Also, 'hydroelastic_stiffness' is a pressure gradient here but a modulus in the rigid pressure fields.
            grad_n = grad_n_a * grad_n_b / (grad_n_b + grad_n_a)  # harmonic average
            i_vb = self.contact_candidates.verts_b_idx[i_cand][0]
            i_g = verts_info.geom_idx[i_vb]
            i_c = func_add_slot(
                i_b,
                self.contact_pairs.n_pairs,
                self.contact_pairs.n_pairs_batch,
                max_slots=self.contact_pairs.env_idx.shape[0] // n_envs,
                code=SAP_ERROR_CODE.OVERFLOW_CONTACTS,
                errno=errno,
            )
            if i_c >= 0:
                self.contact_pairs.env_idx[i_c] = i_b
                self.contact_pairs.normal[i_c] = normal
                self.contact_pairs.tangent_1[i_c] = tangent_1
                self.contact_pairs.tangent_2[i_c] = tangent_2
                n_elements = fem_info.elements.V.shape[0]
                i_f = self.contact_candidates.face_b_idx[i_cand]
                self.contact_pairs.key[i_c] = qd.u64(i_f) * qd.u64(n_elements) + qd.u64(i_el)
                self.contact_pairs.tet_a_idx[i_c] = i_el
                self.contact_pairs.barycentric_a[i_c] = barycentric_a
                self.contact_pairs.link_idx[i_c] = geoms_info.link_idx[i_g]
                self.contact_pairs.contact_pos[i_c] = centroid
                self.contact_pairs.contact_info.stiffness[i_c] = total_area * grad_n
                self.contact_pairs.contact_info.phi0[i_c] = -pressure / grad_n
                self.contact_pairs.contact_info.mu[i_c] = qd.sqrt(
                    fem_info.elements.friction_mu[i_el] * geoms_info.coup_friction[i_g]
                )

    @qd.func
    def func_fem_corner_vertex(self, i_con: int, i_corner: int, fem_info: FEMInfo):
        """Return the FEM vertex at a corner of the tet of a contact pair."""
        i_el = self.contact_pairs.tet_a_idx[i_con]
        return fem_info.elements.el2v_idx[i_el][i_corner]

    @qd.func
    def func_fem_corner_weight(self, i_con: int, i_corner: int):
        """Return the weight of the velocity of a corner in the velocity of its contact pair."""
        return self.contact_pairs.barycentric_a[i_con][i_corner]

    @qd.func
    def func_compute_delassus(
        self,
        i_con: int,
        i_lane: int,
        i_d_start: int,
        chains_dof_idx: qd.Tensor,
        chains_LinvTJT: qd.Tensor,
        fem_state: FEMState,
        dofs_state: DofsState,
        links_state: LinksState,
        fem_info: FEMInfo,
        vertex_constraints: FEMVertexConstraints,
        links_info: LinksInfo,
        rigid_info: RigidInfo,
        sap_config: qd.template(),
        max_chain_dofs: int,
    ):
        i_b = self.contact_pairs.env_idx[i_con]
        W = func_link_point_delassus(
            self.contact_pairs.link_idx[i_con],
            -1,
            i_b,
            i_lane,
            i_d_start,
            self.contact_pairs.contact_pos[i_con],
            chains_dof_idx,
            chains_LinvTJT,
            dofs_state,
            links_state,
            links_info,
            rigid_info,
            sap_config,
            max_chain_dofs,
            mode=0,
        )
        i_el = self.contact_pairs.tet_a_idx[i_con]
        for i_v_ in qd.static(range(4)):
            i_v = fem_info.elements.el2v_idx[i_el][i_v_]
            w = self.contact_pairs.barycentric_a[i_con][i_v_]
            W = W + func_fem_delassus_vertex(i_v, i_b, w, fem_state, fem_info, vertex_constraints)
        frame = self.func_contact_frame(i_con)
        return frame.transpose() @ W @ frame

    @qd.func
    def func_compute_Jx(
        self,
        i_con: int,
        x_fem: qd.Tensor,
        x_rigid: qd.Tensor,
        dofs_state: DofsState,
        links_state: LinksState,
        fem_info: FEMInfo,
        links_info: LinksInfo,
        sap_config: qd.template(),
    ):
        i_b = self.contact_pairs.env_idx[i_con]
        i_el = self.contact_pairs.tet_a_idx[i_con]
        Jx = qd.Vector.zero(gs.qd_float, 3)
        for i_v_ in qd.static(range(4)):
            i_v = fem_info.elements.el2v_idx[i_el][i_v_]
            Jx = Jx + self.contact_pairs.barycentric_a[i_con][i_v_] * x_fem[i_v, i_b]
        Jx_rigid, _ = func_link_point_jacobian_product(
            self.contact_pairs.link_idx[i_con],
            i_b,
            self.contact_pairs.contact_pos[i_con],
            x_rigid,
            dofs_state,
            links_state,
            links_info,
            sap_config,
        )
        Jx = Jx - Jx_rigid
        return self.func_contact_frame(i_con).transpose() @ Jx

    @qd.func
    def func_coarse_hessian(self, i_con: int, i_side: int, sap_state: SAPState, fem_info: FEMInfo, sap_info: SAPInfo):
        """Return the FEM entity and the Hessian restricted to its rigid motions of a contact pair."""
        i_el = self.contact_pairs.tet_a_idx[i_con]
        i_v = fem_info.elements.el2v_idx[i_el][0]
        return func_fem_coarse_contact_hessian(
            i_v,
            self.contact_pairs.env_idx[i_con],
            self.contact_pairs.contact_pos[i_con],
            self.func_contact_frame(i_con),
            self.contact_pairs.contact_info.G[i_con],
            sap_state,
            sap_info,
        )


@qd.data_oriented
class RigidRigidContactHandler(GeomsTreeMixin, RigidContactHandler):
    """The contacts between rigid geoms, through the hydroelastic pressure fields of their tets."""

    has_candidates = True
    has_query = True
    n_rigid_sides = 2
    rigid_sides_sign = (1.0, -1.0)

    def __init__(
        self,
        simulator: "Simulator",
        options: SAPCouplerOptions,
        n_rigid_volume_elems: int,
        rigid_volumes: list[RigidVolume],
        geom_pair_idx: np.ndarray,
    ) -> None:
        rigid_solver = simulator.rigid_solver
        # The key of a pair is its two tets
        self.key_bits = 2 * max(1, n_rigid_volume_elems - 1).bit_length()
        # Each pair of tets of two geoms that may collide gives one candidate and one contact at most
        geoms_n_tets = np.zeros(rigid_solver.n_geoms, dtype=gs.np_int)
        for volume in rigid_volumes:
            geoms_n_tets[volume.geom_idx] = len(volume.elems)
        geoms_is_pair = geom_pair_idx >= 0
        n_pairs_max = int(np.triu(np.outer(geoms_n_tets, geoms_n_tets) * geoms_is_pair, k=1).sum())
        max_contacts, max_candidates = get_contact_capacities(options, n_pairs_max, n_pairs_max)
        self.max_contact_candidates_batch = max_candidates * rigid_solver.n_envs_
        self.contact_candidates = RigidRigidCandidates(
            sizes=dict(envs=rigid_solver.n_envs_, contact_candidates_batch=self.max_contact_candidates_batch)
        )

        self.max_contact_pairs_batch = max_contacts * rigid_solver.n_envs_
        self.contact_pairs = RigidRigidPairs(
            sizes=dict(envs=rigid_solver.n_envs_, contact_pairs_batch=self.max_contact_pairs_batch)
        )

        # The tets of the geoms, the first elements of the rigid volumes, in the frame of their geom, a tree per
        # distinct mesh, and the tree of the geoms of each environment.
        geoms_volume = {volume.geom_idx: volume for volume in rigid_volumes}
        geoms_tet_start = np.cumsum(geoms_n_tets) - geoms_n_tets
        geoms_tets = [
            geoms_volume[i_g].verts[geoms_volume[i_g].elems] if i_g in geoms_volume else np.zeros((0, 4, 3))
            for i_g in range(rigid_solver.n_geoms)
        ]
        tets_instances = build_packed_instances(
            geoms_tet_start.tolist(),
            [tets.min(axis=1) for tets in geoms_tets],
            [tets.max(axis=1) for tets in geoms_tets],
        )
        self.rigid_geoms = RigidRigidGeoms(
            sizes=dict(rigid_rigid_tets=int(geoms_n_tets.sum()), geoms=rigid_solver.n_geoms)
        )
        self.rigid_geoms.tets_geom_idx.from_numpy(
            np.repeat(np.arange(rigid_solver.n_geoms, dtype=gs.np_int), geoms_n_tets)
        )
        self.rigid_geoms.geoms_is_pair.from_numpy(geoms_is_pair)
        self.geoms_bvh_state, self.geoms_bvh_config = get_bvh_data(rigid_solver.n_envs_, rigid_solver.n_geoms)
        self.excluded_geom_idx = -1
        self.broad_pairs = BVHQueryResults(
            sizes=dict(query_results=self.max_contact_candidates_batch, bvh_trees=rigid_solver.n_envs_)
        )
        self.query = InstancesQuery(
            RigidTetsQuery(
                self.broad_pairs,
                self.rigid_geoms,
                rigid_solver.dyn_info.geoms,
                rigid_solver.dyn_info.equalities,
                rigid_solver.rigid_info,
            ),
            tets_instances,
            rigid_solver.dyn_state.geoms,
        )

    @qd.func
    def func_detection(
        self,
        fem_state: FEMState,
        free_verts_state: VertsState,
        fixed_verts_state: VertsState,
        geoms_state: GeomsState,
        sap_state: SAPState,
        fem_surface_tet_bvh_state: BVHState,
        fem_info: FEMInfo,
        vertex_constraints: FEMVertexConstraints,
        links_info: LinksInfo,
        verts_info: VertsInfo,
        faces_info: FacesInfo,
        geoms_info: GeomsInfo,
        sap_info: SAPInfo,
        rigid_config: qd.template(),
        sap_config: qd.template(),
        errno: qd.Tensor,
    ):
        n_envs = self.contact_candidates.n_candidates.shape[0]
        # The tets of each geom against the tets of the lower geoms it may collide with, in their frame
        self.broad_pairs.n_results[0] = 0
        for i_b, i_el in qd.ndrange(n_envs, self.rigid_geoms.tets_geom_idx.shape[0]):
            verts = qd.Matrix.zero(gs.qd_float, 4, 3)
            for i_v_ in qd.static(range(4)):
                i_v = sap_info.rigid_volume_el2v_idx[i_el][i_v_]
                verts[i_v_, :] = sap_state.rigid_volume_verts[i_v, i_b]
            aabb_min = qd.Vector(
                [qd.min(verts[0, i], verts[1, i], verts[2, i], verts[3, i]) for i in qd.static(range(3))]
            )
            aabb_max = qd.Vector(
                [qd.max(verts[0, i], verts[1, i], verts[2, i], verts[3, i]) for i in qd.static(range(3))]
            )
            func_bvh_traverse(
                i_b,
                i_el,
                i_node_root=0,
                leaf_offset=self.geoms_bvh_state.tree.leaves_idx.shape[1] - 1,
                leaf_base=0,
                query=self.query.Query(verts=verts, aabb_min=aabb_min, aabb_max=aabb_max),
                bound=0.0,
                tree=self.geoms_bvh_state.tree,
                visitor=self.query,
            )
        func_flag_broad_pairs_overflow(self.broad_pairs, errno)

        # The candidates, the pairs of tets crossing their equal-pressure plane
        self.contact_candidates.n_candidates_batch[None] = 0
        for i_pair in range(self.broad_pairs.n_results[0]):
            i_b, i_ela, i_elb = self.broad_pairs.triplets_idx[i_pair]
            i_va = sap_info.rigid_volume_el2v_idx[i_ela][0]
            i_vb = sap_info.rigid_volume_el2v_idx[i_elb][0]
            is_valid, normal, pos = func_equal_pressure_plane(
                sap_state.rigid_volume_verts[i_va, i_b],
                sap_state.rigid_volume_verts[i_vb, i_b],
                sap_state.rigid_pressure_grad[i_ela, i_b],
                sap_state.rigid_pressure_grad[i_elb, i_b],
                sap_info.rigid_pressure[i_va],
                sap_info.rigid_pressure[i_vb],
                sap_info.CONTACT_GRAD_RTOL[None],
            )
            if not is_valid:
                continue

            intersection_code_a = qd.int32(0)
            distance_a = qd.Vector.zero(gs.qd_float, 4)
            intersection_code_b = qd.int32(0)
            for i_v_ in qd.static(range(4)):
                i_v = sap_info.rigid_volume_el2v_idx[i_ela][i_v_]
                distance_a[i_v_] = (sap_state.rigid_volume_verts[i_v, i_b] - pos).dot(normal)  # signed distance
                if distance_a[i_v_] > 0.0:
                    intersection_code_a |= 1 << i_v_
            for i_v_ in qd.static(range(4)):
                i_v = sap_info.rigid_volume_el2v_idx[i_elb][i_v_]
                if (sap_state.rigid_volume_verts[i_v, i_b] - pos).dot(normal) > 0.0:
                    intersection_code_b |= 1 << i_v_
            # Fast check for whether both tets intersect with the plane
            if (
                intersection_code_a == 0
                or intersection_code_b == 0
                or intersection_code_a == 15
                or intersection_code_b == 15
            ):
                continue
            i_cand = func_add_slot(
                i_b,
                self.contact_candidates.n_candidates,
                self.contact_candidates.n_candidates_batch,
                max_slots=self.contact_candidates.env_idx.shape[0] // n_envs,
                code=SAP_ERROR_CODE.OVERFLOW_CONTACT_CANDIDATES,
                errno=errno,
            )
            if i_cand >= 0:
                self.contact_candidates.env_idx[i_cand] = i_b
                self.contact_candidates.normal[i_cand] = normal
                self.contact_candidates.x[i_cand] = pos
                self.contact_candidates.tet_a_idx[i_cand] = i_ela
                self.contact_candidates.intersection_code_a[i_cand] = intersection_code_a
                self.contact_candidates.distance_a[i_cand] = distance_a
                self.contact_candidates.tet_b_idx[i_cand] = i_elb

        # The pairs, the polygon of the plane in tet a clipped by tet b
        self.contact_pairs.n_pairs_batch[None] = 0
        for i_cand in range(self.contact_candidates.n_candidates_batch[None]):
            i_b = self.contact_candidates.env_idx[i_cand]
            i_ela = self.contact_candidates.tet_a_idx[i_cand]
            i_elb = self.contact_candidates.tet_b_idx[i_cand]
            distance_a = self.contact_candidates.distance_a[i_cand]
            intersection_code_a = self.contact_candidates.intersection_code_a[i_cand]
            intersected_edges_a = sap_info.marching_tets_edges_idx[intersection_code_a]
            tet_vertices_a = qd.Matrix.zero(gs.qd_float, 3, 4)  # 4 vertices of tet a
            tet_pressures_a = qd.Vector.zero(gs.qd_float, 4)  # pressures at the vertices of tet a
            tet_vertices_b = qd.Matrix.zero(gs.qd_float, 3, 4)  # 4 vertices of tet b
            for i_v_ in qd.static(range(4)):
                i_v = sap_info.rigid_volume_el2v_idx[i_ela][i_v_]
                tet_vertices_a[:, i_v_] = sap_state.rigid_volume_verts[i_v, i_b]
                tet_pressures_a[i_v_] = sap_info.rigid_pressure[i_v]
            for i_v_ in qd.static(range(4)):
                i_v = sap_info.rigid_volume_el2v_idx[i_elb][i_v_]
                tet_vertices_b[:, i_v_] = sap_state.rigid_volume_verts[i_v, i_b]

            polygon_vertices = qd.Matrix.zero(gs.qd_float, 3, 8)  # maximum 8 vertices
            n_polygon_vertices = gs.qd_int(0)
            for i_edge_ in range(4):
                if intersected_edges_a[i_edge_] >= 0:
                    edge = sap_info.tet_edges_idx[intersected_edges_a[i_edge_]]
                    pos_v1 = tet_vertices_a[:, edge[0]]
                    pos_v2 = tet_vertices_a[:, edge[1]]
                    t = distance_a[edge[0]] / (distance_a[edge[0]] - distance_a[edge[1]])
                    polygon_vertices[:, n_polygon_vertices] = pos_v1 + t * (pos_v2 - pos_v1)
                    n_polygon_vertices = n_polygon_vertices + 1
            if not func_clip_polygon_by_tet(polygon_vertices, n_polygon_vertices, tet_vertices_b):
                continue

            # compute centroid and area of the polygon
            total_area = gs.qd_float(0.0)
            total_area_weighted_centroid = qd.Vector.zero(gs.qd_float, 3)
            for i_v_ in range(2, n_polygon_vertices):
                func_accumulate_area_centroid(polygon_vertices, i_v_, total_area, total_area_weighted_centroid)
            if total_area < sap_info.CONTACT_AREA_MIN[None]:
                continue
            centroid = total_area_weighted_centroid / total_area
            normal = self.contact_candidates.normal[i_cand]
            offset_0 = polygon_vertices[:, 0] - centroid
            tangent_1 = offset_0 / offset_0.norm()
            tangent_2 = normal.cross(tangent_1)
            grad_a = sap_state.rigid_pressure_grad[i_ela, i_b]
            grad_b = sap_state.rigid_pressure_grad[i_elb, i_b]
            grad_n_a = grad_a.dot(normal)
            grad_n_b = -grad_b.dot(normal)
            CONTACT_GRAD_RTOL = sap_info.CONTACT_GRAD_RTOL[None]
            if grad_n_a <= CONTACT_GRAD_RTOL * grad_a.norm() or grad_n_b <= CONTACT_GRAD_RTOL * grad_b.norm():
                continue
            grad_n = 1.0 / (1.0 / grad_n_a + 1.0 / grad_n_b)  # harmonic average
            barycentric_a = func_tet_barycentric(centroid, tet_vertices_a)
            phi0 = -barycentric_a.dot(tet_pressures_a) / grad_n
            if phi0 > sap_info.CONTACT_SEPARATION_MAX[None]:
                continue
            i_c = func_add_slot(
                i_b,
                self.contact_pairs.n_pairs,
                self.contact_pairs.n_pairs_batch,
                max_slots=self.contact_pairs.env_idx.shape[0] // n_envs,
                code=SAP_ERROR_CODE.OVERFLOW_CONTACTS,
                errno=errno,
            )
            if i_c >= 0:
                i_ga = sap_info.rigid_volume_elems_geom_idx[i_ela]
                i_gb = sap_info.rigid_volume_elems_geom_idx[i_elb]
                self.contact_pairs.env_idx[i_c] = i_b
                n_elements = sap_info.rigid_volume_el2v_idx.shape[0]
                self.contact_pairs.key[i_c] = qd.u64(i_ela) * qd.u64(n_elements) + qd.u64(i_elb)
                self.contact_pairs.normal[i_c] = normal
                self.contact_pairs.tangent_1[i_c] = tangent_1
                self.contact_pairs.tangent_2[i_c] = tangent_2
                self.contact_pairs.contact_pos[i_c] = centroid
                self.contact_pairs.link_a_idx[i_c] = geoms_info.link_idx[i_ga]
                self.contact_pairs.link_b_idx[i_c] = geoms_info.link_idx[i_gb]
                self.contact_pairs.contact_info.stiffness[i_c] = total_area * grad_n
                self.contact_pairs.contact_info.phi0[i_c] = phi0
                self.contact_pairs.contact_info.mu[i_c] = qd.sqrt(geoms_info.friction[i_ga] * geoms_info.friction[i_gb])

    @qd.func
    def func_rigid_side_link(self, i_con: int, i_side: int):
        i_l = self.contact_pairs.link_a_idx[i_con]
        if i_side == 1:
            i_l = self.contact_pairs.link_b_idx[i_con]
        return i_l

    @qd.func
    def func_compute_delassus(
        self,
        i_con: int,
        i_lane: int,
        i_d_start: int,
        chains_dof_idx: qd.Tensor,
        chains_LinvTJT: qd.Tensor,
        fem_state: FEMState,
        dofs_state: DofsState,
        links_state: LinksState,
        fem_info: FEMInfo,
        vertex_constraints: FEMVertexConstraints,
        links_info: LinksInfo,
        rigid_info: RigidInfo,
        sap_config: qd.template(),
        max_chain_dofs: int,
    ):
        frame = self.func_contact_frame(i_con)
        W = func_link_point_delassus(
            self.contact_pairs.link_a_idx[i_con],
            self.contact_pairs.link_b_idx[i_con],
            self.contact_pairs.env_idx[i_con],
            i_lane,
            i_d_start,
            self.contact_pairs.contact_pos[i_con],
            chains_dof_idx,
            chains_LinvTJT,
            dofs_state,
            links_state,
            links_info,
            rigid_info,
            sap_config,
            max_chain_dofs,
            mode=0,
        )
        return frame.transpose() @ W @ frame

    @qd.func
    def func_compute_Jx(
        self,
        i_con: int,
        x_fem: qd.Tensor,
        x_rigid: qd.Tensor,
        dofs_state: DofsState,
        links_state: LinksState,
        fem_info: FEMInfo,
        links_info: LinksInfo,
        sap_config: qd.template(),
    ):
        i_b = self.contact_pairs.env_idx[i_con]
        contact_pos = self.contact_pairs.contact_pos[i_con]
        Jx = qd.Vector.zero(gs.qd_float, 3)
        for i_side in range(2):
            i_l = self.contact_pairs.link_a_idx[i_con]
            sign = 1.0
            if i_side == 1:
                i_l = self.contact_pairs.link_b_idx[i_con]
                sign = -1.0
            Jx_link, _ = func_link_point_jacobian_product(
                i_l, i_b, contact_pos, x_rigid, dofs_state, links_state, links_info, sap_config
            )
            Jx = Jx + sign * Jx_link
        return self.func_contact_frame(i_con).transpose() @ Jx
