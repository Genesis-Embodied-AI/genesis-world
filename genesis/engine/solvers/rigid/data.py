"""The model, state and scratch of the rigid solver."""

from enum import auto

import numpy as np

import quadrants as qd

import genesis as gs
from genesis.engine.solvers.base_solver import ERROR_CODE
from genesis.engine.state_change import StateChange
from genesis.utils.data import ENVS, Config, Data, DataKind, Size, field, is_opted_in, opt_in
from genesis.utils.simt import ExactSums


class RIGID_ERROR_CODE(ERROR_CODE):
    """The error flags of the rigid solver, its collider and its constraint solver (see 'Solver.register_errors')."""

    OVERFLOW_RAW_CONTACTS = auto()
    OVERFLOW_BROAD_PAIRS = auto()
    OVERFLOW_CONTACTS = auto()
    UNSUPPORTED_COLLISION_PAIR = auto()
    INVALID_CONTACT_NAN = auto()
    INVALID_FORCE_NAN = auto()
    INVALID_ACC_NAN = auto()
    OVERFLOW_PLANNER_EXCLUSIONS = auto()
    INVALID_LINE_SEARCH = auto()


QS = Size("qs")
DOFS = Size("dofs")
LINKS = Size("links")
JOINTS = Size("joints")
GEOMS = Size("geoms")
ROOTS = Size("roots")
FIXED_ROOTS = Size("fixed_roots")
TREES = Size("trees")
# The links of every tree level by level, and the children of every link (see trees_levels_links_idx in RigidInfo)
TREES_LEVELS_LINKS = Size("trees_levels_links")
CHILD_LINKS = Size("child_links")
VERTS = Size("verts")
# The groups of geoms whose contacts take the same friction from the pairs of materials (see contact_group_idx)
CONTACT_GROUPS = Size("contact_groups")

# The arrays of the dynamics, which a kinematic-only solver never reads
DYNAMICS = "dynamics"
# The tables of the level sweep (see trees_levels_links_idx)
LEVEL_SWEEP = "level_sweep"
# The scratch of the register-tiled mass factor (see mass_mat_tiled_scratch)
TILED_MASS = "tiled_mass"
# The post-order dof permutation of the CPU sparse skyline path (see dofs_postorder_idx)
SPARSE_SOLVE = "sparse_solve"
# The buffers of the backward pass of the dynamics and of the constraint solve
BACKWARD = "backward"
# The arrays hibernation alone reads, such as the links of the islands and their sleeping flags
HIBERNATION = "hibernation"
# The arrays of the factorizations along the kinematic trees (see dofs_aba_inertia_sqrt)
TREE_FACTOR = "tree_factor"


class RigidInfo(Data, kind=DataKind.CONSTANT):
    """The model parameters of the rigid solver: configuration, mass matrix and kinematic tree and root tables."""

    gravity: qd.Tensor = field((float, 3), shape=(ENVS,), kind=DataKind.INFO, labels=DYNAMICS)
    meaninertia: qd.Tensor = field(float, shape=(ENVS,), kind=DataKind.INFO, labels=DYNAMICS)
    # Awake dofs per env under hibernation, counted down where an island sleeps and up where one wakes. An env at zero
    # skips the passes gated on it. An env at the dof count skips the passes looking for a sleeper (the chain edges and
    # the wake pass of the island build, the pair filter of the broad phase, the contact advection, the inert rows). A
    # dof-less scene pads its dof buffers to one slot and takes the slow path.
    n_awake_dofs: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.STATE)
    qpos0: qd.Tensor = field(float, shape=(QS, ENVS), kind=DataKind.INFO)
    qpos: qd.Tensor = field(float, shape=(QS, ENVS), kind=DataKind.STATE, grad=True, change=StateChange.GEOMETRY)
    qpos_next: qd.Tensor = field(float, shape=(QS, ENVS), kind=DataKind.SCRATCH, grad=True, labels=DYNAMICS)
    geoms_AABB0: qd.Tensor = field((float, 3), shape=(GEOMS, 8), labels=DYNAMICS)
    # Stored reversed under the cooperative constraint kernels (see RigidData), i_d innermost, for their readers
    # striding i_d across lanes. The writers striding i_b have cooperative variants under the same flag.
    mass_mat: qd.Tensor = field(float, shape=(DOFS, DOFS, ENVS), kind=DataKind.SCRATCH, labels=DYNAMICS, grad=True)
    # Stored in declared order whatever the kernels: its main reader, a serial back-substitution with lanes varying
    # i_b, would lose more from the reversed order than the tiled factor gains.
    mass_mat_L: qd.Tensor = field(float, shape=(DOFS, DOFS, ENVS), kind=DataKind.SCRATCH, labels=DYNAMICS, grad=True)
    mass_mat_D_inv: qd.Tensor = field(float, shape=(DOFS, ENVS), kind=DataKind.SCRATCH, labels=DYNAMICS, grad=True)
    # Scratch of the register-tiled mass factor, environment-first like the tile operations. The constraint Hessian
    # aliases it (see nt_H in ConstraintState).
    mass_mat_tiled_scratch: qd.Tensor = field(float, shape=(ENVS, DOFS, DOFS), kind=DataKind.SCRATCH, labels=TILED_MASS)
    # Kinematic roots: the links sharing a root link (links.root_idx), static ones included. A root spans the links
    # [root, links_root_end[root]), which may interleave links of other roots, so the walks gate each link on its root.
    # The composite inertia and the center of mass are per root.
    roots_link_idx: qd.Tensor = field(int, shape=(ROOTS,))
    links_root_end: qd.Tensor = field(int, shape=(LINKS,))
    # Kinematic trees: the links a chain of moving joints connects, a static link belonging to none (links_tree_idx -1)
    # and each branch of a fixed base being a tree. Tree i_t is rooted at trees_root_idx[i_t], spans the links
    # [trees_root_idx[i_t], trees_link_end[i_t]) mapped to it and the contiguous dofs [trees_dof_start[i_t],
    # trees_dof_start[i_t] + trees_n_dofs[i_t]). The islands are built on the trees. A scene without any tree keeps
    # one padded slot at root 0 and link end 0, so every tree walk is empty.
    trees_root_idx: qd.Tensor = field(int, shape=(TREES,))
    trees_link_end: qd.Tensor = field(int, shape=(TREES,))
    trees_n_links: qd.Tensor = field(int, shape=(TREES,))
    trees_dof_start: qd.Tensor = field(int, shape=(TREES,))
    trees_n_dofs: qd.Tensor = field(int, shape=(TREES,))
    links_tree_idx: qd.Tensor = field(int, shape=(LINKS,))
    # The link and joint holding each dof, and the link holding each configuration entry
    dofs_link_idx: qd.Tensor = field(int, shape=(DOFS,), labels=DYNAMICS)
    dofs_joint_idx: qd.Tensor = field(int, shape=(DOFS,), labels=DYNAMICS)
    qs_link_idx: qd.Tensor = field(int, shape=(QS,), labels=HIBERNATION)
    # The links of every tree level by level, for the level sweep (see func_sweep_links_by_level). The levels of tree
    # i_t start at entry trees_level_start[i_t] and number trees_n_levels[i_t], and the level of entry i_l_ ends before
    # entry trees_levels_links_end[i_l_]. The root tables list the links of every root the same way, the level of entry
    # i_l_ starting at entry roots_levels_links_start[i_l_].
    trees_level_start: qd.Tensor = field(int, shape=(TREES,), labels=LEVEL_SWEEP)
    trees_n_levels: qd.Tensor = field(int, shape=(TREES,), labels=LEVEL_SWEEP)
    trees_levels_links_idx: qd.Tensor = field(int, shape=(TREES_LEVELS_LINKS,), labels=LEVEL_SWEEP)
    trees_levels_links_end: qd.Tensor = field(int, shape=(TREES_LEVELS_LINKS,), labels=LEVEL_SWEEP)
    roots_level_start: qd.Tensor = field(int, shape=(ROOTS,), labels=LEVEL_SWEEP)
    roots_n_levels: qd.Tensor = field(int, shape=(ROOTS,), labels=LEVEL_SWEEP)
    roots_levels_links_idx: qd.Tensor = field(int, shape=(LINKS,), labels=LEVEL_SWEEP)
    roots_levels_links_start: qd.Tensor = field(int, shape=(LINKS,), labels=LEVEL_SWEEP)
    roots_levels_links_end: qd.Tensor = field(int, shape=(LINKS,), labels=LEVEL_SWEEP)
    # The children of link i_l are links_child_idx[links_child_start[i_l]:links_child_start[i_l + 1]], in descending
    # order: the leaf-to-root folds of the level sweep add them into their parent in the order of the serial folds.
    links_child_start: qd.Tensor = field(int, shape=(LINKS + 1,), labels=LEVEL_SWEEP)
    links_child_idx: qd.Tensor = field(int, shape=(CHILD_LINKS,), labels=LEVEL_SWEEP)
    # Bounds of the mass block of each dof: the dofs of its branch rooted where the fixed structure ends, deeper
    # branches staying in the enclosing block, merged across entities and kept contiguous by attach(). The blocks
    # partition the dof range of a kinematic tree (an aligned free link splits into one block per dof), and the
    # assembly, the factor and the solve of the mass matrix walk them.
    dofs_mass_block_start: qd.Tensor = field(int, shape=(DOFS,), labels=DYNAMICS)
    dofs_mass_block_end: qd.Tensor = field(int, shape=(DOFS,), labels=DYNAMICS)
    dofs_mass_envelope_start: qd.Tensor = field(int, shape=(DOFS,), labels=DYNAMICS)
    # Leaves-to-root (post-order) permutation of each tree's dofs, packed in each tree's contiguous dof slice
    # [trees_dof_start[i_t], trees_dof_start[i_t] + trees_n_dofs[i_t]). Eliminating leaves before their ancestors keeps
    # inter-branch mass and constraint fill-in out of the CPU skyline factor (see func_build_islands_per_env).
    dofs_postorder_idx: qd.Tensor = field(int, shape=(DOFS,), labels=SPARSE_SOLVE)
    # Parent of each dof, -1 for none: the previous dof of its link, else the last dof on the chain of the parent link
    # (see func_link_last_dof in forward_dynamics.py). It comes before the mass block of the dof where the mass matrix
    # does not couple both.
    dofs_parent_idx: qd.Tensor = field(int, shape=(DOFS,), labels=DYNAMICS)
    # Mask of the (dof, dof) pairs the mass matrix couples: a dof with its ancestors along the kinematic chain and the
    # dofs of its own link, within its mass block.
    mass_parent_mask: qd.Tensor = field(float, shape=(DOFS, DOFS), labels=DYNAMICS)
    # The sliding, torsional and rolling friction coefficients that the pairs of materials set for the contacts between
    # two groups of geoms (see contact_group_idx in GeomsInfo), -1 where they leave the coefficients of the geoms
    contact_groups_friction: qd.Tensor = field((float, 3), shape=(CONTACT_GROUPS, CONTACT_GROUPS), labels=DYNAMICS)
    # Runtime constants
    substep_dt: qd.Tensor = field(float, shape=(), labels=DYNAMICS)
    iterations: qd.Tensor = field(int, shape=(), labels=DYNAMICS)
    tolerance: qd.Tensor = field(float, shape=(), labels=DYNAMICS)
    ls_iterations: qd.Tensor = field(int, shape=(), labels=DYNAMICS)
    ls_tolerance: qd.Tensor = field(float, shape=(), labels=DYNAMICS)
    # The residual at which the conjugate gradient of a Newton direction stops, relative to the initial one in the norm
    # of the preconditioner (see func_solve_island_trees in constraint/solver.py)
    pcg_tolerance: qd.Tensor = field(float, shape=(), labels=DYNAMICS)
    # See coupled_dense_dofs_max in RigidConfig
    coupled_dense_dofs_max: qd.Tensor = field(int, shape=(), labels=DYNAMICS)
    noslip_iterations: qd.Tensor = field(int, shape=(), labels=DYNAMICS)
    noslip_tolerance: qd.Tensor = field(float, shape=(), labels=DYNAMICS)
    impratio: qd.Tensor = field(float, shape=(), labels=DYNAMICS)
    has_material_pairs: qd.Tensor = field(bool, shape=(), labels=DYNAMICS)
    n_equalities: qd.Tensor = field(int, shape=(), labels=DYNAMICS)
    hibernation_thresh_vel: qd.Tensor = field(float, shape=(), labels=DYNAMICS)
    EPS: qd.Tensor = field(float, shape=())
    # Whether the sleeping trees of each env hold the mass matrix and the factor of their last awake substep, which the
    # substeps leave as they are. A refresh of the mass matrix unsets it to assemble them too, its matrix lacking the
    # terms of the integrator (see func_compute_mass_matrix_masked), and a substep unsets it where a setter or a restore
    # wrote the configuration since the last one (see 'RigidSolver.substep'), a restore leaving the mass matrix as the
    # run before it left it. The substep then assembles and factors them too, and its integration sets it back (see
    # func_integrate). It describes the mass matrix, which is scratch, so a checkpoint holds neither.
    is_hibernated_mass_mat_updated: qd.Tensor = field(bool, shape=(ENVS,), kind=DataKind.SCRATCH, labels=DYNAMICS)
    # Square-root form of the articulated-body algorithm (ABA) of Featherstone, which factors the mass matrix and the
    # Hessian along the kinematic trees (see func_eliminate_tree in abd/forward_dynamics.py). Each dof stands for the
    # links whose chain it ends. Every spatial quantity is about the origin of the link of the dof, linear part first,
    # the mass of a link then giving the first three rows of its triangular factor outright.

    # The upper triangular factor of the inertia of a link with its fixed descendants, on its last dof. The leading
    # block is a scalar times the identity, the upper right block is skew-symmetric, and the last block is upper
    # triangular. Store their 1 + 3 + 6 entries (see func_load_link_inertia_sqrt).
    dofs_inertia_sqrt: qd.Tensor = field((float, 10), shape=(DOFS, ENVS), kind=DataKind.SCRATCH, labels=TREE_FACTOR)
    # The upper triangular factor of the articulated-body inertia of each dof: the inertia that its whole subtree
    # opposes to a motion of its link while the dofs further down move freely. The mass matrix and the Hessian are
    # factored one after the other, through this same scratch. Store the 21 upper entries row by row.
    dofs_aba_inertia_sqrt: qd.Tensor = field((float, 21), shape=(DOFS, ENVS), kind=DataKind.SCRATCH, labels=TREE_FACTOR)
    # The articulated-body inertia along the motion of each dof, plus its own diagonal terms: the armature, the implicit
    # damping and, for the Hessian, the rows acting on this dof alone
    dofs_aba_pivot: qd.Tensor = field(float, shape=(DOFS, ENVS), kind=DataKind.SCRATCH, labels=TREE_FACTOR)
    # The acceleration of the links that each dof stands for, computed from the root down, and the force that they
    # apply, summed from the leaves up (see func_update_gradient_per_island in constraint/solver.py)
    dofs_link_acc: qd.Tensor = field((float, 6), shape=(DOFS, ENVS), kind=DataKind.SCRATCH, labels=TREE_FACTOR)
    dofs_link_force: qd.Tensor = field((float, 6), shape=(DOFS, ENVS), kind=DataKind.SCRATCH, labels=TREE_FACTOR)
    # The force R^T R s of the motion s of a dof at elimination. Neither sweep of a solve needs R itself.
    dofs_aba_force: qd.Tensor = field((float, 6), shape=(DOFS, ENVS), kind=DataKind.SCRATCH, labels=TREE_FACTOR)


# The counts of the largest entity of the solver, each taken over every entity
ENTITY_QS = Size("entity_qs")
ENTITY_DOFS = Size("entity_dofs")
ENTITY_LINKS = Size("entity_links")
ENTITY_JOINTS = Size("entity_joints")


# The scratch of the kinematics queries, over the dofs of the widest entity of the solver (see ENTITY_DOFS)
KINEMATICS = "kinematics"


class KinematicsScratch(Data, kind=DataKind.SCRATCH):
    """The scratch of the kinematics queries of every entity of a solver, one column per environment.

    The Jacobian spans the widest entity, and the configuration cache spans the configuration of the solver, indexed
    by global q indices.
    """

    jacobian: qd.Tensor = field(float, shape=(6, ENTITY_DOFS, ENVS), labels=KINEMATICS)
    qpos_cache: qd.Tensor = field(float, shape=(QS, ENVS), labels=KINEMATICS)


# Sizes of the elements of the rigid solver, and of the environments of the model parameters the options batch (see
# 'batch_dofs_info', 'batch_links_info' and 'batch_joints_info' in RigidOptions)
ENTITIES = Size("entities")
FACES = Size("faces")
EDGES = Size("edges")
FREE_VERTS = Size("free_verts")
FIXED_VERTS = Size("fixed_verts")
EQUALITIES = Size("equalities")
# The backward slots of a link, one per joint plus the link itself
LINK_BW_SLOTS = Size("link_bw_slots")

# The arrays the midpoint integration of free links reads (see func_midpoint_free_link)
MIDPOINT = "midpoint"
# The array only its reverse reads
MIDPOINT_BACKWARD = "midpoint_backward"


class DofsInfo(Data, kind=DataKind.INFO, shape=(DOFS, ENVS)):
    """The model parameters of each dof of the rigid solver, per environment where the options batch them."""

    stiffness: qd.Tensor = field(float)
    invweight: qd.Tensor = field(float)
    armature: qd.Tensor = field(float)
    damping: qd.Tensor = field(float)
    frictionloss: qd.Tensor = field(float)
    motion_ang: qd.Tensor = field((float, 3))
    motion_vel: qd.Tensor = field((float, 3))
    limit: qd.Tensor = field((float, 2))
    vel_limit: qd.Tensor = field(float)
    act_gain: qd.Tensor = field(float)
    act_bias: qd.Tensor = field((float, 3))
    force_range: qd.Tensor = field((float, 2))
    dof_length: qd.Tensor = field(float)


class DofsState(Data, kind=DataKind.DERIVED, shape=(DOFS, ENVS)):
    """The state of each dof of the rigid solver in each environment: its motion, forces and controls."""

    # A *_bw array keeps what the backward pass reads and the forward pass overwrites
    force: qd.Tensor = field(float, grad=True, labels=DYNAMICS)
    qf_bias: qd.Tensor = field(float, grad=True, labels=DYNAMICS)
    qf_passive: qd.Tensor = field(float, grad=True, labels=DYNAMICS)
    qf_applied: qd.Tensor = field(float, grad=True, labels=DYNAMICS)
    pos: qd.Tensor = field(float, grad=True)
    vel: qd.Tensor = field(float, kind=DataKind.STATE, grad=True, change=StateChange.DYNAMICS)
    vel_prev: qd.Tensor = field(float, kind=DataKind.SCRATCH, grad=True, labels=DYNAMICS)
    vel_next: qd.Tensor = field(float, kind=DataKind.SCRATCH, grad=True, labels=DYNAMICS)
    acc: qd.Tensor = field(float, grad=True, labels=DYNAMICS)
    acc_smooth: qd.Tensor = field(float, grad=True, labels=DYNAMICS)
    acc_smooth_bw: qd.Tensor = field(float, shape=(2, DOFS, ENVS), labels=BACKWARD, grad=True)
    qf_smooth: qd.Tensor = field(float, grad=True, labels=DYNAMICS)
    # Implicit damping (see func_implicit_damping in forward_dynamics.py): the implicit share h D qacc of the damping
    # force, D being the diagonal the damped mass factor adds, and the correction (M + hD)^-1 h D qacc subtracted from
    # the acceleration
    qf_damping_implicit: qd.Tensor = field(float, kind=DataKind.SCRATCH, labels=DYNAMICS)
    qacc_damping_implicit: qd.Tensor = field(float, kind=DataKind.SCRATCH, labels=DYNAMICS)
    cdof_ang: qd.Tensor = field((float, 3), grad=True)
    cdof_vel: qd.Tensor = field((float, 3), grad=True)
    cdofd_ang: qd.Tensor = field((float, 3), grad=True)
    cdofd_vel: qd.Tensor = field((float, 3), grad=True)
    f_vel: qd.Tensor = field((float, 3), grad=True, labels=DYNAMICS)
    f_ang: qd.Tensor = field((float, 3), grad=True, labels=DYNAMICS)
    ctrl_force: qd.Tensor = field(float, kind=DataKind.STATE, grad=True)
    ctrl_pos: qd.Tensor = field(float, kind=DataKind.STATE, grad=True)
    ctrl_vel: qd.Tensor = field(float, kind=DataKind.STATE, grad=True)
    ctrl_mode: qd.Tensor = field(int, kind=DataKind.STATE)
    is_hibernated: qd.Tensor = field(int, kind=DataKind.STATE, invalidated_by=())
    # The damping coefficient of each dof the integration makes implicit: the joint damping, plus the velocity gain of
    # its drive as far as its force range lets it act (see func_apply_drive in forward_dynamics.py)
    damping_implicit: qd.Tensor = field(float, kind=DataKind.SCRATCH, grad=True, labels=DYNAMICS)


class LinksInfo(Data, kind=DataKind.INFO, shape=(LINKS, ENVS)):
    """The model parameters of each link, per environment where batched: tree, ranges, pose and inertia."""

    parent_idx: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    # The roots follow MuJoCo: a link hanging from the world roots its own tree while its parent stays the world link,
    # so that each branch expresses its spatial quantities about its own center of mass, their lever arms staying at
    # the size of the branch. A root with a parent hangs from a fixed root link, which moves only as the setters write
    # its pose (see FixedRootsState). The kinematics read that pose as written, since the thread of its own root copies
    # it to the link meanwhile (see func_forward_kinematics_link), and an attach re-roots everything hanging from the
    # attached link (see 'RigidEntity.attach').
    root_idx: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    q_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    dof_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    joint_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    q_end: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    dof_end: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    joint_end: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    n_dofs: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    pos: qd.Tensor = field((float, 3), change=StateChange.GEOMETRY)
    quat: qd.Tensor = field((float, 4), change=StateChange.GEOMETRY)
    invweight: qd.Tensor = field((float, 2))
    is_fixed: qd.Tensor = field(bool, kind=DataKind.CONSTANT)
    # The slot of a fixed root link in FixedRootsState, -1 for every other link
    fixed_root_idx: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    inertial_pos: qd.Tensor = field((float, 3))
    inertial_quat: qd.Tensor = field((float, 4))
    inertial_i: qd.Tensor = field((float, (3, 3)))
    inertial_mass: qd.Tensor = field(float)
    entity_idx: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    # The geoms of each link, which heterogeneous environments vary
    geom_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    geom_end: qd.Tensor = field(int, kind=DataKind.CONSTANT)


class LinksState(Data, kind=DataKind.DERIVED, shape=(LINKS, ENVS)):
    """The state of each link in each environment: pose, velocities, inertias, wrenches and hibernation."""

    # A *_bw array keeps what the backward pass reads and the forward pass overwrites
    cinr_inertial: qd.Tensor = field((float, (3, 3)), grad=True)
    cinr_pos: qd.Tensor = field((float, 3), grad=True)
    cinr_mass: qd.Tensor = field(float, grad=True)
    crb_inertial: qd.Tensor = field((float, (3, 3)), grad=True, labels=DYNAMICS)
    crb_pos: qd.Tensor = field((float, 3), grad=True, labels=DYNAMICS)
    crb_mass: qd.Tensor = field(float, grad=True, labels=DYNAMICS)
    cdd_vel: qd.Tensor = field((float, 3), grad=True, labels=DYNAMICS)
    cdd_ang: qd.Tensor = field((float, 3), grad=True, labels=DYNAMICS)
    pos: qd.Tensor = field((float, 3), grad=True)
    quat: qd.Tensor = field((float, 4), grad=True)
    pos_bw: qd.Tensor = field((float, 3), shape=(LINKS, LINK_BW_SLOTS, ENVS), grad=True)
    quat_bw: qd.Tensor = field((float, 4), shape=(LINKS, LINK_BW_SLOTS, ENVS), grad=True)
    inertial_pos: qd.Tensor = field((float, 3), grad=True)
    inertial_quat: qd.Tensor = field((float, 4), grad=True)
    cd_ang: qd.Tensor = field((float, 3), grad=True)
    cd_vel: qd.Tensor = field((float, 3), grad=True)
    # Whether a contact or a connect or weld equality row involves the link this step, written by the constraint
    # assembly from the sorted contacts and read by the midpoint integration
    is_constrained: qd.Tensor = field(bool, labels=DYNAMICS)
    # Midpoint angular velocity a free link eligible for midpoint integration converged to this substep, in its inertial
    # frame, and the residual of the midpoint equation there. The integration the backward pass reverses resumes from
    # them, since autodiff cannot reverse the Newton iteration (see func_midpoint_free_link).
    midpoint_ang: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, labels=MIDPOINT)
    midpoint_res: qd.Tensor = field((float, 3), kind=DataKind.SCRATCH, labels=MIDPOINT)
    cd_ang_bw: qd.Tensor = field((float, 3), shape=(LINKS, LINK_BW_SLOTS, ENVS), grad=True)
    cd_vel_bw: qd.Tensor = field((float, 3), shape=(LINKS, LINK_BW_SLOTS, ENVS), grad=True)
    # Center of mass of the kinematic tree
    root_COM: qd.Tensor = field((float, 3), grad=True)
    cacc_ang: qd.Tensor = field((float, 3), grad=True, labels=DYNAMICS)
    # Classical linear acceleration of the link origin in world coordinates at the start of the last substep (see
    # func_step_2). Replaces the intermediate spatial linear acceleration at root_COM, which nothing reads directly.
    acc_lin: qd.Tensor = field((float, 3), grad=True, labels=DYNAMICS)
    cfrc_ang: qd.Tensor = field((float, 3), grad=True, labels=DYNAMICS)
    cfrc_vel: qd.Tensor = field((float, 3), grad=True, labels=DYNAMICS)
    cfrc_input_ang: qd.Tensor = field((float, 3), kind=DataKind.STATE, grad=True, change=StateChange.INPUT)
    cfrc_input_vel: qd.Tensor = field((float, 3), kind=DataKind.STATE, grad=True, change=StateChange.INPUT)
    # The wrench the other solvers apply the links during a substep, which the next substep consumes
    cfrc_external_ang: qd.Tensor = field((float, 3), kind=DataKind.STATE, grad=True)
    cfrc_external_vel: qd.Tensor = field((float, 3), kind=DataKind.STATE, grad=True)
    # Hibernation: is_hibernated flags a sleeping link, n_settled_steps counts the consecutive substeps an awake link
    # has spent below the hibernation speed tolerance, up to hibernation_min_steps (see func_count_settled_step), zero
    # again the step it exceeds the tolerance or wakes.
    # Whether the link sleeps, which a write reaching it wakes before the next step reads it (see 'wake_up_entities')
    is_hibernated: qd.Tensor = field(int, kind=DataKind.STATE, invalidated_by=())
    n_settled_steps: qd.Tensor = field(int, kind=DataKind.STATE)
    # The forces and torques the other solvers apply the links over a substep, summed exactly whatever their order, slot
    # 6 i_l + i holding the torque then the force components of link i_l. The solvers coupled with the rigid solver
    # opt it in when the accumulation order must be fixed, and add it to the external wrench of the links within the
    # same substep (see 'kernel_flush_external_wrenches').
    cfrc_external_sums: ExactSums = field(opt_in=True, kind=DataKind.SCRATCH, labels=DYNAMICS)
    # Orientation and angular velocity of each link at the start of the last substep (the instant acc_lin and cacc_ang
    # describe). Opted in only when an IMU sensor is attached or a link carries a non-zero pose offset so transporting
    # or rotating acc_lin after integration uses the matching frame (see func_step_2).
    acc_quat: qd.Tensor = field((float, 4), opt_in=True, grad=True, labels=DYNAMICS)
    acc_cd_ang: qd.Tensor = field((float, 3), opt_in=True, grad=True, labels=DYNAMICS)
    # Inverse Jacobian of the midpoint equation at the solution (see midpoint_ang)
    midpoint_jac_inv: qd.Tensor = field((float, (3, 3)), kind=DataKind.SCRATCH, labels=MIDPOINT_BACKWARD)


class JointsInfo(Data, kind=DataKind.INFO, shape=(JOINTS, ENVS)):
    """The model parameters of each joint, per environment where batched: type, ranges, position, solver."""

    type: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    sol_params: qd.Tensor = field((float, 7))
    link_idx: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    q_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    dof_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    dof_end: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    pos: qd.Tensor = field((float, 3), change=StateChange.GEOMETRY)


class JointsState(Data, kind=DataKind.DERIVED, shape=(JOINTS, ENVS)):
    """The world anchor and axis of each joint of the rigid solver in each environment."""

    xanchor: qd.Tensor = field((float, 3), grad=True)
    xaxis: qd.Tensor = field((float, 3), grad=True)


class GeomsInfo(Data, kind=DataKind.INFO, shape=(GEOMS,)):
    """The model parameters of each collision geom: pose on its link, shape, mesh ranges and contact properties."""

    pos: qd.Tensor = field((float, 3), change=StateChange.GEOMETRY)
    center: qd.Tensor = field((float, 3), change=StateChange.GEOMETRY)
    quat: qd.Tensor = field((float, 4), change=StateChange.GEOMETRY)
    data: qd.Tensor = field((float, 7), change=StateChange.GEOMETRY)
    link_idx: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    type: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    friction: qd.Tensor = field(float)
    friction_torsional: qd.Tensor = field(float)
    friction_rolling: qd.Tensor = field(float)
    contact_group_idx: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    sol_params: qd.Tensor = field((float, 7))
    vert_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    vert_end: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    verts_state_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    face_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    face_end: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    n_edges: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    edge_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    edge_end: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    is_convex: qd.Tensor = field(bool, kind=DataKind.CONSTANT)
    contype: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    conaffinity: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    is_fixed: qd.Tensor = field(bool, kind=DataKind.CONSTANT)
    needs_coup: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    coup_friction: qd.Tensor = field(float)
    coup_softness: qd.Tensor = field(float)
    coup_restitution: qd.Tensor = field(float)


class GeomsState(Data, kind=DataKind.DERIVED, shape=(GEOMS, ENVS)):
    """The pose, bounding box and hibernation flag of each collision geom of the rigid solver in each environment."""

    pos: qd.Tensor = field((float, 3), grad=True)
    quat: qd.Tensor = field((float, 4), grad=True)
    aabb_min: qd.Tensor = field((float, 3))
    aabb_max: qd.Tensor = field((float, 3))
    is_verts_updated: qd.Tensor = field(bool)
    is_hibernated: qd.Tensor = field(int, kind=DataKind.STATE, invalidated_by=())
    friction_ratio: qd.Tensor = field(float, kind=DataKind.INFO)


class VertsInfo(Data, kind=DataKind.CONSTANT, shape=(VERTS,)):
    """The collision vertices of the rigid geoms, in the frame of their geom."""

    init_pos: qd.Tensor = field((float, 3))
    init_normal: qd.Tensor = field((float, 3))
    geom_idx: qd.Tensor = field(int)
    verts_state_idx: qd.Tensor = field(int)
    is_fixed: qd.Tensor = field(bool)


class FacesInfo(Data, kind=DataKind.CONSTANT, shape=(FACES,)):
    """The triangles of the collision meshes of the rigid geoms."""

    verts_idx: qd.Tensor = field((int, 3))
    geom_idx: qd.Tensor = field(int)


class EdgesInfo(Data, kind=DataKind.CONSTANT, shape=(EDGES,)):
    """The edges of the collision meshes of the rigid geoms, with their length."""

    vert_1_idx: qd.Tensor = field(int)
    vert_2_idx: qd.Tensor = field(int)
    length: qd.Tensor = field(float)


class VertsState(Data, kind=DataKind.DERIVED):
    """The world positions of the collision vertices of the rigid geoms."""

    pos: qd.Tensor = field((float, 3))


class EqualitiesInfo(Data, kind=DataKind.INFO, shape=(EQUALITIES, ENVS)):
    """The equality constraints of each environment: type, bound objects, data and solver parameters."""

    eq_obj1id: qd.Tensor = field(int)
    eq_obj2id: qd.Tensor = field(int)
    # The data of a screw constraint, the largest one, sizes the entries of all equalities (see func_screw_frame in
    # constraint/solver.py)
    eq_data: qd.Tensor = field((float, 18))
    eq_type: qd.Tensor = field(int)
    sol_params: qd.Tensor = field((float, 7))
    # The dynamic equality constraints added since the build in each environment, which follow those of the scene
    # (see n_equalities in RigidInfo)
    n_dynamic_constraints: qd.Tensor = field(int, shape=(ENVS,))


class EntitiesInfo(Data, kind=DataKind.INFO, shape=(ENTITIES,)):
    """The model parameters of each entity of the rigid solver: dof, link and geom ranges and gravity compensation."""

    dof_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    dof_end: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    n_dofs: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    link_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    link_end: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    geom_start: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    geom_end: qd.Tensor = field(int, kind=DataKind.CONSTANT)
    gravity_compensation: qd.Tensor = field(float)


class FixedRootsState(Data, kind=DataKind.STATE, shape=(FIXED_ROOTS, ENVS)):
    """The pose of each fixed root link in each environment, which forward kinematics copies into its link."""

    pos: qd.Tensor = field((float, 3), grad=True, change=StateChange.GEOMETRY)
    quat: qd.Tensor = field((float, 4), grad=True, change=StateChange.GEOMETRY)


class EntitiesState(Data, kind=DataKind.STATE, shape=(ENTITIES, ENVS)):
    """The hibernation flag of each entity of the rigid solver in each environment."""

    is_hibernated: qd.Tensor = field(int, invalidated_by=())


class DynInfo(Data):
    """The model of the kinematics and dynamics, one struct per element type."""

    entities: EntitiesInfo
    links: LinksInfo
    joints: JointsInfo
    dofs: DofsInfo
    geoms: GeomsInfo = field(labels=DYNAMICS)
    verts: VertsInfo = field(labels=DYNAMICS)
    faces: FacesInfo = field(labels=DYNAMICS)
    edges: EdgesInfo = field(labels=DYNAMICS)
    equalities: EqualitiesInfo = field(labels=DYNAMICS)


class DynState(Data):
    """The state of the kinematics and dynamics, one struct per element type."""

    entities: EntitiesState
    links: LinksState
    joints: JointsState
    dofs: DofsState
    geoms: GeomsState = field(labels=DYNAMICS)
    free_verts: VertsState = field(shape=(FREE_VERTS, ENVS), labels=DYNAMICS)
    fixed_verts: VertsState = field(shape=(FIXED_VERTS,), labels=DYNAMICS)
    fixed_roots: FixedRootsState


# The live contacts of an environment that the constraint solve takes at most (see the option 'max_contacts')
CONTACTS = Size("contacts")

# The arrays of the islands and of the constraint state the cooperative kernels read, one env per block, which they
# read from consecutive addresses once stored environment-first
COOPERATIVE = "cooperative"
# The tree sweeps and the CPU skyline reorder both visit the trees of each island
TREE_LIST = "tree_list"
# The reverse Cuthill-McKee tree reorder of the CPU per-island skyline path (see rcm_trees_sort_idx)
RCM = "rcm"


class IslandSlices(Data, kind=DataKind.SCRATCH, shape=(TREES, ENVS)):
    """The slice of a packed index array that each island of each environment owns."""

    # Slices of a packed index array per (island, env): the items of island i_island are idx[start[i_island, i_b] :
    # start[i_island, i_b] + n_items[i_island, i_b]]. next_idx is the write cursor of the partition build, start +
    # n_items once built. An island holds at least one tree, hence one slice per tree.
    next_idx: qd.Tensor = field(int, labels=COOPERATIVE)
    n_items: qd.Tensor = field(int, labels=COOPERATIVE)
    start: qd.Tensor = field(int, labels=COOPERATIVE)


class IslandState(Data, kind=DataKind.SCRATCH):
    """The islands of the kinematic trees of each environment, with their members and their sleeping flags."""

    # Partition of the dof-carrying kinematic trees (see trees_root_idx in RigidInfo) into islands, the connected
    # components of the trees under the contact, equality and hibernation couplings, rebuilt every step by
    # abd/island.py. trees_parent_idx is the forest the hooking of the build grows over the trees, trees_island_idx the
    # island of each tree and links_island_idx that of each link, -1 for a static link and for a dof-less tree and its
    # links. link_slices maps an island to its slice of links_idx, dof_slices to its slice of dofs_idx (island-local dof
    # -> global dof, ascending unless the CPU skyline path reorders it by contact adjacency).
    trees_parent_idx: qd.Tensor = field(int, shape=(TREES, ENVS), labels=COOPERATIVE)
    trees_island_idx: qd.Tensor = field(int, shape=(TREES, ENVS), labels=COOPERATIVE)
    links_island_idx: qd.Tensor = field(int, shape=(LINKS, ENVS), labels=COOPERATIVE)
    n_islands: qd.Tensor = field(int, shape=(ENVS,))
    link_slices: IslandSlices = field(labels=HIBERNATION)
    links_idx: qd.Tensor = field(int, shape=(LINKS, ENVS), labels=(COOPERATIVE, HIBERNATION))
    dof_slices: IslandSlices
    dofs_idx: qd.Tensor = field(int, shape=(DOFS, ENVS), labels=COOPERATIVE)
    # Inverse of dofs_idx: dofs_slot_idx[d] is the island-local position of global dof d
    dofs_slot_idx: qd.Tensor = field(int, shape=(DOFS, ENVS), labels=COOPERATIVE)
    dofs_island_idx: qd.Tensor = field(int, shape=(DOFS, ENVS), labels=COOPERATIVE)
    # First dof of an island whose dof list holds consecutive dofs in ascending order, -1 otherwise (see func_list_item
    # in abd/misc.py).
    dof_range_start: qd.Tensor = field(int, shape=(TREES, ENVS), labels=COOPERATIVE)
    # The trees of each island in the same order as its dof list, including after the CPU skyline reorder.
    tree_slices: IslandSlices = field(labels=TREE_LIST)
    trees_idx: qd.Tensor = field(int, shape=(TREES, ENVS), labels=TREE_LIST)
    # is_hibernated marks an island whose every link is asleep. hibernated_next_link_idx chains the links of a sleeping
    # component, which the partition build re-unions before labeling, so the component stays one island across steps
    # although its links generate no live contacts.
    is_hibernated: qd.Tensor = field(int, shape=(TREES, ENVS), kind=DataKind.STATE, labels=HIBERNATION)
    hibernated_next_link_idx: qd.Tensor = field(int, shape=(LINKS, ENVS), kind=DataKind.STATE, labels=HIBERNATION)
    # Scratch of the reverse Cuthill-McKee tree reorder of the CPU per-island skyline path. The trees in contact with
    # tree i_t are rcm_neighbor_trees_idx[rcm_trees_neighbor_end[i_t] - rcm_trees_degree[i_t] : rcm_trees_neighbor_end[
    # i_t]], once per contact between them. rcm_trees_sort_idx holds the visit order of the trees of each island, in its
    # slots of trees_idx.
    rcm_trees_neighbor_end: qd.Tensor = field(int, shape=(TREES, ENVS), labels=RCM)
    rcm_trees_degree: qd.Tensor = field(int, shape=(TREES, ENVS), labels=RCM)
    rcm_trees_is_ordered: qd.Tensor = field(bool, shape=(TREES, ENVS), labels=RCM)
    rcm_trees_sort_idx: qd.Tensor = field(int, shape=(TREES, ENVS), labels=RCM)
    # The trace of the mass matrix over the dofs of each island, the scale of the convergence tests of its solve (see
    # linesearch.py)
    inertia: qd.Tensor = field(float, shape=(TREES, ENVS), labels=COOPERATIVE)
    # A contact between two trees lists each of them among the neighbors of the other (see rcm_trees_neighbor_end)
    rcm_neighbor_trees_idx: qd.Tensor = field(int, shape=(CONTACTS * 2, ENVS), labels=RCM)


class RigidConfig(Config):
    """The compile-time configuration of the kernels of the rigid solver."""

    backend: int
    para_level: int
    enable_collision: bool
    use_hibernation: bool
    batch_links_info: bool
    batch_dofs_info: bool
    batch_joints_info: bool
    enable_mujoco_compatibility: bool
    enable_elliptic_friction: bool
    # Whether contact friction is bounded by the disc of radius mu * f_n, f_n being the normal force at the current
    # iterate, rather than jointly with it through the coupled cone (see gs.contact_resolution). It implies
    # enable_elliptic_friction, whose rows separate the normal force from the friction disc.
    enable_signorini_contact: bool
    enable_multi_contact: bool
    enable_joint_limit: bool
    box_box_detection: bool
    sparse_solve: bool
    integrator: gs.integrator
    solver_type: gs.constraint_solver
    requires_grad: bool
    # -1 to let the dispatch pick, 0 or 1 to force it
    prefer_decomposed_solver: int = -1
    # Whether the Hessian without its cone blocks persists in the mirror slots of nt_H (see nt_H in ConstraintState)
    enable_cone_free_hessian_reuse: bool = False
    # Whether the mass matrix factors along the kinematic trees (see dofs_aba_inertia_sqrt in RigidInfo)
    enable_tree_factor: bool = False
    # Dof capacity of the projection of coupled rows and shared memory per block in 32-bit words, zero if disabled
    tree_projection_dofs: int = 0
    tree_shared_words: int = 0
    # Largest dof count of an island whose coupled trees use the dense factor under enable_tree_hessian, 0 if none does
    coupled_dense_dofs_max: int = 0
    # Whether contacts carry torsional friction rows resisting relative spin about the contact normal: one extra
    # opposing pyramid pair per contact with the pyramidal cone, one extra cone row with the elliptic cone.
    enable_torsional_friction: bool = False
    # Whether contacts also carry rolling friction rows resisting relative rotation about the two tangent axes: two
    # extra opposing pyramid pairs per contact with the pyramidal cone, two extra cone rows with the elliptic cone.
    # It requires enable_torsional_friction, the rolling rows following the spin row.
    enable_rolling_friction: bool = False
    # Consecutive steps the dof velocities of a link must stay below the tolerance before it hibernates, so a link
    # momentarily slow (at the apex of a toss) stays awake
    hibernation_min_steps: int = 10
    # Whether the initialization of the solve runs over (row, env) pairs instead of whole environments
    enable_parallel_init: bool = False
    # Whether the walks of the kinematic trees and roots sweep them level by level (see func_sweep_links_by_level)
    enable_level_sweep: bool = False
    # Lanes of the level sweep per env, a power of two dividing its blocks of 32 lanes. Four envs per block balance the
    # lanes a narrow level leaves idle against the links a wide level serializes.
    level_sweep_n_lanes: int = 8
    broadphase_traversal: gs.broadphase_traversal = gs.broadphase_traversal.SAP
    enable_tiled_cholesky_mass_matrix: bool = False
    is_mass_matrix_in_shared: bool = False
    # Register-tile width of the mass-matrix Cholesky kernels, 16 or 32 (see cholesky_tile_size_for)
    cholesky_tile_size: int = 32
    # Whether func_factor_mass factors the mass block of each entity in registers with the tiled Cholesky of the
    # Hessian, where the block exceeds shared memory. It requires every entity to be one mass block, and its tiles are
    # 32 wide, a block exceeding shared memory spanning well over 48 dofs.
    enable_register_tiled_mass: bool = False
    # Whether the shared-memory mass factor also solves the smooth acceleration against the factor it holds, after the
    # force passes, in place of func_compute_qacc. See its resolution in the rigid solver.
    enable_fused_smooth_acc_solve: bool = False
    # Whether kernel_solve_init seeds the factor of every island with the tiled per-island kernels, else one env per
    # thread (see has_per_env_solve_seed). See its resolution in the rigid solver.
    enable_tiled_island_seed: bool = False
    # Whether the scene holds one dof-carrying kinematic tree, an env then forming one island at most, whose passes read
    # the dof and row ranges of the env
    is_single_island: bool = False
    # Whether the seed kernel assembles the Hessian of a single-island scene too large for the cooperative factor, which
    # the monolith factors with the scalar dense Cholesky (see _kernel_solve_monolith)
    has_scalar_seed_factor: bool = False
    # Whether the constraint solver runs the subgroup-cooperative GPU kernels (linesearch refinement, friction rows,
    # mass-matrix assembly) on environment-first arrays (see COOPERATIVE)
    enable_cooperative_constraint_kernels: bool = False
    # A noslip sweep needs the individual Jacobian entries of every contact
    enable_noslip: bool = False
    # Whether the arrays labeled COOPERATIVE are stored environment-first, under the cooperative constraint
    # kernels, on CPU or under serialized execution. Loops whose order follows the memory order key on it, and the
    # choice of the cooperative algorithms on enable_cooperative_constraint_kernels.
    enable_constraint_env_first: bool = False
    # Whether the Newton system is Jacobi-equilibrated (see nt_jacobi in ConstraintState)
    enable_jacobi_equilibration: bool = False
    max_dofs_per_block: int = -1
    # Dof caps of the shared tiles of the cooperative per-island factor and solve, one launch per cap (see
    # island_tile_caps): the doublings of the first cap below the last one. The first cap is the tile size doubled up
    # to the smallest dof-carrying tree, the last one the largest multiple of the tile size fitting GPU shared memory.
    # An island above the last cap factors in global memory.
    island_tile_cap_first: int = 0
    island_tile_cap_last: int = 0
    # Whether an island can hold more dofs than the last cap, which compiles the factor paths above it
    has_island_above_tile_cap: bool = False
    # Whether islands wider than island_tile_cap_last factor across SMs in multi-block kernels (see solve_decomposed)
    enable_multiblock_island_factor: bool = False

    @property
    def enable_cooperative_noslip(self) -> bool:
        """Whether the noslip sweep runs on one block per island.

        Lanes update the rows of one color in parallel, since they act on disjoint mass blocks. As with the other
        cooperative kernels, use a block only when there are too few environments to occupy the device with one thread
        each.
        """
        return self.enable_cooperative_constraint_kernels and self.enable_noslip

    @property
    def rows_per_contact(self) -> int:
        """Constraint rows per contact.

        The pyramidal cone has two opposing edges per friction axis, the elliptic cone the normal row plus one row per
        friction axis. Torsional friction adds the spin axis, and rolling friction the two tangent axes.
        """
        n_extra_axes = int(self.enable_torsional_friction) + 2 * int(self.enable_rolling_friction)
        if self.enable_elliptic_friction:
            return 3 + n_extra_axes
        return 4 + 2 * n_extra_axes

    @property
    def hessian_rank_update_k(self) -> int:
        """Rank-1 Cholesky updates the per-island incremental factor fuses into one column sweep.

        It sizes the nt_vec slots and the unroll of func_rank_k_update_per_island, and covers the two slots per cone row
        of the coupled elliptic-cone update (see func_cone_rank_update_per_island).
        """
        return max(8, 2 * self.rows_per_contact)

    @property
    def enable_shared_mass_assembly(self) -> bool:
        """Whether the cooperative assembly of the mass matrix computes its blocks in shared memory, along with the
        forces and the diagonal terms the other assemblies take from passes of their own.
        """
        return self.enable_cooperative_constraint_kernels and self.is_mass_matrix_in_shared

    @property
    def enable_tree_hessian(self) -> bool:
        """Whether the Newton solve goes through the forces and accelerations of the links (see dofs_link_acc in
        RigidInfo), each island choosing its factor at the start of the step (see is_tree in IslandSolve).
        """
        return self.enable_tree_factor and self.solver_type == gs.constraint_solver.Newton

    @property
    def use_convex_tree_cone(self) -> bool:
        """Use the step of the preceding line search to bound slip in the elliptic Newton model."""
        return (
            self.enable_tree_hessian
            and self.enable_elliptic_friction
            and not self.enable_signorini_contact
            and not self.enable_mujoco_compatibility
        )

    @property
    def use_signorini_latch(self) -> bool:
        """The dense Signorini solver latches pressure. The tree solver uses the current normal force."""
        return self.enable_signorini_contact and not self.enable_tree_hessian

    @property
    def use_link_contact_rows(self) -> bool:
        """Whether to leave the contact Jacobian in link space.

        The tree solve can project the relative velocity of the links directly at the contact point. A dense fallback, a
        noslip sweep or a comparison to MuJoCo still needs the individual entries.
        """
        return (
            self.enable_tree_hessian
            and self.coupled_dense_dofs_max == 0
            and not self.enable_noslip
            and not self.enable_mujoco_compatibility
        )

    @property
    def has_trailing_contact_rows(self) -> bool:
        """Whether the contact rows follow all rows with explicit Jacobian entries."""
        return self.use_link_contact_rows and not self.enable_elliptic_friction

    @property
    def has_per_env_solve_seed(self) -> bool:
        """Whether kernel_solve_init seeds the Newton factor, the gradient and the convergence test one env per thread.

        It holds on GPU wherever the tiled seed is off or leaves the factor to the scalar dense Cholesky (see
        has_scalar_seed_factor). The decomposed arm then factors one env per thread at every iteration too, its tiled
        factor maintaining the Hessian the tiled seed assembles.
        """
        return (
            self.solver_type == gs.constraint_solver.Newton
            and self.backend != gs.cpu
            and (not self.enable_tiled_island_seed or self.has_scalar_seed_factor)
        )


class RigidData(Data):
    """Every array of a kinematic or rigid solver, allocated from the solver once its scene is built."""

    rigid_info: RigidInfo
    dyn_info: DynInfo
    dyn_state: DynState
    kinematics_scratch: KinematicsScratch
    errno: qd.Tensor = field(int, shape=(ENVS,), kind=DataKind.STATE)

    def __init__(self, solver, kinematic_only: bool):
        is_dynamic = not kinematic_only
        config, options = solver.rigid_config, solver._options
        entities = solver.entities
        max_entity_dofs = max([entity.n_dofs for entity in entities], default=0)
        sizes = dict(
            envs=solver.n_envs_,
            qs=solver.n_qs_,
            dofs=solver.n_dofs_,
            links=solver.n_links_,
            joints=solver.n_joints_,
            roots=solver.n_roots_,
            fixed_roots=solver.n_fixed_roots_,
            trees=solver.n_trees_,
            entities=solver.n_entities_,
            link_bw_slots=max([link.n_joints for link in solver.links], default=0) + 1 if solver._requires_grad else 1,
            entity_dofs=max_entity_dofs,
        )
        if not options.batch_dofs_info:
            sizes[RigidData.dyn_info.dofs] = dict(envs=())
        if not options.batch_links_info:
            sizes[RigidData.dyn_info.links] = dict(envs=())
        if not options.batch_joints_info:
            sizes[RigidData.dyn_info.joints] = dict(envs=())
        values = dict(EPS=gs.EPS)
        if is_dynamic:
            sizes.update(
                geoms=solver.n_geoms_,
                verts=solver.n_verts_,
                faces=solver.n_faces_,
                edges=solver.n_edges_,
                free_verts=solver.n_free_verts_,
                fixed_verts=solver.n_fixed_verts_,
                equalities=solver.max_equalities_,
                trees_levels_links=np.count_nonzero(solver._links_tree_root_idx >= 0),
                child_links=np.count_nonzero(solver._links_parent_idx >= 0),
                contact_groups=solver._n_contact_groups,
            )
            values.update(
                substep_dt=solver._substep_dt,
                iterations=options.iterations,
                tolerance=options.tolerance,
                ls_iterations=options.ls_iterations,
                ls_tolerance=options.ls_tolerance,
                pcg_tolerance=1e-1,
                coupled_dense_dofs_max=config.coupled_dense_dofs_max,
                noslip_iterations=options.noslip_iterations,
                noslip_tolerance=options.noslip_tolerance,
                impratio=options.impratio,
                has_material_pairs=solver._has_material_pairs,
                n_equalities=solver.n_equalities,
                hibernation_thresh_vel=solver._hibernation_thresh_vel,
            )
        if is_dynamic and not solver._links_offset_pos_is_identity.all():
            opt_in(RigidData.dyn_state.links.acc_quat)
            opt_in(RigidData.dyn_state.links.acc_cd_ang)
        is_external_wrench_exact = is_dynamic and is_opted_in(RigidData.dyn_state.links.cfrc_external_sums)
        if is_external_wrench_exact:
            sizes.update(exact_sum_slots=6 * solver.n_links_, exact_sum_bins=8)
        super().__init__(
            sizes=sizes,
            values=dict(rigid_info=values),
            layout={
                RigidData.rigid_info.mass_mat: (2, 1, 0)
                if is_dynamic and config.enable_cooperative_constraint_kernels
                else None
            },
            unused=dict(
                dynamics=kinematic_only,
                level_sweep=not (is_dynamic and config.enable_level_sweep),
                tiled_mass=not (is_dynamic and config.enable_register_tiled_mass),
                tree_factor=not (is_dynamic and config.enable_tree_factor),
                sparse_solve=not (is_dynamic and config.sparse_solve),
                midpoint=not (is_dynamic and config.integrator != gs.integrator.Euler),
                midpoint_backward=not (
                    is_dynamic and solver._requires_grad and config.integrator != gs.integrator.Euler
                ),
                backward=not solver._requires_grad,
                kinematics=max_entity_dofs == 0,
                hibernation=not config.use_hibernation,
            ),
            requires_grad=solver._requires_grad,
        )
        if is_external_wrench_exact:
            # Units from 2^-120 up to 2^104 N or N.m, 2^32 apart (see ExactSums)
            self.dyn_state.links.cfrc_external_sums.bins_unit.from_numpy(
                2.0 ** (-120 + 32 * np.arange(8, dtype=gs.np_float))
            )
