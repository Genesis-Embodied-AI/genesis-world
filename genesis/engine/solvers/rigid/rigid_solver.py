import dataclasses
import weakref
from collections.abc import Iterator, Sequence
from enum import IntEnum
from operator import attrgetter
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.mesh as mu
from genesis.constants import link_ref_frame
from genesis.engine.entities import DroneEntity, RigidEntity, TerrainEntity
from genesis.engine.entities.rigid_entity import RigidGeom
from genesis.engine.entities.rigid_entity.description import RigidEntityDescription, _balanced_variant_mapping
from genesis.engine.entities.rigid_entity.rigid_equality import RigidEquality
from genesis.engine.material_pair import MaterialPairDescription, resolve_material_pairs
from genesis.engine.render_context import (
    CONSTRAINT_COLOR,
    CONSTRAINT_LINE_RADIUS,
    CONSTRAINT_POINT_RADIUS,
    DEBUG,
    LABELS_HUE_STEP,
    NORMAL,
    ArrayRef,
    Arrows,
    CircularArrows,
    Floor,
    Lines,
    MeshGeometry,
    Points,
    ScopedRenderContext,
    Shape,
    ShapeRoles,
    StaticMeshBatch,
)
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.constraint.data import ConstraintState
from genesis.engine.solvers.rigid.constraint.solver import cholesky_tile_size_for
from genesis.engine.solvers.rigid.data import (
    RIGID_ERROR_CODE,
    DynInfo,
    DynState,
    IslandState,
    RigidConfig,
    RigidData,
    RigidInfo,
)
from genesis.engine.state_change import (
    ChangeRecord,
    StateChange,
    Tracker,
    guard_reads,
    mutates,
    scoped_kind,
    untracked_launches,
)
from genesis.engine.states import SystemCheckpoint
from genesis.grad.bridge import is_recording_launches, register_custom_backward
from genesis.options.morphs import Drone, Morph, Terrain
from genesis.options.solvers import RigidOptions
from genesis.options.surfaces import Surface
from genesis.typing import FArrayType, IndexType, Vec2FType, Vec3FType
from genesis.utils.data import ConfigItem, DataItem, DataKind, iter_data
from genesis.utils.misc import (
    DeprecationError,
    assign_indexed_tensor,
    broadcast_tensor,
    get_gpu_block_shared_memory_bytes,
    get_gpu_core_count,
    get_gpu_cores_per_unit,
    get_gpu_shared_tile_sizes,
    get_last_occurrence,
    indices_to_mask,
    qd_to_numpy,
    qd_to_torch,
    read_indexed_tensor,
    sanitize_index,
    tensor_to_array,
)

from ..base_solver import GravityMixin, Solver, TimeBasedMixin, kernel_set_info
from ..kinematic_solver import (
    KinematicScopedRenderContext,
    KinematicSolver,
    _fill_base_link_geom_offsets,
    _offset_world_shift,
    _select_links_offset,
)
from .abd.accessor import (
    CONSTRAINT_TYPE,
    kernel_control_dofs_force,
    kernel_control_dofs_position,
    kernel_control_dofs_position_velocity,
    kernel_control_dofs_velocity,
    kernel_get_links_acc,
    kernel_get_links_vel,
    kernel_set_dofs_act_bias,
    kernel_set_dofs_act_gain,
    kernel_set_dofs_armature,
    kernel_set_dofs_damping,
    kernel_set_dofs_force_range,
    kernel_set_dofs_frictionloss,
    kernel_set_dofs_kp,
    kernel_set_dofs_kv,
    kernel_set_dofs_limit,
    kernel_set_dofs_position,
    kernel_set_dofs_stiffness,
    kernel_set_dofs_vel_limit,
    kernel_set_drone_rpm,
    kernel_set_geoms_friction_ratio,
    kernel_set_global_sol_params,
    kernel_set_links_COM,
    kernel_set_links_inertia,
    kernel_set_links_mass,
    kernel_set_links_pos,
    kernel_set_links_quat,
    kernel_set_qpos,
    kernel_set_sol_params,
    kernel_wake_up_entities_by_items,
    kernel_wake_up_entities_by_links,
)
from .abd.diff import func_copy_next_to_state, kernel_copy_next_to_state_clear_coupling
from .abd.forward_dynamics import (
    func_clear_external_wrench,
    func_forward_dynamics,
    func_integrate,
    func_update_acc,
    kernel_compute_smooth_qacc,
    kernel_factor_mass_mat,
    kernel_forward_dynamics_without_qacc,
    kernel_integrate,
    kernel_refresh_invweight_and_meaninertia,
    kernel_torque_and_passive_force,
    kernel_update_acc,
    kernel_update_mass_mat,
    kernel_update_qacc_from_qvel_delta,
    kernel_update_qvel,
)
from .abd.forward_kinematics import (
    func_forward_velocity,
    func_update_cartesian_space,
    kernel_forward_kinematics_links_geoms,
    kernel_masked_forward_kinematics_links_geoms,
    kernel_update_cartesian_space,
    kernel_update_verts_for_geoms,
)
from .abd.island import func_build_islands, kernel_build_islands
from .abd.misc import (
    FORWARD_STATUS,
    MASS_MAT_ASSEMBLY,
    func_hibernate_island_if_settled,
    get_mass_mat_assembly,
    kernel_apply_links_external_wrench,
    kernel_clear_external_force,
    kernel_clear_hibernated_mass_mat_updated,
    kernel_init_entity_fields,
    kernel_init_equality_fields,
    kernel_init_geom_fields,
    kernel_init_link_dynamics,
    kernel_init_vert_fields,
    kernel_masked_reset_dynamic_constraints,
    kernel_masked_reset_hibernation,
    kernel_reset_dynamic_constraints,
    kernel_reset_hibernation,
    kernel_update_heterogeneous_link_info,
    kernel_wake_up_coupled_links,
)
from .collider.collider import Collider

# Importing the decomposed solve registers it with solve_body (see solver_breakdown.py)
from .constraint import solver_breakdown
from .constraint.backward import (
    kernel_manual_add_contact_constraints_bw,
    kernel_manual_add_equality_constraints_bw,
    kernel_manual_add_frictionloss_constraints_bw,
    kernel_manual_add_joint_limit_constraints_bw,
)
from .constraint.solver import (
    ConstraintSolver,
    func_add_equality_constraints,
    func_add_inequality_constraints,
    func_clear_links_constrained,
    func_resolve_post,
    solve_body,
)
from .planner import Planner
from .render import VARIANTS, RigidRenderGeoms

if TYPE_CHECKING:
    from genesis.engine.simulator import Simulator


# minimum constraint impedance
IMP_MIN = 0.0001
# maximum constraint impedance
IMP_MAX = 0.9999

# Minimum ratio between simulation timestep `_substep_dt` and time constant of constraints
TIME_CONSTANT_SAFETY_FACTOR = 2.0

# Friction coefficients of a geom whose options and asset both leave them unset
DEFAULT_FRICTION = 1.0
DEFAULT_FRICTION_TORSIONAL = 0.005
DEFAULT_FRICTION_ROLLING = 0.0001

# The bits of the substep status a substep combines on the host, as plain integers, cheaper to combine than the members
# of an IntEnum (see 'RigidSolver.substep').
FORWARD_UPDATED = int(FORWARD_STATUS.POS_UPDATED | FORWARD_STATUS.VEL_UPDATED)
FIXED_POSES_UPDATED = int(FORWARD_STATUS.FIXED_POSES_UPDATED)
MASS_MAT_UPDATED = int(FORWARD_STATUS.MASS_MAT_UPDATED)
MASS_MAT_L_UPDATED = int(FORWARD_STATUS.MASS_MAT_L_UPDATED)


def _sanitize_sol_params(
    sol_params, min_timeconst: float, default_timeconst: float | None = None, *, floor_timeconst: bool = True
):
    timeconst, dampratio, dmin, dmax, width, mid, power = sol_params.reshape((-1, 7)).T
    direct_mask = timeconst < 0.0
    if direct_mask.any():
        gs.logger.warning(
            "Constraint solver `timeconst` is negative, which parameterizes the constraint by its stiffness and its "
            "damping directly. Genesis does not support it for now, so the default time constant is used instead."
        )
        timeconst[direct_mask] = 0.0
        dampratio[direct_mask] = gu.default_solver_params()[1]
    if (timeconst < gs.EPS).any() and default_timeconst is not None:
        gs.logger.debug(
            f"Constraint solver time constant not specified. Using default value (`{default_timeconst:0.6g}`)."
        )
    invalid_mask = (timeconst > gs.EPS) & (timeconst + gs.EPS < min_timeconst)
    if invalid_mask.any():
        gs.logger.warning(
            "Constraint solver time constant should be greater than 2*substep_dt. timeconst is changed from "
            f"`{min(timeconst[invalid_mask]):0.6g}` to `{min_timeconst:0.6g}`). Decrease simulation timestep or "
            "increase timeconst to avoid altering the original value."
        )
    # An unspecified time constant takes the default, when there is one; a caller that passes none leaves it bare for
    # the floor to handle. The floor itself may be deferred, which contact assembly does so that it applies to the
    # mixed value of the two geoms rather than to each of them.
    if default_timeconst is not None:
        timeconst[timeconst < gs.EPS] = default_timeconst
    if floor_timeconst:
        timeconst[:] = timeconst.clip(min_timeconst)
    if (dampratio < gs.EPS).any():
        gs.raise_exception(
            "Constraint solver `dampratio` must be strictly positive. Despite its name, it controls spring stiffness, "
            "not damping. See `genesis.utils.geom.default_solver_params` for details."
        )
    dmin[:] = dmin.clip(IMP_MIN, IMP_MAX)
    dmax[:] = dmax.clip(IMP_MIN, IMP_MAX)
    mid[:] = mid.clip(IMP_MIN, IMP_MAX)
    width[:] = width.clip(0.0)
    power[:] = power.clip(1)
    return sol_params


class RIGID_STAGE(IntEnum):
    """The stages of a substep at which the rigid solver hands over to the coupler (see 'Coupler.resolve_handover')."""

    SUBSTEP_START = 0
    """The coupler runs first, and the solver then runs its substep whole."""
    CONSTRAINT_ASSEMBLY = 1
    """The coupler detects the collisions, then assembles and solves the contacts and the constraints itself.

    The solver has integrated the acceleration without constraints into the velocity of the dofs beforehand.
    'Coupler.couple' updates that velocity, which the solver then advances the configuration with.
    """
    CONSTRAINT_SOLVE = 2
    """The coupler solves the constraints that the solver assembled, together with its own coupling.

    'Coupler.couple' writes the solution into the state of the constraint solver (`qacc` and `qfrc_constraint`), or into
    the acceleration and the force of the dofs in a scene with `disable_constraint`. The solver then integrates it.
    """


class RigidSolver(GravityMixin, TimeBasedMixin, KinematicSolver, Solver[RigidOptions]):
    stage_cls = RIGID_STAGE
    entity_spec_cls: ClassVar[type[gs.entities.Spec]] = gs.entities.Rigid
    entity_selector_cls: ClassVar[type[gs.indices.Entity]] = gs.indices.RigidEntity

    _entity_classes = ((Drone, DroneEntity), (Terrain, TerrainEntity), (Morph, RigidEntity))
    # override typing
    _entities: list[RigidEntity] = gs.List()

    # ------------------------------------------------------------------------------------
    # --------------------------------- Initialization -----------------------------------
    # ------------------------------------------------------------------------------------

    def __init__(self, sim: "Simulator", options: RigidOptions) -> None:
        super().__init__(sim, options)

        self._material_pairs: list[MaterialPairDescription] = []
        self._n_contact_groups: int = 1
        self._has_material_pairs: bool = False

        self._enable_collision = options.enable_collision
        self._enable_multi_contact = options.enable_multi_contact
        self._enable_mujoco_compatibility = options.enable_mujoco_compatibility
        self._enable_joint_limit = options.enable_joint_limit
        self._enable_self_collision = options.enable_self_collision
        self._enable_neutral_collision = options.enable_neutral_collision
        self._enable_adjacent_collision = options.enable_adjacent_collision
        self._disable_constraint = options.disable_constraint
        self._max_collision_pairs = options.max_collision_pairs
        self._integrator = options.integrator
        self._box_box_detection = options.box_box_detection
        self._requires_grad = self._sim.options.requires_grad

        # Every link participates in the adjoint, including links at rest (see the use_hibernation option).
        self._use_hibernation = options.use_hibernation and not self._requires_grad
        self._is_mass_mat_reusable = False
        # The status a substep starts from when nothing was recorded since the last commit (see 'substep')
        self._committed_substep_status = 0

        # Resolve the hibernation velocity tolerance. MuJoCo compatibility uses MuJoCo's own default (1e-4); otherwise
        # use a coarser floor that a link reliably settles below across float precisions and dense contact piles, where
        # the contact solve leaves a larger residual resting-velocity jitter.
        if options.hibernation_thresh_vel is None:
            self._hibernation_thresh_vel = 1e-4 if self._enable_mujoco_compatibility else 2e-3
        else:
            self._hibernation_thresh_vel = options.hibernation_thresh_vel

        if options.friction_cone == gs.friction_cone.elliptic and self._requires_grad:
            gs.raise_exception("The elliptic friction cone is not supported yet when 'requires_grad' is True.")
        if options.box_box_detection and self._requires_grad:
            gs.raise_exception("Box-box contact detection is not supported yet when 'requires_grad' is True.")

        # Bounding friction against the developed normal force needs the contact to split into a normal row and a
        # friction disc, which only the elliptic cone provides. MuJoCo compatibility keeps the coupled cone regardless,
        # since letting sliding inflate the normal force is part of the behaviour being reproduced. The disc radius is
        # relatched every iteration, making the solve a successive approximation whose objective moves underneath the
        # solver; only Newton re-derives its curvature each iteration and lands on the fixed point, while conjugate
        # gradient carries a search history that the moving objective invalidates, leaving friction short.
        signorini_blocker = ""
        if self._enable_mujoco_compatibility:
            signorini_blocker = "'enable_mujoco_compatibility' is True"
        elif options.friction_cone != gs.friction_cone.elliptic:
            signorini_blocker = "it requires 'friction_cone' to be 'gs.friction_cone.elliptic'"
        elif options.constraint_solver != gs.constraint_solver.Newton:
            signorini_blocker = "it requires 'constraint_solver' to be 'gs.constraint_solver.Newton'"
        if options.contact_resolution is None:
            options.contact_resolution = (
                gs.contact_resolution.convex if signorini_blocker else gs.contact_resolution.signorini
            )
        elif options.contact_resolution == gs.contact_resolution.signorini and signorini_blocker:
            gs.raise_exception(
                f"'contact_resolution' cannot be 'gs.contact_resolution.signorini' when {signorini_blocker}."
            )
        self._contact_resolution = options.contact_resolution

        # A high tangential-to-normal impedance ratio suppresses the tangential creep of regularized friction that
        # lets resting structures slowly slide apart under their own weight. With the elliptic cone the tangential
        # rows are stiffened independently, so it resolves to a high ratio - except under MuJoCo compatibility, where
        # behavioral parity with MuJoCo (whose own default is 1) takes priority. The pyramidal cone mixes the normal
        # direction into every row, so it always keeps the neutral default of 1.
        if options.impratio is None:
            if options.friction_cone == gs.friction_cone.elliptic and not self._enable_mujoco_compatibility:
                options.impratio = 100.0
            else:
                options.impratio = 1.0

        # The structure of the entities added so far, which 'add_entity' and 'attach' keep up to date
        self._geoms: list[RigidGeom] = gs.List()
        self._equalities: list[RigidEquality] = gs.List()
        self._n_verts = 0
        self._n_free_verts = 0
        self._n_fixed_verts = 0
        self._n_faces = 0
        self._n_edges = 0

        self.collider = None
        self.island_state = None
        self.constraint_solver = None
        self._planner: Planner | None = None
        # The writes outside the substeps that leave the sleeping trees without their mass matrix (see 'substep')
        self._hibernated_mass_mat_tracker = None
        # Whether any runtime equality constraint was written since the build or the last full reset (see 'set_state')
        self._dynamic_constraints_tracker = None

        self.qpos: qd.Tensor | qd.Field | qd.Ndarray | None = None

    @property
    def planner(self) -> Planner:
        if self._planner is None:
            self._planner = Planner(self)
        return self._planner

    def add_entity(
        self,
        idx: int,
        surface: Surface | None,
        spec: "gs.entities.Rigid | None",
        desc: RigidEntityDescription | None = None,
    ) -> RigidEntity:
        entity = super().add_entity(idx, surface, spec, desc)
        self._geoms.extend(entity.geoms)
        self._equalities.extend(entity.equalities)
        self._n_verts += entity.n_verts
        self._n_faces += entity.n_faces
        self._n_edges += entity.n_edges
        # The vertices of a link the world carries are stored once for every environment (see 'batch_fixed_verts').
        # The entity comes last, so its vertices end both pools, wherever an attachment restored above moved them.
        n_free_verts, n_fixed_verts = entity._free_verts_state_start, entity._fixed_verts_state_start
        for link in entity.links:
            if link.is_fixed and not entity._batch_fixed_verts:
                n_fixed_verts += link.n_verts
            else:
                n_free_verts += link.n_verts
        self._n_free_verts, self._n_fixed_verts = n_free_verts, n_fixed_verts
        return entity

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        # A link the world carries holds None where its asset states nothing (see 'RigidLinkDescription'). The solver
        # stores a value for every link, and the inertial of such a link never enters the dynamics, so zero it is.
        for link in self.links:
            if link.is_fixed:
                desc = link.desc
                if desc.mass is None:
                    desc.mass = 0.0
                if desc.inertial_pos is None:
                    desc.inertial_pos = gu.zero_pos()
                if desc.inertial_quat is None:
                    desc.inertial_quat = gu.identity_quat()
                if desc.inertia is None:
                    desc.inertia = np.zeros((3, 3), dtype=gs.np_float)

        # The simulator settles the substep shared by every solver before building them, possibly at the rate another
        # solver asks for, so the time constants are floored against it here rather than at construction.
        self._sol_min_timeconst = TIME_CONSTANT_SAFETY_FACTOR * self._substep_dt
        self._sol_default_timeconst = None
        if self._options.constraint_timeconst is not None:
            self._sol_default_timeconst = max(self._options.constraint_timeconst, self._sol_min_timeconst)

        self.n_geoms_ = max(1, self.n_geoms)
        self.n_verts_ = max(1, self.n_verts)
        self.n_faces_ = max(1, self.n_faces)
        self.n_edges_ = max(1, self.n_edges)
        self.n_free_verts_ = max(1, self.n_free_verts)
        self.n_fixed_verts_ = max(1, self.n_fixed_verts)
        self.max_equalities_ = max(1, self.n_equalities + self._options.max_dynamic_constraints)

        # Resolve precision-dependent tolerance default. The convergence thresholds reference the scene's free-motion
        # cost (see func_exit_decision in linesearch.py), which stands an order of magnitude above the bare inertia
        # for a metre-scale scene under standard gravity, so the ratio drops by as much to leave the thresholds where
        # they stood. Reproducing the reference behaviour compares against the inertia and keeps its value.
        if self._options.tolerance is None:
            self._options.tolerance = 1e-5 if gs.qd_float == qd.f32 else 1e-8
            if not self._enable_mujoco_compatibility:
                self._options.tolerance *= 0.1

        super().build(n_envs)

        self._init_vert_fields()
        self._init_geom_fields()
        self._init_equality_fields()
        self._init_dof_length()

        # Compute the pose of every link in the neutral configuration and update the pose of all the geometries,
        # including inactive variants for a given env: the step updates the active variant alone, so this is the only
        # pose the inactive ones get (see func_update_geoms_link). The collider built next relies on these updated poses
        # to determine which geom pairs are valid.
        kernel_update_cartesian_space(
            self.dyn_state,
            self.dyn_info,
            self.rigid_info,
            self.rigid_config,
            force_update_all_geoms=True,
            is_backward=False,
        )

        self.collider = Collider(self)

        # The islands of the kinematic trees, rebuilt every substep once the contacts are detected (see
        # func_build_islands in abd/island.py), whose neighbor lists of the trees hold two entries per contact the
        # constraint solve takes at most (see the option 'max_contacts', which the collider resolves). Allocated right
        # before the constraint state with no kernel launch in between, so both share one buffer.
        self.island_state = IslandState(
            sizes=dict(
                envs=self.n_envs_,
                dofs=self.n_dofs_,
                links=self.n_links_,
                trees=self.n_trees_,
                contacts=self._options.max_contacts,
            ),
            env_first=dict(cooperative=self.rigid_config.enable_constraint_env_first),
            unused=dict(
                hibernation=not self._use_hibernation,
                tree_list=not (self.rigid_config.sparse_solve or self.rigid_config.enable_tree_hessian),
                rcm=not self.rigid_config.sparse_solve,
            ),
        )
        self.changelog.register_arrays(iter_data(self, "island_state"))
        self.constraint_solver = ConstraintSolver(self)
        # A static link belongs to no tree, so the partition build labels it with no island (see
        # func_build_islands_per_env): its slot of links_island_idx holds -1 for the life of the scene. The daisy chain
        # of the sleeping islands starts empty (-1, no successor). It persists across steps, written when an island
        # falls asleep and cleared when it wakes.
        self.island_state.links_island_idx.fill(-1)
        if self._use_hibernation:
            self.island_state.hibernated_next_link_idx.fill(-1)
        # A single-island scene keeps one island holding the links of its one tree. The labels of these links, and under
        # hibernation the list of the links of the island that the sleep and wake paths read, are written once here. The
        # partition build leaves them (see func_build_single_island_per_env). The reads are copies, since a view of an
        # array on CPU is read-only.
        if self.rigid_config.is_single_island:
            links_idx = np.flatnonzero(qd_to_numpy(self.rigid_info.links_tree_idx) == 0)
            links_island_idx = qd_to_numpy(self.island_state.links_island_idx, copy=True)
            links_island_idx[links_idx] = 0
            self.island_state.links_island_idx.from_numpy(links_island_idx)
            if self._use_hibernation:
                island_links_idx = qd_to_numpy(self.island_state.links_idx, copy=True)
                island_links_idx[: len(links_idx)] = links_idx[:, None]
                self.island_state.links_idx.from_numpy(island_links_idx)
                for link_slice in (self.island_state.link_slices.n_items, self.island_state.link_slices.next_idx):
                    link_slice_np = qd_to_numpy(link_slice, copy=True)
                    link_slice_np[0] = len(links_idx)
                    link_slice.from_numpy(link_slice_np)

        collider_info = self.collider.collider_info
        self.register_errors(
            self._errno,
            {
                RIGID_ERROR_CODE.OVERFLOW_BROAD_PAIRS: lambda: (
                    "Exceeding max number of geom pairs whose bounding boxes overlap "
                    f"({collider_info.max_broad_pairs[None]}). Please increase the value of "
                    f"{type(self).__name__}'s option 'multiplier_collision_broad_phase'."
                ),
                RIGID_ERROR_CODE.OVERFLOW_RAW_CONTACTS: lambda: (
                    f"Exceeding max number of contact points before pruning ({collider_info.max_raw_contacts[None]}). "
                    f"Please increase the value of {type(self).__name__}'s option 'max_collision_pairs'."
                ),
                RIGID_ERROR_CODE.OVERFLOW_CONTACTS: lambda: (
                    f"Exceeding max number of post-pruning contact points ({collider_info.max_contacts[None]}) "
                    "supported by the constraint solver. Please increase the value of "
                    f"{type(self).__name__}'s option 'max_contacts'."
                ),
                RIGID_ERROR_CODE.UNSUPPORTED_COLLISION_PAIR: lambda: (
                    "Contacts of a terrain or a non-convex geom are not supported yet when 'requires_grad' is True. Set "
                    "'convexify=True' on a mesh, or 'collision=False' where its contacts do not matter."
                    if self._requires_grad
                    else "Collision between a non-convex geom and a terrain is not supported. Set 'convexify=True' or "
                    "filter this pair out via 'contype'/'conaffinity'."
                ),
                RIGID_ERROR_CODE.INVALID_CONTACT_NAN: lambda: (
                    "Collision detection reported a contact whose position, normal or penetration is not finite. This "
                    "is a solver-internal error, please report it."
                ),
                RIGID_ERROR_CODE.INVALID_LINE_SEARCH: lambda: (
                    "The rigid constraint line search produced a non-finite step, cost or derivative. Check the applied "
                    "controls and the simulation timestep."
                ),
                RIGID_ERROR_CODE.INVALID_FORCE_NAN: lambda: (
                    "Invalid constraint forces causing 'nan'. Please decrease Rigid simulation timestep."
                ),
                RIGID_ERROR_CODE.INVALID_ACC_NAN: lambda: (
                    "Invalid accelerations causing 'nan' or 'inf'. Please decrease Rigid simulation timestep, or check "
                    "the controls given to the dofs."
                ),
                RIGID_ERROR_CODE.OVERFLOW_PLANNER_EXCLUSIONS: lambda: (
                    "Too many boundary-configuration contacts for the planner exclusion lists. The start or goal "
                    "configuration is deeply entangled with the world."
                ),
            },
        )
        self._refresh_invweight_and_meaninertia(force_update=False)

        # Fill in the default rotor inertia (see 'KinematicVariantDescription'), one variant per environment. It is
        # written to the armature field from the host once the parsed inverse weights stand, and a second refresh
        # recomputes the ones it changes: those of every degree of freedom and link of the kinematic roots holding a
        # defaulted joint. The parsed inverse weights stand everywhere else.
        dofs_idx, dofs_default, dofs_link = [], [], []
        for entity in self._entities:
            rotor_links = [
                link
                for link in entity.links
                if link.n_dofs == 1 and link.joints[0].type in (gs.JOINT_TYPE.REVOLUTE, gs.JOINT_TYPE.PRISMATIC)
            ]
            if not rotor_links:
                continue
            # Only a scene or robot description file yields a rotor link, and those morphs state a default armature.
            if entity.desc.variants:
                variants_default = np.array([variant.default_armature or 0.0 for variant in entity.desc.variants])
            else:
                variants_default = np.array([entity.main_morph.default_armature or 0.0])
            envs_default = variants_default[_balanced_variant_mapping(variants_default.size, self.n_envs_)]
            if (envs_default <= 0.0).all():
                continue
            dofs_idx.extend(link.dof_start for link in rotor_links)
            dofs_default.extend([envs_default] * len(rotor_links))
            dofs_link.extend(rotor_links)
        if dofs_idx:
            # Field layout, batch last, since the arrays are written back as fields.
            dofs_armature = qd_to_numpy(self.dyn_info.dofs.armature, transpose=False, copy=True)
            is_default = (np.atleast_2d(dofs_armature[dofs_idx].T) <= 0.0).all(axis=0)
            if is_default.any():
                dofs_idx = np.array(dofs_idx)[is_default]
                default_armature = np.stack(dofs_default, axis=1)[:, is_default]
                dofs_armature[dofs_idx] = default_armature.T if self._options.batch_dofs_info else default_armature[0]
                self.dyn_info.dofs.armature.from_numpy(dofs_armature)
                roots_idx = {link.root_idx for link, is_dof_default in zip(dofs_link, is_default) if is_dof_default}
                roots_links = [link for link in self.links if link.root_idx in roots_idx]
                dofs_invweight = qd_to_numpy(self.dyn_info.dofs.invweight, transpose=False, copy=True)
                dofs_invweight[[i_d for link in roots_links for i_d in range(link.dof_start, link.dof_end)]] = -1.0
                self.dyn_info.dofs.invweight.from_numpy(dofs_invweight)
                links_idx = [link.idx for link in roots_links]
                links_invweight = qd_to_numpy(self.dyn_info.links.invweight, transpose=False, copy=True)
                links_invweight[links_idx] = -1.0
                self.dyn_info.links.invweight.from_numpy(links_invweight)
                self._refresh_invweight_and_meaninertia(force_update=False)

        # The constraint solver decides it has converged from quantities summed over the whole scene, and every DOF of
        # a link contributes a cost of the order of the link's mass. A link whose mass is a tolerance-fraction of the
        # scene total therefore contributes less than the tolerance, and the solve stops while that link still carries
        # residual. The floor below follows the tolerance linearly, down to the resolution of the working precision in
        # kilograms. The scene total is summed before the loop below folds each link into its parent, after which every
        # entry holds the mass of a whole subtree, which is what the floor is compared against.
        links_subtree_mass = np.atleast_2d(qd_to_numpy(self.dyn_info.links.inertial_mass, transpose=True, copy=True))
        movable_links_idx = np.flatnonzero([link.n_dofs > 0 for link in self.links])
        if movable_links_idx.size:
            total_mass = links_subtree_mass[:, movable_links_idx].sum(axis=1)
            for i_l in reversed(range(self.n_links)):
                if self.links[i_l].parent_idx >= 0:
                    links_subtree_mass[:, self.links[i_l].parent_idx] += links_subtree_mass[:, i_l]
            movable_links_mass = links_subtree_mass[:, movable_links_idx]
            mass_floor = np.maximum(self._options.tolerance * total_mass, 0.2 * self._options.tolerance)[:, None]
            i_b_min, i_l_min = np.unravel_index((movable_links_mass / mass_floor).argmin(), movable_links_mass.shape)
            mass_min = movable_links_mass[i_b_min, i_l_min]
            if mass_min < mass_floor[i_b_min, 0]:
                link = self.links[movable_links_idx[i_l_min]]
                if gs.qd_float == qd.f32:
                    remedy = "Use 64-bit simulation precision or tighten the solver tolerance."
                else:
                    remedy = "Tighten the solver tolerance."
                gs.logger.warning(
                    f"Link '{link.name}' has mass {mass_min:.1e}, too small for the constraint solver to be "
                    f"numerically stable. {remedy} Note that increasing the solver iterations would not help."
                )

        # Morph pose offset of each collision geom, conjugated into the geom's own frame so the relative getters
        # revert it for geoms rotated relative to the link. Each root link carries its own offset; child-link geoms
        # inherit it through the kinematic chain and keep an identity offset. Forward offset device tensors, None when
        # everything is identity; the relative geom getters recompute the inverse.
        geoms_offset_pos = np.zeros((self.n_geoms, 3), dtype=gs.np_float)
        geoms_offset_quat = np.tile(gu.identity_quat(), (self.n_geoms, 1))
        for entity in self._entities:
            ranges = entity.base_link._variant_geom_ranges if entity._desc.variants else None
            _fill_base_link_geom_offsets(geoms_offset_pos, geoms_offset_quat, entity, entity.geoms, ranges)
        self._geoms_offset_pos = self._geoms_offset_quat = None
        if not (
            np.allclose(geoms_offset_pos, 0.0, atol=gs.EPS)
            and np.allclose(gu.quat_to_xyz(geoms_offset_quat), 0.0, atol=gs.EPS)
        ):
            self._geoms_offset_pos = torch.from_numpy(geoms_offset_pos).to(device=gs.device, dtype=gs.tc_float)
            self._geoms_offset_quat = torch.from_numpy(geoms_offset_quat).to(device=gs.device, dtype=gs.tc_float)

        self._is_built = True

        # Only a step computes the mass matrix and its factor otherwise, so these refreshes are what makes a read of
        # them after a write of the configuration, such as 'get_mass_mat', return them at the new configuration instead
        # of None. The mass matrix is assembled from the poses of the links, which its launch refreshes first as it
        # reads them. A mask of environments refreshes every one of them, these kernels taking indices alone.
        solver = weakref.proxy(self)

        def refresh_mass_mat(envs_idx: torch.Tensor | None) -> None:
            if envs_idx is None or envs_idx.dtype == torch.bool:
                envs_idx = solver._envs_idx
            kernel_update_mass_mat(envs_idx, solver.dyn_state, solver.dyn_info, solver.rigid_info, solver.rigid_config)

        def refresh_mass_mat_factor(envs_idx: torch.Tensor | None) -> None:
            if envs_idx is None or envs_idx.dtype == torch.bool:
                envs_idx = solver._envs_idx
            kernel_factor_mass_mat(envs_idx, solver.dyn_state, solver.dyn_info, solver.rigid_info, solver.rigid_config)

        self.changelog.register_refresh(refresh_mass_mat)
        self.changelog.register_refresh(refresh_mass_mat_factor)
        # The external wrench applied to the links holds over the next step, then stays as the step left it until the
        # next write of it or the next step clears it (see 'ChangeLog.mark_stale')
        self.changelog.register_refresh(self.clear_external_force)
        if self._use_hibernation:
            links_is_reached = torch.empty((self.n_links,), dtype=gs.tc_bool, device=gs.device)
            if self.n_dofs > 0:
                joints_link_idx = np.array([joint.link.idx for joint in self.joints], dtype=gs.np_int)
                qs_link_idx = np.repeat(joints_link_idx, [joint.n_qs for joint in self.joints])
                self.rigid_info.qs_link_idx.from_numpy(qs_link_idx)

            def wake_up_entities(record: ChangeRecord) -> None:
                """Wake up the entities, with their hibernated islands, holding the links some writes reached.

                The record tells the environments and the links, dofs or configuration entries each write named (see
                'ChangeRecord.masks'), a write naming none of them reaching every link. A write reaches the links
                holding what it names and their kinematic subtrees, which it moves. The step acts on awake links alone,
                so a state written to a sleeping link counts once it wakes, before the next step reads it. A write also
                wakes the links resting on or constrained to the links it reaches, which would stay asleep where they
                were otherwise, such as those a fixed link holds, which never sleeps.
                """
                for envs_idx, items in record.masks or ((None, None),):
                    envs_idx = solver._sim.sanitize_envs_idx(envs_idx)
                    for name, items_idx in items or (("links_idx", None),):
                        if name == "links_idx":
                            links_idx = sanitize_index(
                                items_idx, expected_size=-1, max_size=solver.n_links, dim=0, name=name
                            )
                            kernel_wake_up_entities_by_links(
                                links_idx,
                                envs_idx,
                                links_is_reached,
                                solver.dyn_state,
                                solver.island_state,
                                solver.collider.collider_state,
                                solver.dyn_info,
                                solver.rigid_info,
                                solver.rigid_config,
                            )
                        else:
                            n_items = solver.n_dofs if name == "dofs_idx" else solver.n_qs
                            items_idx = sanitize_index(items_idx, expected_size=-1, max_size=n_items, dim=0, name=name)
                            kernel_wake_up_entities_by_items(
                                items_idx,
                                envs_idx,
                                solver.dyn_state,
                                solver.island_state,
                                solver.dyn_info,
                                solver.rigid_info,
                                solver.rigid_config,
                                is_dof=name == "dofs_idx",
                            )

            # The writes from outside a step wake the links they reach, a step putting its own links to sleep
            tracker = Tracker(
                self.changelog,
                StateChange.GEOMETRY,
                StateChange.DYNAMICS,
                StateChange.INPUT,
                follow_commits=False,
                track_item_indices=True,
            )
            self.changelog.register_refresh(wake_up_entities, tracker=tracker)
            self._hibernated_mass_mat_tracker = self.changelog.track(self.rigid_info.mass_mat, self.rigid_info.qpos)
        self._dynamic_constraints_tracker = self.changelog.track(self.dyn_info.equalities.n_dynamic_constraints)
        self._dynamic_constraints_tracker.pull()

    def refresh_forward_kinematics(self, envs_idx: torch.Tensor | None) -> None:
        # The geoms are refreshed alongside the links, collision and ray casting reading the poses of the geoms
        if envs_idx is None:
            envs_idx = self._envs_idx
        if envs_idx.dtype == torch.bool:
            kernel_refresh = kernel_masked_forward_kinematics_links_geoms
        else:
            kernel_refresh = kernel_forward_kinematics_links_geoms
        kernel_refresh(envs_idx, self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config)

    def _resolve_broadphase_traversal(self):
        if self._options.broadphase_traversal is not None:
            return self._options.broadphase_traversal
        # The valid link pairs are shared by every environment, while a heterogeneous environment carries one variant of
        # each entity. ALL_VS_ALL tests the link pairs of every variant in every environment, those of the variants it
        # does not carry failing on their empty axis-aligned bounding box (see func_collision_clear), whereas
        # sweep-and-prune (SAP) sorts those empty boxes out of the sweep.
        if gs.backend == gs.cpu or self._has_heterogeneous_entities:
            return gs.broadphase_traversal.SAP
        return gs.broadphase_traversal.ALL_VS_ALL

    def _build_config(self):
        # The scene has sparse structure when it holds several independent dof-carrying entities or free joints
        # (multi-island block structure), or when a branched kinematic tree leaves more than half of the lower triangle
        # of its mass matrix structurally zero. In both cases the CPU sparse Jacobian and post-order skyline factor pay
        # off over the dense single-chain path.
        n_dof_entities = sum(entity.n_dofs > 0 for entity in self.entities)
        n_free_joints = sum(joint.type == gs.JOINT_TYPE.FREE for joint in self.joints)
        has_multi_island_structure = n_dof_entities >= 2 or n_free_joints >= 2

        links_n_dofs = np.array([link.n_dofs for link in self.links], dtype=gs.np_int)
        links_chain_n_dofs = links_n_dofs.copy()
        links_ancestor_idx = self._links_parent_idx
        while (links_ancestor_idx >= 0).any():
            has_ancestor = links_ancestor_idx >= 0
            links_chain_n_dofs += np.where(has_ancestor, links_n_dofs[links_ancestor_idx], 0)
            links_ancestor_idx = np.where(has_ancestor, self._links_parent_idx[links_ancestor_idx], -1)
        self._links_chain_n_dofs = links_chain_n_dofs
        n_mass_nnz = (links_n_dofs * (links_chain_n_dofs - links_n_dofs) + links_n_dofs * (links_n_dofs + 1) // 2).sum()
        has_sparse_tree_structure = self.n_dofs > 0 and 2 * n_mass_nnz < self.n_dofs * (self.n_dofs + 1) // 2

        # sparse_solve=None resolves automatically: the sparse Jacobian makes the per-iteration Jacobian-vector
        # products, the row-to-island lookup and the per-island Hessian assembly cost O(nonzeros) instead of
        # O(n_rows * n_dofs), and the post-order skyline factor avoids fill-in across independent branches. An explicit
        # value overrides this on CPU. On GPU the dense tiled path is faster, so the sparse representation is dropped
        # there whatever the option says.
        if self._options.sparse_solve is None:
            sparse_solve = (
                gs.backend == gs.cpu
                and not self._enable_mujoco_compatibility
                and (has_multi_island_structure or has_sparse_tree_structure)
            )
        else:
            sparse_solve = self._options.sparse_solve
            if sparse_solve and gs.backend != gs.cpu:
                gs.logger.warning(
                    "'sparse_solve' is ignored on the GPU backend, where the dense tiled factorization is faster."
                )
        sparse_solve = sparse_solve and gs.backend == gs.cpu

        is_newton = self._options.constraint_solver == gs.constraint_solver.Newton
        is_elliptic = self._options.friction_cone == gs.friction_cone.elliptic
        is_fp32 = gs.qd_float == qd.f32

        # Under the elliptic cone any middle-zone contact invalidates the Cholesky factor every Newton iteration, so
        # a contact-dense solve rebuilds it nearly every iteration; persisting the cone-free assembled Hessian turns
        # each rebuild into an envelope copy (see the nt_H declaration in constraint/data.py for the packed storage).
        # Confined to the CPU per-island skyline path that owns per-iteration rebuilds, the GPU arms rebuilding through
        # the tiled assembly.
        enable_cone_free_hessian_reuse = is_elliptic and gs.backend == gs.cpu and sparse_solve and is_newton

        # The tiled per-island seed (see enable_tiled_island_seed in rigid/data.py) replaces a per-env thread walking
        # O(n^3) dependent loads, slower than the whole Newton iteration above the core count. The cooperative solve
        # kernels run one warp per env, which stops paying once the envs alone saturate the GPU. Their lanes share the
        # constraint rows as well as the dofs, so they pay off below 16 dofs too, as long as the scene can hold many
        # rows: a single threaded or conforming contact of a non-convex geom takes over a hundred of them, while one
        # moving body or a short mechanism (cart-pole, door, drone) of convex geoms, or spheres touching at one point
        # each, leave the lanes idle. Both are dense-only.
        # Outside performance mode the ndarray kernels serve every scene shape, so the static config drops the scene
        # bounds whose generic value costs little.
        is_generic = gs.use_ndarray
        is_undersaturated = is_generic or self.n_envs_ <= get_gpu_core_count()
        point_types = (gs.GEOM_TYPE.SPHERE, gs.GEOM_TYPE.ELLIPSOID)
        has_many_rows = (
            is_generic
            or any(not geom.is_convex for geom in self.geoms)
            or (self.n_dofs > 6 and sum(geom.type not in point_types for geom in self.geoms) > 2)
        )
        enable_tiled_island_seed = (
            gs.backend != gs.cpu
            and not sparse_solve
            and self.n_dofs > 0
            and (self.n_dofs >= 16 or (is_undersaturated and has_many_rows))
        )
        enable_cooperative_constraint_kernels = enable_tiled_island_seed and is_undersaturated
        # Dofs per kinematic tree, counted from the links here since _init_tree_fields runs once the fields this config
        # sizes are allocated. A scene holding one tree forms at most one island per env, and the per-island passes
        # read the env's plain ranges.
        tree_links = np.flatnonzero(self._links_tree_root_idx >= 0)
        trees_n_dofs = np.bincount(
            self._links_tree_root_idx[tree_links], np.array([link.n_dofs for link in self.links])[tree_links]
        )
        self._min_tree_dofs = trees_n_dofs[trees_n_dofs > 0].min() if self.n_dofs else 0
        is_single_island = self._n_trees == 1 and not is_generic
        # Above the cooperative bound one thread per env saturates the GPU, where the scalar dense Cholesky of an env's
        # one block beats the tiled factor, so the seed kernel assembles the block and the monolith factors it.
        has_scalar_seed_factor = (
            enable_tiled_island_seed and is_single_island and not enable_cooperative_constraint_kernels
        )
        # A CPU thread runs a contiguous range of environments, one after the other (see _allocate in data.py)
        enable_constraint_env_first = (
            gs.backend == gs.cpu or enable_cooperative_constraint_kernels or self.sim.para_level < gs.PARA_LEVEL.ALL
        )

        # The level sweep (see func_sweep_links_by_level) syncs the lanes of a block, which the CPU does not offer, and
        # which a reversed launch replaces by the serial walk (see reversed_with). The serial walks run one thread per
        # tree or root and env through all the links of its group, so they take as long as the longest group. The lanes
        # of an env step through a level in chunks of their count, so the sweep stays within that time while its lane
        # steps over all the levels and envs fit in the cores times the longest group. Past that bound it only adds
        # instructions to a busy GPU, whether the links are grouped by tree or by root.
        enable_level_sweep = gs.backend != gs.cpu
        if enable_level_sweep and not is_generic:
            n_lanes = RigidConfig.level_sweep_n_lanes
            for links_group_idx, links_level in (
                (self._links_tree_root_idx, self._links_tree_level),
                (self._links_root_idx, self._links_root_level),
            ):
                group_links = np.flatnonzero(links_level >= 0)
                if group_links.size:
                    _, groups_n_links = np.unique(links_group_idx[group_links], return_counts=True)
                    _, levels_n_links = np.unique(
                        links_group_idx[group_links] * self.n_links + links_level[group_links], return_counts=True
                    )
                    n_lane_steps = n_lanes * (-(-levels_n_links // n_lanes)).sum() * self.n_envs_
                    enable_level_sweep &= bool(n_lane_steps <= groups_n_links.max() * get_gpu_core_count())

        # A dense factor runs one block per island, the tree factor one lane. On a large GPU the dense factor wins
        # on short chains when the batch cannot fill one warp per compute unit. A wider coupled system fills a dense
        # tile sooner, while the tree factor only needs the paths of its active coupling rows.
        n_gpu_units = max(get_gpu_core_count() // get_gpu_cores_per_unit(), 1)
        max_chain_dofs = int(links_chain_n_dofs.max(initial=0))
        chain_dofs_min = 30
        is_large_batch = self.n_envs_ >= 32 * n_gpu_units
        if gs.backend != gs.cpu and not is_elliptic:
            chain_dofs_min = 60
            if is_fp32 and is_newton and (is_large_batch or self.n_dofs >= 96):
                chain_dofs_min = 36
        # The backward pass reverses only the dense factorization. The tree Newton solve recomputes constraint forces
        # after the solve (see func_resolve_post), which would overwrite those supplied by a custom coupler.
        enable_tree_factor = (
            max_chain_dofs >= chain_dofs_min
            and not self._requires_grad
            and not (self._handover_stage == RIGID_STAGE.CONSTRAINT_SOLVE and is_newton)
        )
        enable_tree_hessian = enable_tree_factor and is_newton

        # A dense fallback requires explicit contact Jacobians even when no island uses it. Sharing a small coupled
        # island across GPU lanes offsets that cost in double precision.
        coupled_dense_dofs_max = 0
        if enable_tree_hessian and gs.backend != gs.cpu and not is_fp32:
            coupled_dense_dofs_max = 160 if is_elliptic else 240
        # An island holds at most every dof of the scene
        dense_island_dofs_max = min(self.n_dofs, coupled_dense_dofs_max) if enable_tree_hessian else self.n_dofs

        rigid_config = dict(
            backend=gs.backend,
            para_level=self.sim.para_level,
            requires_grad=self.sim.options.requires_grad,
            use_hibernation=self._use_hibernation,
            batch_links_info=self._options.batch_links_info,
            batch_dofs_info=self._options.batch_dofs_info,
            batch_joints_info=self._options.batch_joints_info,
            enable_mujoco_compatibility=self._enable_mujoco_compatibility,
            enable_elliptic_friction=is_elliptic,
            enable_signorini_contact=self._contact_resolution == gs.contact_resolution.signorini,
            enable_torsional_friction=self._options.enable_torsional_friction,
            enable_rolling_friction=self._options.enable_rolling_friction,
            enable_multi_contact=self._enable_multi_contact,
            enable_collision=self._enable_collision,
            enable_joint_limit=self._enable_joint_limit,
            box_box_detection=self._box_box_detection,
            sparse_solve=sparse_solve,
            enable_cone_free_hessian_reuse=enable_cone_free_hessian_reuse and not enable_tree_hessian,
            enable_tree_factor=enable_tree_factor,
            coupled_dense_dofs_max=coupled_dense_dofs_max,
            integrator=self._integrator,
            solver_type=self._options.constraint_solver,
            broadphase_traversal=self._resolve_broadphase_traversal(),
            # On GPU, distribute the rows when the environments alone cannot fill the device. On CPU, walk only the
            # active rows of each environment (see _func_initialize_Jaref_serial).
            enable_parallel_init=gs.backend != gs.cpu and (is_generic or self.n_envs <= get_gpu_core_count()),
            enable_level_sweep=enable_level_sweep,
            enable_tiled_island_seed=enable_tiled_island_seed,
            enable_cooperative_constraint_kernels=enable_cooperative_constraint_kernels,
            has_scalar_noslip=self._options.noslip_iterations > 0,
            is_single_island=is_single_island,
            has_scalar_seed_factor=has_scalar_seed_factor,
            enable_constraint_env_first=enable_constraint_env_first,
        )

        # The monolith is faster on CPU. Only Newton supports a differentiable decomposed solve.
        if gs.backend == gs.cpu or (self._requires_grad and not is_newton):
            rigid_config["prefer_decomposed_solver"] = 0

        # Per-DOF mass-block bounds (see dofs_mass_block_start in rigid/data.py), computed here because the tiled
        # factor arms below are sized for the largest block; _init_tree_fields uploads them.
        links_by_idx = {link.idx: link for link in self.links}
        dofs_mass_block_start = np.arange(self.n_dofs_, dtype=gs.np_int)
        for link in self.links:
            if link.n_dofs == 0:
                continue
            root_link = link
            node = link
            while node.parent_idx != -1:
                node = links_by_idx[node.parent_idx]
                if node.n_dofs > 0:
                    root_link = node
            dofs_mass_block_start[link.dof_start : link.dof_end] = root_link.dof_start
        mass_blocks_end_by_start = np.empty(self.n_dofs_, dtype=gs.np_int)
        for i_d in range(self.n_dofs_):
            mass_blocks_end_by_start[dofs_mass_block_start[i_d]] = i_d + 1
        dofs_mass_block_end = mass_blocks_end_by_start[dofs_mass_block_start]

        # Blocks form clean intervals: attach() is the only source of cross-entity blocks and rejects any layout that
        # would interleave foreign DOFs inside a merged one (see RigidEntity.attach).
        self._dofs_mass_block_start = dofs_mass_block_start
        self._dofs_mass_block_end = dofs_mass_block_end

        if self.is_active:
            # The tiled and cooperative Cholesky kernels trade per-env serial work for cross-lane parallelism, so they
            # only help while envs alone do not already saturate the GPU. Above that env count one-thread-per-env keeps
            # every core busy and the scalar path wins; below it the parallel kernels hide latency by swapping warps.
            # The crossover is also hardware- and kernel-dependent, so the env threshold (GPU core count) is a heuristic
            # and a dynamic timer-based selection would be more accurate still.
            # Largest mass block in DOFs, the unit the per-block factor is sized for: merged entities can make a block
            # exceed any single entity (see attach).
            max_block_dofs = int((dofs_mass_block_end - dofs_mass_block_start).max()) if self.n_dofs else 0
            if gs.backend != gs.cpu:
                max_tiled_envs = get_gpu_core_count()
                envs_undersaturate = self.n_envs <= max_tiled_envs

                # Register tile of the mass-matrix Cholesky kernels and unit of the island tile caps, see
                # cholesky_tile_size_for in constraint/solver.py.
                cholesky_tile_size = 32 if is_generic else cholesky_tile_size_for(self.n_dofs)

                # A shared tile holds the dofs it factors rounded up to the next size of get_gpu_shared_tile_sizes,
                # which bounds the sizes compiled while keeping the occupancy of the tightest fit. A mass block above
                # the largest size factors outside the shared tile, which leaves the tile size unused.
                shared_tile_sizes = get_gpu_shared_tile_sizes(2 if is_generic else 8)
                is_mass_matrix_in_shared = max_block_dofs <= shared_tile_sizes[-1]
                max_dofs_per_block = min(
                    (size for size in shared_tile_sizes if size >= max_block_dofs), default=shared_tile_sizes[-1]
                )

                if (
                    enable_tree_hessian
                    and enable_cooperative_constraint_kernels
                    and is_fp32
                    and not is_elliptic
                    and not self._enable_mujoco_compatibility
                    and not self._options.noslip_iterations
                ):
                    # The projection holds up to half as many coupled rows as dofs. Use twice the largest square tile
                    # for wide islands and half a tile to let several blocks run together on short chains. Both widths
                    # span whole warps. Outside performance mode one kernel serves every scene size on the device.
                    tile_size = shared_tile_sizes[-1]
                    small_dofs, large_dofs = (-(-n // 32) * 32 for n in (tile_size // 2, 2 * tile_size))
                    rigid_config["tree_projection_dofs"] = (
                        small_dofs if not is_generic and self.n_dofs <= small_dofs else large_dofs
                    )
                    rigid_config["tree_shared_words"] = get_gpu_block_shared_memory_bytes() // 4

                # The no-slip sweep visits every island, including the ones the Newton solve assigns to the trees.
                # A dense island cap would leave some of those to the scalar solve even when the warp could fit them.
                if self._options.noslip_iterations and enable_cooperative_constraint_kernels:
                    # A warp holds one component per lane for each group of 32 dofs. Half a tile covers two
                    # coupled short chains. For longer chains, keep three components per lane when they suffice.
                    # In performance mode a 40-dof tile covers both Go2 and G1. A smaller tile buys little on Go2.
                    tile_size = shared_tile_sizes[-1]
                    medium_dofs = tile_size // 16 * 8
                    small_dofs = min(40, medium_dofs)
                    large_dofs = min(3 * 32, tile_size)
                    noslip_tile_cap = tile_size
                    if not is_generic and self.n_dofs <= small_dofs:
                        noslip_tile_cap = small_dofs
                    elif self.n_dofs <= medium_dofs:
                        noslip_tile_cap = medium_dofs
                    elif self.n_dofs <= large_dofs:
                        noslip_tile_cap = large_dofs
                    rigid_config.update(
                        noslip_tile_cap=noslip_tile_cap, has_scalar_noslip=self.n_dofs > noslip_tile_cap
                    )

                # The cooperative per-island solve stages one island's tile in shared memory, in size classes (see
                # island_tile_cap_first in rigid/data.py): the last cap is the shared tile of the largest island that
                # uses the dense factor, or the largest one where its dofs exceed it. An island holds at least one tree,
                # so a class below the smallest tree never holds an island: the first cap starts at that tree.
                island_tile_cap_last = min(
                    (size for size in shared_tile_sizes if size >= dense_island_dofs_max), default=shared_tile_sizes[-1]
                )
                island_tile_cap_first = cholesky_tile_size
                while island_tile_cap_first < min(self._min_tree_dofs, island_tile_cap_last):
                    island_tile_cap_first *= 2
                island_tile_cap_first = min(island_tile_cap_first, island_tile_cap_last)
                # The first doubling that reaches the largest dense island is the last class holding islands: a larger
                # cap would launch an empty class every iteration.
                island_tile_cap_doubling = island_tile_cap_first
                while island_tile_cap_doubling < min(dense_island_dofs_max, island_tile_cap_last):
                    island_tile_cap_doubling *= 2
                island_tile_cap_last = min(island_tile_cap_last, island_tile_cap_doubling)

                # The cooperative in-place LDL^T has no cap; the shared-memory tile is faster but capped. Same env logic
                # as the Hessian: tile from the largest block >= 8 DOFs, drop the env guard above the cap where the
                # scalar O(n_dofs_block^3) per-(block, env) factor is always worse. Outside performance mode every scene
                # holding dofs takes the tiled factor, whatever its block size and env count.
                enable_tiled_cholesky_mass_matrix = (
                    max_block_dofs > 0
                    if is_generic
                    else max_block_dofs >= 8 and (not is_mass_matrix_in_shared or envs_undersaturate)
                )

                # Register-streaming tiled mass factor for the >shared-cap forward GPU path: factors each mass
                # block in registers via the same primitive as the Hessian, faster than and numerically matching the
                # cooperative LDL^T. Reuses cholesky_tile_size (always 32 here).
                enable_register_tiled_mass = (
                    enable_tiled_cholesky_mass_matrix
                    and not is_mass_matrix_in_shared
                    and not enable_tree_factor
                    and not self._requires_grad
                )

                # The shared-memory mass factor solves the smooth acceleration while it still holds the factor. A
                # differentiable scene keeps the separate solve, which kernel_manual_compute_qacc_bw reverses.
                enable_fused_smooth_acc_solve = (
                    enable_tiled_cholesky_mass_matrix
                    and is_mass_matrix_in_shared
                    and not enable_tree_factor
                    and not self._requires_grad
                )

                # Route above-cap Newton solves to the wave-batched multi-block path when envs alone undersaturate the
                # GPU or total dofs exceed 4x the tile cap (where zero-tile skipping and coalesced TRSV beat the dense
                # single-warp path).
                has_above_cap_newton = (
                    dense_island_dofs_max > island_tile_cap_last and enable_cooperative_constraint_kernels and is_newton
                )
                enable_multiblock_island_factor = has_above_cap_newton and (
                    self.n_envs_ <= n_gpu_units or dense_island_dofs_max > 4 * island_tile_cap_last
                )
                rigid_config.update(
                    enable_tiled_cholesky_mass_matrix=enable_tiled_cholesky_mass_matrix,
                    is_mass_matrix_in_shared=is_mass_matrix_in_shared,
                    enable_register_tiled_mass=enable_register_tiled_mass,
                    enable_fused_smooth_acc_solve=enable_fused_smooth_acc_solve,
                    cholesky_tile_size=cholesky_tile_size,
                    max_dofs_per_block=max_dofs_per_block,
                    island_tile_cap_first=island_tile_cap_first,
                    island_tile_cap_last=island_tile_cap_last,
                    # No dense island exceeds this bound, below which the factor paths above the last cap (see
                    # func_factor_solve_above_cap_per_island) are dead code and stay uncompiled.
                    has_island_above_tile_cap=dense_island_dofs_max > island_tile_cap_last,
                    enable_multiblock_island_factor=enable_multiblock_island_factor,
                )

                # Without the multi-block above-cap path, one thread block assembles and factors an island above the
                # last cap for the Newton solver, at a cost growing with the cube of its dof count.
                if (
                    is_newton
                    and dense_island_dofs_max > 4 * island_tile_cap_last
                    and not enable_multiblock_island_factor
                ):
                    gs.logger.warning(
                        f"The scene holds {self.n_dofs} dofs. A contact island wider than {4 * island_tile_cap_last} "
                        "dofs takes seconds per step with the Newton constraint solver on the GPU backend. If the "
                        "entities can pile up into one island, use the CPU backend or the CG constraint solver."
                    )

                # Pin the solve arm wherever the static scene description settles the winner. Genuinely scene- and
                # backend-dependent cases fall through to the per-step autotuner.
                if not enable_cooperative_constraint_kernels:
                    # The envs alone saturate the GPU or hold few rows, so the decomposed arm has no cooperative layout
                    # to exploit and the scalar one-thread-per-env monolith is the clear winner.
                    rigid_config["prefer_decomposed_solver"] = 0
                elif has_above_cap_newton or enable_tree_hessian:
                    # The monolith arm updates L on one lane per env (O(n^2) per flipped row), which stalls once an
                    # island exceeds the tile cap and can get locked in during free-fall warmup before contacts appear.
                    # It also solves the tree islands of an env in turn, where the decomposed arm takes one thread each.
                    rigid_config["prefer_decomposed_solver"] = 1

                # The autotuner picks between two numerically distinct arms by timing them as the simulation runs, so
                # which one runs at a given step follows the machine rather than the scene. Pinning the arm is what
                # makes a trajectory reproducible; the decomposed one takes whatever the static scene description
                # leaves open, every case that description settles in the monolith's favor being pinned above already.
                if gs.use_deterministic_algorithms and rigid_config.get("prefer_decomposed_solver", -1) == -1:
                    rigid_config["prefer_decomposed_solver"] = 1

        # Jacobi equilibration of the dense Newton system (see nt_jacobi in constraint/data.py) limits the spread of
        # the mass diagonal to what the Cholesky factor resolves in the working precision. Only fp64 tree solves can
        # fall back to a dense factor, which keeps the raw coordinates as in MuJoCo compatibility mode.
        mass_spread_threshold = 1e4 if is_fp32 else 5e12
        rigid_config["enable_jacobi_equilibration"] = (
            not self._enable_mujoco_compatibility
            and is_newton
            and not enable_tree_hessian
            and self._jacobi_mass_spread_bound() > mass_spread_threshold
        )
        self.rigid_config = RigidConfig(**rigid_config)
        # Whether a fresh mass matrix spares a substep its assembly, which the substep then asks for (see
        # 'get_mass_mat_assembly'), its freshness telling nothing otherwise.
        mass_mat_status = FORWARD_STATUS.MASS_MAT_UPDATED | FORWARD_STATUS.MASS_MAT_L_UPDATED
        mass_mat_assembly = get_mass_mat_assembly(self.rigid_config, mass_mat_status)
        self._is_mass_mat_reusable = mass_mat_assembly != MASS_MAT_ASSEMBLY.ASSEMBLE
        # A commit leaves the cartesian space fresh and no scratch array fresh, the mass matrix and its factor among
        # them, the substep assembling them before it integrates.
        self._committed_substep_status = int(
            FORWARD_STATUS.POS_UPDATED | FORWARD_STATUS.VEL_UPDATED | FORWARD_STATUS.FIXED_POSES_UPDATED
        )

        if self.rigid_config.requires_grad:
            if self.rigid_config.use_hibernation:
                gs.raise_exception("Hibernation is not supported yet when requires_grad is True")
            if self.rigid_config.integrator != gs.integrator.approximate_implicitfast:
                gs.raise_exception(
                    "Only approximate_implicitfast integrator is supported yet when requires_grad is True."
                )
            if self._options.noslip_iterations > 0:
                gs.raise_exception("Noslip is not supported yet when requires_grad is True.")
            if self._options.enable_torsional_friction or self._options.enable_rolling_friction:
                gs.raise_exception("Torsional and rolling friction are not supported yet when requires_grad is True.")

    @property
    def material_pairs(self) -> tuple[MaterialPairDescription, ...]:
        """The options set on the contacts between pairs of materials (see 'Scene.set_material_pair')."""
        return tuple(self._material_pairs)

    @gs.assert_unbuilt
    def set_material_pair(self, pair: MaterialPairDescription) -> None:
        """Set the options of the contacts between two materials (see 'Scene.set_material_pair')."""
        self._material_pairs = [other for other in self._material_pairs if other.sides_key != pair.sides_key]
        self._material_pairs.append(pair)

    def _create_data_manager(self):
        geoms = self.geoms
        materials_name = {geom.material.name for geom in geoms if geom.material.name is not None}
        for pair in self._material_pairs:
            for side in (pair.material_a, pair.material_b):
                if isinstance(side, str) and side not in materials_name:
                    gs.raise_exception(f"No rigid geom is made of material '{side}', which a material pair sets.")
        geoms_unset_frictions = [
            tuple(
                name
                for name, value in (
                    ("friction", geom.desc.friction),
                    ("friction_torsional", geom.desc.friction_torsional),
                    ("friction_rolling", geom.desc.friction_rolling),
                )
                if value is None
            )
            for geom in geoms
        ]
        geoms_contact_group_idx, contact_groups_friction = resolve_material_pairs(
            self._material_pairs,
            [geom.material for geom in geoms],
            geoms_unset_frictions,
            fields=("friction", "friction_torsional", "friction_rolling"),
        )
        self._n_contact_groups = len(contact_groups_friction)
        self._has_material_pairs = bool((contact_groups_friction >= 0.0).any())

        # We initialize data even if the solver is not active because the coupler needs arguments like
        # rigid_solver.dyn_state.links, etc. regardless of the solver is active or not.
        self.data_manager = RigidData(self, kinematic_only=False)
        if geoms:
            self.data_manager.dyn_info.geoms.contact_group_idx.from_numpy(geoms_contact_group_idx)
        self.data_manager.rigid_info.contact_groups_friction.from_numpy(contact_groups_friction)
        self._errno = self.data_manager.errno

        self.rigid_info = self.data_manager.rigid_info
        self.dyn_info = self.data_manager.dyn_info
        self.dyn_state = self.data_manager.dyn_state
        self.kinematics_scratch = self.data_manager.kinematics_scratch
        if self._use_hibernation:
            self.n_awake_dofs = self.rigid_info.n_awake_dofs

        # Gravity lives with the rigid arrays, which the kernels read, so that array is the one handed over to hold it.
        self._build_gravity(self.rigid_info.gravity)

    def _sanitize_joint_sol_params(self, sol_params):
        return _sanitize_sol_params(sol_params, self._sol_min_timeconst, self._sol_default_timeconst)

    def _jacobi_mass_spread_bound(self):
        """Upper-bound the spread of the mass matrix diagonal over every configuration, from the model alone.

        Each entry gets a lower and an upper bound that hold in every configuration. A translational entry is armature
        plus subtree mass exactly. A rotational entry is at least armature plus the link inertia about its axis (the
        smallest principal inertia for free and spherical DOFs), and at most the same with the largest principal inertia
        plus, per descendant, its largest principal inertia and its mass times the squared anchor-to-COM distance no
        configuration exceeds (frame offsets along the chain, each anchor twice, prismatic spans, infinite when
        unlimited). The variants of a heterogeneous entity each bring their own inertial, link frames, joints and
        build-time default armature, which adds its value to the entries it fills in, and any variant may be dispatched
        to any environment, so the bounds are kept per variant of each entity and the spread is the largest over every
        combination of variants across entities. That spread is at least the true one, so the gate never leaves a scene
        that needs equilibration without it, its only error being to enable it at a small cost for one that does not.
        """
        children = {}
        for entity in self._entities:
            for link in entity.links:
                children.setdefault(link.parent_idx, []).append(link)

        # Per entity, the smallest lower bound and the largest upper bound over its entries, per variant.
        entities_lower, entities_upper = [], []
        for entity in self._entities:
            rotor_links = [
                link
                for link in entity.links
                if link.n_dofs == 1 and link.joints[0].type in (gs.JOINT_TYPE.REVOLUTE, gs.JOINT_TYPE.PRISMATIC)
            ]
            # Only a scene or robot description file yields a rotor link, and those morphs state a default armature.
            if entity.desc.variants:
                variants_default = np.array([variant.default_armature or 0.0 for variant in entity.desc.variants])
            elif rotor_links:
                variants_default = np.array([entity.main_morph.default_armature or 0.0])
            else:
                variants_default = np.zeros(1)
            variants_links = [entity.desc.links, *(variant.links for variant in entity.desc.variants[1:])]
            variants_lower, variants_upper = [], []
            for variant_default, variant_links in zip(variants_default, variants_links):
                # The subtree of a link reaches the entities attached to it, which have no variants of their own
                links_desc = {link.idx: l_desc for link, l_desc in zip(entity.links, variant_links)}
                lower, upper = [], []
                for link in entity.links:
                    if link.is_fixed:
                        continue
                    l_desc = links_desc[link.idx]
                    is_rotor = link in rotor_links
                    for joint, j_desc in zip(link.joints, l_desc.joints):
                        if joint.type == gs.JOINT_TYPE.FIXED:
                            continue
                        anchor = j_desc.pos
                        # Anchor-to-COM distance bound per subtree link (see the docstring); the carrying link's own
                        # term is exact only when this joint is its sole joint, since later chained joints re-rotate the
                        # link about their own anchors.
                        is_sole_joint = len(link.joints) == 1
                        if is_sole_joint:
                            dist_com = {link.idx: np.linalg.norm(l_desc.inertial_pos - anchor)}
                        else:
                            dist_com = {link.idx: np.linalg.norm(anchor) + np.linalg.norm(l_desc.inertial_pos)}
                        dist_origin = {link.idx: np.linalg.norm(anchor)}
                        sub, stack = [], [link]
                        while stack:
                            cur = stack.pop()
                            sub.append(cur)
                            for child in children.get(cur.idx, []):
                                child_desc = links_desc.get(child.idx, child.desc)
                                hop = np.linalg.norm(child_desc.pos) + 2.0 * sum(
                                    np.linalg.norm(j.pos) for j in child_desc.joints
                                )
                                # A prismatic descendant carries the subtree outward by up to its full travel span
                                # (which covers the offset from any zero configuration within limits); an unlimited
                                # slide makes the upper bound infinite and the gate enables.
                                hop += sum(
                                    np.ptp(j.dofs_limit) for j in child_desc.joints if j.type == gs.JOINT_TYPE.PRISMATIC
                                )
                                dist_origin[child.idx] = dist_origin[cur.idx] + hop
                                dist_com[child.idx] = dist_origin[child.idx] + np.linalg.norm(child_desc.inertial_pos)
                                stack.append(child)
                        sub_desc = [links_desc.get(sub_link.idx, sub_link.desc) for sub_link in sub]
                        sub_mass = sum(sub_link_desc.mass for sub_link_desc in sub_desc)
                        eigvals = np.linalg.eigvalsh(l_desc.inertia)
                        rot_descendants_upper = sum(
                            np.linalg.eigvalsh(sub_link_desc.inertia)[-1]
                            + sub_link_desc.mass * dist_com[sub_link.idx] ** 2
                            for sub_link, sub_link_desc in zip(sub, sub_desc)
                            if sub_link is not link
                        )
                        # Carrying link's inertia about the anchor: exact along a fixed axis, otherwise between its
                        # smallest and largest principal inertia.
                        if is_sole_joint:
                            R_inertial = gu.quat_to_R(l_desc.inertial_quat)
                            inertia_com = R_inertial @ l_desc.inertia @ R_inertial.T
                            offset_com = l_desc.inertial_pos - anchor
                            rot_self_lower = eigvals[0]
                            rot_self_upper = eigvals[-1] + l_desc.mass * np.dot(offset_com, offset_com)
                        else:
                            inertia_com = None
                            offset_com = None
                            rot_self_lower = eigvals[0]
                            rot_self_upper = eigvals[-1] + l_desc.mass * dist_com[link.idx] ** 2
                        for i_d, armature_d in enumerate(j_desc.dofs_armature):
                            armature = variant_default if is_rotor and armature_d <= 0.0 else armature_d
                            if joint.type == gs.JOINT_TYPE.PRISMATIC or (joint.type == gs.JOINT_TYPE.FREE and i_d < 3):
                                lower.append(armature + sub_mass)
                                upper.append(armature + sub_mass)
                            elif joint.type == gs.JOINT_TYPE.REVOLUTE and is_sole_joint:
                                axis = j_desc.dofs_motion_ang[i_d]
                                lever = np.cross(axis, offset_com)
                                rot_self = axis @ inertia_com @ axis + l_desc.mass * np.dot(lever, lever)
                                lower.append(armature + rot_self)
                                upper.append(armature + rot_self + rot_descendants_upper)
                            else:
                                lower.append(armature + max(rot_self_lower, 0.0))
                                upper.append(armature + rot_self_upper + rot_descendants_upper)
                variants_lower.append(lower)
                variants_upper.append(upper)
            if variants_lower[0]:
                lower, upper = np.array(variants_lower).T, np.array(variants_upper).T
                entities_lower.append(np.where(lower > 0.0, lower, np.inf).min(axis=0))
                entities_upper.append(upper.max(axis=0))
        if not entities_lower:
            return 0.0

        # The largest upper bound of a variant pairs with the smallest lower bound reachable alongside it: its own, or
        # the one of any variant of another entity. A variant without a positive lower bound has no spread to speak of.
        lower_min = np.array([entity_lower.min() for entity_lower in entities_lower])
        mass_spread = 0.0
        for i_e, (entity_lower, entity_upper) in enumerate(zip(entities_lower, entities_upper)):
            lower_paired = np.minimum(entity_lower, np.delete(lower_min, i_e).min(initial=np.inf))
            is_bounded = np.isfinite(lower_paired)
            mass_spread_entity = np.zeros_like(entity_upper)
            np.divide(entity_upper, lower_paired, out=mass_spread_entity, where=is_bounded)
            mass_spread = max(mass_spread, mass_spread_entity.max())
        return mass_spread

    def _refresh_invweight_and_meaninertia(self, envs_idx=None, *, force_update=True):
        # Every kinematic tree of the solver is recomputed. A change limited to some links is handled by the setter
        # writing them, which recomputes their own tree only.
        # Early return if no DoFs. This is essential to avoid segfault on CUDA.
        if self._n_dofs == 0:
            return

        # Handling default arguments
        batched = self._options.batch_dofs_info or self._options.batch_links_info
        if not batched and envs_idx is not None:
            gs.raise_exception(
                "Links and dofs must be batched to selectively update invweight and meaninertia for some environment."
            )
        envs_idx = self._sim.sanitize_envs_idx(envs_idx)

        # The weights are solved at the neutral configuration, after which the kernel brings back the current one, which
        # forward kinematics has to have computed for every environment the kernel overwrites (see '_set_links_info').
        self.changelog.refresh(self.dyn_state.links.pos)
        is_forward_current = self.changelog.is_fresh(self.dyn_state.links.pos)
        kernel_refresh_invweight_and_meaninertia(
            envs_idx,
            self.dyn_state,
            self.island_state,
            self.constraint_solver.constraint_state,
            self.dyn_info,
            self.rigid_info,
            self.rigid_config,
            force_update,
            refresh_position=is_forward_current,
            refresh_velocity=is_forward_current,
        )

    def _init_tree_fields(self):
        """Initialize the fields describing the kinematic trees, the structure of the joint-space mass matrix
        included."""
        super()._init_tree_fields()

        self.mass_mat = self.rigid_info.mass_mat
        self.mass_mat_L = self.rigid_info.mass_mat_L
        self.mass_mat_D_inv = self.rigid_info.mass_mat_D_inv
        self.meaninertia = self.rigid_info.meaninertia

        # tree structure information
        mass_parent_mask = np.zeros((self.n_dofs_, self.n_dofs_), dtype=gs.np_float)
        for i_l in range(self.n_links):
            j_l = i_l
            while j_l != -1:
                for i_d, j_d in qd.ndrange(
                    (self.links[i_l].dof_start, self.links[i_l].dof_end),
                    (self.links[j_l].dof_start, self.links[j_l].dof_end),
                ):
                    mass_parent_mask[i_d, j_d] = 1.0
                j_l = self.links[j_l].parent_idx

        # Per-DOF mass-block bounds, computed by _build_config (which sizes the tiled factor arms from them).
        dofs_mass_block_start = self._dofs_mass_block_start
        dofs_mass_block_end = self._dofs_mass_block_end

        # An aligned free link whose only DOFs are its own free joint has a diagonal joint-space mass block, so zero its
        # within-link off-diagonal mask to make the assembled mass exactly diagonal (else ~1e-6 round-off once it
        # rotates) and the skyline envelope tighter. A DOF-bearing (articulated) descendant adds off-diagonal base
        # coupling, so the block must be exactly the root's own DOFs for the diagonalization to be valid.
        # Writing a center of mass or an inertia on such a link is rejected, so the block stays valid for good (see
        # _set_links_info).
        for link in self.links:
            # 'aligned' already implies a free joint; the block bounds must additionally be exactly the link's own DOFs
            # (no DOF-bearing ancestor or descendant), otherwise the coupled block is not diagonal.
            if (
                not link.aligned
                or dofs_mass_block_start[link.dof_start] != link.dof_start
                or dofs_mass_block_end[link.dof_start] != link.dof_end
            ):
                continue
            for i_d in range(link.dof_start, link.dof_end):
                for j_d in range(link.dof_start, link.dof_end):
                    if i_d != j_d:
                        mass_parent_mask[i_d, j_d] = 0.0
                dofs_mass_block_start[i_d] = i_d
                dofs_mass_block_end[i_d] = i_d + 1

        # Earliest dof structurally coupled to each dof by the mass matrix in the active island ordering: leaves-to-root
        # (post-order) within each tree on the CPU skyline path (see dofs_postorder_idx in rigid/data.py), ascending
        # global order otherwise. Read by the skyline envelope and by per-island mass assembly.
        mass_coupled_mask = (mass_parent_mask + mass_parent_mask.T) > 0.5
        if self.rigid_config.sparse_solve:
            children_by_link = [[] for _ in range(self.n_links)]
            for link in self.links:
                if (
                    link.parent_idx >= 0
                    and self._links_tree_root_idx[link.idx] == self._links_tree_root_idx[link.parent_idx]
                ):
                    children_by_link[link.parent_idx].append(link.idx)
            dofs_postorder_idx = np.arange(self.n_dofs_, dtype=gs.np_int)
            if self._n_trees:
                trees_root_idx = qd_to_numpy(self.rigid_info.trees_root_idx, transpose=True)
                trees_dof_start = qd_to_numpy(self.rigid_info.trees_dof_start, transpose=True)
                for i_t in range(self._n_trees):
                    i_d_next = trees_dof_start[i_t]
                    stack = [(trees_root_idx[i_t], False)]
                    while stack:
                        i_l, is_expanded = stack.pop()
                        if is_expanded:
                            link = self.links[i_l]
                            if link.n_dofs > 0:
                                dofs_postorder_idx[i_d_next : i_d_next + link.n_dofs] = np.arange(
                                    link.dof_start, link.dof_end, dtype=gs.np_int
                                )
                                i_d_next += link.n_dofs
                        else:
                            stack.append((i_l, True))
                            for i_l_child in reversed(children_by_link[i_l]):
                                stack.append((i_l_child, False))
            self.rigid_info.dofs_postorder_idx.from_numpy(dofs_postorder_idx)
            dofs_mass_envelope_start = dofs_postorder_idx[mass_coupled_mask[:, dofs_postorder_idx].argmax(axis=1)]
        else:
            dofs_mass_envelope_start = mass_coupled_mask.argmax(axis=1).astype(gs.np_int)
        self.rigid_info.mass_parent_mask.from_numpy(mass_parent_mask)
        self.rigid_info.dofs_mass_envelope_start.from_numpy(dofs_mass_envelope_start)
        self.rigid_info.dofs_mass_block_start.from_numpy(dofs_mass_block_start)
        self.rigid_info.dofs_mass_block_end.from_numpy(dofs_mass_block_end)

        # A link comes after its parent
        dofs_link_idx = np.zeros(self.n_dofs_, dtype=gs.np_int)
        dofs_joint_idx = np.zeros(self.n_dofs_, dtype=gs.np_int)
        links_last_dof_idx = np.full(self.n_links_, -1, dtype=gs.np_int)
        dofs_parent_idx = np.arange(-1, self.n_dofs_ - 1, dtype=gs.np_int)
        for link in self.links:
            i_d_parent = links_last_dof_idx[link.parent_idx] if link.parent_idx != -1 else -1
            links_last_dof_idx[link.idx] = i_d_parent
            if link.n_dofs > 0:
                dofs_link_idx[link.dof_start : link.dof_end] = link.idx
                dofs_parent_idx[link.dof_start] = i_d_parent
                links_last_dof_idx[link.idx] = link.dof_end - 1
        for joint in self.joints:
            if joint.n_dofs > 0:
                dofs_joint_idx[joint.dof_start : joint.dof_end] = joint.idx
        self.rigid_info.dofs_link_idx.from_numpy(dofs_link_idx)
        self.rigid_info.dofs_joint_idx.from_numpy(dofs_joint_idx)
        self.rigid_info.dofs_parent_idx.from_numpy(dofs_parent_idx)

    def _dispatch_heterogeneous_vgeoms(self):
        """
        Dispatch per-environment geom ranges and inertial properties for heterogeneous links.

        Extends the base class (which marks the environments holding each vgeom) to also dispatch collision geom
        ranges and per-variant inertial properties, which the description of each variant states.
        """
        super()._dispatch_heterogeneous_vgeoms()
        for link in self.links:
            if link._variant_vgeom_ranges is None:
                continue

            n_variants = len(link._variant_vgeom_ranges)
            variant_idx = _balanced_variant_mapping(n_variants, self.n_envs_)

            # Build per-env arrays from link's variant data
            geom_starts = np.array([link._variant_geom_ranges[v][0] for v in variant_idx], dtype=gs.np_int)
            geom_ends = np.array([link._variant_geom_ranges[v][1] for v in variant_idx], dtype=gs.np_int)

            # Build per-env inertial arrays from the description of the link in each variant, its own coming first
            variants_desc = [link.desc, *(variant.links[link.idx_local] for variant in link.entity.desc.variants[1:])]
            inertial_mass = np.array([variants_desc[v].mass for v in variant_idx], dtype=gs.np_float)
            inertial_pos = np.array([variants_desc[v].inertial_pos for v in variant_idx], dtype=gs.np_float)
            inertial_quat = np.array([variants_desc[v].inertial_quat for v in variant_idx], dtype=gs.np_float)
            inertial_i = np.array([variants_desc[v].inertia for v in variant_idx], dtype=gs.np_float)

            # Update links_info with per-environment values
            # Note: when batch_links_info is True, the shape is (n_links, B)
            kernel_update_heterogeneous_link_info(
                link.idx,
                geom_starts,
                geom_ends,
                inertial_mass,
                inertial_pos,
                inertial_quat,
                inertial_i,
                self.dyn_info,
                self.rigid_config,
            )

            # Set active_envs_mask and active_envs_idx on geoms, the environments each geom is active in
            for geom in link.geoms:
                active_envs_mask = (geom_starts <= geom.idx) & (geom.idx < geom_ends)
                geom.active_envs_mask = torch.tensor(active_envs_mask, device=gs.device)
                (geom.active_envs_idx,) = np.where(active_envs_mask)

    def _init_link_fields(self):
        # The base initialization ends by dispatching each heterogeneous variant's inertial per environment, which
        # must write last, so this runs first.
        if self.links:
            links = self.links
            kernel_init_link_dynamics(
                np.array([link.desc.invweight for link in links], dtype=gs.np_float),
                np.array([link.desc.inertial_pos for link in links], dtype=gs.np_float),
                np.array([link.desc.inertial_quat for link in links], dtype=gs.np_float),
                np.array([link.desc.inertia for link in links], dtype=gs.np_float),
                np.array([link.desc.mass for link in links], dtype=gs.np_float),
                self.dyn_info,
            )

        super()._init_link_fields()

    def _init_vert_fields(self):
        if self.n_verts > 0:
            geoms = self.geoms
            kernel_init_vert_fields(
                np.concatenate([np.full(geom.n_verts, geom.idx) for geom in geoms], dtype=gs.np_int),
                np.concatenate(
                    [np.arange(geom.verts_state_start, geom.verts_state_start + geom.n_verts) for geom in geoms],
                    dtype=gs.np_int,
                ),
                np.concatenate([geom.init_verts for geom in geoms], dtype=gs.np_float),
                np.concatenate([geom.init_faces + geom.vert_start for geom in geoms], dtype=gs.np_int),
                np.concatenate([geom.init_edges + geom.vert_start for geom in geoms], dtype=gs.np_int),
                np.concatenate([geom.init_normals for geom in geoms], dtype=gs.np_float),
                np.concatenate(
                    [np.full(geom.n_verts, geom.is_fixed and not geom.entity._batch_fixed_verts) for geom in geoms],
                    dtype=gs.np_bool,
                ),
                self.dyn_info,
                self.rigid_config,
            )

    def _init_dof_length(self):
        # Characteristic length of each dof (1 for translation, the swept radius for rotation), used to weight dof
        # velocities in the hibernation rest test. Computed here, after geom dispatch, because a heterogeneous entity's
        # per-variant geoms (and hence the swept radius) are only assigned to environments at that point. Only needed
        # when hibernation is on.
        if not self._use_hibernation:
            return

        joints = self.joints
        if sum(joint.n_dofs for joint in joints) == 0:
            return

        # dofs_length is per-env only for a heterogeneous entity; broadcast the shared row across envs when dofs_info
        # is batched (always so for a heterogeneous entity, optionally for a homogeneous one).
        dof_length = np.concatenate([joint.dofs_length for joint in joints], axis=0)
        if self._options.batch_dofs_info and dof_length.ndim == 1:
            dof_length = np.broadcast_to(dof_length[:, None], (len(dof_length), self.n_envs_))
        self.dyn_info.dofs.dof_length.from_numpy(dof_length)

    def _init_geom_fields(self):
        if self.n_geoms > 0:
            geoms = self.geoms
            geoms_sol_params = np.array([geom.desc.sol_params for geom in geoms], dtype=gs.np_float)
            # A geom keeps the time constant the model states; the floor lands on the value a contact mixes out of its
            # two geoms (see func_set_contact), the value the solver actually consumes. Flooring per geom would
            # raise the mix of a pair that is already above the floor, distorting the stated stiffness with no
            # stability benefit.
            _sanitize_sol_params(
                geoms_sol_params, self._sol_min_timeconst, self._sol_default_timeconst, floor_timeconst=False
            )

            # Accurately compute the center of mass of each geometry if possible.
            # Note that the mean vertex position is a bad approximation, which is impeding the ability of MPR to
            # estimate the exact contact information.
            geoms_center = []
            for geom in geoms:
                # A geom enclosing no volume has no center of mass, and its inertial reports no mass
                if geom.mesh.is_watertight and geom.mesh.inertial.mass > 0.0:
                    geoms_center.append(geom.mesh.inertial.com)
                else:
                    # Still fallback to mean vertex position if no better option...
                    geoms_center.append(np.mean(geom.mesh.verts, axis=0))

            geoms_friction, geoms_friction_torsional, geoms_friction_rolling = (
                np.array([default if value is None else value for value in values], dtype=gs.np_float)
                for values, default in (
                    ([geom.desc.friction for geom in geoms], DEFAULT_FRICTION),
                    ([geom.desc.friction_torsional for geom in geoms], DEFAULT_FRICTION_TORSIONAL),
                    ([geom.desc.friction_rolling for geom in geoms], DEFAULT_FRICTION_ROLLING),
                )
            )
            kernel_init_geom_fields(
                np.array([geom.link.idx for geom in geoms], dtype=gs.np_int),
                np.array([geom.vert_start for geom in geoms], dtype=gs.np_int),
                np.array([geom.face_start for geom in geoms], dtype=gs.np_int),
                np.array([geom.edge_start for geom in geoms], dtype=gs.np_int),
                np.array([geom.verts_state_start for geom in geoms], dtype=gs.np_int),
                np.array([geom.vert_end for geom in geoms], dtype=gs.np_int),
                np.array([geom.face_end for geom in geoms], dtype=gs.np_int),
                np.array([geom.edge_end for geom in geoms], dtype=gs.np_int),
                np.array([geom.init_pos for geom in geoms], dtype=gs.np_float),
                np.array(geoms_center, dtype=gs.np_float),
                np.array([geom.init_quat for geom in geoms], dtype=gs.np_float),
                np.array([geom.type for geom in geoms], dtype=gs.np_int),
                geoms_friction,
                geoms_friction_torsional,
                geoms_friction_rolling,
                geoms_sol_params,
                np.array([geom.data for geom in geoms], dtype=gs.np_float),
                np.array([geom.is_convex for geom in geoms], dtype=gs.np_bool),
                np.array([geom.needs_coup for geom in geoms], dtype=gs.np_int),
                np.array([geom.contype for geom in geoms], dtype=np.int32),
                np.array([geom.conaffinity for geom in geoms], dtype=np.int32),
                np.array([geom.coup_softness for geom in geoms], dtype=gs.np_float),
                np.array([geom.coup_friction for geom in geoms], dtype=gs.np_float),
                np.array([geom.coup_restitution for geom in geoms], dtype=gs.np_float),
                np.array([geom.is_fixed for geom in geoms], dtype=gs.np_bool),
                self.dyn_state,
                self.dyn_info,
                self.rigid_info,
                self.rigid_config,
            )

    def _init_entity_fields(self):
        if self._entities:
            entities = self._entities
            kernel_init_entity_fields(
                np.array([entity.dof_start for entity in entities], dtype=gs.np_int),
                np.array([entity.dof_end for entity in entities], dtype=gs.np_int),
                np.array([entity.link_start for entity in entities], dtype=gs.np_int),
                np.array([entity.link_end for entity in entities], dtype=gs.np_int),
                np.array([entity.geom_start for entity in entities], dtype=gs.np_int),
                np.array([entity.geom_end for entity in entities], dtype=gs.np_int),
                np.array([entity.gravity_compensation for entity in entities], dtype=gs.np_float),
                self.dyn_state,
                self.dyn_info,
                self.rigid_config,
            )

    def _init_equality_fields(self):
        if self.n_equalities > 0:
            equalities = self.equalities

            equalities_sol_params = np.array([equality.desc.sol_params for equality in equalities], dtype=gs.np_float)
            _sanitize_sol_params(equalities_sol_params, self._sol_min_timeconst, self._sol_default_timeconst)

            kernel_init_equality_fields(
                np.array([equality.eq_obj1id for equality in equalities], dtype=gs.np_int),
                np.array([equality.eq_obj2id for equality in equalities], dtype=gs.np_int),
                np.array([equality.eq_data for equality in equalities], dtype=gs.np_float),
                np.array([equality.type for equality in equalities], dtype=gs.np_int),
                equalities_sol_params,
                self.dyn_info,
                self.rigid_config,
            )

    # Its launches compute the derived arrays the next ones read, so they go untracked, the substep recording what it
    # wrote at once (see 'untracked_launches').
    @untracked_launches()
    def substep(self, i_substep: int):
        # The substep writes the state and computes what derives from it, committed once it is over, so that couplers
        # and other solvers read its arrays fresh within the substep (see 'Simulator.substep'). Derived arrays:
        # * At its start after another substep with nothing written in between, the common case, every derived array is
        #   fresh and no scratch one is.
        # * At its start otherwise, the cartesian space is refreshed once a write reached what it is computed from, the
        #   static links included once a write reached what places them (see 'func_update_cartesian_space'), and the
        #   mass matrix and its factor a getter left fresh are reused where they match what the substep would compute.
        # * Under MuJoCo compatibility, the cartesian space stays as the substep computed it at its start until the
        #   state is written again, as MuJoCo leaves it after a step, and is recomputed at the start of each substep.
        # * Under the SAP coupler, the state is integrated after the coupler solves, and the cartesian space recomputed
        #   as at the end of any substep (see 'func_step_2').
        # * The replay of a substep for its backward pass starts from a checkpoint, which holds no derived quantity, so
        #   it recomputes the cartesian space as the previous substep did. It launches each stage alone, reversed by the
        #   autodiff of its kernel or by its own backward (see LaunchRecorder), while the forward pass fuses them all.
        is_recording = self._requires_grad and is_recording_launches()
        if self.changelog.is_committed:
            substep_status = self._committed_substep_status
        else:
            changelog, links_pos = self.changelog, self.dyn_state.links.pos
            substep_status = 0
            if changelog.is_fresh(links_pos):
                substep_status |= self._committed_substep_status
            elif changelog.is_fresh(links_pos, excluded=(self.rigid_info.qpos, self.dyn_state.dofs.vel)):
                substep_status |= FIXED_POSES_UPDATED
            if self._is_mass_mat_reusable:
                if changelog.is_fresh(self.rigid_info.mass_mat):
                    substep_status |= MASS_MAT_UPDATED
                if changelog.is_fresh(self.rigid_info.mass_mat_L):
                    substep_status |= MASS_MAT_L_UPDATED
            # A restore, a setter or a refresh of the mass matrix leaves the sleeping trees with a mass matrix the
            # substep assembles anew (see is_hibernated_mass_mat_updated in rigid/data.py)
            if self._hibernated_mass_mat_tracker is not None:
                record = self._hibernated_mass_mat_tracker.pull()
                if record is not None:
                    if gs.use_zerocopy:
                        is_updated = qd_to_torch(self.rigid_info.is_hibernated_mass_mat_updated, copy=False)
                        assign_indexed_tensor(is_updated, indices_to_mask(record.envs), False)
                        if gs.backend == gs.metal:
                            torch.mps.synchronize()
                    else:
                        envs_idx = self._envs_idx if record.envs is None else self._envs_idx[record.envs]
                        kernel_clear_hibernated_mass_mat_updated(envs_idx, self.rigid_info)
        if self._enable_mujoco_compatibility:
            substep_status &= ~FORWARD_UPDATED
        enable_constraint = not self._disable_constraint

        # The forces of the previous coupling phase may target hibernated links (see 'kernel_wake_up_coupled_links').
        if self._use_hibernation and self._is_coupled:
            kernel_wake_up_coupled_links(
                self.dyn_state, self.island_state, self.dyn_info, self.rigid_info, self.rigid_config
            )

        # A differentiable scene has no SAP coupler, which a scene with 'requires_grad' refuses at build
        if is_recording:
            envs_idx = self._sim.sanitize_envs_idx(None)
            kernel_forward_kinematics_links_geoms(
                envs_idx, self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config
            )
            kernel_torque_and_passive_force(
                self.dyn_state, self.island_state, self.dyn_info, self.rigid_info, self.rigid_config, is_backward=False
            )
            kernel_forward_dynamics_without_qacc(
                self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config, is_backward=False
            )
            # The detection is an entry of its own, which the backward pass reverses after the constraint solve reading
            # its contacts (see reverse_detection in collider/collider.py).
            if self._enable_collision:
                self.collider.detection()
            if self._disable_constraint:
                kernel_compute_smooth_qacc(self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config)
            else:
                self._compute_constraint_force()
            kernel_integrate(self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config, is_backward=False)
            kernel_update_acc(self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config)
            kernel_copy_next_to_state_clear_coupling(
                self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config, self._errno
            )
            if not self._enable_mujoco_compatibility:
                kernel_forward_kinematics_links_geoms(
                    envs_idx, self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config
                )
            # The external wrench holds over one step. Reversing its clearing keeps the adjoint that the next steps left
            # on it out of this one.
            if i_substep == self._substeps - 1:
                self.clear_external_force()
        elif self._handover_stage == RIGID_STAGE.CONSTRAINT_ASSEMBLY:
            # The coupler's own solve replaces the constraint solve, so such a substep keeps its own launches.
            kernel_step_1(
                self.dyn_state, self.island_state, self.dyn_info, self.rigid_info, self.rigid_config, substep_status
            )
            kernel_update_qvel(self.dyn_state, self.rigid_info, self.rigid_config)
        else:
            # The work before the constraint solve is captured as three graphs, since the compile time of a kernel grows
            # faster than its size while one more graph replay costs next to nothing. The collision detection takes a
            # graph of its own, the one Collider.detection launches, so that a scene compiles it once whether it steps
            # or detects collisions alone. The work after the solve is captured as one graph.
            collider = self.collider
            constraint_solver = self.constraint_solver
            kernel_substep_dynamics(
                self.dyn_state,
                self.island_state,
                collider.collider_state,
                constraint_solver.constraint_state,
                self.dyn_info,
                self.rigid_info,
                self.rigid_config,
                substep_status,
                enable_constraint,
            )
            if self._enable_collision:
                collider.detection()
            if enable_constraint:
                kernel_substep_inequality(
                    self.dyn_state,
                    self.island_state,
                    collider.collider_state,
                    constraint_solver.constraint_state,
                    self.dyn_info,
                    self.rigid_info,
                    self.rigid_config,
                )
                if self._handover_stage != RIGID_STAGE.CONSTRAINT_SOLVE:
                    solve_body(
                        self.dyn_state,
                        self.island_state,
                        constraint_solver.constraint_state,
                        self.dyn_info,
                        self.rigid_info,
                        self.rigid_config,
                        constraint_solver._n_iterations,
                        self._errno,
                    )
            if self._handover_stage != RIGID_STAGE.CONSTRAINT_SOLVE:
                kernel_substep_post(
                    self.dyn_state,
                    self.island_state,
                    collider.collider_state,
                    constraint_solver.constraint_state,
                    self.dyn_info,
                    self.rigid_info,
                    self.rigid_config,
                    enable_constraint,
                    self.rigid_config.enable_noslip,
                    self._errno,
                )
        self.changelog.commit()

    # An explicit detection computes current-pose contacts outside a step, leaving ChangeLog contacts and forces stale
    # in the selected environments (while Collider tracks detected contact points for get_contacts).
    @scoped_kind(DataKind.SCRATCH, attrgetter("collider.collider_state"))
    def _detect_collision(self, envs_idx=None):
        if self.collider._n_valid_geom_pairs == 0:
            return
        self.collider.detection(envs_idx, is_step=False)

    def detect_collision(self, envs_idx=None, is_padded: bool = False) -> torch.Tensor:
        """Detect collisions in the selected environments and return the colliding geom pairs.

        Runs collision detection on the selected environments at their current poses without stepping physics, leaving
        unselected environments and their solved contact forces intact. Environments already detected at their current
        pose are skipped.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The environments to detect and read, all of them if None. Defaults to None.
        is_padded : bool, optional
            Return tensors padded to a fixed capacity along the contact axis instead of trimmed to the live contact
            count, with -1 in invalid slots. This avoids a device-to-host synchronization. Defaults to False.

        Returns
        -------
        collision_pairs : torch.Tensor
            Integer tensor of colliding ``(geom_a, geom_b)`` pairs with shape ``(n_contacts, 2)`` for non-parallelized
            scenes or ``(n_envs, n_contacts, 2)`` for parallelized scenes, padded with -1 in unused slots.
        """
        if self.collider._n_valid_geom_pairs == 0:
            if envs_idx is not None:
                envs_idx = self._sim.sanitize_envs_idx(envs_idx)
            shape = (0, 2) if self.n_envs == 0 else (self.n_envs if envs_idx is None else len(envs_idx), 0, 2)
            return torch.full(shape, -1, dtype=gs.tc_int, device=gs.device)
        contacts = self.collider.get_contacts(
            as_tensor=True, to_torch=True, is_padded=is_padded, envs_idx=envs_idx, force_update=True, copy=None
        )
        return torch.stack((contacts["geom_a"], contacts["geom_b"]), dim=-1)

    def _constraint_force_grad(self):
        """
        Reverse the smooth acceleration together with the constraint solve, through the implicit function theorem.

        The adjoint solve consumes the gradients of the acceleration and total force. Its row gradients then
        propagate through each type of constraint.
        """
        self.constraint_solver.backward()
        constraint_state = self.constraint_solver.constraint_state
        kernel_manual_add_equality_constraints_bw(
            self.dyn_state, constraint_state, self.dyn_info, self.rigid_info, self.rigid_config
        )
        kernel_manual_add_frictionloss_constraints_bw(
            self.dyn_state, constraint_state, self.dyn_info, self.rigid_info, self.rigid_config
        )

        if self._enable_collision:
            collider_state = self.collider.collider_state
            kernel_manual_add_contact_constraints_bw(
                self.dyn_state, collider_state, constraint_state, self.dyn_info, self.rigid_info, self.rigid_config
            )

        if self._enable_joint_limit:
            kernel_manual_add_joint_limit_constraints_bw(
                self.dyn_state,
                self.collider.collider_state,
                constraint_state,
                self.dyn_info,
                self.rigid_info,
                self.rigid_config,
                enable_collision=self._enable_collision,
            )

    @register_custom_backward(_constraint_force_grad)
    def _compute_constraint_force(self):
        kernel_compute_smooth_qacc(self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config)
        self.constraint_solver.add_equality_constraints()
        kernel_build_islands(
            self.dyn_state,
            self.island_state,
            self.collider.collider_state,
            self.dyn_info,
            self.rigid_info,
            self.rigid_config,
        )
        self.constraint_solver.add_inequality_constraints()
        self.constraint_solver.resolve()

    @mutates
    def apply_links_external_wrench(
        self,
        force=None,
        torque=None,
        links_idx=None,
        envs_idx=None,
        *,
        pos=None,
        ref: link_ref_frame = link_ref_frame.link_origin,
        local: bool = False,
    ):
        """
        Apply an external wrench over one simulation step on a set of links.

        Parameters
        ----------
        force : None | array_like, optional
            The linear force to apply. None for a pure torque. Defaults to None.
        torque : None | array_like, optional
            The torque to apply, on top of the moment induced by the linear force. Defaults to None.
        links_idx : None | array_like, optional
            The indices of the links on which to apply the wrench. None to specify all links. Default to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        pos : None | array_like, optional
            Where the linear force is applied, which sets the moment arm of the induced torque. With `local=True`, an
            offset from the origin of the `ref` frame, so the point follows each link as it moves; otherwise a world
            position. None applies the force at the origin of the `ref` frame. Defaults to None.
        ref: gs.link_ref_frame, optional
            The reference frame: the origin of each link ('link_origin'), or its center of mass ('link_COM'). It fixes
            where the linear force acts when `pos` is None, and the axes of the input coordinates when `local=True`.
            Defaults to 'link_origin'.
        local: bool, optional
            Whether `force`, `torque` and `pos` are expressed in the coordinates of the `ref` frame rather than the
            world frame, a convenience to set a world wrench from local coordinates. The wrench is converted to world
            when the call is made and held constant in world over the substeps of the step, so it does not turn with the
            link during the step. Defaults to False.
        """
        if force is None and torque is None:
            gs.raise_exception("Either 'force' or 'torque' must be specified.")
        if force is None and pos is not None:
            gs.raise_exception("'pos' requires 'force', as a torque acts the same wherever it is applied.")
        ref_frame = self._sanitize_ref_frame(ref, has_root_COM=False)

        if pos is not None:
            pos, _, _ = self._sanitize_io_variables(
                pos, links_idx, self.n_links, "links_idx", envs_idx, (3,), skip_allocation=True, accumulate=True
            )
        # An absent wrench component contributes nothing, which the kernel spells out as zeros.
        force = 0.0 if force is None else force
        torque = 0.0 if torque is None else torque
        force, _, _ = self._sanitize_io_variables(
            force, links_idx, self.n_links, "links_idx", envs_idx, (3,), skip_allocation=True, accumulate=True
        )
        selections = (envs_idx, links_idx)
        torque, links_idx, envs_idx = self._sanitize_io_variables(
            torque, links_idx, self.n_links, "links_idx", envs_idx, (3,), skip_allocation=True, accumulate=True
        )
        if self.n_envs == 0:
            force, torque = force[None], torque[None]
            if pos is not None:
                pos = pos[None]

        # Combine moments in the frame in which they were supplied. Rotating the arm and force separately before
        # subtracting an opposing torque would leave a spurious moment even when the local wrench balances exactly.
        if local and pos is not None:
            torque = torque + torch.linalg.cross(pos, force)
            pos = None

        # Only the integer keys are sorted. The kernel reads each wrench directly from the original tensors.
        orders = [None, None]
        if gs.use_deterministic_algorithms:
            indices = [envs_idx, links_idx]
            for axis, selection in enumerate(selections):
                if selection is None or isinstance(selection, (int, slice)) or len(indices[axis]) < 2:
                    continue
                if isinstance(selection, range) and selection.start >= 0 and selection.step > 0:
                    continue
                if isinstance(selection, torch.Tensor) and selection.dtype == torch.bool:
                    continue
                if isinstance(selection, (list, tuple, np.ndarray)):
                    # Host selections can prove uniqueness without reading back the sanitized device indices.
                    size = self.n_envs if axis == 0 else self.n_links
                    if len(np.unique(np.mod(selection, size))) == len(selection):
                        continue
                indices[axis], orders[axis] = torch.sort(indices[axis], stable=True)
            envs_idx, links_idx = indices

        envs_order, links_order = orders
        # Debug mode enables deterministic PyTorch operations independently of Genesis. Metal then rejects
        # index_put_ with accumulate=True, so use the wrench kernel for that write.
        is_kernel_required = (
            gs.backend == gs.metal
            and not gs.use_deterministic_algorithms
            and torch.are_deterministic_algorithms_enabled()
        )
        if gs.use_zerocopy and envs_order is None and links_order is None and not is_kernel_required:
            # The generalized force is expressed about the root COM, so a linear force adds the moment of the arm going
            # from the root COM to its application point, while a torque is a free couple (see
            # func_apply_link_external_wrench).
            links_state = self.dyn_state.links
            root_COM = qd_to_torch(links_state.root_COM, envs_idx, links_idx, transpose=True)
            if ref_frame == gs.link_ref_frame.link_COM:
                frame_quat = qd_to_torch(links_state.inertial_quat, envs_idx, links_idx, transpose=True)
                arm = qd_to_torch(links_state.inertial_pos, envs_idx, links_idx, transpose=True)
            else:
                frame_quat = qd_to_torch(links_state.quat, envs_idx, links_idx, transpose=True)
                arm = qd_to_torch(links_state.pos, envs_idx, links_idx, transpose=True) - root_COM
            world_force = gu.transform_by_quat(force, frame_quat) if local else force
            world_torque = gu.transform_by_quat(torque, frame_quat) if local else torque
            if pos is not None:
                arm = pos - root_COM
            # The same link may come several times in one call, the wrenches then adding up
            envs_links_idx = (envs_idx[:, None], links_idx[None, :])
            for tensor, value in (
                (links_state.cfrc_input_vel, world_force),
                (links_state.cfrc_input_ang, world_torque + torch.linalg.cross(arm, world_force, dim=-1)),
            ):
                wrench = qd_to_torch(tensor, transpose=True, copy=False)
                if gs.use_deterministic_algorithms:
                    wrench[envs_links_idx] = wrench[envs_links_idx] - value
                else:
                    wrench.index_put_(envs_links_idx, -value, accumulate=True)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        # Even a unique selection can have pending torch writes, e.g. indices computed from a boolean mask.
        if gs.backend == gs.metal:
            torch.mps.synchronize()
        # Match the index dtype returned by torch.sort so all selections share the same kernel.
        if links_order is None or envs_order is None:
            empty_order = torch.empty(0, dtype=torch.int64, device=gs.device)
            if links_order is None:
                links_order = empty_order
            if envs_order is None:
                envs_order = empty_order
        has_pos = pos is not None
        if not has_pos:
            pos = force.new_empty((0, 0, 3))
        kernel_apply_links_external_wrench(
            links_idx,
            envs_idx,
            links_order,
            envs_order,
            pos,
            force,
            torque,
            self.dyn_state,
            self.rigid_config,
            ref_frame,
            local,
            has_pos,
            is_backward=False,
        )

    def substep_pre_coupling(self, i_substep: int):
        if self.is_active and self._handover_stage != RIGID_STAGE.SUBSTEP_START:
            self.substep(i_substep)

    def substep_post_coupling(self, i_substep: int):
        if not self.is_active:
            return

        if self._handover_stage == RIGID_STAGE.CONSTRAINT_ASSEMBLY:
            # The integration belongs to the substep, which recorded it (see 'substep')
            with untracked_launches():
                kernel_update_qacc_from_qvel_delta(self.dyn_state, self.rigid_info, self.rigid_config)
                kernel_step_2(self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config, self._errno)
        elif self._handover_stage == RIGID_STAGE.CONSTRAINT_SOLVE:
            # The integration belongs to the substep, which recorded it (see 'substep')
            with untracked_launches():
                kernel_substep_post(
                    self.dyn_state,
                    self.island_state,
                    self.collider.collider_state,
                    self.constraint_solver.constraint_state,
                    self.dyn_info,
                    self.rigid_info,
                    self.rigid_config,
                    enable_constraint=not self._disable_constraint,
                    run_noslip=self.rigid_config.enable_noslip,
                    errno=self._errno,
                )
        elif self._handover_stage == RIGID_STAGE.SUBSTEP_START:
            self.substep(i_substep)

    @property
    def is_differentiable(self) -> bool:
        # The backward pass reverses the constraint solve of the solver, which the later stages leave to the coupler
        return self._handover_stage in (None, RIGID_STAGE.SUBSTEP_START)

    # ------------------------------------------------------------------------------------
    # -------------------------------- state get/set -------------------------------------
    # ------------------------------------------------------------------------------------

    @mutates
    def set_state(
        self, state: SystemCheckpoint, envs_idx: int | Sequence[int] | np.ndarray | torch.Tensor | None = None
    ) -> None:
        """
        Write back the state 'get_state' returned, in some environments.

        A restored state resumes fully awake (see kernel_reset_hibernation), its contacts, its constraints and the
        equality constraints added since the build cleared, with the warm starts of the collision detection and of the
        constraint solve as saved.

        Parameters
        ----------
        state : SystemCheckpoint
            The state 'get_state' returned.
        envs_idx : None | int | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        # Prepare the selection for the kernels before the state copy synchronizes Torch on Metal. The views
        # still take the original selection.
        envs_idx_ = self._sim.sanitize_envs_idx(envs_idx, boolean_mask=True)
        super().set_state(state, envs_idx)
        has_dynamic_constraints = self._dynamic_constraints_tracker.is_modified()
        # The equality constraints added at runtime are model data, which a state holds none of: they belong to the
        # episode a reset ends (see 'add_weld_constraint'). Scenes holding none leave the model untouched on reset.
        if gs.use_zerocopy and (has_dynamic_constraints or self._use_hibernation):
            envs_mask = indices_to_mask(envs_idx)
            if has_dynamic_constraints:
                n_dynamic_constraints = qd_to_torch(
                    self.dyn_info.equalities.n_dynamic_constraints, transpose=True, copy=False
                )
                assign_indexed_tensor(n_dynamic_constraints, envs_mask, 0)
            if self._use_hibernation:
                links_state = self.dyn_state.links
                for array, value in (
                    (links_state.is_hibernated, 0),
                    (links_state.n_settled_steps, 0),
                    (self.dyn_state.dofs.is_hibernated, 0),
                    (self.dyn_state.geoms.is_hibernated, 0),
                    (self.dyn_state.entities.is_hibernated, 0),
                    (self.island_state.is_hibernated, 0),
                    (self.island_state.hibernated_next_link_idx, -1),
                ):
                    view = qd_to_torch(array, transpose=True, copy=False)
                    assign_indexed_tensor(view, envs_mask, value)
                n_awake_dofs = qd_to_torch(self.rigid_info.n_awake_dofs, transpose=True, copy=False)
                assign_indexed_tensor(n_awake_dofs, envs_mask, self.n_dofs)
        if gs.backend == gs.metal and (not gs.use_zerocopy or has_dynamic_constraints or self._use_hibernation):
            torch.mps.synchronize()
        if has_dynamic_constraints:
            if gs.use_zerocopy:
                # The launches of this call record their own writes alone, so a write through a view records itself,
                # for the trackers of the model to see the reset (see 'ChangeLog.add')
                self.changelog.add(self.dyn_info.equalities.n_dynamic_constraints, envs_idx=envs_idx)
            else:
                is_masked = envs_idx_.dtype == torch.bool
                kernel_reset_constraints = (
                    kernel_masked_reset_dynamic_constraints if is_masked else kernel_reset_dynamic_constraints
                )
                kernel_reset_constraints(envs_idx_, self.dyn_info, self.rigid_config)
            if envs_idx is None:
                self._dynamic_constraints_tracker.pull()
        if self._use_hibernation and not gs.use_zerocopy:
            kernel_reset = (
                kernel_masked_reset_hibernation if envs_idx_.dtype == torch.bool else kernel_reset_hibernation
            )
            kernel_reset(
                envs_idx_, self.dyn_state, self.island_state, self.dyn_info, self.rigid_info, self.rigid_config
            )
        self.collider.clear(envs_idx_, reset_warm_start=False)
        self.constraint_solver.clear(envs_idx if gs.use_zerocopy else envs_idx_)
        self._restart()

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        # FIXME: Components should be built in reverse dependency order. The kinematic build registers the data of a
        # rigid solver before its islands, collider and constraint solver exist, whose arrays are registered at build.
        if self.island_state is not None:
            yield from iter_data(self, "island_state")
        if self.collider is not None:
            yield from self.collider.data
        if self.constraint_solver is not None:
            yield from self.constraint_solver.data

    def _restart(self):
        """Re-arm the once-per-step propeller guard of each drone (see 'set_propellers_rpm')."""
        for entity in self.entities:
            if isinstance(entity, DroneEntity):
                entity._last_rpm_step = -1

    @mutates
    def __setstate__(self, state: SystemCheckpoint) -> None:
        super().__setstate__(state)
        self._restart()

    # ------------------------------------------------------------------------------------
    # ------------------------------------ control ---------------------------------------
    # ------------------------------------------------------------------------------------

    def set_links_pos(self, pos, links_idx=None, envs_idx=None):
        raise DeprecationError("This method has been removed. Please use 'set_base_links_pos' instead.")

    @mutates
    def set_base_links_pos(self, pos, links_idx=None, envs_idx=None, *, relative=False):
        if links_idx is None:
            links_idx = self._base_links_idx

        # Without any offset position on the targeted links, the authored and internal link origins coincide, so a
        # relative set is just an absolute one.
        idx = links_idx if isinstance(links_idx, int) else slice(None)
        if relative and self._links_offset_pos_is_identity[idx].all():
            relative = False

        # Map a single base link's authored position to world here (keeping the current orientation) so the zero-copy
        # in-place write below still applies, both for an environment-uniform and a per-environment offset. Multi-link
        # relative sets are composed in the kernel branch instead.
        if relative and isinstance(links_idx, int):
            quat = self.get_links_quat(links_idx, envs_idx, relative=False)[..., 0, :]
            offset_pos = _select_links_offset(self._links_offset_pos, links_idx, envs_idx)[..., 0, :]
            offset_quat = _select_links_offset(self._links_offset_quat, links_idx, envs_idx)[..., 0, :]
            pos = torch.as_tensor(pos, dtype=gs.tc_float, device=gs.device) + _offset_world_shift(
                offset_pos, offset_quat, quat
            )
            relative = False

        # Zero-copy fast path: single base link, non-relative. Write the position buffer in place instead of
        # launching a kernel. The kernel path below handles relative or multi-link updates, as well as waking up
        # hibernated entities, which is required whenever hibernation is enabled.
        if gs.use_zerocopy and not relative and isinstance(links_idx, int) and not self._use_hibernation:
            link = self.links[links_idx]
            i_fr = self._links_fixed_root_idx[links_idx]
            if i_fr >= 0:
                fixed_roots_pos = qd_to_torch(self.dyn_state.fixed_roots.pos, transpose=True, copy=False)
                target = fixed_roots_pos[:, i_fr]
            else:
                qpos = qd_to_torch(self.rigid_info.qpos, transpose=True, copy=False)
                target = qpos[:, link.q_start : link.q_start + 3]
            # Fixed links with at least one geom and non-batched vertices cannot take env-specific positions
            if link.is_fixed and link.geoms and not link.entity._batch_fixed_verts:
                pos = torch.as_tensor(pos, dtype=gs.tc_float, device=gs.device)
                is_pos_uniform = pos.ndim < 2 or len(pos) == 1 or (torch.diff(pos, dim=0).abs() < gs.EPS).all()
                is_every_env_set = envs_idx is None or torch.equal(
                    torch.sort(self._sim.sanitize_envs_idx(envs_idx)).values, self._envs_idx
                )
                if not (is_every_env_set and is_pos_uniform):
                    gs.raise_exception(
                        "Specifying env-specific pos for fixed links with at least one geometry requires "
                        "setting morph option 'batch_fixed_verts=True'."
                    )
            mask = (0,) if self.n_envs == 0 else indices_to_mask(envs_idx)
            assign_indexed_tensor(target, mask, pos)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
        else:
            pos, links_idx, envs_idx = self._sanitize_io_variables(
                pos, links_idx, self.n_links, "links_idx", envs_idx, (3,), skip_allocation=True
            )
            if self.n_envs == 0:
                pos = pos[None]

            if relative:
                # Compose the link-frame offset onto the authored position, keeping the current orientation, then set
                # the resulting world position absolutely.
                quat = self._read_data(self.dyn_state.links.quat, envs_idx, links_idx)
                offset_pos = _select_links_offset(self._links_offset_pos, links_idx, envs_idx)
                offset_quat = _select_links_offset(self._links_offset_quat, links_idx, envs_idx)
                pos = pos + _offset_world_shift(offset_pos, offset_quat, quat)
                relative = False

            # Raise exception for fixed links with at least one geom and non-batched fixed vertices, except if setting
            # same location for all envs at once
            is_every_env_set = torch.equal(torch.sort(envs_idx).values, self._envs_idx)
            has_fixed_verts = any(
                link.is_fixed and link.geoms and not link.entity._batch_fixed_verts
                for link in (self.links[i_l] for i_l in links_idx)
            )
            if has_fixed_verts and not (is_every_env_set and (torch.diff(pos, dim=0).abs() < gs.EPS).all()):
                gs.raise_exception(
                    "Specifying env-specific pos for fixed links with at least one geometry requires setting morph "
                    "option 'batch_fixed_verts=True'."
                )

            kernel_set_links_pos(
                links_idx, envs_idx, pos, self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config
            )

    def set_links_quat(self, quat, links_idx=None, envs_idx=None):
        raise DeprecationError("This method has been removed. Please use 'set_base_links_quat' instead.")

    @mutates
    def set_base_links_quat(self, quat, links_idx=None, envs_idx=None, *, relative=False):
        if links_idx is None:
            links_idx = self._base_links_idx

        # Without any pose offset on the targeted links, the authored and internal link origins coincide, so a relative
        # set is just an absolute one.
        idx = links_idx if isinstance(links_idx, int) else slice(None)
        if relative and (
            self._links_offset_quat_is_identity[idx].all() and self._links_offset_pos_is_identity[idx].all()
        ):
            relative = False

        # Reused by the int fast path and the kernel branch below.
        is_relative_pos_passthrough = relative and self._links_offset_pos_is_identity[idx].all()

        # Compose a single base link's authored orientation to world here so the zero-copy in-place write below still
        # applies, both for an environment-uniform and a per-environment offset. This only preserves the authored-frame
        # position when the offset position is identity; a non-zero offset position rotates with the orientation and
        # is handled (together with multi-link relative sets) in the kernel branch instead.
        if isinstance(links_idx, int) and is_relative_pos_passthrough:
            offset_quat = _select_links_offset(self._links_offset_quat, links_idx, envs_idx)[..., 0, :]
            quat = gu.transform_quat_by_quat(offset_quat, torch.as_tensor(quat, dtype=gs.tc_float, device=gs.device))
            relative = False

        # Zero-copy fast path: single base link, non-relative. Write the quaternion buffer in place instead of
        # launching a kernel. The kernel path below handles relative or multi-link updates, as well as waking up
        # hibernated entities, which is required whenever hibernation is enabled.
        if gs.use_zerocopy and not relative and isinstance(links_idx, int) and not self._use_hibernation:
            link = self.links[links_idx]
            i_fr = self._links_fixed_root_idx[links_idx]
            if i_fr >= 0:
                fixed_roots_quat = qd_to_torch(self.dyn_state.fixed_roots.quat, transpose=True, copy=False)
                target = fixed_roots_quat[:, i_fr]
            else:
                qpos = qd_to_torch(self.rigid_info.qpos, transpose=True, copy=False)
                target = qpos[:, link.q_start + 3 : link.q_start + 7]
            # Fixed links with at least one geom and non-batched vertices cannot take env-specific orientations
            if link.is_fixed and link.geoms and not link.entity._batch_fixed_verts:
                quat = torch.as_tensor(quat, dtype=gs.tc_float, device=gs.device)
                is_quat_uniform = quat.ndim < 2 or len(quat) == 1 or (torch.diff(quat, dim=0).abs() < gs.EPS).all()
                is_every_env_set = envs_idx is None or torch.equal(
                    torch.sort(self._sim.sanitize_envs_idx(envs_idx)).values, self._envs_idx
                )
                if not (is_every_env_set and is_quat_uniform):
                    gs.raise_exception(
                        "Impossible to set env-specific quat for fixed links with at least one geometry."
                    )
            mask = (0,) if self.n_envs == 0 else indices_to_mask(envs_idx)
            assign_indexed_tensor(target, mask, quat)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
        else:
            quat, links_idx, envs_idx = self._sanitize_io_variables(
                quat, links_idx, self.n_links, "links_idx", envs_idx, (4,), skip_allocation=True
            )
            if self.n_envs == 0:
                quat = quat[None]

            if relative:
                offset_quat = _select_links_offset(self._links_offset_quat, links_idx, envs_idx)
                if not is_relative_pos_passthrough:
                    # The offset position rotates with the orientation, so keep the authored-frame position fixed by
                    # rewriting the world position from the current authored position and the new authored orientation.
                    links_pos, links_quat = self._read_data(
                        (self.dyn_state.links.pos, self.dyn_state.links.quat), envs_idx, links_idx
                    )
                    offset_pos = _select_links_offset(self._links_offset_pos, links_idx, envs_idx)
                    authored_pos = links_pos - _offset_world_shift(offset_pos, offset_quat, links_quat)
                    world_pos = authored_pos + gu.transform_by_quat(offset_pos, quat)
                    kernel_set_links_pos(
                        links_idx,
                        envs_idx,
                        world_pos,
                        self.dyn_state,
                        self.dyn_info,
                        self.rigid_info,
                        self.rigid_config,
                    )
                # Compose the offset onto the authored orientation, then set the resulting world orientation absolutely.
                quat = gu.transform_quat_by_quat(offset_quat, quat)
                relative = False

            is_every_env_set = torch.equal(torch.sort(envs_idx).values, self._envs_idx)
            has_fixed_verts = any(
                link.is_fixed and link.geoms and not link.entity._batch_fixed_verts
                for link in (self.links[i_l] for i_l in links_idx)
            )
            if has_fixed_verts and not (is_every_env_set and (torch.diff(quat, dim=0).abs() < gs.EPS).all()):
                gs.raise_exception("Impossible to set env-specific quat for fixed links with at least one geometry.")

            kernel_set_links_quat(
                links_idx, envs_idx, quat, self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config
            )

    @mutates
    def _set_links_info(self, values, links_idx, name, envs_idx=None, *, scale_inertia=False):
        """Write one inertial property of the given links, then recompute the inverse weights of their trees once.

        The property is the mass, the center of mass or the inertia, selected by `name`. The inverse weights are per
        environment even when the property itself is shared by the whole batch, so writing shared link info recomputes
        them for every environment.
        """
        if not self._options.batch_links_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched links info.")
        shape = {"mass": (), "COM": (3,), "inertia": (3, 3)}[name]
        # A value of fewer dimensions than the property holds would be spread over it, which for an inertia means a
        # tensor of one number repeated: the inertia of no link.
        if shape and np.shape(values)[-len(shape) :] != shape:
            gs.raise_exception(f"{name} is {shape} per link, and {np.shape(values)} cannot be read as that.")
        # The anchor check below reads the written indices as given, in any form the sanitizer accepts. A tensor on a
        # GPU device is read back in debug mode only, since that stalls the GPU.
        links_idx_ = None
        if links_idx is None:
            links_idx_ = range(self.n_links)
        elif not isinstance(links_idx, torch.Tensor) or gs.debug or links_idx.device.type == "cpu":
            (links_idx_,) = indices_to_mask(links_idx, keepdim=False, to_torch=False, boolean_mask=False)
            if isinstance(links_idx_, slice):
                links_idx_ = range(*links_idx_.indices(self.n_links))
            elif isinstance(links_idx_, torch.Tensor):
                links_idx_ = tensor_to_array(links_idx_)
            if np.ndim(links_idx_) == 0:
                links_idx_ = (links_idx_,)
        values, links_idx, envs_idx = self._sanitize_io_variables(
            values,
            links_idx,
            self.n_links,
            "links_idx",
            envs_idx,
            element_shape=shape,
            is_batched=self._options.batch_links_info,
            skip_allocation=True,
        )
        if links_idx_ is not None:
            # TODO: the anchor of an aligned root keeps its mass block diagonal (see _init_tree_fields). A center of
            # mass or an inertia written on any of the links sharing the anchor moves it. A mass write keeps it only as
            # one rescale of every link sharing it, inertia included. A frame move shifts the local pose of every geom
            # ('GeomsInfo.pos' / 'quat', one entry per geom for all environments). It also shifts 'qpos', quoted in the
            # anchored frame, and the origin a fixed child reports. A per-environment value has no frame to go to, so
            # the guard stays until 'GeomsInfo' gets a batch dimension.
            links_anchor = []
            for link in self.links:
                anchor = link
                while anchor.parent_idx != -1 and all(joint.type == gs.JOINT_TYPE.FIXED for joint in anchor.joints):
                    anchor = self.links[anchor.parent_idx]
                links_anchor.append(anchor if anchor.aligned else None)
            values_idx_by_link = {i_l: i_col for i_col, i_l in enumerate(links_idx_)}
            for i_l in values_idx_by_link:
                anchor = links_anchor[i_l]
                if anchor is None:
                    continue
                anchored_links_idx = [link.idx for link in self.links if links_anchor[link.idx] is anchor]
                if name == "mass" and len(anchored_links_idx) == 1:
                    continue
                if name == "mass" and scale_inertia and all(j_l in values_idx_by_link for j_l in anchored_links_idx):
                    # The rescale check reads the values back and stalls the GPU, so it runs in debug mode only.
                    if not gs.debug:
                        continue
                    ratios = values[..., [values_idx_by_link[j_l] for j_l in anchored_links_idx]]
                    ratios = ratios / self.get_links_mass(anchored_links_idx, envs_idx)
                    if torch.allclose(ratios, ratios[..., :1], rtol=gs.EPS, atol=gs.EPS):
                        continue
                link = self.links[i_l]
                remedy = (
                    "Load the entity with 'align=False' to write inertial properties at runtime."
                    if isinstance(link.entity.main_morph, gs.options.morphs.FileMorph)
                    else "Writing the inertial properties of a primitive morph is not supported yet."
                )
                what = {"mass": "mass", "COM": "center of mass", "inertia": "inertia"}[name]
                gs.raise_exception(
                    f"Cannot set the {what} of link '{link.name}': the links sharing its anchor have their frame on "
                    f"the center of mass and principal axes of them all. Set the mass of the whole entity instead. "
                    f"{remedy}"
                )

        envs_idx = envs_idx if self._options.batch_links_info else self._envs_idx
        if not self._options.batch_links_info or self.n_envs == 0:
            values = values[None]
        # The weights are solved at the neutral configuration, after which the kernel brings back the current one, which
        # forward kinematics has to have computed for every environment the kernel overwrites.
        self.changelog.refresh(self.dyn_state.links.pos)
        # The weights are solved again rather than scaled by the mass ratio: a weight follows the mass alone for a link
        # whose degrees of freedom carry no armature, which a model loaded from a file has.
        if name == "mass":
            kernel_set_links_mass(
                links_idx,
                envs_idx,
                values,
                self.dyn_state,
                self.island_state,
                self.constraint_solver.constraint_state,
                self.dyn_info,
                self.rigid_info,
                self.rigid_config,
                scale_inertia,
            )
        elif name == "COM":
            kernel_set_links_COM(
                links_idx,
                envs_idx,
                values,
                self.dyn_state,
                self.island_state,
                self.constraint_solver.constraint_state,
                self.dyn_info,
                self.rigid_info,
                self.rigid_config,
            )
        else:
            kernel_set_links_inertia(
                links_idx,
                envs_idx,
                values,
                self.dyn_state,
                self.island_state,
                self.constraint_solver.constraint_state,
                self.dyn_info,
                self.rigid_info,
                self.rigid_config,
            )

    def set_links_mass(self, mass, links_idx=None, envs_idx=None, scale_inertia=False):
        """Set the mass of the given links, in kg.

        Set 'scale_inertia' to scale their inertia by the same factor, which gives what a link of the same shape made
        heavier behaves like, its inertia being proportional to its mass. Without it, the mass of a link changes and
        the inertia it was given stays as it is.

        Every mass must be finite and strictly positive, which is not checked.

        The value written survives `scene.reset()`: a reset restores the configuration the scene was built at and
        leaves inertial properties alone.
        """
        # Neither the masses nor the links they are written to are read back for checking: a condition drawn from
        # values on the device forces a synchronization at every call. The mass is spread over the links given, so
        # they have to carry some between them. A selection already on the device is left as it is, for that reason.
        if not isinstance(links_idx, torch.Tensor):
            if links_idx is None:
                links = self.links
            elif isinstance(links_idx, slice):
                links = self.links[links_idx]
            elif isinstance(links_idx, (int, np.integer)):
                links = (self.links[links_idx],)
            else:
                links = [self.links[i_l] for i_l in links_idx]
            if sum(0.0 if link.is_fixed else link.desc.mass for link in links) <= gs.EPS:
                gs.raise_exception(
                    "None of the links being set holds a mass to spread out, so there is no mass to set."
                )

        self._set_links_info(mass, links_idx, "mass", envs_idx, scale_inertia=scale_inertia)

    def set_links_inertia(self, inertia, links_idx=None, envs_idx=None):
        """Set the inertia tensor of the given links, expressed in their inertial frame.

        The caller is responsible for making sure that the inertia specified is physically sound, that is symmetric
        positive definite. There is no runtime check of this precondition, for the sake of efficiency.
        """
        self._set_links_info(inertia, links_idx, "inertia", envs_idx)

    def set_links_COM(self, com, links_idx=None, envs_idx=None):
        """Set the center of mass (COM) of the given links, as an offset from the origin of their local frame."""
        self._set_links_info(com, links_idx, "COM", envs_idx)

    @mutates
    def set_geoms_friction_ratio(self, friction_ratio, geoms_idx=None, envs_idx=None):
        friction_ratio, geoms_idx, envs_idx = self._sanitize_io_variables(
            friction_ratio, geoms_idx, self.n_geoms, "geoms_idx", envs_idx, skip_allocation=True
        )
        if self.n_envs == 0:
            friction_ratio = friction_ratio[None]
        kernel_set_geoms_friction_ratio(geoms_idx, envs_idx, friction_ratio, self.dyn_state, self.rigid_config)

    @mutates
    def set_qpos(
        self,
        qpos: torch.Tensor | FArrayType,
        qs_idx: IndexType | None = None,
        envs_idx: IndexType | None = None,
    ) -> None:
        if gs.use_zerocopy:
            qpos_t = qd_to_torch(self.rigid_info.qpos, transpose=True, copy=False)
            mask = (0, *indices_to_mask(qs_idx)) if self.n_envs == 0 else indices_to_mask(envs_idx, qs_idx)
            assign_indexed_tensor(qpos_t, mask, qpos)
            if mask and isinstance(mask[0], torch.Tensor):
                envs_idx = mask[0].reshape((-1,))
            if gs.backend == gs.metal:
                torch.mps.synchronize()
        else:
            qpos, qs_idx, envs_idx = self._sanitize_io_variables(
                qpos, qs_idx, self.n_qs, "qs_idx", envs_idx, skip_allocation=True
            )
            if self.n_envs == 0:
                qpos = qpos[None]

            kernel_set_qpos(qs_idx, envs_idx, qpos, self.rigid_info, self.rigid_config)
        self.clear_errno(envs_idx)

    @mutates
    def set_global_sol_params(self, sol_params):
        """
        Set constraint solver parameters.

        Reference: https://mujoco.readthedocs.io/en/latest/modeling.html#solver-parameters

        Parameters
        ----------
        sol_params: Tuple[float] | List[float] | np.ndarray | torch.tensor
            array of length 7 in which each element corresponds to
            (timeconst, dampratio, dmin, dmax, width, mid, power)
        """
        sol_params_ = broadcast_tensor(sol_params, gs.tc_float, (7,), ("",))
        sol_params_ = _sanitize_sol_params(sol_params_.clone(), self._sol_min_timeconst)
        kernel_set_global_sol_params(sol_params_, self.dyn_info, self.rigid_config)

    @mutates
    def set_sol_params(self, sol_params, geoms_idx=None, envs_idx=None, *, joints_idx=None, eqs_idx=None):
        """
        Set constraint solver parameters.

        See :func:`genesis.utils.geom.default_solver_params` for the parameter semantics, in particular the
        relationship between ``dampratio``, spring stiffness, and velocity damping.

        Reference: https://mujoco.readthedocs.io/en/latest/modeling.html#solver-parameters

        Parameters
        ----------
        sol_params: Tuple[float] | List[float] | np.ndarray | torch.tensor
            array of length 7 in which each element corresponds to
            (timeconst, dampratio, dmin, dmax, width, mid, power)
        """
        # Make sure that a single constraint type has been selected at once
        if sum(inputs_idx is not None for inputs_idx in (geoms_idx, joints_idx, eqs_idx)) > 1:
            gs.raise_exception("Cannot set more than one constraint type at once.")

        # Select the right input type
        if eqs_idx is not None:
            constraint_type = CONSTRAINT_TYPE.EQUALITY
            idx_name = "eqs_idx"
            inputs_idx = eqs_idx
            inputs_length = self.n_equalities
            batched = True
        elif joints_idx is not None:
            constraint_type = CONSTRAINT_TYPE.JOINT
            idx_name = "joints_idx"
            inputs_idx = joints_idx
            inputs_length = self.n_joints
            batched = self._options.batch_joints_info
        else:
            constraint_type = CONSTRAINT_TYPE.GEOM
            idx_name = "geoms_idx"
            inputs_idx = geoms_idx
            inputs_length = self.n_geoms
            batched = False

        # Sanitize input arguments
        sol_params_, inputs_idx, envs_idx = self._sanitize_io_variables(
            sol_params, inputs_idx, inputs_length, idx_name, envs_idx, (7,), is_batched=batched, skip_allocation=True
        )
        # Geom values resolve an unspecified time constant to the default, then defer the floor to contact
        # assembly, which floors the mixed pair value (see func_set_contact), mirroring the build-time
        # sanitization; joint and equality values are consumed unmixed, so they are floored here.
        sol_params_ = _sanitize_sol_params(
            sol_params_.clone(),
            self._sol_min_timeconst,
            self._sol_default_timeconst if constraint_type == CONSTRAINT_TYPE.GEOM else None,
            floor_timeconst=constraint_type != CONSTRAINT_TYPE.GEOM,
        )
        if self.n_envs == 0 and batched:
            sol_params_ = sol_params_[None]

        kernel_set_sol_params(inputs_idx, envs_idx, sol_params_, self.dyn_info, self.rigid_config, int(constraint_type))

    @mutates
    def _set_dofs_info(self, tensor_list, dofs_idx, name, envs_idx=None):
        if gs.use_zerocopy and name in {
            "kp",
            "kv",
            "act_gain",
            "act_bias",
            "force_range",
            "stiffness",
            "damping",
            "frictionloss",
            "limit",
            "vel_limit",
        }:
            mask = indices_to_mask(*((envs_idx, dofs_idx) if self._options.batch_dofs_info else (dofs_idx,)))
            if name == "kp":
                # kp sets act_gain, act_bias[0] = 0, act_bias[1] = -kp (full PD reset)
                kp = torch.as_tensor(tensor_list[0], dtype=gs.tc_float, device=gs.device)
                act_gain = qd_to_torch(self.dyn_info.dofs.act_gain, transpose=True, copy=False)
                assign_indexed_tensor(act_gain, mask, kp)
                act_bias = qd_to_torch(self.dyn_info.dofs.act_bias, transpose=True, copy=False)
                assign_indexed_tensor(act_bias, (*mask, ..., 0), 0.0)
                assign_indexed_tensor(act_bias, (*mask, ..., 1), -kp)
            elif name == "kv":
                # kv sets act_bias[..., 2] = -kv
                kv = torch.as_tensor(tensor_list[0], dtype=gs.tc_float, device=gs.device)
                act_bias = qd_to_torch(self.dyn_info.dofs.act_bias, transpose=True, copy=False)
                assign_indexed_tensor(act_bias, (*mask, ..., 2), -kv)
            else:
                data = qd_to_torch(getattr(self.dyn_info.dofs, name), transpose=True, copy=False)
                n_values = len(tensor_list)
                for j, mask_j in enumerate(((*mask, ..., j) for j in range(n_values)) if n_values > 1 else (mask,)):
                    assign_indexed_tensor(data, mask_j, tensor_list[j])
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        tensor_list = list(tensor_list)
        for j, tensor in enumerate(tensor_list):
            tensor, dofs_idx, envs_idx_ = self._sanitize_io_variables(
                tensor,
                dofs_idx,
                self.n_dofs,
                "dofs_idx",
                envs_idx,
                is_batched=self._options.batch_dofs_info,
                skip_allocation=True,
            )
            if self.n_envs == 0 and self._options.batch_dofs_info:
                tensor = tensor[None]
            tensor_list[j] = tensor
        if name == "kp":
            kernel_set_dofs_kp(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "kv":
            kernel_set_dofs_kv(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "force_range":
            kernel_set_dofs_force_range(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "stiffness":
            kernel_set_dofs_stiffness(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "armature":
            kernel_set_dofs_armature(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
            self._refresh_invweight_and_meaninertia(envs_idx=envs_idx, force_update=True)
        elif name == "damping":
            kernel_set_dofs_damping(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "frictionloss":
            kernel_set_dofs_frictionloss(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "limit":
            kernel_set_dofs_limit(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "vel_limit":
            kernel_set_dofs_vel_limit(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "act_gain":
            kernel_set_dofs_act_gain(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "act_bias":
            kernel_set_dofs_act_bias(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        else:
            gs.raise_exception(f"Invalid `name` {name}.")

    def set_dofs_kp(self, kp, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([kp], dofs_idx, "kp", envs_idx)

    def set_dofs_kv(self, kv, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([kv], dofs_idx, "kv", envs_idx)

    def set_dofs_act_gain(self, act_gain, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([act_gain], dofs_idx, "act_gain", envs_idx)

    def set_dofs_act_bias(self, bias0, bias1, bias2, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([bias0, bias1, bias2], dofs_idx, "act_bias", envs_idx)

    def set_dofs_force_range(self, lower, upper, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([lower, upper], dofs_idx, "force_range", envs_idx)

    def set_dofs_stiffness(self, stiffness, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([stiffness], dofs_idx, "stiffness", envs_idx)

    def set_dofs_armature(self, armature, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([armature], dofs_idx, "armature", envs_idx)

    def set_dofs_damping(self, damping, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([damping], dofs_idx, "damping", envs_idx)

    def set_dofs_frictionloss(self, frictionloss, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([frictionloss], dofs_idx, "frictionloss", envs_idx)

    def set_dofs_limit(self, lower, upper, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([lower, upper], dofs_idx, "limit", envs_idx)

    def set_dofs_vel_limit(self, vel_limit, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([vel_limit], dofs_idx, "vel_limit", envs_idx)

    @mutates
    def set_dofs_position(self, position, dofs_idx=None, envs_idx=None):
        position, dofs_idx, envs_idx = self._sanitize_io_variables(
            position, dofs_idx, self.n_dofs, "dofs_idx", envs_idx, skip_allocation=True
        )
        if self.n_envs == 0:
            position = position[None]

        dofs_pos = self._read_data(self.dyn_state.dofs.pos, envs_idx, None, copy=True)
        dofs_pos[:, dofs_idx] = position
        set_dofs_mask = torch.zeros((self.n_dofs,), dtype=gs.tc_bool, device=gs.device)
        set_dofs_mask[dofs_idx] = True
        kernel_set_dofs_position(set_dofs_mask, envs_idx, dofs_pos, self.dyn_info, self.rigid_info, self.rigid_config)

        self.clear_errno(envs_idx)

    @mutates
    def control_dofs_force(self, force, dofs_idx=None, envs_idx=None):
        # A control target is consumed by the actuation pass of the next step, which wakes a sleeping link it actuates
        # (see func_torque_and_passive_force), so the target is written without waking anything here.
        if gs.use_zerocopy:
            mask = (0, *indices_to_mask(dofs_idx)) if self.n_envs == 0 else indices_to_mask(envs_idx, dofs_idx)
            ctrl_mode = qd_to_torch(self.dyn_state.dofs.ctrl_mode, transpose=True, copy=False)
            assign_indexed_tensor(ctrl_mode, mask, gs.CTRL_MODE.FORCE)
            ctrl_force = qd_to_torch(self.dyn_state.dofs.ctrl_force, transpose=True, copy=False)
            assign_indexed_tensor(ctrl_force, mask, force)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        force, dofs_idx, envs_idx = self._sanitize_io_variables(
            force, dofs_idx, self.n_dofs, "dofs_idx", envs_idx, skip_allocation=True
        )
        if self.n_envs == 0:
            force = force[None]

        kernel_control_dofs_force(dofs_idx, envs_idx, force, self.dyn_state, self.rigid_config)

    @mutates
    def control_dofs_velocity(self, velocity, dofs_idx=None, envs_idx=None):
        if gs.use_zerocopy:
            mask = (0, *indices_to_mask(dofs_idx)) if self.n_envs == 0 else indices_to_mask(envs_idx, dofs_idx)
            ctrl_mode = qd_to_torch(self.dyn_state.dofs.ctrl_mode, transpose=True, copy=False)
            assign_indexed_tensor(ctrl_mode, mask, gs.CTRL_MODE.VELOCITY)
            ctrl_vel = qd_to_torch(self.dyn_state.dofs.ctrl_vel, transpose=True, copy=False)
            assign_indexed_tensor(ctrl_vel, mask, velocity)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        velocity, dofs_idx, envs_idx = self._sanitize_io_variables(
            velocity, dofs_idx, self.n_dofs, "dofs_idx", envs_idx, skip_allocation=True
        )
        if self.n_envs == 0:
            velocity = velocity[None]

        kernel_control_dofs_velocity(dofs_idx, envs_idx, velocity, self.dyn_state, self.rigid_config)

    @mutates
    def control_dofs_position(self, position, dofs_idx=None, envs_idx=None):
        if gs.use_zerocopy:
            mask = (0, *indices_to_mask(dofs_idx)) if self.n_envs == 0 else indices_to_mask(envs_idx, dofs_idx)
            ctrl_mode = qd_to_torch(self.dyn_state.dofs.ctrl_mode, transpose=True, copy=False)
            assign_indexed_tensor(ctrl_mode, mask, gs.CTRL_MODE.POSITION)
            ctrl_pos = qd_to_torch(self.dyn_state.dofs.ctrl_pos, transpose=True, copy=False)
            assign_indexed_tensor(ctrl_pos, mask, position)
            ctrl_vel = qd_to_torch(self.dyn_state.dofs.ctrl_vel, transpose=True, copy=False)
            assign_indexed_tensor(ctrl_vel, mask, 0.0)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        position, dofs_idx, envs_idx = self._sanitize_io_variables(
            position, dofs_idx, self.n_dofs, "dofs_idx", envs_idx, skip_allocation=True
        )
        if self.n_envs == 0:
            position = position[None]

        kernel_control_dofs_position(dofs_idx, envs_idx, position, self.dyn_state, self.rigid_config)

    @mutates
    def control_dofs_position_velocity(self, position, velocity, dofs_idx=None, envs_idx=None):
        if gs.use_zerocopy:
            mask = (0, *indices_to_mask(dofs_idx)) if self.n_envs == 0 else indices_to_mask(envs_idx, dofs_idx)
            ctrl_mode = qd_to_torch(self.dyn_state.dofs.ctrl_mode, transpose=True, copy=False)
            assign_indexed_tensor(ctrl_mode, mask, gs.CTRL_MODE.POSITION)
            ctrl_pos = qd_to_torch(self.dyn_state.dofs.ctrl_pos, transpose=True, copy=False)
            assign_indexed_tensor(ctrl_pos, mask, position)
            ctrl_vel = qd_to_torch(self.dyn_state.dofs.ctrl_vel, transpose=True, copy=False)
            assign_indexed_tensor(ctrl_vel, mask, velocity)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        position, _, _ = self._sanitize_io_variables(
            position, dofs_idx, self.n_dofs, "dofs_idx", envs_idx, skip_allocation=True
        )
        velocity, dofs_idx, envs_idx = self._sanitize_io_variables(
            velocity, dofs_idx, self.n_dofs, "dofs_idx", envs_idx, skip_allocation=True
        )
        if self.n_envs == 0:
            position = position[None]
            velocity = velocity[None]

        kernel_control_dofs_position_velocity(dofs_idx, envs_idx, position, velocity, self.dyn_state, self.rigid_config)

    def get_sol_params(self, geoms_idx=None, envs_idx=None, *, joints_idx=None, eqs_idx=None, copy: bool | None = True):
        """
        Get constraint solver parameters.
        """
        if eqs_idx is not None:
            # Always batched
            tensor = qd_to_torch(self.dyn_info.equalities.sol_params, envs_idx, eqs_idx, transpose=True, copy=copy)
            if self.n_envs == 0:
                tensor = tensor[0]
        elif joints_idx is not None:
            # Conditionally batched
            assert envs_idx is None
            # batch_shape = (envs_idx, joints_idx) if self._options.batch_joints_info else (joints_idx,) tensor =
            # qd_to_torch(self.dyn_info.joints.sol_params, *batch_shape, transpose=True)
            tensor = qd_to_torch(self.dyn_info.joints.sol_params, envs_idx, joints_idx, transpose=True, copy=copy)
            if self.n_envs == 0 and self._options.batch_joints_info:
                tensor = tensor[0]
        else:  # geoms_idx is not None
            # Never batched
            assert envs_idx is None
            tensor = qd_to_torch(self.dyn_info.geoms.sol_params, geoms_idx, transpose=True, copy=copy)
        return tensor

    @staticmethod
    def _sanitize_ref_frame(ref: link_ref_frame, *, has_root_COM: bool = True) -> int:
        """Check that a reference frame is supported and return it as a plain int.

        The value is returned as a plain int rather than the enum member itself because quadrants' fastcache holds a
        weak reference to template arguments, which enum members do not support.
        """
        frames = tuple(link_ref_frame) if has_root_COM else (link_ref_frame.link_origin, link_ref_frame.link_COM)
        if not isinstance(ref, link_ref_frame) or ref not in frames:
            refs = ", ".join(f"'gs.link_ref_frame.{frame.name}'" for frame in frames)
            gs.raise_exception(f"'ref' must be one of {refs}.")
        return int(ref)

    def get_links_pos(
        self,
        links_idx=None,
        envs_idx=None,
        *,
        ref: link_ref_frame = link_ref_frame.link_origin,
        relative=False,
        copy: bool | None = True,
    ):
        idx = links_idx if isinstance(links_idx, int) else slice(None)
        if not gs.use_zerocopy:
            _, links_idx, envs_idx = self._sanitize_io_variables(
                None, links_idx, self.n_links, "links_idx", envs_idx, (3,), skip_allocation=True
            )

        ref_frame = self._sanitize_ref_frame(ref)
        links_state = self.dyn_state.links
        if ref_frame == link_ref_frame.root_COM:
            pos = self._read_data(links_state.root_COM, envs_idx, links_idx, copy=copy)
        elif ref_frame == link_ref_frame.link_COM:
            inertial_pos, root_COM = self._read_data(
                (links_state.inertial_pos, links_state.root_COM), envs_idx, links_idx
            )
            pos = inertial_pos + root_COM
        else:
            pos = self._read_data(links_state.pos, envs_idx, links_idx, copy=copy)

        # The pose offset is defined on the link origin, so it is only stripped for the 'link_origin' reference.
        if relative and ref_frame == link_ref_frame.link_origin and not self._links_offset_pos_is_identity[idx].all():
            quat = self._read_data(links_state.quat, envs_idx, links_idx)
            offset_pos = _select_links_offset(self._links_offset_pos, links_idx, envs_idx)
            offset_quat = _select_links_offset(self._links_offset_quat, links_idx, envs_idx)
            authored_pos = pos - _offset_world_shift(offset_pos, offset_quat, quat)
            return authored_pos[0] if self.n_envs == 0 else authored_pos

        return pos[0] if self.n_envs == 0 else pos

    def get_links_vel(
        self, links_idx=None, envs_idx=None, *, ref: link_ref_frame = link_ref_frame.link_origin, relative=False
    ):
        ref_frame = self._sanitize_ref_frame(ref, has_root_COM=False)
        idx = links_idx if isinstance(links_idx, int) else slice(None)
        # Only the 'link_origin' reference carries the offset, as in 'get_links_pos'.
        is_relative = (
            relative and ref_frame == link_ref_frame.link_origin and not self._links_offset_pos_is_identity[idx].all()
        )
        # See 'KinematicSolver.get_links_vel'
        if gs.use_zerocopy or self.is_recording:
            links_state = self.dyn_state.links
            if ref_frame == link_ref_frame.link_COM:
                cd_vel, cd_ang, arm = self._read_data(
                    (links_state.cd_vel, links_state.cd_ang, links_state.inertial_pos), envs_idx, links_idx
                )
            else:
                cd_vel, cd_ang, pos, root_COM = self._read_data(
                    (links_state.cd_vel, links_state.cd_ang, links_state.pos, links_state.root_COM), envs_idx, links_idx
                )
                if is_relative:
                    quat = self._read_data(links_state.quat, envs_idx, links_idx)
                    offset_pos = _select_links_offset(self._links_offset_pos, links_idx, envs_idx)
                    offset_quat = _select_links_offset(self._links_offset_quat, links_idx, envs_idx)
                    arm = pos - root_COM - _offset_world_shift(offset_pos, offset_quat, quat)
                else:
                    arm = pos - root_COM
            links_vel = cd_vel + cd_ang.cross(arm, dim=-1)
            return links_vel[0] if self.n_envs == 0 else links_vel

        links_vel, links_idx, envs_idx = self._sanitize_io_variables(
            None, links_idx, self.n_links, "links_idx", envs_idx, (3,)
        )
        tensor = links_vel[None] if self.n_envs == 0 else links_vel
        kernel_get_links_vel(
            links_idx,
            envs_idx,
            tensor,
            self._links_offset_pos,
            self._links_offset_quat,
            self.dyn_state,
            self.rigid_config,
            ref_frame,
            is_relative=is_relative,
        )
        return links_vel

    @guard_reads
    def get_links_acc(self, links_idx=None, envs_idx=None, *, relative=False, copy: bool | None = True):
        idx = links_idx if isinstance(links_idx, int) else slice(None)
        is_relative = relative and not self._links_offset_pos_is_identity[idx].all()
        # See 'KinematicSolver.get_links_vel'
        if gs.use_zerocopy or self.is_recording:
            if self.n_envs == 0 and envs_idx is not None:
                gs.raise_exception("`envs_idx` is not supported for non-parallelized scene.")
            if isinstance(envs_idx, (int, np.integer)) and not -self.n_envs <= envs_idx < self.n_envs:
                gs.raise_exception(f"`envs_idx` out of range: {envs_idx} not in [{-self.n_envs}, {self.n_envs}).")
            links_state = self.dyn_state.links
            if not is_relative:
                links_acc = self._read_data(links_state.acc_lin, envs_idx, links_idx, copy=copy)
                return links_acc if links_acc is None or self.n_envs > 0 else links_acc[0]
            values = self._read_data(
                (links_state.acc_lin, links_state.cacc_ang, links_state.acc_quat, links_state.acc_cd_ang),
                envs_idx,
                links_idx,
            )
            if values is None:
                return None
            acc_lin, cacc_ang, acc_quat, acc_cd_ang = values
            offset_pos = _select_links_offset(self._links_offset_pos, links_idx, envs_idx)
            offset_quat = _select_links_offset(self._links_offset_quat, links_idx, envs_idx)
            offset_shift = _offset_world_shift(offset_pos, offset_quat, acc_quat)
            links_acc = (
                acc_lin
                - cacc_ang.cross(offset_shift, dim=-1)
                - acc_cd_ang.cross(acc_cd_ang.cross(offset_shift, dim=-1), dim=-1)
            )
            return links_acc[0] if self.n_envs == 0 else links_acc

        links_acc, links_idx, envs_idx = self._sanitize_io_variables(
            None, links_idx, self.n_links, "links_idx", envs_idx, (3,)
        )
        tensor = links_acc[None] if self.n_envs == 0 else links_acc
        kernel_get_links_acc(
            links_idx,
            envs_idx,
            tensor,
            self._links_offset_pos,
            self._links_offset_quat,
            self.dyn_state,
            self.rigid_config,
            is_relative=is_relative,
        )
        return links_acc

    def get_links_net_contact_force(self, links_idx=None, envs_idx=None, *, copy: bool | None = True):
        """Return the net force the contacts apply to each link, the sum of the forces of the contacts it takes part in.

        None after a change of the state or of the model in one of the environments read, until the next step solves the
        contact forces anew. The forces of every link are computed once between two changes of the contacts, and shared
        by the reads asking for no copy.
        """
        if self.n_envs == 0 and envs_idx is not None:
            gs.raise_exception("`envs_idx` is not supported for non-parallelized scene.")
        if isinstance(envs_idx, (int, np.integer)) and not -self.n_envs <= envs_idx < self.n_envs:
            gs.raise_exception(f"`envs_idx` out of range: {envs_idx} not in [{-self.n_envs}, {self.n_envs}).")
        tensor = self.collider.get_links_net_contact_force(envs_idx)
        if tensor is None:
            return None
        allow_fancy = copy is not False
        if self.n_envs == 0:
            mask = (0, *indices_to_mask(links_idx, boolean_mask=False, allow_fancy=allow_fancy))
        else:
            mask = indices_to_mask(envs_idx, links_idx, boolean_mask=False, allow_fancy=allow_fancy)
        selected = tensor[mask]
        # Advanced indexing already returns a fresh tensor, so only basic slicing aliases the cached buffer.
        return selected.clone() if copy and not any(isinstance(entry, torch.Tensor) for entry in mask) else selected

    def get_links_acc_ang(self, links_idx=None, envs_idx=None, *, copy: bool | None = True):
        tensor = self._read_data(self.dyn_state.links.cacc_ang, envs_idx, links_idx, copy=copy)
        return tensor if tensor is None or self.n_envs > 0 else tensor[0]

    def get_links_root_COM(self, links_idx=None, envs_idx=None, *, copy: bool | None = True):
        """Return the center of mass (COM) of the kinematic tree each link belongs to, as the solver roots it.

        Each link attached to the world roots a tree of its own, and so does each link without parent, a free joint
        detaching its link from its parent. An entity attached to a link joins the tree of that link. For a tree moving
        freely, the COM is that of the floating tree. For a tree attached to the world, it is the point the solver
        expresses the motion of the tree about, with no physical meaning of its own.
        """
        tensor = self._read_data(self.dyn_state.links.root_COM, envs_idx, links_idx, copy=copy)
        return tensor[0] if self.n_envs == 0 else tensor

    def get_links_COM(self, links_idx=None, envs_idx=None, *, copy: bool | None = True):
        """The center of mass (COM) of each link, as an offset from the origin of its local frame."""
        if not self._options.batch_links_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched links info.")
        tensor = qd_to_torch(self.dyn_info.links.inertial_pos, envs_idx, links_idx, transpose=True, copy=copy)
        return tensor[0] if self.n_envs == 0 and self._options.batch_links_info else tensor

    @property
    def is_links_info_batched(self) -> bool:
        """Whether the inertial properties of a link are stored per environment rather than shared by the batch."""
        return self._options.batch_links_info

    def get_links_mass(self, links_idx=None, envs_idx=None, *, copy: bool | None = True):
        """The mass of each link, as the solver currently uses it."""
        if not self._options.batch_links_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched links info.")
        tensor = qd_to_torch(self.dyn_info.links.inertial_mass, envs_idx, links_idx, transpose=True, copy=copy)
        return tensor[0] if self.n_envs == 0 and self._options.batch_links_info else tensor

    def get_links_inertia(self, links_idx=None, envs_idx=None, *, copy: bool | None = True):
        """The inertia matrix of each link, in its inertial frame, as the solver currently uses it."""
        if not self._options.batch_links_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched links info.")
        tensor = qd_to_torch(self.dyn_info.links.inertial_i, envs_idx, links_idx, transpose=True, copy=copy)
        return tensor[0] if self.n_envs == 0 and self._options.batch_links_info else tensor

    def get_links_invweight(self, links_idx=None, envs_idx=None, *, copy: bool | None = True):
        if not self._options.batch_links_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched links info.")
        tensor = qd_to_torch(self.dyn_info.links.invweight, envs_idx, links_idx, transpose=True, copy=copy)
        return tensor[0] if self.n_envs == 0 and self._options.batch_links_info else tensor

    def get_geoms_friction_ratio(self, geoms_idx=None, envs_idx=None, *, copy: bool | None = True):
        tensor = qd_to_torch(self.dyn_state.geoms.friction_ratio, envs_idx, geoms_idx, transpose=True, copy=copy)
        return tensor[0] if self.n_envs == 0 else tensor

    def get_geoms_pos(self, geoms_idx=None, envs_idx=None, *, relative=False, copy: bool | None = True):
        pos = self._read_data(self.dyn_state.geoms.pos, envs_idx, geoms_idx, copy=copy)
        if relative and self._geoms_offset_pos is not None:
            quat = self._read_data(self.dyn_state.geoms.quat, envs_idx, geoms_idx)
            offset_pos = self._geoms_offset_pos if geoms_idx is None else self._geoms_offset_pos[geoms_idx]
            offset_quat = self._geoms_offset_quat if geoms_idx is None else self._geoms_offset_quat[geoms_idx]
            authored_pos = pos - _offset_world_shift(offset_pos, offset_quat, quat)
            return authored_pos[0] if self.n_envs == 0 else authored_pos
        return pos[0] if self.n_envs == 0 else pos

    def get_geoms_quat(self, geoms_idx=None, envs_idx=None, *, relative=False, copy: bool | None = True):
        quat = self._read_data(self.dyn_state.geoms.quat, envs_idx, geoms_idx, copy=copy)
        if relative and self._geoms_offset_quat is not None:
            offset_quat = self._geoms_offset_quat if geoms_idx is None else self._geoms_offset_quat[geoms_idx]
            authored_quat = gu.transform_quat_by_quat(gu.inv_quat(offset_quat), quat)
            return authored_quat[0] if self.n_envs == 0 else authored_quat
        return quat[0] if self.n_envs == 0 else quat

    def get_dofs_control_force(self, dofs_idx=None, envs_idx=None, *, copy: bool | None = True):
        tensor = self._read_data(self.dyn_state.dofs.qf_applied, envs_idx, dofs_idx, copy=copy)
        return tensor if tensor is None or self.n_envs > 0 else tensor[0]

    def get_dofs_actuator_force(self, dofs_idx=None, envs_idx=None):
        """
        Generalized effort transmitted to each DOF at the actuator output (torque for revolute DOFs, force for
        prismatic DOFs), accounting for the gearbox losses between the motor and the joint.

        Computed over the last step as qf_applied - armature * acc + qf_frictionloss + qf_passive: the control force the
        step applied (see get_dofs_control_force) minus the armature-inertia load, plus the dissipative frictionloss and
        passive damping efforts. Contact, Coriolis and gravity loads are captured implicitly through the acceleration of
        the dofs.
        """
        dofs_state = self.dyn_state.dofs
        arrays = (dofs_state.qf_applied, dofs_state.qf_passive, dofs_state.acc, self.constraint_solver.efc_force)
        data = self._read_data(arrays, envs_idx, None)
        if data is None:
            return None
        qf_applied, qf_passive, dofs_acc, efc_force = data
        info_envs_idx = envs_idx if self._options.batch_dofs_info else None
        armature, frictionloss = [
            qd_to_torch(field, info_envs_idx, transpose=True)
            for field in (self.dyn_info.dofs.armature, self.dyn_info.dofs.frictionloss)
        ]

        # Frictionloss constraint forces mapped back to DOF space. Frictionloss constraints occupy the contiguous rows
        # [n_rows_equality, n_rows_equality + n_rows_frictionloss), the DOF rows first (the rows of screw constraints
        # follow them). A DOF row has an identity Jacobian, so `efc_force` at that row is exactly the DOF-space
        # frictionloss effort. The assembly loop appends the DOF rows in ascending DOF order (it iterates links ->
        # joints -> DOFs serially within each env, matching the global DOF numbering), so the k-th frictionloss row is
        # the k-th DOF with nonzero frictionloss. Its row index is therefore `n_rows_equality + dofs_row_offset`, with
        # `dofs_row_offset` the running count of frictionloss-enabled DOFs (-1 for DOFs without frictionloss, which
        # contribute zero).
        n_rows_equality = qd_to_torch(self.constraint_solver.n_rows_equality, envs_idx)
        has_frictionloss = frictionloss > gs.EPS
        dofs_row_offset = torch.cumsum(has_frictionloss, dim=-1) - 1
        dofs_row_idx = (n_rows_equality[:, None] + dofs_row_offset).clamp_(min=0)
        rows_env_idx = torch.arange(len(efc_force), device=gs.device)[:, None]
        qf_frictionloss = read_indexed_tensor(efc_force, (rows_env_idx, dofs_row_idx)) * has_frictionloss

        actuator_force = qf_applied - armature * dofs_acc + qf_frictionloss + qf_passive
        if dofs_idx is not None:
            actuator_force = read_indexed_tensor(actuator_force, indices_to_mask(None, dofs_idx))
        return actuator_force[0] if self.n_envs == 0 else actuator_force

    def get_dofs_force(self, dofs_idx=None, envs_idx=None, *, copy: bool | None = True):
        tensor = self._read_data(self.dyn_state.dofs.force, envs_idx, dofs_idx, copy=copy)
        return tensor if tensor is None or self.n_envs > 0 else tensor[0]

    def get_dofs_acc(self, dofs_idx=None, envs_idx=None, *, copy: bool | None = True):
        tensor = self._read_data(self.dyn_state.dofs.acc, envs_idx, dofs_idx, copy=copy)
        return tensor if tensor is None or self.n_envs > 0 else tensor[0]

    def get_dofs_kp(self, dofs_idx=None, envs_idx=None, *, copy: bool | None = True):
        if not self._options.batch_dofs_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched dofs info.")
        act_gain = qd_to_torch(self.dyn_info.dofs.act_gain, envs_idx, dofs_idx, transpose=True, copy=copy)
        act_bias = qd_to_torch(self.dyn_info.dofs.act_bias, envs_idx, dofs_idx, transpose=True)
        if self.n_envs == 0 and self._options.batch_dofs_info:
            act_gain, act_bias = act_gain[0], act_bias[0]
        if not (torch.abs(act_gain + act_bias[..., 1]) < gs.EPS * torch.clamp(torch.abs(act_gain), min=1.0)).all():
            gs.raise_exception(
                "Some DOFs use a non-PD-reducible actuator (act_gain != -act_bias[1]). "
                "Use get_dofs_act_gain() and get_dofs_act_bias() instead."
            )
        if not (torch.abs(act_bias[..., 0]) < gs.EPS).all():
            gs.raise_exception(
                "Some DOFs use a non-PD-reducible actuator (act_bias[0] != 0). "
                "Use get_dofs_act_gain() and get_dofs_act_bias() instead."
            )
        return act_gain

    def get_dofs_kv(self, dofs_idx=None, envs_idx=None):
        if not self._options.batch_dofs_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched dofs info.")
        act_gain = qd_to_torch(self.dyn_info.dofs.act_gain, envs_idx, dofs_idx, transpose=True)
        act_bias = qd_to_torch(self.dyn_info.dofs.act_bias, envs_idx, dofs_idx, transpose=True)
        if self.n_envs == 0 and self._options.batch_dofs_info:
            act_gain, act_bias = act_gain[0], act_bias[0]
        if not (torch.abs(act_gain + act_bias[..., 1]) < gs.EPS * torch.clamp(torch.abs(act_gain), min=1.0)).all():
            gs.raise_exception(
                "Some DOFs use a non-PD-reducible actuator (act_gain != -act_bias[1]). "
                "Use get_dofs_act_gain() and get_dofs_act_bias() instead."
            )
        if not (torch.abs(act_bias[..., 0]) < gs.EPS).all():
            gs.raise_exception(
                "Some DOFs use a non-PD-reducible actuator (act_bias[0] != 0). "
                "Use get_dofs_act_gain() and get_dofs_act_bias() instead."
            )
        return -act_bias[..., 2]

    def get_dofs_act_gain(self, dofs_idx=None, envs_idx=None, *, copy: bool | None = True):
        if not self._options.batch_dofs_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched dofs info.")
        tensor = qd_to_torch(self.dyn_info.dofs.act_gain, envs_idx, dofs_idx, transpose=True, copy=copy)
        return tensor[0] if self.n_envs == 0 and self._options.batch_dofs_info else tensor

    def get_dofs_act_bias(self, dofs_idx=None, envs_idx=None, *, copy: bool | None = True):
        if not self._options.batch_dofs_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched dofs info.")
        tensor = qd_to_torch(self.dyn_info.dofs.act_bias, envs_idx, dofs_idx, transpose=True, copy=copy)
        if self.n_envs == 0 and self._options.batch_dofs_info:
            tensor = tensor[0]
        return tensor[..., 0], tensor[..., 1], tensor[..., 2]

    def get_dofs_force_range(self, dofs_idx=None, envs_idx=None, *, copy: bool | None = True):
        if not self._options.batch_dofs_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched dofs info.")
        tensor = qd_to_torch(self.dyn_info.dofs.force_range, envs_idx, dofs_idx, transpose=True, copy=copy)
        if self.n_envs == 0 and self._options.batch_dofs_info:
            tensor = tensor[0]
        return tensor[..., 0], tensor[..., 1]

    def get_dofs_stiffness(self, dofs_idx=None, envs_idx=None, *, copy: bool | None = True):
        if not self._options.batch_dofs_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched dofs info.")
        tensor = qd_to_torch(self.dyn_info.dofs.stiffness, envs_idx, dofs_idx, transpose=True, copy=copy)
        return tensor[0] if self.n_envs == 0 and self._options.batch_dofs_info else tensor

    def get_dofs_invweight(self, dofs_idx=None, envs_idx=None, *, copy: bool | None = True):
        if not self._options.batch_dofs_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched dofs info.")
        tensor = qd_to_torch(self.dyn_info.dofs.invweight, envs_idx, dofs_idx, transpose=True, copy=copy)
        return tensor[0] if self.n_envs == 0 and self._options.batch_dofs_info else tensor

    def get_dofs_armature(self, dofs_idx=None, envs_idx=None, *, copy: bool | None = True):
        if not self._options.batch_dofs_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched dofs info.")
        tensor = qd_to_torch(self.dyn_info.dofs.armature, envs_idx, dofs_idx, transpose=True, copy=copy)
        return tensor[0] if self.n_envs == 0 and self._options.batch_dofs_info else tensor

    def get_dofs_damping(self, dofs_idx=None, envs_idx=None, *, copy: bool | None = True):
        if not self._options.batch_dofs_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched dofs info.")
        tensor = qd_to_torch(self.dyn_info.dofs.damping, envs_idx, dofs_idx, transpose=True, copy=copy)
        return tensor[0] if self.n_envs == 0 and self._options.batch_dofs_info else tensor

    def get_dofs_frictionloss(self, dofs_idx=None, envs_idx=None, *, copy: bool | None = True):
        if not self._options.batch_dofs_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched dofs info.")
        tensor = qd_to_torch(self.dyn_info.dofs.frictionloss, envs_idx, dofs_idx, transpose=True, copy=copy)
        return tensor[0] if self.n_envs == 0 and self._options.batch_dofs_info else tensor

    # The mass matrix and its factor are the working buffers of the step, which the getter reads as the refresh computes
    # them at the current configuration.
    @scoped_kind(
        DataKind.DERIVED,
        *map(attrgetter, ("rigid_info.mass_mat", "rigid_info.mass_mat_L", "rigid_info.mass_mat_D_inv")),
    )
    def get_mass_mat(self, dofs_idx=None, envs_idx=None, decompose=False, *, copy: bool | None = True):
        """Return the joint-space mass matrix at the current configuration, armature included.

        It follows the setters, assembled anew as it is read after one, and holds no implicit damping term, which the
        'approximate_implicitfast' integrator adds to the matrix a step solves with.

        Parameters
        ----------
        dofs_idx : None | array_like, optional
            The dofs, all of them if None. Defaults to None.
        envs_idx : None | array_like, optional
            The environments, all of them if None. Defaults to None.
        decompose : bool, optional
            Whether to return the lower-triangular factor and the inverse of the diagonal of its LDL^T decomposition
            instead. Defaults to False.
        copy : bool | None, optional
            Whether to return a copy, a view where zero-copy allows it for None (see 'qd_to_torch'). Defaults to True.
        """
        tensor = qd_to_torch(self.mass_mat_L if decompose else self.mass_mat, envs_idx, transpose=True, copy=copy)
        if dofs_idx is not None:
            tensor = tensor[indices_to_mask(None, dofs_idx, dofs_idx, boolean_mask=False)]
        if self.n_envs == 0:
            tensor = tensor[0]

        if decompose:
            mass_mat_D_inv = qd_to_torch(self.rigid_info.mass_mat_D_inv, envs_idx, dofs_idx, transpose=True, copy=copy)
            if self.n_envs == 0:
                mass_mat_D_inv = mass_mat_D_inv[0]
            return tensor, mass_mat_D_inv

        return tensor

    def get_links_spatial_inertia_inv(self, links_idx=None, envs_idx=None, *, pos=None) -> torch.Tensor:
        """Return the operational-space inverse inertia matrix at a world point on each selected link.

        Evaluates ``J M^-1 J^T`` in the current configuration from the spatial Jacobian ``J`` of each point and the
        joint-space mass matrix ``M`` of each link's kinematic tree (armature included). The top-left 3x3 block maps a
        linear impulse at the point to its linear velocity change, the bottom-right 3x3 block maps an angular impulse to
        the link's angular velocity change, and the off-diagonal blocks capture their coupling.

        Parameters
        ----------
        links_idx : None | int | array_like, optional
            The indices of the links. If None, all links will be considered. Defaults to None.
        envs_idx : None | int | array_like, optional
            The environments, all of them if None. Defaults to None.
        pos : None | array_like, optional
            World-frame points at which to evaluate the spatial Jacobian, broadcastable to
            ``(n_envs_selected, n_links_selected, 3)``. Evaluated at the origin of each selected link when None.
            Defaults to None.

        Returns
        -------
        spatial_inertia_inv : torch.Tensor
            Symmetric positive semi-definite 6x6 inverse inertia matrices, of shape ``(n_links_selected, 6, 6)`` when
            ``n_envs == 0`` or ``(n_envs_selected, n_links_selected, 6, 6)`` otherwise.
        """
        root_COM = self._read_data(self.dyn_state.links.root_COM, envs_idx, links_idx)
        n_envs_selected, n_links_selected = root_COM.shape[:2]
        spatial_inertia_inv = torch.zeros(
            (n_envs_selected, n_links_selected, 6, 6), dtype=gs.tc_float, device=gs.device
        )
        if n_links_selected == 0 or n_envs_selected == 0:
            return spatial_inertia_inv[0] if self.n_envs == 0 else spatial_inertia_inv

        links_idx_full = np.arange(self.n_links)
        if links_idx is None:
            links_idx_selected = links_idx_full
        else:
            if isinstance(links_idx, torch.Tensor):
                links_idx_host = tensor_to_array(links_idx)
            elif isinstance(links_idx, tuple):
                links_idx_host = list(links_idx)
            else:
                links_idx_host = links_idx
            links_idx_selected = np.atleast_1d(links_idx_full[links_idx_host])

        # Group selected links by their kinematic-tree mass block so each tree's mass matrix is solved once. Inverting
        # the full tree block (rather than only ancestor DOFs) keeps free descendant or sibling branches contributing
        # their true apparent inertia rather than behaving as locked.
        links_by_mass_block: dict[tuple[int, int], list[tuple[int, list[int]]]] = {}
        for i_l_, i_l in enumerate(links_idx_selected.tolist()):
            ancestor_dofs_idx = []
            j_l = i_l
            while j_l != -1:
                link = self.links[j_l]
                ancestor_dofs_idx.extend(range(link.dof_start, link.dof_end))
                j_l = link.parent_idx
            if not ancestor_dofs_idx:
                continue
            mass_block = (
                int(self._dofs_mass_block_start[min(ancestor_dofs_idx)]),
                int(self._dofs_mass_block_end[max(ancestor_dofs_idx)]),
            )
            links_by_mass_block.setdefault(mass_block, []).append((i_l_, ancestor_dofs_idx))

        if not links_by_mass_block:
            return spatial_inertia_inv[0] if self.n_envs == 0 else spatial_inertia_inv

        if pos is None:
            pos_t = self._read_data(self.dyn_state.links.pos, envs_idx, links_idx)
        else:
            pos_t = torch.as_tensor(pos, dtype=gs.tc_float, device=gs.device)
            if pos_t.ndim == 1:
                pos_t = pos_t[None, None, :]
            elif pos_t.ndim == 2:
                if self.n_envs > 0 and n_links_selected == 1 and pos_t.shape[0] == n_envs_selected:
                    pos_t = pos_t[:, None, :]
                else:
                    pos_t = pos_t[None, :, :]
        offset = pos_t - root_COM

        # Hoist mass matrix and motion-subspace reads across the span of queried blocks so non-zerocopy backends copy
        # each buffer once rather than once per kinematic tree.
        i_d_span_start = min(i_d_start for i_d_start, _ in links_by_mass_block)
        i_d_span_end = max(i_d_end for _, i_d_end in links_by_mass_block)
        dofs_span_slice = slice(i_d_span_start, i_d_span_end)
        mass_mat_span = self.get_mass_mat(dofs_span_slice, envs_idx, copy=None)
        if self.n_envs == 0:
            mass_mat_span = mass_mat_span[None]
        cdof_ang_span, cdof_vel_span = self._read_data(
            (self.dyn_state.dofs.cdof_ang, self.dyn_state.dofs.cdof_vel), envs_idx, dofs_span_slice
        )

        for (i_d_start, i_d_end), group_links in links_by_mass_block.items():
            n_dofs_block = i_d_end - i_d_start
            n_links_group = len(group_links)
            dofs_local_slice = slice(i_d_start - i_d_span_start, i_d_end - i_d_span_start)
            mass_mat = mass_mat_span[:, dofs_local_slice, dofs_local_slice]
            cdof_ang = cdof_ang_span[:, dofs_local_slice, :]
            cdof_vel = cdof_vel_span[:, dofs_local_slice, :]

            group_links_idx_ = [i_l_ for i_l_, _ in group_links]
            group_offset = offset[:, group_links_idx_, :]
            cdof_ang_expanded = cdof_ang[:, None, :, :].expand(-1, n_links_group, -1, -1)
            jac_lin = cdof_vel[:, None, :, :] + torch.linalg.cross(
                cdof_ang_expanded, group_offset[:, :, None, :].expand(-1, -1, n_dofs_block, -1), dim=-1
            )
            jac_T = torch.cat((jac_lin, cdof_ang_expanded), dim=-1)

            if any(len(ancestor_dofs_idx) < n_dofs_block for _, ancestor_dofs_idx in group_links):
                ancestor_dofs_mask = torch.zeros((n_links_group, n_dofs_block), dtype=torch.bool, device=gs.device)
                for i_l_group, (_, ancestor_dofs_idx) in enumerate(group_links):
                    ancestor_dofs_mask[i_l_group, [i_d - i_d_start for i_d in ancestor_dofs_idx]] = True
                jac_T = jac_T * ancestor_dofs_mask[None, :, :, None]

            jac_T_flat = jac_T.transpose(1, 2).reshape(n_envs_selected, n_dofs_block, 6 * n_links_group)
            mass_mat_inv_jac_T_flat = torch.linalg.solve(mass_mat, jac_T_flat)
            mass_mat_inv_jac_T = mass_mat_inv_jac_T_flat.reshape(n_envs_selected, n_dofs_block, n_links_group, 6)
            mass_mat_inv_jac_T = mass_mat_inv_jac_T.transpose(1, 2)
            spatial_inertia_inv_group = jac_T.mT @ mass_mat_inv_jac_T
            spatial_inertia_inv[:, group_links_idx_] = 0.5 * (spatial_inertia_inv_group + spatial_inertia_inv_group.mT)

        return spatial_inertia_inv[0] if self.n_envs == 0 else spatial_inertia_inv

    def get_kinetic_energy(self, links_idx=None, dofs_idx=None, envs_idx=None):
        """Get the kinetic energy of the specified links and DOFs in Joules [J] (translational + rotational).

        Summed over the links, each contributing ``0.5 * V^T * I * V`` for its spatial velocity ``V`` and spatial
        inertia ``I`` about the center of mass (COM) of its kinematic tree, plus the motor armature contribution
        ``0.5 * sum_d(armature_d * dq_d^2)`` of the DOFs. This equals the joint-space form ``0.5 * dq^T * M(q) * dq``
        while reading the link velocities and inertias that forward kinematics already maintains, so it needs no mass
        matrix and stays consistent with the current configuration whatever the integrator.

        A link and the DOFs driving it contribute independently, so selecting one without the other is meaningful only
        to isolate that one term.

        Parameters
        ----------
        links_idx : None | array_like, optional
            The indices of the links. If None, all links will be considered. Defaults to None.
        dofs_idx : None | array_like, optional
            The indices of the degrees of freedom. If None, all of them will be considered. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        kinetic_energy : torch.Tensor, shape () or (n_envs,)
        """
        # Spatial velocity and inertia are both referenced to the tree COM, so the quadratic form expands as
        # 0.5 * m * |v|^2 + v . (w x (m * c)) + 0.5 * w . (I * w), with `cinr_pos` holding the first moment m * c.
        cd_ang = self._read_data(self.dyn_state.links.cd_ang, envs_idx, links_idx)
        cd_vel = self._read_data(self.dyn_state.links.cd_vel, envs_idx, links_idx)
        cinr_inertial = self._read_data(self.dyn_state.links.cinr_inertial, envs_idx, links_idx)
        cinr_pos = self._read_data(self.dyn_state.links.cinr_pos, envs_idx, links_idx)
        cinr_mass = self._read_data(self.dyn_state.links.cinr_mass, envs_idx, links_idx)
        translational_term = cinr_mass * torch.sum(cd_vel**2, dim=-1)
        coupling_term = torch.sum(cd_vel * torch.cross(cd_ang, cinr_pos, dim=-1), dim=-1)
        rotational_term = torch.sum(cd_ang * torch.matmul(cinr_inertial, cd_ang.unsqueeze(-1)).squeeze(-1), dim=-1)
        kinetic_energy = torch.sum(0.5 * (translational_term + rotational_term) + coupling_term, dim=-1)

        dofs_vel = self._read_data(self.dyn_state.dofs.vel, envs_idx, dofs_idx)
        armature = self.get_dofs_armature(dofs_idx, envs_idx if self._options.batch_dofs_info else None)
        kinetic_energy += 0.5 * torch.sum(armature * dofs_vel**2, dim=-1)

        return kinetic_energy[0] if self.n_envs == 0 else kinetic_energy

    def get_potential_energy(self, links_idx=None, dofs_idx=None, envs_idx=None):
        """Get the potential energy of the specified links and DOFs in Joules [J] (gravitational + joint springs).

        Gravity contributes ``-sum_i(m_i * g^T * p_i)`` over the links free to move, where ``p_i`` is the center of
        mass (COM) position of link *i*. A link fixed to the world is left out, as it is of the mass of an entity: its
        potential is a constant of the scene. Joint springs contribute ``0.5 * sum_d(stiffness_d * (q_d - q0_d)^2)``,
        the elastic energy stored by holding each DOF away from its neutral position. The deflection of the three DOFs
        of a ball joint is the rotation vector from its neutral orientation. Both are state functions, so their sum with
        the kinetic energy is conserved by a passive, frictionless, contact-free model. The one exception is a ball
        joint with different stiffnesses on its DOFs under MuJoCo compatibility, whose spring derives from no energy.

        Contacts contribute nothing: they are resolved by the constraint solver, which stabilizes a penetration
        rather than storing it as an elastic potential.

        Parameters
        ----------
        links_idx : None | array_like, optional
            The indices of the links. If None, all links will be considered. Defaults to None.
        dofs_idx : None | array_like, optional
            The indices of the degrees of freedom. If None, all of them will be considered. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        potential_energy : torch.Tensor, shape () or (n_envs,)
        """
        gravity = self.get_gravity(envs_idx=envs_idx)  # (3,) or (n_envs, 3)
        links_pos = self.get_links_pos(links_idx, envs_idx, ref=link_ref_frame.link_COM)  # (..., n_links, 3)
        links_envs_idx = envs_idx if self._options.batch_links_info else None
        links_mass = qd_to_torch(self.dyn_info.links.inertial_mass, links_envs_idx, links_idx, transpose=True)
        links_is_fixed = qd_to_torch(self.dyn_info.links.is_fixed, links_envs_idx, links_idx, transpose=True)
        links_mass = links_mass.masked_fill(links_is_fixed.to(torch.bool), 0.0)
        if self.n_envs == 0 and self._options.batch_links_info:
            links_mass = links_mass[0]

        # PE_i = m_i * g^T * p_i => PE = sum_i(m_i * (g . p_i))
        # g is (..., 3), links_pos is (..., n_links, 3) -> broadcast g to (..., 1, 3)
        g_dot_p = torch.sum(gravity.unsqueeze(-2) * links_pos, dim=-1)  # (..., n_links)
        potential_energy = -torch.sum(links_mass * g_dot_p, dim=-1)

        # `dofs.pos` holds the deflection `qpos - qpos0` that the spring force is proportional to, so the elastic
        # energy integrates directly against it whatever the neutral configuration. A ball joint holds the Euler angles
        # of its orientation there instead, while its spring stores the energy of the rotation vector of that
        # orientation relative to its neutral one (see func_torque_and_passive_force). The orientation is recovered
        # from those angles rather than read from 'qpos', so that every term describes the state the other derived
        # quantities describe, which precedes the integration of the last step under MuJoCo compatibility.
        dofs_deflection = self._read_data(self.dyn_state.dofs.pos, envs_idx, None, copy=True)
        # A free joint has no spring, whatever the stiffness of its dofs
        free_dofs_idx = [i_d for joint in self.joints if joint.type == gs.JOINT_TYPE.FREE for i_d in joint.dofs_idx]
        dofs_deflection[..., free_dofs_idx] = 0.0
        spherical_joints = [joint for joint in self.joints if joint.type == gs.JOINT_TYPE.SPHERICAL]
        if spherical_joints:
            joints_qs_idx = [joint.q_start + i for joint in spherical_joints for i in range(4)]
            joints_dofs_idx = [joint.dof_start + i for joint in spherical_joints for i in range(3)]
            quat = gu.xyz_to_quat(dofs_deflection[..., joints_dofs_idx].unflatten(-1, (-1, 3)))
            quat0 = qd_to_torch(self.rigid_info.qpos0, envs_idx, joints_qs_idx, transpose=True)
            quat_rel = gu.transform_quat_by_quat(quat, gu.inv_quat(quat0.unflatten(-1, (-1, 4))))
            dofs_deflection[..., joints_dofs_idx] = gu.quat_to_rotvec(quat_rel).flatten(-2)
        dofs_deflection = dofs_deflection[(..., *indices_to_mask(dofs_idx))]
        stiffness = self.get_dofs_stiffness(dofs_idx, envs_idx if self._options.batch_dofs_info else None)
        spring_energy = 0.5 * torch.sum(stiffness * dofs_deflection**2, dim=-1)
        if self.n_envs == 0:
            spring_energy = spring_energy[0]

        return potential_energy + spring_energy

    def get_total_energy(self, envs_idx=None):
        """Get the total mechanical energy of all entities in Joules [J] (kinetic + potential).

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        total_energy : torch.Tensor, shape () or (n_envs,)
        """
        return self.get_kinetic_energy(envs_idx=envs_idx) + self.get_potential_energy(envs_idx=envs_idx)

    def get_geoms_friction(self, geoms_idx=None, *, copy: bool | None = True):
        return qd_to_torch(self.dyn_info.geoms.friction, geoms_idx, copy=copy)

    def get_geoms_friction_torsional(self, geoms_idx=None, *, copy: bool | None = True):
        return qd_to_torch(self.dyn_info.geoms.friction_torsional, geoms_idx, copy=copy)

    def get_geoms_friction_rolling(self, geoms_idx=None, *, copy: bool | None = True):
        return qd_to_torch(self.dyn_info.geoms.friction_rolling, geoms_idx, copy=copy)

    def get_AABB(self, entities_idx=None, envs_idx=None):
        aabb_min = qd_to_torch(self.dyn_state.geoms.aabb_min, envs_idx, transpose=True)
        aabb_max = qd_to_torch(self.dyn_state.geoms.aabb_max, envs_idx, transpose=True)

        geoms_aabb = torch.stack([aabb_min, aabb_max], dim=-2)

        if entities_idx is not None:
            entity_geom_starts = []
            entity_geom_ends = []
            for entity_idx in entities_idx:
                entity = self._entities[entity_idx]
                entity_geom_starts.append(entity._geom_start)
                entity_geom_ends.append(entity._geom_start + entity.n_geoms)

            entity_aabbs = []
            for start, end in zip(entity_geom_starts, entity_geom_ends):
                if start < end:
                    entity_geoms_aabb = geoms_aabb[..., start:end, :, :]
                    entity_min = entity_geoms_aabb[..., :, 0, :].min(dim=-2)[0]
                    entity_max = entity_geoms_aabb[..., :, 1, :].max(dim=-2)[0]
                    entity_aabb = torch.stack([entity_min, entity_max], dim=-2)
                else:
                    entity_aabb = torch.zeros_like(geoms_aabb[..., 0:1, :, :])
                entity_aabbs.append(entity_aabb)

            entities_aabb = torch.stack(entity_aabbs, dim=-2)
            return entities_aabb[0] if self.n_envs == 0 else entities_aabb

        return geoms_aabb[0] if self.n_envs == 0 else geoms_aabb

    @mutates
    def _set_geoms_friction(self, values, geoms_idx, name):
        values_t = torch.as_tensor(values)
        if name == "friction":
            if not ((values_t >= 0.0) & (values_t <= 5.0)).all():
                gs.raise_exception("`friction` must be in the range [0.0, 5.0] for simulation stability.")
            field = self.dyn_info.geoms.friction
        elif name == "friction_torsional":
            if not ((values_t >= 0.0) & torch.isfinite(values_t)).all():
                gs.raise_exception("`friction_torsional` must be non-negative.")
            field = self.dyn_info.geoms.friction_torsional
        elif name == "friction_rolling":
            if not ((values_t >= 0.0) & torch.isfinite(values_t)).all():
                gs.raise_exception("`friction_rolling` must be non-negative.")
            field = self.dyn_info.geoms.friction_rolling
        else:
            gs.raise_exception(f"Invalid `name` {name}.")

        if gs.use_zerocopy:
            field = qd_to_torch(field, copy=False)
            assign_indexed_tensor(field, indices_to_mask(geoms_idx), values)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        values, geoms_idx, _ = self._sanitize_io_variables(
            values, geoms_idx, self.n_geoms, "geoms_idx", envs_idx=None, is_batched=False, skip_allocation=True
        )
        kernel_set_info(geoms_idx, values, field)

    def set_geoms_friction(self, friction, geoms_idx=None):
        """Set the sliding friction coefficient of the given geoms.

        The contacts whose friction a pair of materials sets keep it (see 'Scene.set_material_pair').
        """
        self._set_geoms_friction(friction, geoms_idx, "friction")

    def set_geoms_friction_torsional(self, friction_torsional, geoms_idx=None):
        """Set the torsional friction coefficient of the given geoms.

        The contacts whose torsional friction a pair of materials sets keep it (see 'Scene.set_material_pair').
        """
        self._set_geoms_friction(friction_torsional, geoms_idx, "friction_torsional")

    def set_geoms_friction_rolling(self, friction_rolling, geoms_idx=None):
        """Set the rolling friction coefficient of the given geoms.

        The contacts whose rolling friction a pair of materials sets keep it (see 'Scene.set_material_pair').
        """
        self._set_geoms_friction(friction_rolling, geoms_idx, "friction_rolling")

    @mutates
    def add_weld_constraint(self, link1_idx, link2_idx, envs_idx=None):
        """
        Weld two links together, holding their current relative pose.

        The two links stop colliding with each other while the constraint holds, until 'delete_weld_constraint' or a
        'scene.reset()' of the environment removes it. While runtime constraints are in use, a reset changes the model
        parameters, which a trajectory recording stores again at its next frame (see 'TrajectoryFile'). A checkpoint
        restores the constraints held when it was saved (see 'Scene.save_checkpoint').

        Parameters
        ----------
        link1_idx : int
            The global index of the first link.
        link2_idx : int
            The global index of the second link.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        # The only type-specific entry is the torque scale of the rotation rows.
        self.constraint_solver.add_dynamic_constraint(
            gs.EQUALITY_TYPE.WELD,
            link1_idx,
            link2_idx,
            anchor_link_idx=link1_idx,
            anchor_pos=np.zeros(3, dtype=gs.np_float),
            eq_data_tail=torch.ones(1, dtype=gs.tc_float, device=gs.device),
            envs_idx=envs_idx,
        )

    @mutates
    def delete_weld_constraint(self, link1_idx, link2_idx, envs_idx=None):
        """
        Remove the weld constraint that 'add_weld_constraint' put between two links, given in either order.

        An environment holding no such constraint is left as it is.

        Parameters
        ----------
        link1_idx : int
            The global index of the first link.
        link2_idx : int
            The global index of the second link.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        self.constraint_solver.delete_dynamic_constraint(gs.EQUALITY_TYPE.WELD, link1_idx, link2_idx, envs_idx)

    @mutates
    def add_screw_constraint(
        self,
        link1_idx: int,
        link2_idx: int,
        axis: Vec3FType,
        pitch: float,
        pos: Vec3FType | None = None,
        limit: Vec2FType | None = None,
        frictionloss: float = 0.0,
        envs_idx=None,
    ):
        """
        Constrain a link to screw along an axis attached to another link, starting from their current relative pose.

        The two links stop colliding with each other while the constraint holds, until 'delete_screw_constraint' or a
        'scene.reset()' of the environment removes it. While runtime constraints are in use, a reset changes the model
        parameters, which a trajectory recording stores again at its next frame (see 'TrajectoryFile'). A checkpoint
        restores the constraints held when it was saved (see 'Scene.save_checkpoint').

        Parameters
        ----------
        link1_idx : int
            The global index of the link carrying the screw axis, such as a bolt.
        link2_idx : int
            The global index of the link screwing along the axis, such as a nut.
        axis : array_like
            The direction of the screw axis, in the frame of link1.
        pitch : float
            The travel of link2 along the axis per full turn about it [m], positive for a right-handed screw, as
            thread pitches are given (3 mm for an M24 x 3 thread). Zero gives a revolute motion, and infinity a
            prismatic one.
        pos : None | array_like, optional
            A point of the screw axis, in the frame of link1. If None, the axis passes through the origin of link2.
            Defaults to None.
        limit : None | array_like, optional
            The lower and upper travel of link2 along the axis [m], counted from the current pose, such as the seat of
            a nut. If None, the travel is unbounded. Defaults to None.
        frictionloss : float, optional
            The dry friction torque about the axis [N*m], or the dry friction force along it [N] for an infinite pitch.
            Defaults to 0.0.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        if self._requires_grad:
            gs.raise_exception("Screw constraints are not supported yet when requires_grad is True.")
        if (limit is not None or frictionloss > 0.0) and self._handover_stage == RIGID_STAGE.CONSTRAINT_ASSEMBLY:
            gs.raise_exception("The coupler does not support the limit and dry friction of screw constraints yet.")
        axis = np.asarray(axis, dtype=gs.np_float)
        axis_norm = np.linalg.norm(axis)
        anchor_pos = np.zeros(3, dtype=gs.np_float) if pos is None else np.asarray(pos, dtype=gs.np_float)
        limit = np.array((-np.inf, np.inf) if limit is None else limit, dtype=gs.np_float)
        if (
            axis.shape != (3,)
            or not gs.EPS <= axis_norm < np.inf
            or np.isnan(pitch)
            or anchor_pos.shape != (3,)
            or not np.isfinite(anchor_pos).all()
            or limit.shape != (2,)
            or not limit[0] <= 0.0 <= limit[1]
            or not 0.0 <= frictionloss < np.inf
        ):
            gs.raise_exception(
                "Invalid screw parameters: 'axis' must be a finite non-zero 3D vector, 'pitch' a number, 'pos' a "
                "finite 3D point, 'limit' a (lower, upper) pair enclosing the current pose and 'frictionloss' finite "
                f"and non-negative. Got axis={axis}, pitch={pitch}, pos={pos}, limit={limit} and "
                f"frictionloss={frictionloss}."
            )

        # The pitch enters the constraint per radian, as the direction (cos, sin) of (1, pitch / 2pi), which stays
        # finite for a zero pitch and an infinite one (see func_screw_frame).
        if np.isinf(pitch):
            pitch_cos, pitch_sin = 0.0, 1.0
        else:
            pitch_norm = np.hypot(1.0, pitch / (2.0 * np.pi))
            pitch_cos, pitch_sin = 1.0 / pitch_norm, pitch / (2.0 * np.pi) / pitch_norm

        # The axis and its point are given in the authored link frames, which the morph offset and the inertial
        # alignment move away from the internal ones the constraint is solved in (see '_offset_world_shift'). The
        # offsets follow the sorted unique envs that 'add_dynamic_constraint' fills.
        envs_idx_unique = torch.unique(self._sim.sanitize_envs_idx(envs_idx))
        anchor_link_idx = link2_idx if pos is None else link1_idx
        anchor_offset_pos = _select_links_offset(self._links_offset_pos, anchor_link_idx, envs_idx_unique)[..., 0, :]
        anchor_offset_quat = _select_links_offset(self._links_offset_quat, anchor_link_idx, envs_idx_unique)[..., 0, :]
        link1_offset_quat = _select_links_offset(self._links_offset_quat, link1_idx, envs_idx_unique)[..., 0, :]
        internal_anchor_pos = gu.inv_transform_by_trans_quat(
            torch.as_tensor(anchor_pos, dtype=gs.tc_float, device=gs.device), anchor_offset_pos, anchor_offset_quat
        )
        internal_axis = gu.inv_transform_by_quat(
            torch.as_tensor(axis / axis_norm, dtype=gs.tc_float, device=gs.device), link1_offset_quat
        )
        pitch_params = torch.tensor((pitch_cos, pitch_sin, *limit, frictionloss), dtype=gs.tc_float, device=gs.device)
        self.constraint_solver.add_dynamic_constraint(
            gs.EQUALITY_TYPE.SCREW,
            link1_idx,
            link2_idx,
            anchor_link_idx,
            internal_anchor_pos,
            eq_data_tail=torch.cat((internal_axis, pitch_params.expand(*internal_axis.shape[:-1], 5)), dim=-1),
            envs_idx=envs_idx,
        )

    @mutates
    def delete_screw_constraint(self, link1_idx: int, link2_idx: int, envs_idx=None):
        """
        Remove the screw constraint that 'add_screw_constraint' put between two links, given in either order.

        An environment holding no such constraint is left as it is.

        Parameters
        ----------
        link1_idx : int
            The global index of the first link.
        link2_idx : int
            The global index of the second link.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        self.constraint_solver.delete_dynamic_constraint(gs.EQUALITY_TYPE.SCREW, link1_idx, link2_idx, envs_idx)

    def get_weld_constraints(self, as_tensor: bool = True, to_torch: bool = True):
        return self.constraint_solver.get_weld_constraints(as_tensor, to_torch)

    def get_equality_constraints(self, as_tensor: bool = True, to_torch: bool = True):
        return self.constraint_solver.get_equality_constraints(as_tensor, to_torch)

    def clear_external_force(self):
        if gs.use_zerocopy:
            for cfrc_input in (self.dyn_state.links.cfrc_input_ang, self.dyn_state.links.cfrc_input_vel):
                cfrc_input = qd_to_torch(cfrc_input, copy=False)
                cfrc_input.zero_()
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        kernel_clear_external_force(self.dyn_state, self.rigid_config)

    @mutates(differentiable=False)
    def set_drone_rpm(self, propellers_link_idx, kf, km, propellers_rpm, propellers_spin, invert):
        # The backward pass of a step stops at the speed of the propellers, an input without gradient
        kernel_set_drone_rpm(
            propellers_link_idx, kf, km, propellers_rpm, propellers_spin, self.dyn_state, self.rigid_config, invert
        )

    def update_verts_for_geoms(self, geoms_idx):
        _, geoms_idx, _ = self._sanitize_io_variables(
            None, geoms_idx, self.n_geoms, "geoms_idx", envs_idx=None, skip_allocation=True
        )
        kernel_update_verts_for_geoms(geoms_idx, self.dyn_state, self.dyn_info, self.rigid_config)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def n_geoms(self) -> int:
        return len(self._geoms)

    @property
    def n_verts(self) -> int:
        return self._n_verts

    @property
    def n_free_verts(self) -> int:
        return self._n_free_verts

    @property
    def n_fixed_verts(self) -> int:
        return self._n_fixed_verts

    @property
    def n_faces(self) -> int:
        return self._n_faces

    @property
    def n_edges(self) -> int:
        return self._n_edges

    @property
    def max_collision_pairs(self):
        return self._max_collision_pairs

    @property
    def n_equalities(self) -> int:
        return len(self._equalities)

    @property
    def geoms(self) -> gs.List[RigidGeom]:
        """The collision geoms of the solver, as a copy."""
        return gs.List(self._geoms)

    @property
    def equalities(self) -> gs.List[RigidEquality]:
        """The equality constraints of the solver, as a copy."""
        return gs.List(self._equalities)


@qd.func
def func_step_1(
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    substep_status: qd.template(),
    is_backward: qd.template(),
    is_tree_only: qd.template() = False,
):
    is_fixed_pose_stale = qd.static(not (substep_status & FORWARD_STATUS.FIXED_POSES_UPDATED))
    mode = qd.static(get_mass_mat_assembly(rigid_config, substep_status))
    assembly = qd.static(MASS_MAT_ASSEMBLY.DIAGONAL if is_tree_only and mode == MASS_MAT_ASSEMBLY.ASSEMBLE else mode)
    if qd.static(not (substep_status & FORWARD_STATUS.POS_UPDATED)):
        func_update_cartesian_space(dyn_state, dyn_info, rigid_info, rigid_config, is_fixed_pose_stale, is_backward)
    if qd.static(not (substep_status & FORWARD_STATUS.VEL_UPDATED)):
        func_forward_velocity(dyn_state, dyn_info, rigid_info, rigid_config, is_backward)

    func_forward_dynamics(dyn_state, island_state, dyn_info, rigid_info, rigid_config, assembly, is_backward)


@qd.kernel(fastcache=True)
def kernel_step_1(
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    substep_status: qd.template(),
):
    """Run the first half of a substep on its own (see func_step_1).

    The constraint involvement of the links is reset, which the constraint assembly or a coupler solving instead of it
    marks back (see func_mark_link_constrained).
    """
    func_step_1(dyn_state, island_state, dyn_info, rigid_info, rigid_config, substep_status, is_backward=False)
    func_clear_links_constrained(dyn_state.links, rigid_config)


@qd.func
def func_step_2(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template(), errno: qd.Tensor
):
    # Position, velocity and acceleration must belong to the same instant when computing link accelerations. Running
    # func_update_acc after func_integrate and before func_copy_next_to_state uses the final integrated dofs.acc
    # (including implicit damping and midpoint free-body updates) while link pose, velocity and tree COM still hold
    # their pre-integration values. The accelerations therefore lag one substep behind the pose and velocity the step
    # ends with, since the acceleration at the end of the step depends on forces and constraints not yet known. A
    # substep whose launches are recorded for its backward pass runs these steps as one launch each (see
    # 'RigidSolver.substep').
    func_integrate(dyn_state, dyn_info, rigid_info, rigid_config, is_backward=False)
    func_update_acc(dyn_state, dyn_info, rigid_info, rigid_config, update_cacc=True, is_backward=False)
    func_copy_next_to_state(dyn_state, rigid_info, rigid_config, errno)
    func_clear_external_wrench(dyn_state, dyn_info, rigid_info, rigid_config)
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        func_update_cartesian_space(
            dyn_state, dyn_info, rigid_info, rigid_config, force_update_all_geoms=False, is_backward=False
        )
        func_forward_velocity(dyn_state, dyn_info, rigid_info, rigid_config, is_backward=False)


@qd.kernel(fastcache=True)
def kernel_step_2(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template(), errno: qd.Tensor
):
    """Run the second half of a substep on its own (see func_step_2)."""
    func_step_2(dyn_state, dyn_info, rigid_info, rigid_config, errno)


@qd.kernel(graph=True, fastcache=True)
def kernel_substep_dynamics(
    dyn_state: DynState,
    island_state: IslandState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    substep_status: qd.template(),
    enable_constraint: qd.template(),
):
    """Run the forward dynamics of a substep, then assemble its equality constraints, captured as one graph.

    enable_constraint selects the assembly of the equality constraints.
    """
    # The smooth solve, the tree Newton direction and the damping correction use the articulated factor. Only the trace
    # of M enters the convergence criterion. A SAP substep calls kernel_step_1.
    is_tree_only = qd.static(rigid_config.use_link_contact_rows and not rigid_config.use_hibernation)
    func_step_1(
        dyn_state,
        island_state,
        dyn_info,
        rigid_info,
        rigid_config,
        substep_status,
        is_backward=False,
        is_tree_only=is_tree_only,
    )
    if qd.static(enable_constraint):
        func_add_equality_constraints(dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)


@qd.kernel(graph=True, fastcache=True)
def kernel_substep_inequality(
    dyn_state: DynState,
    island_state: IslandState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Build the islands of a substep, then assemble its inequality constraints, captured as one graph."""
    func_build_islands(dyn_state, island_state, collider_state, dyn_info, rigid_info, rigid_config)
    func_add_inequality_constraints(dyn_state, collider_state, constraint_state, dyn_info, rigid_info, rigid_config)


@qd.kernel(graph=True, fastcache=True)
def kernel_substep_post(
    dyn_state: DynState,
    island_state: IslandState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    enable_constraint: qd.template(),
    run_noslip: qd.template(),
    errno: qd.Tensor,
):
    """Run the part of a substep that follows the constraint solve, captured as one graph.

    It updates the accelerations and the contact forces from the solved constraint forces when enable_constraint is set
    (see func_resolve_post for run_noslip), puts the settled islands to sleep, then integrates.
    """
    if qd.static(enable_constraint):
        func_resolve_post(
            dyn_state, island_state, collider_state, constraint_state, rigid_info, rigid_config, run_noslip, errno
        )
        # The settled islands fall asleep here, once the solve has written the forces their contacts and dofs keep
        # reporting for as long as they sleep, and before the integration skips their dofs.
        if qd.static(rigid_config.use_hibernation):
            qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
            for i_b in range(island_state.n_islands.shape[0]):
                for i_island in range(island_state.n_islands[i_b]):
                    func_hibernate_island_if_settled(
                        i_island, i_b, dyn_state, island_state, dyn_info, rigid_info, rigid_config
                    )
    func_step_2(dyn_state, dyn_info, rigid_info, rigid_config, errno)


# The colors of the arrows of the force and of the normal of a contact
CONTACT_FORCE_COLOR = (0.0, 0.9, 0.8, 1.0)
CONTACT_NORMAL_COLOR = (0.9, 0.0, 0.8, 1.0)
# Contact normal shafts are narrower than force shafts so collinear arrows stay free of z-fighting, while the normal
# arrowhead (twice the shaft radius) still clears the force shaft when the force is longer
CONTACT_NORMAL_RADIUS_SCALE = 0.85
# Torques scale down relative to linear forces so their circular arrows stay close to their link or contact point
TORQUE_SCALE = 0.4
# The color and the radius of the arrows of the external forces, which stand out of those of the contacts
EXTERNAL_FORCE_COLOR = (1.0, 0.85, 0.0, 1.0)
EXTERNAL_FORCE_RADIUS = 0.006
# The tint of a sleeping link: a grey, weighted by the alpha. A sleeping link colored by its island blends that color
# toward the grey by the same weight.
HIBERNATION_TINT = (0.35, 0.35, 0.38, 0.7)
# The color of the edges of the collision geoms in the debug views (see ``RigidVisOptions.collision_wireframe``)
COLLISION_EDGES_COLOR = (0.05, 0.05, 0.05, 0.4)


class RigidScopedRenderContext(KinematicScopedRenderContext, ScopedRenderContext[RigidSolver]):
    """The visual meshes of a rigid solver (see KinematicScopedRenderContext), its markers, and its collision geoms.

    The collision geoms of the entities are their debug representation, their mesh or the surface of their signed
    distance field (SDF). The markers are the frames of the links, the equality constraints and the arrows of the force
    and of the normal of the contacts of the geoms showing them, as the options of the solver and of its geoms ask. The
    debug views color the links by island and fade the sleeping ones on request (see ``RigidVisOptions.islands``).
    """

    debug_vis_modes = ("collision", "sdf")

    def _get_geoms_batch(
        self, debug_vis_mode: str, geometries: tuple[MeshGeometry, ...], is_looks: bool, geom_start: int = 0
    ) -> StaticMeshBatch:
        # Every batch of the collision geoms views the poses of the geoms from the geom 'geom_start' on, and draws the
        # debug representation 'debug_vis_mode' of the entities asking for it, plus the entities as they look when
        # 'is_looks' holds.
        geoms_cols = slice(geom_start, geom_start + len(geometries))
        geoms = self.owner.dyn_state.geoms
        batch_geoms = self.owner.geoms[geoms_cols]
        entities = [geom.entity for geom in batch_geoms]
        batch = StaticMeshBatch(
            geometries,
            ArrayRef(geoms.pos, geoms_cols),
            ArrayRef(geoms.quat, geoms_cols),
            is_active=ArrayRef(self._geoms.is_active, geoms_cols) if self._has_geoms_variants else None,
            aabb_min=ArrayRef(geoms.aabb_min, geoms_cols),
            aabb_max=ArrayRef(geoms.aabb_max, geoms_cols),
            roles=ShapeRoles.of(
                [entity.idx for entity in entities],
                is_looks=is_looks,
                is_debug=[not is_looks and entity.spec.vis.debug_vis_mode == debug_vis_mode for entity in entities],
            ),
            _views=frozenset() if is_looks else frozenset((debug_vis_mode,)),
            invalidated_by={self.owner: (StateChange.GEOMETRY,)},
        )
        self._shapes_links_idx[batch] = torch.tensor(
            [geom.link.idx for geom in batch_geoms], dtype=gs.tc_int, device=gs.device
        )
        return batch

    def build(self) -> None:
        """Build the data of the visual geoms, of the collision geoms and of the markers, and the shapes of the visual
        geoms and of the collision geoms.

        The collision geoms make one batch per debug representation: their mesh, and the surface of their SDF, made at
        the first read asking for it (see 'update_shapes'). The debug read holds in each the geoms of the entities
        taking its representation (see 'Shape.reads').
        """
        solver = self.owner
        # Whether each collision geom shows its contacts, the last entry standing for no geom, for a solver some geoms
        # of which show them.
        self._geoms_is_contact_shown: torch.Tensor | None = None
        if any(geom.desc.visualize_contact for geom in solver.geoms):
            self._geoms_is_contact_shown = torch.tensor(
                [geom.desc.visualize_contact for geom in solver.geoms] + [False], dtype=torch.bool, device=gs.device
            )
        # The size of each link, which scales the arrows of its contacts, computed once they are first drawn
        self._links_init_aabb_size: torch.Tensor | None = None
        # The arrows of the external forces and torques, made once an external wrench is applied
        self._external_forces_marker: Arrows | None = None
        self._external_torques_marker: CircularArrows | None = None
        self._external_wrenches_tracker = solver.changelog.track(
            solver.dyn_state.links.cfrc_input_vel, solver.dyn_state.links.cfrc_input_ang
        )
        self._external_wrenches_tracker.pull()
        # The arrows of the normals, forces and (when torsional friction is enabled) torques of the contacts, made as
        # they are first drawn
        self._contacts_markers: tuple[Arrows, Arrows, CircularArrows | None] | None = None
        # The changes of the solver since the arrows were last drawn
        self._contacts_tracker = solver.changelog.track()
        # The collision geoms as drawn
        self._geoms_collision: list[MeshGeometry] = []
        # The representations whose read makes the surfaces of the SDF of the collision geoms, until one is read: the
        # SDF of every geom, the debug views of entities asking for their SDF, and the scene as it looks for entities a
        # deprecated 'vis_mode' shows as such.
        self._sdf_views: set[str] = set()
        if solver.n_geoms > 0:
            self._sdf_views.add("sdf")
            if any(geom.entity.spec.vis.debug_vis_mode == "sdf" for geom in solver.geoms):
                self._sdf_views.add(DEBUG)
            if any(entity.surface.vis_mode == "sdf" and entity.n_geoms > 0 for entity in solver.entities):
                self._sdf_views.add(NORMAL)
        self._has_geoms_variants = any(geom.active_envs_mask is not None for geom in solver.geoms)
        self._geoms = RigidRenderGeoms(
            sizes=dict(geoms=solver.n_geoms, envs=solver.n_envs_), unused={VARIANTS: not self._has_geoms_variants}
        )
        if self._has_geoms_variants:
            geoms_is_active = np.ones((solver.n_geoms, solver.n_envs_), dtype=gs.np_bool)
            for geom in solver.geoms:
                if geom.active_envs_mask is not None:
                    geoms_is_active[geom.idx] = tensor_to_array(geom.active_envs_mask)
            self._geoms.is_active.from_numpy(geoms_is_active)
        # The links bound by the equality constraints of the model, their anchors on them, and their markers
        self._constraints_links_idx: torch.Tensor | None = None
        self._constraints_anchors: torch.Tensor | None = None
        self._constraints_markers: tuple[Lines, Points] | tuple[()] = ()
        # The marker of each constraint added at runtime, by the links it binds, kept while the constraint is removed
        self._dynamic_constraints_marker: dict[tuple[int, int], Lines] = {}
        # Whether the debug views color the links by island and fade the sleeping ones, and the color of each link, which
        # an island takes from its smallest link (see 'update_shapes').
        self._is_islands_shown = solver.options.vis.islands
        self._is_hibernation_shown = solver.options.vis.hibernation
        # The links of one entity, whose indices are close, get distant hues (see 'LABELS_HUE_STEP')
        links_hue = (np.arange(solver.n_links) * LABELS_HUE_STEP) % 1.0
        self._links_island_color = torch.as_tensor(
            mu.hsv_to_rgb(links_hue, saturation=0.8, value=0.95), dtype=gs.tc_float, device=gs.device
        )
        super().build()
        if solver.n_geoms > 0:
            dyn_info = solver.dyn_info
            for geom in solver.geoms:
                entity = geom.entity
                # The collision mesh of a geom is drawn flat and single-sided, in the color of its surface
                surface_flat = geom.surface.model_copy(update=dict(smooth=False, double_sided=False))
                morph = entity.main_morph
                verts_cols = slice(geom.vert_start, geom.vert_end)
                self._geoms_collision.append(
                    MeshGeometry(
                        surface_flat,
                        visual=geom.trimesh.visual,
                        seg_keys=geom.seg_keys,
                        floor=Floor(morph.normal, morph.plane_size) if isinstance(morph, gs.morphs.Plane) else None,
                        verts_ref=ArrayRef(dyn_info.verts.init_pos, verts_cols),
                        normals_ref=ArrayRef(dyn_info.verts.init_normal, verts_cols),
                        faces_ref=ArrayRef(dyn_info.faces.verts_idx, slice(geom.face_start, geom.face_end)),
                    )
                )
            self._shapes += (self._get_geoms_batch("collision", tuple(self._geoms_collision), is_looks=False),)
            # The edges of the triangles of the collision geoms are drawn over them in one dark color, which stands out
            # on the surface of any geom
            if solver.options.vis.collision_wireframe:
                surface_edges = gs.surfaces.Default(color=COLLISION_EDGES_COLOR)
                geoms_edges = tuple(
                    dataclasses.replace(geometry, surface=surface_edges, visual=None, is_wireframe=True)
                    for geometry in self._geoms_collision
                )
                self._shapes += (self._get_geoms_batch("collision", geoms_edges, is_looks=False),)
            # The scene as it looks shows the collision geoms of the entities a deprecated 'vis_mode' asks for
            for entity in solver.entities:
                if entity.surface.vis_mode == "collision" and entity.n_geoms > 0:
                    geometries = tuple(self._geoms_collision[entity.geom_start : entity.geom_end])
                    self._shapes += (
                        self._get_geoms_batch("collision", geometries, is_looks=True, geom_start=entity.geom_start),
                    )
        if solver.options.vis.constraints and solver.n_equalities > 0:
            # The anchors of a connect constraint on its two links, the origins of the links bound by the others
            links_idx = np.empty((2, solver.n_equalities), dtype=gs.np_int)
            anchors = np.zeros((2, solver.n_equalities, 3), dtype=gs.np_float)
            for i_eq, equality in enumerate(solver.equalities):
                objs_idx = (equality.eq_obj1id, equality.eq_obj2id)
                if equality.type == gs.EQUALITY_TYPE.JOINT:
                    # A joint fixed to a constant binds its link alone
                    links_idx[:, i_eq] = tuple(
                        solver.joints[i_j if i_j >= 0 else objs_idx[0]].link.idx for i_j in objs_idx
                    )
                else:
                    links_idx[:, i_eq] = objs_idx
                if equality.type == gs.EQUALITY_TYPE.CONNECT:
                    anchors[:, i_eq] = np.reshape(equality.eq_data[:6], (2, 3))
            self._constraints_links_idx = torch.as_tensor(links_idx, dtype=gs.tc_int, device=gs.device)
            self._constraints_anchors = torch.as_tensor(anchors, dtype=gs.tc_float, device=gs.device)
            # The lines join the two ends of each constraint, which the points mark
            ends = torch.zeros((solver.n_envs_, 2, solver.n_equalities, 3), dtype=gs.tc_float, device=gs.device)
            invalidated_by = {solver: (StateChange.GEOMETRY,)}
            self._constraints_markers = (
                Lines(ends[:, 0], ends[:, 1], CONSTRAINT_LINE_RADIUS, CONSTRAINT_COLOR, invalidated_by=invalidated_by),
                Points(
                    ends.reshape((solver.n_envs_, -1, 3)),
                    CONSTRAINT_POINT_RADIUS,
                    CONSTRAINT_COLOR,
                    invalidated_by=invalidated_by,
                ),
            )

    def update_shapes(self, envs_idx: torch.Tensor | None, view: str) -> tuple[Shape, ...]:
        """Refresh the shapes of the visual geoms and of the collision geoms, and return those of a representation.

        The batches of the surfaces of the SDF of the collision geoms are made at the first read asking for one, the
        surfaces being extracted from the grids of the geoms. While the islands or the sleeping links are shown (see
        ``RigidVisOptions.islands``), each mesh is tinted by the state of its link. Turning them on or off adds or removes
        the tint of the shapes, which keep their identity.
        """
        solver = self.owner
        if view in self._sdf_views:
            self._sdf_views.clear()
            geoms_sdf = []
            for geom in solver.geoms:
                mesh = geom.sdf_trimesh
                geometry = self._geoms_collision[geom.idx]
                # A geom whose SDF has no surface, such as a plane, is drawn with its collision mesh
                if len(mesh.faces) > 0:
                    geometry = MeshGeometry(
                        geom.surface,
                        seg_keys=geometry.seg_keys,
                        floor=geometry.floor,
                        verts_ref=ArrayRef(mesh.vertices),
                        normals_ref=ArrayRef(mesh.vertex_normals),
                        faces_ref=ArrayRef(mesh.faces),
                    )
                geoms_sdf.append(geometry)
            self._shapes += (self._get_geoms_batch("sdf", tuple(geoms_sdf), is_looks=False),)
            for entity in solver.entities:
                if entity.surface.vis_mode == "sdf" and entity.n_geoms > 0:
                    geometries = tuple(geoms_sdf[entity.geom_start : entity.geom_end])
                    self._shapes += (
                        self._get_geoms_batch("sdf", geometries, is_looks=True, geom_start=entity.geom_start),
                    )
        if envs_idx is not None:
            links_tint = None
            if self._is_islands_shown or self._is_hibernation_shown:
                links_tint = torch.zeros((solver.n_envs_, solver.n_links, 4), dtype=gs.tc_float, device=gs.device)
            if self._is_islands_shown:
                # The islands are labeled in the order of their smallest tree, so a merge or a split relabels every
                # island after it. The color is keyed on the smallest link of the island instead, which changes only
                # when the island merges into one holding a smaller link. The smallest link of an island is its first
                # link, found as its last one in the reversed order.
                links_island_idx = qd_to_torch(solver.island_state.links_island_idx, transpose=True)
                links_first = solver.n_links - 1 - get_last_occurrence(links_island_idx.flip(-1)).flip(-1)
                links_tint[..., :3] = self._links_island_color[links_first]
                links_tint[..., 3] = links_island_idx >= 0
            if self._is_hibernation_shown:
                is_hibernated = qd_to_torch(solver.dyn_state.links.is_hibernated, transpose=True)[..., None] != 0
                hibernation_tint = torch.tensor(HIBERNATION_TINT, dtype=gs.tc_float, device=gs.device)
                if self._is_islands_shown:
                    hibernation_rgb = torch.lerp(links_tint[..., :3], hibernation_tint[:3], hibernation_tint[3])
                    hibernation_tint = torch.cat((hibernation_rgb, links_tint[..., 3:]), dim=-1)
                links_tint = torch.where(is_hibernated, hibernation_tint, links_tint)
            # A shape gains or loses its tint as a fork, which keeps its identity, and is tinted in place otherwise
            shapes = []
            for shape in self._shapes:
                links_idx = self._shapes_links_idx.get(shape)
                if links_idx is not None:
                    tint = None if links_tint is None else links_tint[:, links_idx]
                    if (tint is None) != (shape.tint is None):
                        shape = shape.fork(tint=tint)
                    elif tint is not None:
                        shape.tint.copy_(tint)
                shapes.append(shape)
            self._shapes = tuple(shapes)
        return super().update_shapes(envs_idx, view)

    @property
    def islands(self) -> bool:
        """Whether the debug views color the links by island (see ``RigidVisOptions.islands``)."""
        return self._is_islands_shown

    def set_islands(self, islands: bool) -> None:
        """Color the links by island in the debug views, or stop coloring them (see ``RigidVisOptions.islands``)."""
        self._is_islands_shown = islands
        self._context.invalidate((self,))

    @property
    def hibernation(self) -> bool:
        """Whether the debug views fade the sleeping links (see ``RigidVisOptions.hibernation``)."""
        return self._is_hibernation_shown

    def set_hibernation(self, hibernation: bool) -> None:
        """Fade the sleeping links in the debug views, or stop fading them (see ``RigidVisOptions.hibernation``)."""
        if hibernation and not self.owner.options.use_hibernation:
            gs.raise_exception("'RigidVisOptions.hibernation' requires 'RigidOptions.use_hibernation'.")
        self._is_hibernation_shown = hibernation
        self._context.invalidate((self,))

    def get_visualize_contact(self, entity: RigidEntity) -> bool:
        """Whether the contacts of an entity are drawn (see the ``visualize_contact`` of its entity spec)."""
        is_shown = self._geoms_is_contact_shown
        return is_shown is not None and bool(is_shown[entity.geom_start : entity.geom_end].any())

    def set_visualize_contact(self, entity: RigidEntity, visualize_contact: bool) -> None:
        """Draw the contacts of an entity of the solver, or stop drawing them.

        Parameters
        ----------
        entity : RigidEntity
            The entity.
        visualize_contact : bool
            Whether the contacts are drawn (see the ``visualize_contact`` of its entity spec).
        """
        if self._geoms_is_contact_shown is None:
            self._geoms_is_contact_shown = torch.zeros(self.owner.n_geoms + 1, dtype=torch.bool, device=gs.device)
        is_shown = self._geoms_is_contact_shown
        is_shown[entity.geom_start : entity.geom_end] = visualize_contact
        # The contacts are read back only while some geom shows them, and their arrows are made anew
        if not is_shown.any():
            self._geoms_is_contact_shown = None
        self._contacts_markers = None
        self._context.invalidate((self,))

    def update_markers(self, envs_idx: torch.Tensor) -> tuple[Shape, ...]:
        """Return the constraints, the frames of the links and the arrows of the contacts.

        Each constraint added at runtime is a line joining the origins of the links it binds, alive while the constraint
        exists in some environment and of zero length in the others. The arrows of the contacts are those the latest
        step or detection computed, while they hold (see 'Collider.get_contacts'). The contacts are hidden after a
        change of the configuration or of the model, and their forces alone after any other change or a detection.
        """
        link_frames = super().update_markers(envs_idx)
        solver = self.owner
        n_envs = len(envs_idx)
        markers: list = []
        if solver.options.vis.constraints:
            links_pos = qd_to_torch(solver.dyn_state.links.pos, envs_idx, transpose=True)
            if self._constraints_markers:
                links_quat = qd_to_torch(solver.dyn_state.links.quat, envs_idx, transpose=True)
                anchors = self._constraints_anchors.expand((n_envs, 2, solver.n_equalities, 3))
                links_idx = self._constraints_links_idx
                ends = gu.transform_by_trans_quat(anchors, links_pos[:, links_idx], links_quat[:, links_idx])
                # The points view the ends of the lines
                ends_pos = self._constraints_markers[1].pos
                ends_pos[envs_idx] = ends.reshape((n_envs, -1, 3))
                markers += self._constraints_markers
            markers += link_frames
            if solver.options.max_dynamic_constraints > 0:
                equalities = solver.get_equality_constraints()
                objs_idx = torch.stack((equalities["obj_a"], equalities["obj_b"]), dim=-1)
                objs_idx = objs_idx[envs_idx, solver.n_equalities :]
                for link_a, link_b in np.unique(tensor_to_array(objs_idx[(objs_idx >= 0).all(dim=-1)]), axis=0):
                    marker = self._dynamic_constraints_marker.get((link_a, link_b))
                    if marker is None:
                        ends = torch.zeros((solver.n_envs_, 1, 3), dtype=gs.tc_float, device=gs.device)
                        marker = Lines(
                            ends,
                            ends.clone(),
                            CONSTRAINT_LINE_RADIUS,
                            CONSTRAINT_COLOR,
                            invalidated_by={solver: (StateChange.GEOMETRY, StateChange.MODEL)},
                        )
                        self._dynamic_constraints_marker[(link_a, link_b)] = marker
                    is_bound = (objs_idx == torch.tensor((link_a, link_b), device=gs.device)).all(dim=-1).any(dim=-1)
                    marker.start[envs_idx, 0] = links_pos[:, link_a]
                    marker.end[envs_idx, 0] = torch.where(is_bound[:, None], links_pos[:, link_b], links_pos[:, link_a])
                    markers.append(marker)
        else:
            markers += link_frames
        # The arrows show the external wrench of the links as it stands, that of the last step until the next
        # application or step (see 'ChangeLog.mark_stale'). It is about the center of mass of the kinematic tree of each
        # link, stored negated (see func_apply_link_external_wrench).
        if solver.options.vis.external_forces and (
            self._external_forces_marker is not None
            or self._external_torques_marker is not None
            or self._external_wrenches_tracker.is_modified()
        ):
            # Each linear force points at the point of its line of action nearest the origin of its link, its moment
            # about the center of mass of the kinematic tree being moved there first. The remaining free torque
            # (parallel to the force, or the full pure torque when force is zero) revolves around that axis.
            links = solver.dyn_state.links
            links_pos = qd_to_torch(links.pos, envs_idx, transpose=True)
            links_root_COM = qd_to_torch(links.root_COM, envs_idx, transpose=True)
            force = -qd_to_torch(links.cfrc_input_vel, envs_idx, transpose=True)
            torque = -qd_to_torch(links.cfrc_input_ang, envs_idx, transpose=True)
            torque_origin = torque - torch.cross(links_pos - links_root_COM, force, dim=-1)
            force_sq = (force**2).sum(dim=-1, keepdim=True)
            arm = torch.cross(force, torque_origin, dim=-1) / torch.clamp(force_sq, min=gs.EPS)
            torque_free = torque_origin - torch.cross(arm, force, dim=-1)
            torque_free_sq = (torque_free**2).sum(dim=-1, keepdim=True)
            is_force_active = force_sq[..., 0] > gs.EPS
            is_torque_active = torque_free_sq[..., 0] > gs.EPS
            axis_pos = links_pos + arm
            if self._external_forces_marker is None and is_force_active.any():
                vec = torch.zeros((solver.n_envs_, solver.n_links, 3), dtype=gs.tc_float, device=gs.device)
                self._external_forces_marker = Arrows(
                    vec,
                    vec.clone(),
                    EXTERNAL_FORCE_RADIUS,
                    EXTERNAL_FORCE_COLOR,
                    torch.zeros(vec.shape[:-1], dtype=torch.bool, device=gs.device),
                    invalidated_by={solver: (StateChange.GEOMETRY, StateChange.DYNAMICS, StateChange.INPUT)},
                )
            if self._external_forces_marker is not None:
                vec = force * solver.options.vis.contact_force_scale
                self._external_forces_marker.pos[envs_idx] = axis_pos - vec
                self._external_forces_marker.vec[envs_idx] = vec
                self._external_forces_marker.is_active[envs_idx] = is_force_active
                markers.append(self._external_forces_marker)
            if self._external_torques_marker is None and is_torque_active.any():
                vec = torch.zeros((solver.n_envs_, solver.n_links, 3), dtype=gs.tc_float, device=gs.device)
                self._external_torques_marker = CircularArrows(
                    vec,
                    vec.clone(),
                    EXTERNAL_FORCE_RADIUS,
                    EXTERNAL_FORCE_COLOR,
                    torch.zeros(vec.shape[:-1], dtype=torch.bool, device=gs.device),
                    invalidated_by={solver: (StateChange.GEOMETRY, StateChange.DYNAMICS, StateChange.INPUT)},
                )
            if self._external_torques_marker is not None:
                self._external_torques_marker.pos[envs_idx] = axis_pos
                self._external_torques_marker.vec[envs_idx] = torque_free * (
                    solver.options.vis.contact_force_scale * TORQUE_SCALE
                )
                self._external_torques_marker.is_active[envs_idx] = is_torque_active
                markers.append(self._external_torques_marker)
            if (
                self._external_forces_marker is None
                and self._external_torques_marker is None
                and len(envs_idx) == solver.n_envs_
            ):
                self._external_wrenches_tracker.pull()
        if self._geoms_is_contact_shown is None:
            return tuple(markers)

        if self._links_init_aabb_size is None:
            # The arrows scale with the size of the link rather than of the contacting geom, so that they stay legible
            # on links made of many small convex pieces. The size of a link is the diagonal of its box once its longest
            # side is cut down to the middle one: the length of a slender link would oversize its arrows, while a
            # compact link and a plate keep their diagonal. A plane keeps its width, which leaves the scale to the link
            # it touches. The box of each geom is in its own frame, so its corners are placed on the link first. The
            # last entry stands for no link.
            geoms_aabb = qd_to_numpy(solver.rigid_info.geoms_AABB0)
            links_init_aabb_size = np.zeros(solver.n_links + 1, dtype=gs.np_float)
            for link in solver.links:
                if link.n_geoms > 0:
                    corners = np.concatenate(
                        [
                            gu.transform_by_trans_quat(geoms_aabb[geom.idx], geom.init_pos, geom.init_quat)
                            for geom in link.geoms
                        ]
                    )
                    extent_min, extent_mid, _ = np.sort(corners.max(axis=0) - corners.min(axis=0))
                    links_init_aabb_size[link.idx] = np.sqrt(extent_min**2 + 2.0 * extent_mid**2)
            self._links_init_aabb_size = torch.as_tensor(links_init_aabb_size, dtype=gs.tc_float, device=gs.device)
        is_created = self._contacts_markers is None
        if is_created:
            pos = torch.zeros((solver.n_envs_, 0, 3), dtype=gs.tc_float, device=gs.device)
            radius = torch.zeros(pos.shape[:-1], dtype=gs.tc_float, device=gs.device)
            is_active = torch.zeros(pos.shape[:-1], dtype=gs.tc_bool, device=gs.device)
            torques_marker = (
                CircularArrows(
                    pos.clone(),
                    pos.clone(),
                    radius.clone(),
                    CONTACT_FORCE_COLOR,
                    is_active.clone(),
                    pos.clone(),
                    invalidated_by={solver: (StateChange.GEOMETRY, StateChange.DYNAMICS, StateChange.MODEL)},
                )
                if solver.rigid_config.enable_torsional_friction
                else None
            )
            self._contacts_markers = (
                Arrows(
                    pos,
                    pos.clone(),
                    radius,
                    CONTACT_NORMAL_COLOR,
                    is_active,
                    invalidated_by={solver: (StateChange.GEOMETRY,)},
                ),
                Arrows(
                    pos.clone(),
                    pos.clone(),
                    radius.clone(),
                    CONTACT_FORCE_COLOR,
                    is_active.clone(),
                    invalidated_by={solver: (StateChange.GEOMETRY, StateChange.DYNAMICS, StateChange.MODEL)},
                ),
                torques_marker,
            )
        normals_marker, forces_marker, torques_marker = self._contacts_markers
        # The contacts are drawn anew once the solver changed, or as the arrows are made, for every environment at once
        if self._contacts_tracker.pull() is not None or is_created:
            contacts = solver.collider.get_contacts(as_tensor=True, to_torch=True, copy=None)
            if contacts is None:
                n_contacts, has_forces, has_torques = 0, False, False
            else:
                if solver.n_envs == 0:
                    contacts = {key: None if value is None else value[None] for key, value in contacts.items()}
                n_contacts = contacts["geom_a"].shape[1]
                has_forces = contacts["force"] is not None
                has_torques = torques_marker is not None and contacts.get("torque") is not None
            normals_marker = self.resize_marker(normals_marker, 2 * n_contacts)
            forces_marker = self.resize_marker(forces_marker, 2 * n_contacts if has_forces else 0)
            if torques_marker is not None:
                torques_marker = self.resize_marker(torques_marker, 4 * n_contacts if has_torques else 0)
            self._contacts_markers = (normals_marker, forces_marker, torques_marker)
            if n_contacts > 0:
                arrows_scale = torch.minimum(
                    self._links_init_aabb_size[contacts["link_a"]], self._links_init_aabb_size[contacts["link_b"]]
                )
                radius = torch.clamp(arrows_scale * 0.04, max=0.005)
                # Each arrow of a contact points along the vector at its geom A, and the opposite way at its geom B,
                # the arrows of the geoms showing no contact and of the padding being inactive.
                is_shown_a = self._geoms_is_contact_shown[contacts["geom_a"]]
                is_shown_b = self._geoms_is_contact_shown[contacts["geom_b"]]
                is_active = torch.cat((is_shown_a, is_shown_b), dim=1)
                normal_vec = contacts["normal"] * arrows_scale[..., None]
                markers_spec = [(normals_marker, normal_vec, radius * CONTACT_NORMAL_RADIUS_SCALE)]
                if has_forces:
                    force_vec = -contacts["force"] * solver.options.vis.contact_force_scale
                    markers_spec.append((forces_marker, force_vec, radius))
                for marker, vec, marker_radius in markers_spec:
                    marker.pos[:] = torch.cat((contacts["position"], contacts["position"]), dim=1)
                    marker.vec[:] = torch.cat((vec, -vec), dim=1)
                    marker.radius[:] = torch.cat((marker_radius, marker_radius), dim=1)
                    marker.is_active[:] = is_active
                if has_torques:
                    # Split contact torque into torsion around the normal and rolling in the tangent plane
                    torque_a = -contacts["torque"] * (solver.options.vis.contact_force_scale * TORQUE_SCALE)
                    normal = contacts["normal"]
                    torque_torsion = (torque_a * normal).sum(dim=-1, keepdim=True) * normal
                    torque_rolling = torque_a - torque_torsion
                    # Swap torsion and rolling as each other's reference direction so their open gaps face opposite
                    # sides of their intersection line and the two rings never intersect
                    vecs_a = torch.cat((torque_torsion, torque_rolling), dim=1)
                    ups_a = torch.cat((torque_rolling, torque_torsion), dim=1)
                    torques_marker.pos[:] = contacts["position"].repeat(1, 4, 1)
                    torques_marker.vec[:] = torch.cat((vecs_a, -vecs_a), dim=1)
                    torques_marker.up[:] = torch.cat((ups_a, -ups_a), dim=1)
                    torques_marker.radius[:] = radius.repeat(1, 4)
                    is_shown = torch.cat((is_shown_a, is_shown_a, is_shown_b, is_shown_b), dim=1)
                    torques_marker.is_active[:] = is_shown & ((torques_marker.vec**2).sum(dim=-1) > gs.EPS**2)
        if torques_marker is not None:
            return (*markers, normals_marker, forces_marker, torques_marker)
        return (*markers, normals_marker, forces_marker)
