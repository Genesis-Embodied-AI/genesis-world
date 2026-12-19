from enum import IntEnum

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, DynState, IslandState, LinksState, RigidConfig, RigidInfo
from genesis.grad.bridge import no_grad
from genesis.utils.data import eoa
from genesis.utils.simt import func_exact_sum_add, func_exact_sum_take


@qd.func
def func_linear_to_lower_tri(i_flat: qd.i32, is_strict: qd.template() = False):
    """Convert a linear index into (row, col) of a lower-triangular matrix.

    Maps i_flat -> (i, j) over the lower triangle in the order (0,0), (1,0), (1,1), (2,0), ...
    (i_flat = i * (i + 1) / 2 + j, j in [0, i]). When ``is_strict`` the diagonal is excluded, mapping over
    the strict lower triangle (1,0), (2,0), (2,1), (3,0), ... (i_flat = i * (i - 1) / 2 + j, j in [0, i)).

    Uses a float sqrt with an integer post-correction to handle GPUs whose sqrt is not correctly rounded for perfect
    squares (observed on Apple Metal where e.g. sqrt(11881) returns ~108.999 instead of 109). Without it the row index
    lands one short on every j=0 boundary, silently dropping those matrix entries.
    """
    offset = qd.static(1.0 if is_strict else -1.0)
    i = qd.cast(qd.floor((qd.sqrt(qd.cast(8 * i_flat + 1, gs.qd_float)) + offset) / 2.0), qd.i32)
    j = qd.i32(0)
    if qd.static(is_strict):
        if (i + 1) * i // 2 <= i_flat:
            i = i + 1
        j = i_flat - i * (i - 1) // 2
    else:
        if (i + 1) * (i + 2) // 2 <= i_flat:
            i = i + 1
        j = i_flat - i * (i + 1) // 2
    return i, j


@qd.func
def func_equality_links(i_eq: int, i_b: int, n_links: int, dyn_info: DynInfo, rigid_config: qd.template()):
    """Return the pair of links coupled by equality constraint i_eq of env i_b, -1 standing for a missing link.

    CONNECT, WELD and SCREW equalities reference links. JOINT equalities reference joints, each mapped to the link whose
    dof range owns its first dof. The linear scan this takes stays cheap, since joint equalities are rare and link
    counts are small.
    """
    i_l1 = -1
    i_l2 = -1
    if dyn_info.equalities.eq_type[i_eq, i_b] == gs.EQUALITY_TYPE.JOINT:
        i_j1 = dyn_info.equalities.eq_obj1id[i_eq, i_b]
        i_j2 = dyn_info.equalities.eq_obj2id[i_eq, i_b]
        for i_side in qd.static(range(2)):
            i_j = i_j1 if qd.static(i_side == 0) else i_j2
            i_l_joint = -1
            if i_j >= 0:
                I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
                i_d = dyn_info.joints.dof_start[I_j]
                for i_l in range(n_links):
                    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                    if dyn_info.links.dof_start[I_l] <= i_d < dyn_info.links.dof_end[I_l]:
                        i_l_joint = i_l
            if qd.static(i_side == 0):
                i_l1 = i_l_joint
            else:
                i_l2 = i_l_joint
    else:
        i_l1 = dyn_info.equalities.eq_obj1id[i_eq, i_b]
        i_l2 = dyn_info.equalities.eq_obj2id[i_eq, i_b]
    return i_l1, i_l2


@qd.func
def func_wake_up_island_links(
    i_island: int,
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Wake every link of island i_island of env i_b (see func_wake_up_link).

    Waking the whole island clears its daisy chain, which would otherwise keep re-connecting the woken links to their
    previous island at the next partition build.
    """
    if i_island >= 0:
        i_l_start = island_state.link_slices.start[i_island, i_b]
        for i_l_ in range(island_state.link_slices.n_items[i_island, i_b]):
            i_l = island_state.links_idx[i_l_start + i_l_, i_b]
            func_wake_up_link(i_l, i_b, dyn_state, island_state, dyn_info, rigid_info, rigid_config)


@qd.func
def func_wake_up_island(
    i_l: int,
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Wake every link of the island of link i_l of env i_b where i_l sleeps (see func_wake_up_island_links)."""
    if dyn_state.links.is_hibernated[i_l, i_b]:
        i_island = island_state.links_island_idx[i_l, i_b]
        func_wake_up_island_links(i_island, i_b, dyn_state, island_state, dyn_info, rigid_info, rigid_config)


@qd.func
def func_wake_up_link(
    i_l: int,
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Wake link i_l of env i_b where it sleeps: its dofs and geoms are revived, the owning entity's flag cleared, the
    link taken off its daisy chain, and its dofs counted awake (see n_awake_dofs in rigid/data.py)."""
    # Atomically claim the link by clearing its hibernation flag and reading the previous value. Only the caller that
    # observes the True->False transition counts its dofs awake. A plain read-check-set would let several wake threads
    # targeting the same link (redundant grid threads a backend may launch, or several triggers in one step) all pass
    # the guard and count the dofs once each, corrupting the count.
    was_hibernated = qd.atomic_exchange(dyn_state.links.is_hibernated[i_l, i_b], 0)

    if was_hibernated:
        island_state.hibernated_next_link_idx[i_l, i_b] = -1
        dyn_state.links.n_settled_steps[i_l, i_b] = 0

        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        n_dofs = dyn_info.links.n_dofs[I_l]
        if n_dofs > 0:
            i_d_start = dyn_info.links.dof_start[I_l]
            # Several threads may wake links of one env at once, hence the atomic on the env's count
            qd.atomic_add(rigid_info.n_awake_dofs[i_b], n_dofs)
            for i_d_ in range(n_dofs):
                dyn_state.dofs.is_hibernated[i_d_start + i_d_, i_b] = False

        for i_g in range(dyn_info.links.geom_start[I_l], dyn_info.links.geom_end[I_l]):
            dyn_state.geoms.is_hibernated[i_g, i_b] = False

        # The entity owning this link now has an awake link
        i_e = dyn_info.links.entity_idx[I_l]
        dyn_state.entities.is_hibernated[i_e, i_b] = False


class MASS_MAT_ASSEMBLY(IntEnum):
    """Select what a substep computes of the mass matrix and of its factor (see func_forward_dynamics).

    A sleeping tree keeps the mass matrix and the factor of its last awake substep, unless a pass wrote them meanwhile
    (see func_is_mass_mat_assembled), in which case it is computed along the awake ones.
    """

    ASSEMBLE = 0
    """Assemble and factor the mass matrix."""

    FACTOR = 1
    """Factor the mass matrix, which is updated."""

    NONE = 2
    """Neither, the mass matrix and its factor being updated."""


# The status bits are combined on the host at every substep, where the plain integer arithmetic of an IntEnum is
# cheaper than that of an IntFlag.
class FORWARD_STATUS(IntEnum):
    """The bits of the status of the derived arrays a substep starts from, which its kernels take as one static integer.

    A substep refreshes the cartesian space from it, and selects what it computes of the mass matrix (see
    'get_mass_mat_assembly').
    """

    POS_UPDATED = 1
    """The poses of the moving links are updated."""

    VEL_UPDATED = 2
    """The velocities of the links are updated."""

    FIXED_POSES_UPDATED = 4
    """The poses of the fixed links are updated."""

    MASS_MAT_UPDATED = 8
    """The mass matrix of the awake trees is updated."""

    MASS_MAT_L_UPDATED = 16
    """The factor of the mass matrix of the awake trees is updated."""


def get_mass_mat_assembly(rigid_config: RigidConfig, substep_status: int) -> MASS_MAT_ASSEMBLY:
    """Select what a substep computes of the mass matrix and of its factor, as its kernels compile.

    Parameters
    ----------
    rigid_config : RigidConfig
        The static configuration of the rigid solver.
    substep_status : int
        The status of the derived arrays the substep starts from, a combination of the bits of FORWARD_STATUS.
    """
    # A mass matrix updated outside the substep holds no implicit damping term, the derived quantities stand as at the
    # start of the substep, and no gradient flows through it.
    if (
        rigid_config.integrator == gs.integrator.approximate_implicitfast
        or rigid_config.enable_mujoco_compatibility
        or rigid_config.requires_grad
        or not (substep_status & FORWARD_STATUS.MASS_MAT_UPDATED)
    ):
        return MASS_MAT_ASSEMBLY.ASSEMBLE
    # The fused solve of the smooth acceleration runs in the factor pass, which it needs then
    if rigid_config.enable_fused_smooth_acc_solve or not (substep_status & FORWARD_STATUS.MASS_MAT_L_UPDATED):
        return MASS_MAT_ASSEMBLY.FACTOR
    return MASS_MAT_ASSEMBLY.NONE


@qd.func
def func_is_awake_link(i_l: int, i_b: int, dyn_state: DynState, rigid_config: qd.template()):
    """Whether link i_l of env i_b is awake.

    A static link never sleeps: only the links of a contact island do (see func_hibernate_island_if_settled).
    """
    is_awake = True
    if qd.static(rigid_config.use_hibernation):
        is_awake = not dyn_state.links.is_hibernated[i_l, i_b]
    return is_awake


@qd.func
def func_is_awake_tree(i_t: int, i_b: int, dyn_state: DynState, rigid_info: RigidInfo, rigid_config: qd.template()):
    """Whether kinematic tree i_t of env i_b is awake.

    The links of a tree sleep as a unit (see func_hibernate_island_if_settled), so the flag of the root link stands for
    the tree. A sleeping tree keeps the poses, velocities, mass matrix and factor of its last awake step, which stay
    valid until it wakes, the mass matrix and its factor unless a pass wrote them meanwhile (see
    func_is_mass_mat_assembled).
    """
    is_awake = True
    if qd.static(rigid_config.use_hibernation):
        i_rl = rigid_info.trees_root_idx[i_t]
        is_awake = not dyn_state.links.is_hibernated[i_rl, i_b]
    return is_awake


@qd.func
def func_is_mass_mat_assembled(i_b: int, is_awake: bool, rigid_info: RigidInfo, rigid_config: qd.template()):
    """Whether a pass assembles and factors the mass matrix of a link, a dof or a kinematic tree.

    An awake one is always assembled, and a sleeping one of env i_b unless its mass matrix is updated (see
    is_hibernated_mass_mat_updated in rigid/data.py).
    """
    is_assembled = is_awake
    if qd.static(rigid_config.use_hibernation):
        if not is_awake:
            is_assembled = not rigid_info.is_hibernated_mass_mat_updated[i_b]
    return is_assembled


@qd.func
def func_hibernate_link(
    i_l: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Put link i_l of env i_b to sleep: the link, its dofs and its geoms are flagged, the dof and link velocities and
    accelerations zeroed, and its dofs counted asleep (see n_awake_dofs in rigid/data.py).

    The next-velocity buffer is zeroed too: the integration copy runs over every dof, so a stale value there would be
    restored as the sleeper's velocity on the following substep. The link Cartesian velocity is zeroed as well: the
    velocity pass skips a sleeping link (see func_forward_velocity), so the value it holds at the transition is what
    every velocity getter reports for as long as the link sleeps, and a restored state recomputes it from the zeroed
    velocities of its dofs.
    """
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    # The islands of one env sleep on its own thread, so the count needs no atomic here
    rigid_info.n_awake_dofs[i_b] = rigid_info.n_awake_dofs[i_b] - dyn_info.links.n_dofs[I_l]
    dyn_state.links.is_hibernated[i_l, i_b] = True
    dyn_state.links.cd_vel[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
    dyn_state.links.cd_ang[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
    dyn_state.links.cacc_ang[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
    dyn_state.links.acc_lin[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
    if qd.static(dyn_state.links.acc_quat is not None):
        dyn_state.links.acc_cd_ang[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
        dyn_state.links.acc_quat[i_l, i_b] = dyn_state.links.quat[i_l, i_b]

    for i_d in range(dyn_info.links.dof_start[I_l], dyn_info.links.dof_end[I_l]):
        dyn_state.dofs.is_hibernated[i_d, i_b] = True
        dyn_state.dofs.vel[i_d, i_b] = 0.0
        dyn_state.dofs.vel_next[i_d, i_b] = 0.0
        dyn_state.dofs.acc[i_d, i_b] = 0.0

    for i_g in range(dyn_info.links.geom_start[I_l], dyn_info.links.geom_end[I_l]):
        dyn_state.geoms.is_hibernated[i_g, i_b] = True


@qd.func
def func_hibernate_island_if_settled(
    i_island: int,
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Put awake island i_island of env i_b to sleep once every one of its links has stayed below the hibernation speed
    tolerance for hibernation_min_steps consecutive steps (see n_settled_steps in rigid/data.py).

    The island sleeps as a unit: every link is flagged (see func_hibernate_link) and daisy-chained to the next, so the
    partition build keeps the component one island for as long as it sleeps. An entity is hibernated once every one of
    its movable links is, which its getter reports. Fixed links never hibernate and are left out,
    otherwise a ground plane held by an entity of several free links would keep that entity awake forever. Runs on the
    thread of its env, after the solve wrote the forces the sleepers keep reporting.
    """
    if island_state.is_hibernated[i_island, i_b] == 0:
        n_links = island_state.link_slices.n_items[i_island, i_b]
        i_l_start = island_state.link_slices.start[i_island, i_b]
        # The walk reads the links up to the first unsettled one: a moving island costs one read per step
        is_settled = n_links > 0
        for i_l_ in range(n_links):
            if is_settled:
                i_l = island_state.links_idx[i_l_start + i_l_, i_b]
                if dyn_state.links.n_settled_steps[i_l, i_b] < rigid_config.hibernation_min_steps:
                    is_settled = False
        if is_settled:
            i_l_prev = island_state.links_idx[i_l_start + n_links - 1, i_b]
            for i_l_ in range(n_links):
                i_l = island_state.links_idx[i_l_start + i_l_, i_b]
                func_hibernate_link(i_l, i_b, dyn_state, dyn_info, rigid_info, rigid_config)
                island_state.hibernated_next_link_idx[i_l_prev, i_b] = i_l
                i_l_prev = i_l
            # The island lists its trees in ascending order of their first dof, and an entity holds a range of dofs, so
            # the links of an entity come one after the other: its flag is derived once, at the first of them
            i_e_prev = -1
            for i_l_ in range(n_links):
                i_l = island_state.links_idx[i_l_start + i_l_, i_b]
                I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                i_e = dyn_info.links.entity_idx[I_l]
                if i_e != i_e_prev:
                    is_entity_hibernated = True
                    for j_l in range(dyn_info.entities.link_start[i_e], dyn_info.entities.link_end[i_e]):
                        J_l = [j_l, i_b] if qd.static(rigid_config.batch_links_info) else j_l
                        if not dyn_info.links.is_fixed[J_l] and not dyn_state.links.is_hibernated[j_l, i_b]:
                            is_entity_hibernated = False
                    dyn_state.entities.is_hibernated[i_e, i_b] = is_entity_hibernated
                i_e_prev = i_e
            island_state.is_hibernated[i_island, i_b] = 1


# --------------------------------------------------------------------------------------
# Initialization kernels
# --------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def kernel_init_dof_fields(
    dofs_motion_ang: qd.types.ndarray(),
    dofs_motion_vel: qd.types.ndarray(),
    dofs_limit: qd.types.ndarray(),
    dofs_vel_limit: qd.types.ndarray(),
    dofs_invweight: qd.types.ndarray(),
    dofs_stiffness: qd.types.ndarray(),
    dofs_damping: qd.types.ndarray(),
    dofs_frictionloss: qd.types.ndarray(),
    dofs_armature: qd.types.ndarray(),
    dofs_act_gain: qd.types.ndarray(),
    dofs_act_bias: qd.types.ndarray(),
    dofs_force_range: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    n_dofs = dyn_state.dofs.ctrl_mode.shape[0]
    B = dyn_state.dofs.ctrl_mode.shape[1]
    # FIXME: quadrants#1181 - a static conditional expression compiles both branches, and shape[1] fails on unbatched
    # info, so the batched size goes through a static if statement over three lines.
    _B_info = 1
    if qd.static(rigid_config.batch_dofs_info):
        _B_info = dyn_info.dofs.invweight.shape[1]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d, i_b in qd.ndrange(n_dofs, _B_info, axes=qd.static(eoa(dyn_info.dofs.invweight))):
        I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d

        for i in qd.static(range(3)):
            dyn_info.dofs.motion_ang[I_d][i] = dofs_motion_ang[i_d, i]
            dyn_info.dofs.motion_vel[I_d][i] = dofs_motion_vel[i_d, i]
            dyn_info.dofs.act_bias[I_d][i] = dofs_act_bias[i_d, i]

        for i in qd.static(range(2)):
            dyn_info.dofs.limit[I_d][i] = dofs_limit[i_d, i]
            dyn_info.dofs.force_range[I_d][i] = dofs_force_range[i_d, i]

        dyn_info.dofs.vel_limit[I_d] = dofs_vel_limit[i_d]
        dyn_info.dofs.armature[I_d] = dofs_armature[i_d]
        dyn_info.dofs.invweight[I_d] = dofs_invweight[i_d]
        dyn_info.dofs.stiffness[I_d] = dofs_stiffness[i_d]
        dyn_info.dofs.damping[I_d] = dofs_damping[i_d]
        dyn_info.dofs.frictionloss[I_d] = dofs_frictionloss[i_d]
        dyn_info.dofs.act_gain[I_d] = dofs_act_gain[i_d]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d, i_b in qd.ndrange(n_dofs, B, axes=qd.static(eoa(dyn_state.dofs.ctrl_mode))):
        dyn_state.dofs.ctrl_mode[i_d, i_b] = gs.CTRL_MODE.FORCE
        dyn_state.dofs.ctrl_force[i_d, i_b] = gs.qd_float(0.0)

    if qd.static(rigid_config.use_hibernation):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_d, i_b in qd.ndrange(n_dofs, B, axes=qd.static(eoa(dyn_state.dofs.is_hibernated))):
            dyn_state.dofs.is_hibernated[i_d, i_b] = False

        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
        for i_b in range(B):
            rigid_info.n_awake_dofs[i_b] = n_dofs


@qd.kernel(fastcache=True)
def kernel_clear_hibernated_mass_mat_updated(envs_idx: qd.types.ndarray(), rigid_info: RigidInfo):
    """Mark the mass matrix of the sleeping trees of some environments as outdated (see rigid/data.py)."""
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        rigid_info.is_hibernated_mass_mat_updated[i_b] = False


@qd.func
def func_reset_hibernation_per_env(
    i_b: int,
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Wake every link of an environment, with its dofs, geoms, entity and island.

    A scene whose state is set (reset or set_state) must resume fully awake: the restored positions and velocities are a
    discontinuity, and a link left hibernated would stay frozen and never be simulated again. The dofs are counted per
    link, so that a scene without dofs reports none awake even though its dof buffers hold one slot at least.
    """
    n_links = dyn_state.links.is_hibernated.shape[0]
    n_geoms = dyn_state.geoms.is_hibernated.shape[0]
    n_entities = dyn_state.entities.is_hibernated.shape[0]
    max_islands = island_state.is_hibernated.shape[0]

    n_awake_dofs = 0
    for i_l in range(n_links):
        dyn_state.links.is_hibernated[i_l, i_b] = False
        dyn_state.links.n_settled_steps[i_l, i_b] = 0
        island_state.hibernated_next_link_idx[i_l, i_b] = -1
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        i_d_start = dyn_info.links.dof_start[I_l]
        for i_d_ in range(dyn_info.links.n_dofs[I_l]):
            dyn_state.dofs.is_hibernated[i_d_start + i_d_, i_b] = False
            n_awake_dofs = n_awake_dofs + 1
    rigid_info.n_awake_dofs[i_b] = n_awake_dofs
    for i_g in range(n_geoms):
        dyn_state.geoms.is_hibernated[i_g, i_b] = False
    for i_e in range(n_entities):
        dyn_state.entities.is_hibernated[i_e, i_b] = False
    for i_island in range(max_islands):
        island_state.is_hibernated[i_island, i_b] = 0


@qd.kernel(fastcache=True)
def kernel_reset_hibernation(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Wake every link of the given envs (see func_reset_hibernation_per_env)."""
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        func_reset_hibernation_per_env(i_b, dyn_state, island_state, dyn_info, rigid_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_masked_reset_hibernation(
    envs_mask: qd.types.ndarray(),
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Wake every link of the envs the mask selects (see func_reset_hibernation_per_env)."""
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b in range(envs_mask.shape[0]):
        if envs_mask[i_b]:
            func_reset_hibernation_per_env(i_b, dyn_state, island_state, dyn_info, rigid_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_reset_dynamic_constraints(envs_idx: qd.types.ndarray(), dyn_info: DynInfo, rigid_config: qd.template()):
    """Remove the dynamic equality constraints added since the build from the given envs."""
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        dyn_info.equalities.n_dynamic_constraints[i_b] = 0


@qd.kernel(fastcache=True)
def kernel_masked_reset_dynamic_constraints(
    envs_mask: qd.types.ndarray(), dyn_info: DynInfo, rigid_config: qd.template()
):
    """Remove the dynamic equality constraints added since the build from the envs the mask selects."""
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b in range(envs_mask.shape[0]):
        if envs_mask[i_b]:
            dyn_info.equalities.n_dynamic_constraints[i_b] = 0


@qd.kernel(fastcache=True)
def kernel_init_link_fields(
    links_parent_idx: qd.types.ndarray(),
    links_root_idx: qd.types.ndarray(),
    links_q_start: qd.types.ndarray(),
    links_dof_start: qd.types.ndarray(),
    links_joint_start: qd.types.ndarray(),
    links_q_end: qd.types.ndarray(),
    links_dof_end: qd.types.ndarray(),
    links_joint_end: qd.types.ndarray(),
    links_entity_idx: qd.types.ndarray(),
    links_geom_start: qd.types.ndarray(),
    links_geom_end: qd.types.ndarray(),
    links_is_fixed: qd.types.ndarray(),
    links_fixed_root_idx: qd.types.ndarray(),
    links_pos: qd.types.ndarray(),
    links_quat: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    n_links = links_parent_idx.shape[0]
    B = dyn_state.links.pos.shape[1]
    # FIXME: quadrants#1181 - see kernel_init_dof_fields.
    _B_info = 1
    if qd.static(rigid_config.batch_links_info):
        _B_info = dyn_info.links.parent_idx.shape[1]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(n_links, _B_info, axes=qd.static(eoa(dyn_info.links.parent_idx))):
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l

        dyn_info.links.parent_idx[I_l] = links_parent_idx[i_l]
        dyn_info.links.root_idx[I_l] = links_root_idx[i_l]
        dyn_info.links.q_start[I_l] = links_q_start[i_l]
        dyn_info.links.joint_start[I_l] = links_joint_start[i_l]
        dyn_info.links.dof_start[I_l] = links_dof_start[i_l]
        dyn_info.links.q_end[I_l] = links_q_end[i_l]
        dyn_info.links.dof_end[I_l] = links_dof_end[i_l]
        dyn_info.links.joint_end[I_l] = links_joint_end[i_l]
        dyn_info.links.n_dofs[I_l] = links_dof_end[i_l] - links_dof_start[i_l]
        dyn_info.links.is_fixed[I_l] = links_is_fixed[i_l]
        dyn_info.links.fixed_root_idx[I_l] = links_fixed_root_idx[i_l]
        dyn_info.links.entity_idx[I_l] = links_entity_idx[i_l]
        dyn_info.links.geom_start[I_l] = links_geom_start[i_l]
        dyn_info.links.geom_end[I_l] = links_geom_end[i_l]

        for i in qd.static(range(4)):
            dyn_info.links.quat[I_l][i] = links_quat[i_l, i]

        for i in qd.static(range(3)):
            dyn_info.links.pos[I_l][i] = links_pos[i_l, i]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(n_links, B, axes=qd.static(eoa(dyn_state.fixed_roots.quat))):
        i_fr = links_fixed_root_idx[i_l]
        if i_fr != -1:
            for i in qd.static(range(4)):
                dyn_state.fixed_roots.quat[i_fr, i_b][i] = links_quat[i_l, i]
            for i in qd.static(range(3)):
                dyn_state.fixed_roots.pos[i_fr, i_b][i] = links_pos[i_l, i]

    if qd.static(rigid_config.use_hibernation):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_l, i_b in qd.ndrange(n_links, B, axes=qd.static(eoa(dyn_state.links.is_hibernated))):
            dyn_state.links.is_hibernated[i_l, i_b] = False


@qd.kernel(fastcache=True)
def kernel_init_link_dynamics(
    links_invweight: qd.types.ndarray(),
    links_inertial_pos: qd.types.ndarray(),
    links_inertial_quat: qd.types.ndarray(),
    links_inertial_i: qd.types.ndarray(),
    links_inertial_mass: qd.types.ndarray(),
    # Quadrants variables
    dyn_info: DynInfo,
):
    """Write each simulated link's inertial frame, inertia, mass and inverse weight."""
    for I_l in qd.grouped(dyn_info.links.invweight):
        i_l = I_l[0]

        for i in qd.static(range(2)):
            dyn_info.links.invweight[I_l][i] = links_invweight[i_l, i]

        for i in qd.static(range(4)):
            dyn_info.links.inertial_quat[I_l][i] = links_inertial_quat[i_l, i]

        for i in qd.static(range(3)):
            dyn_info.links.inertial_pos[I_l][i] = links_inertial_pos[i_l, i]

        dyn_info.links.inertial_mass[I_l] = links_inertial_mass[i_l]
        for i, j in qd.static(qd.ndrange(3, 3)):
            dyn_info.links.inertial_i[I_l][i, j] = links_inertial_i[i_l, i, j]


@qd.kernel(fastcache=True)
def kernel_update_heterogeneous_link_info(
    i_l: qd.i32,
    geom_start: qd.types.ndarray(),
    geom_end: qd.types.ndarray(),
    inertial_mass: qd.types.ndarray(),
    inertial_pos: qd.types.ndarray(),
    inertial_quat: qd.types.ndarray(),
    inertial_i: qd.types.ndarray(),
    # Quadrants variables
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    """Update per-environment link info for heterogeneous entities."""
    B = geom_start.shape[0]

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(B):
        dyn_info.links.geom_start[i_l, i_b] = geom_start[i_b]
        dyn_info.links.geom_end[i_l, i_b] = geom_end[i_b]
        dyn_info.links.inertial_mass[i_l, i_b] = inertial_mass[i_b]

        for i in qd.static(range(3)):
            dyn_info.links.inertial_pos[i_l, i_b][i] = inertial_pos[i_b, i]

        for i in qd.static(range(4)):
            dyn_info.links.inertial_quat[i_l, i_b][i] = inertial_quat[i_b, i]

        for i, j in qd.static(qd.ndrange(3, 3)):
            dyn_info.links.inertial_i[i_l, i_b][i, j] = inertial_i[i_b, i, j]


@qd.kernel(fastcache=True)
def kernel_init_joint_fields(
    joints_q_start: qd.types.ndarray(),
    joints_dof_start: qd.types.ndarray(),
    joints_dof_end: qd.types.ndarray(),
    joints_type: qd.types.ndarray(),
    joints_sol_params: qd.types.ndarray(),
    joints_pos: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    n_joints = joints_type.shape[0]
    # FIXME: quadrants#1181 - see kernel_init_dof_fields.
    _B_info = 1
    if qd.static(rigid_config.batch_joints_info):
        _B_info = dyn_info.joints.type.shape[1]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_j, i_b in qd.ndrange(n_joints, _B_info, axes=qd.static(eoa(dyn_info.joints.type))):
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j

        dyn_info.joints.type[I_j] = joints_type[i_j]
        dyn_info.joints.q_start[I_j] = joints_q_start[i_j]
        dyn_info.joints.dof_start[I_j] = joints_dof_start[i_j]
        dyn_info.joints.dof_end[I_j] = joints_dof_end[i_j]

        for i in qd.static(range(7)):
            dyn_info.joints.sol_params[I_j][i] = joints_sol_params[i_j, i]
        for i in qd.static(range(3)):
            dyn_info.joints.pos[I_j][i] = joints_pos[i_j, i]


@qd.kernel(fastcache=True)
def kernel_init_vert_fields(
    verts_geom_idx: qd.types.ndarray(),
    verts_state_idx: qd.types.ndarray(),
    verts_init_pos: qd.types.ndarray(),
    faces_verts_idx: qd.types.ndarray(),
    edges_verts_idx: qd.types.ndarray(),
    verts_init_normal: qd.types.ndarray(),
    verts_is_fixed: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    n_verts = verts_init_pos.shape[0]
    n_faces = faces_verts_idx.shape[0]
    n_edges = edges_verts_idx.shape[0]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_v in range(n_verts):
        for i in qd.static(range(3)):
            dyn_info.verts.init_pos[i_v][i] = verts_init_pos[i_v, i]
            dyn_info.verts.init_normal[i_v][i] = verts_init_normal[i_v, i]

        dyn_info.verts.geom_idx[i_v] = verts_geom_idx[i_v]
        dyn_info.verts.verts_state_idx[i_v] = verts_state_idx[i_v]
        dyn_info.verts.is_fixed[i_v] = verts_is_fixed[i_v]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_f in range(n_faces):
        for i in qd.static(range(3)):
            dyn_info.faces.verts_idx[i_f][i] = faces_verts_idx[i_f, i]
        dyn_info.faces.geom_idx[i_f] = verts_geom_idx[faces_verts_idx[i_f, 0]]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_edge in range(n_edges):
        dyn_info.edges.vert_1_idx[i_edge] = edges_verts_idx[i_edge, 0]
        dyn_info.edges.vert_2_idx[i_edge] = edges_verts_idx[i_edge, 1]
        # minus = (
        #     dyn_info.verts.init_pos[edges_verts_idx[i_edge, 0]] - dyn_info.verts.init_pos[edges_verts_idx[i_edge, 1]]
        # )
        # dyn_info.edges.length[i_edge] = minus.norm()
        # FIXME: the line below does not work
        dyn_info.edges.length[i_edge] = (
            dyn_info.verts.init_pos[edges_verts_idx[i_edge, 0]] - dyn_info.verts.init_pos[edges_verts_idx[i_edge, 1]]
        ).norm()


@qd.kernel(fastcache=True)
def kernel_init_geom_fields(
    geoms_link_idx: qd.types.ndarray(),
    geoms_vert_start: qd.types.ndarray(),
    geoms_face_start: qd.types.ndarray(),
    geoms_edge_start: qd.types.ndarray(),
    geoms_verts_state_start: qd.types.ndarray(),
    geoms_vert_end: qd.types.ndarray(),
    geoms_face_end: qd.types.ndarray(),
    geoms_edge_end: qd.types.ndarray(),
    geoms_pos: qd.types.ndarray(),
    geoms_center: qd.types.ndarray(),
    geoms_quat: qd.types.ndarray(),
    geoms_type: qd.types.ndarray(),
    geoms_friction: qd.types.ndarray(),
    geoms_friction_torsional: qd.types.ndarray(),
    geoms_friction_rolling: qd.types.ndarray(),
    geoms_sol_params: qd.types.ndarray(),
    geoms_data: qd.types.ndarray(),
    geoms_is_convex: qd.types.ndarray(),
    geoms_needs_coup: qd.types.ndarray(),
    geoms_contype: qd.types.ndarray(),
    geoms_conaffinity: qd.types.ndarray(),
    geoms_coup_softness: qd.types.ndarray(),
    geoms_coup_friction: qd.types.ndarray(),
    geoms_coup_restitution: qd.types.ndarray(),
    geoms_is_fixed: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    n_geoms = geoms_pos.shape[0]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_g in range(n_geoms):
        for i in qd.static(range(3)):
            dyn_info.geoms.pos[i_g][i] = geoms_pos[i_g, i]
            dyn_info.geoms.center[i_g][i] = geoms_center[i_g, i]

        for i in qd.static(range(4)):
            dyn_info.geoms.quat[i_g][i] = geoms_quat[i_g, i]

        for i in qd.static(range(7)):
            dyn_info.geoms.data[i_g][i] = geoms_data[i_g, i]
            dyn_info.geoms.sol_params[i_g][i] = geoms_sol_params[i_g, i]

        dyn_info.geoms.vert_start[i_g] = geoms_vert_start[i_g]
        dyn_info.geoms.vert_end[i_g] = geoms_vert_end[i_g]

        dyn_info.geoms.face_start[i_g] = geoms_face_start[i_g]
        dyn_info.geoms.face_end[i_g] = geoms_face_end[i_g]

        dyn_info.geoms.edge_start[i_g] = geoms_edge_start[i_g]
        dyn_info.geoms.edge_end[i_g] = geoms_edge_end[i_g]
        dyn_info.geoms.n_edges[i_g] = geoms_edge_end[i_g] - geoms_edge_start[i_g]

        dyn_info.geoms.verts_state_start[i_g] = geoms_verts_state_start[i_g]

        dyn_info.geoms.link_idx[i_g] = geoms_link_idx[i_g]
        dyn_info.geoms.type[i_g] = geoms_type[i_g]
        dyn_info.geoms.friction[i_g] = geoms_friction[i_g]
        dyn_info.geoms.friction_torsional[i_g] = geoms_friction_torsional[i_g]
        dyn_info.geoms.friction_rolling[i_g] = geoms_friction_rolling[i_g]

        dyn_info.geoms.is_convex[i_g] = geoms_is_convex[i_g]
        dyn_info.geoms.needs_coup[i_g] = geoms_needs_coup[i_g]
        dyn_info.geoms.contype[i_g] = geoms_contype[i_g]
        dyn_info.geoms.conaffinity[i_g] = geoms_conaffinity[i_g]

        dyn_info.geoms.coup_softness[i_g] = geoms_coup_softness[i_g]
        dyn_info.geoms.coup_friction[i_g] = geoms_coup_friction[i_g]
        dyn_info.geoms.coup_restitution[i_g] = geoms_coup_restitution[i_g]

        dyn_info.geoms.is_fixed[i_g] = geoms_is_fixed[i_g]

        # Compute the corners of the AABB of the geom in its own frame (geoms_AABB0).
        # Beware the ordering the this corners is critical and MUST NOT be changed as this order is used elsewhere in
        # the codebase, e.g. overlap estimation between two convex geometries using there bounding boxes. For
        # primitives, use exact analytical AABB bounds rather than tessellated mesh vertices, which are inscribed in
        # the true surface. Using the mesh AABB would shrink the box and cause broadphase to false-negative shallow
        # penetrations.
        aabb_min = gu.qd_vec3(qd.math.inf)
        aabb_max = gu.qd_vec3(-qd.math.inf)
        geom_type = geoms_type[i_g]
        if geom_type == gs.GEOM_TYPE.SPHERE:
            radius = geoms_data[i_g, 0]
            aabb_min = qd.Vector([-radius, -radius, -radius], dt=gs.qd_float)
            aabb_max = qd.Vector([radius, radius, radius], dt=gs.qd_float)
        elif geom_type == gs.GEOM_TYPE.ELLIPSOID:
            radius_x = geoms_data[i_g, 0]
            radius_y = geoms_data[i_g, 1]
            radius_z = geoms_data[i_g, 2]
            aabb_min = qd.Vector([-radius_x, -radius_y, -radius_z], dt=gs.qd_float)
            aabb_max = qd.Vector([radius_x, radius_y, radius_z], dt=gs.qd_float)
        elif geom_type == gs.GEOM_TYPE.CAPSULE:
            radius = geoms_data[i_g, 0]
            half_length = 0.5 * geoms_data[i_g, 1]
            aabb_min = qd.Vector([-radius, -radius, -(half_length + radius)], dt=gs.qd_float)
            aabb_max = qd.Vector([radius, radius, half_length + radius], dt=gs.qd_float)
        elif geom_type == gs.GEOM_TYPE.CYLINDER:
            radius = geoms_data[i_g, 0]
            half_length = 0.5 * geoms_data[i_g, 1]
            aabb_min = qd.Vector([-radius, -radius, -half_length], dt=gs.qd_float)
            aabb_max = qd.Vector([radius, radius, half_length], dt=gs.qd_float)
        else:
            for i_v in range(geoms_vert_start[i_g], geoms_vert_end[i_g]):
                aabb_min = qd.min(aabb_min, dyn_info.verts.init_pos[i_v])
                aabb_max = qd.max(aabb_max, dyn_info.verts.init_pos[i_v])
        rigid_info.geoms_AABB0[i_g, 0] = qd.Vector([aabb_min[0], aabb_min[1], aabb_min[2]], dt=gs.qd_float)
        rigid_info.geoms_AABB0[i_g, 1] = qd.Vector([aabb_min[0], aabb_min[1], aabb_max[2]], dt=gs.qd_float)
        rigid_info.geoms_AABB0[i_g, 2] = qd.Vector([aabb_min[0], aabb_max[1], aabb_min[2]], dt=gs.qd_float)
        rigid_info.geoms_AABB0[i_g, 3] = qd.Vector([aabb_min[0], aabb_max[1], aabb_max[2]], dt=gs.qd_float)
        rigid_info.geoms_AABB0[i_g, 4] = qd.Vector([aabb_max[0], aabb_min[1], aabb_min[2]], dt=gs.qd_float)
        rigid_info.geoms_AABB0[i_g, 5] = qd.Vector([aabb_max[0], aabb_min[1], aabb_max[2]], dt=gs.qd_float)
        rigid_info.geoms_AABB0[i_g, 6] = qd.Vector([aabb_max[0], aabb_max[1], aabb_min[2]], dt=gs.qd_float)
        rigid_info.geoms_AABB0[i_g, 7] = qd.Vector([aabb_max[0], aabb_max[1], aabb_max[2]], dt=gs.qd_float)

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_g, i_b in qd.ndrange(
        *dyn_state.geoms.friction_ratio.shape, axes=qd.static(eoa(dyn_state.geoms.friction_ratio))
    ):
        dyn_state.geoms.friction_ratio[i_g, i_b] = 1.0


@qd.kernel(fastcache=True)
def kernel_init_entity_fields(
    entities_dof_start: qd.types.ndarray(),
    entities_dof_end: qd.types.ndarray(),
    entities_link_start: qd.types.ndarray(),
    entities_link_end: qd.types.ndarray(),
    entities_geom_start: qd.types.ndarray(),
    entities_geom_end: qd.types.ndarray(),
    entities_gravity_compensation: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    n_entities = entities_dof_start.shape[0]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_e in range(n_entities):
        dyn_info.entities.dof_start[i_e] = entities_dof_start[i_e]
        dyn_info.entities.dof_end[i_e] = entities_dof_end[i_e]
        dyn_info.entities.n_dofs[i_e] = entities_dof_end[i_e] - entities_dof_start[i_e]

        dyn_info.entities.link_start[i_e] = entities_link_start[i_e]
        dyn_info.entities.link_end[i_e] = entities_link_end[i_e]

        dyn_info.entities.geom_start[i_e] = entities_geom_start[i_e]
        dyn_info.entities.geom_end[i_e] = entities_geom_end[i_e]

        dyn_info.entities.gravity_compensation[i_e] = entities_gravity_compensation[i_e]

    if qd.static(rigid_config.use_hibernation):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_e, i_b in qd.ndrange(
            *dyn_state.entities.is_hibernated.shape, axes=qd.static(eoa(dyn_state.entities.is_hibernated))
        ):
            dyn_state.entities.is_hibernated[i_e, i_b] = False


@qd.kernel(fastcache=True)
def kernel_init_equality_fields(
    equalities_eq_obj1id: qd.types.ndarray(),
    equalities_eq_obj2id: qd.types.ndarray(),
    equalities_eq_data: qd.types.ndarray(),
    equalities_eq_type: qd.types.ndarray(),
    equalities_sol_params: qd.types.ndarray(),
    # Quadrants variables
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    n_equalities = equalities_eq_obj1id.shape[0]
    B = dyn_info.equalities.eq_obj1id.shape[1]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_eq, i_b in qd.ndrange(n_equalities, B, axes=qd.static(eoa(dyn_info.equalities.eq_obj1id))):
        dyn_info.equalities.eq_obj1id[i_eq, i_b] = equalities_eq_obj1id[i_eq]
        dyn_info.equalities.eq_obj2id[i_eq, i_b] = equalities_eq_obj2id[i_eq]
        dyn_info.equalities.eq_type[i_eq, i_b] = equalities_eq_type[i_eq]
        for i in range(equalities_eq_data.shape[1]):
            dyn_info.equalities.eq_data[i_eq, i_b][i] = equalities_eq_data[i_eq, i]
        for i in qd.static(range(7)):
            dyn_info.equalities.sol_params[i_eq, i_b][i] = equalities_sol_params[i_eq, i]


# --------------------------------------------------------------------------------------
# External force kernels
# --------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def kernel_apply_links_external_wrench(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    force: qd.types.ndarray(),
    torque: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_config: qd.template(),
    ref: qd.template(),
    local: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l_, i_b_ in qd.ndrange(
        links_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.cfrc_input_vel))
    ):
        force_i = qd.Vector([force[i_b_, i_l_, 0], force[i_b_, i_l_, 1], force[i_b_, i_l_, 2]], dt=gs.qd_float)
        torque_i = qd.Vector([torque[i_b_, i_l_, 0], torque[i_b_, i_l_, 1], torque[i_b_, i_l_, 2]], dt=gs.qd_float)
        func_apply_link_external_wrench(
            links_idx[i_l_],
            envs_idx[i_b_],
            qd.Vector.zero(gs.qd_float, 3),
            force_i,
            torque_i,
            dyn_state,
            ref,
            local,
            has_pos=False,
        )


@qd.kernel(fastcache=True)
def kernel_apply_links_external_wrench_at_pos(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    pos: qd.types.ndarray(),
    force: qd.types.ndarray(),
    torque: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_config: qd.template(),
    ref: qd.template(),
    local: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l_, i_b_ in qd.ndrange(
        links_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.cfrc_input_vel))
    ):
        pos_i = qd.Vector([pos[i_b_, i_l_, 0], pos[i_b_, i_l_, 1], pos[i_b_, i_l_, 2]], dt=gs.qd_float)
        force_i = qd.Vector([force[i_b_, i_l_, 0], force[i_b_, i_l_, 1], force[i_b_, i_l_, 2]], dt=gs.qd_float)
        torque_i = qd.Vector([torque[i_b_, i_l_, 0], torque[i_b_, i_l_, 1], torque[i_b_, i_l_, 2]], dt=gs.qd_float)
        func_apply_link_external_wrench(
            links_idx[i_l_], envs_idx[i_b_], pos_i, force_i, torque_i, dyn_state, ref, local, has_pos=True
        )


@qd.func
def func_add_external_wrench(
    i_l: int,
    i_b: int,
    pos: qd.types.vector(3),
    force: qd.types.vector(3),
    torque: qd.types.vector(3),
    links_state: LinksState,
    is_exact: qd.template(),
):
    """
    Apply a force at a point of a rigid link and a couple, their reaction on another solver.

    With `is_exact`, the force and its torque add to the exact sums of the link, whatever the order of the terms, which
    kernel_flush_external_wrenches adds to the link at the end of the substep (see LinksState). Otherwise, they
    add to the external wrench of the link directly, which the variant of a kernel that autodiff reverses requires, since
    the reversal reads the adjoint of the external wrench of the link and not that of its sums.
    """
    moment = torque + (pos - links_state.root_COM[i_l, i_b]).cross(force)
    if qd.static(is_exact):
        # A runtime loop over the components keeps a single inlined copy of the bin updates
        for i in range(6):
            term = gs.qd_float(0.0)
            if i < 3:
                term = -moment[i % 3]
            else:
                term = -force[i % 3]
            func_exact_sum_add(6 * i_l + i, i_b, term, links_state.cfrc_external_sums)
    else:
        qd.atomic_sub(links_state.cfrc_external_ang[i_l, i_b], moment)
        qd.atomic_sub(links_state.cfrc_external_vel[i_l, i_b], force)


@no_grad
@qd.kernel(fastcache=True)
def kernel_flush_external_wrenches(links_state: LinksState):
    """Add the exact sums of the external wrenches of the links to them, and empty the sums for the next substep."""
    for i_l, i_b in qd.ndrange(*links_state.pos.shape):
        frc_ang = qd.Vector.zero(gs.qd_float, 3)
        frc_vel = qd.Vector.zero(gs.qd_float, 3)
        # A runtime loop over the components keeps a single inlined copy of the bin reads
        for i in range(6):
            term = func_exact_sum_take(6 * i_l + i, i_b, links_state.cfrc_external_sums)
            if i < 3:
                frc_ang[i % 3] = term
            else:
                frc_vel[i % 3] = term
        links_state.cfrc_external_ang[i_l, i_b] = links_state.cfrc_external_ang[i_l, i_b] + frc_ang
        links_state.cfrc_external_vel[i_l, i_b] = links_state.cfrc_external_vel[i_l, i_b] + frc_vel


@qd.kernel(fastcache=True)
def kernel_wake_up_coupled_links(
    dyn_state: DynState,
    island_state: IslandState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """
    Wake the hibernated islands of links holding a pending coupling force.

    Couplers accumulate forces into cfrc_external_* directly, bypassing the wake-aware public force API, while
    forward dynamics only consumes the forces of awake entities before clearing the field. Waking the receiving
    islands before the forces are consumed keeps hibernated links responsive to the other solvers and preserves
    the momentum exchange whose opposite half has already been applied on the coupled side.
    """
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_l, i_b in qd.ndrange(
        *dyn_state.links.is_hibernated.shape, axes=qd.static(eoa(dyn_state.links.is_hibernated))
    ):
        if (
            dyn_state.links.cfrc_external_vel[i_l, i_b].norm_sqr() > 0
            or dyn_state.links.cfrc_external_ang[i_l, i_b].norm_sqr() > 0
        ):
            func_wake_up_island(i_l, i_b, dyn_state, island_state, dyn_info, rigid_info, rigid_config)


@qd.func
def func_apply_link_external_wrench(
    i_l: int,
    i_b: int,
    pos: qd.types.vector(3),
    force: qd.types.vector(3),
    torque: qd.types.vector(3),
    dyn_state: DynState,
    ref: qd.template(),
    local: qd.template(),
    has_pos: qd.template(),
):
    # The generalized force is expressed about the root COM, so a linear force adds the moment of the arm going from
    # the root COM to its application point, while a torque is a free couple.
    arm = qd.Vector.zero(gs.qd_float, 3)
    force_world = force
    torque_world = torque
    offset_world = pos
    if qd.static(ref == gs.link_ref_frame.link_COM):
        if qd.static(local):
            inertial_quat = dyn_state.links.inertial_quat[i_l, i_b]
            force_world = gu.qd_transform_by_quat(force, inertial_quat)
            torque_world = gu.qd_transform_by_quat(torque, inertial_quat)
            if qd.static(has_pos):
                offset_world = gu.qd_transform_by_quat(pos, inertial_quat)
        arm = dyn_state.links.inertial_pos[i_l, i_b]
    if qd.static(ref == gs.link_ref_frame.link_origin):
        if qd.static(local):
            quat = dyn_state.links.quat[i_l, i_b]
            force_world = gu.qd_transform_by_quat(force, quat)
            torque_world = gu.qd_transform_by_quat(torque, quat)
            if qd.static(has_pos):
                offset_world = gu.qd_transform_by_quat(pos, quat)
        arm = dyn_state.links.pos[i_l, i_b] - dyn_state.links.root_COM[i_l, i_b]
    if qd.static(has_pos):
        # A local point is an offset from the reference frame origin, whose own arm has just been computed, while a
        # world point already locates the application point and makes the reference frame irrelevant.
        if qd.static(local):
            arm = arm + offset_world
        else:
            arm = pos - dyn_state.links.root_COM[i_l, i_b]

    # The same link may come several times in one call, the wrenches then adding up
    qd.atomic_sub(dyn_state.links.cfrc_input_vel[i_l, i_b], force_world)
    qd.atomic_sub(dyn_state.links.cfrc_input_ang[i_l, i_b], torque_world + arm.cross(force_world))


@qd.func
def func_clear_external_force(dyn_state: DynState, rigid_config: qd.template()):
    # Every link, a sleeping one included: a wrench wakes the link it is applied to, so a sleeper carries none
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(
        *dyn_state.links.cfrc_input_ang.shape, axes=qd.static(eoa(dyn_state.links.cfrc_input_ang))
    ):
        dyn_state.links.cfrc_input_ang[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
        dyn_state.links.cfrc_input_vel[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)


# --------------------------------------------------------------------------------------
# Render transform kernels
# --------------------------------------------------------------------------------------


@qd.func
def func_atomic_add_if(I, value, field: qd.Tensor, cond: qd.template()):
    if qd.static(cond):
        qd.atomic_add(field[I], value)
    return value


@qd.func
def func_add_safe_backward(I, value, field: qd.Tensor, cond: qd.template()):
    # Use (expensive) atomic add in backward for differentiability -- when there is race condition on the field to
    # write, use atomic add directly. For reference, see official Quadrants documentation:
    # https://docs.taichi-lang.org/docs/differentiable_programming#global-data-access-rules
    if qd.static(cond):
        qd.atomic_add(field[I], value)
    else:
        field[I] = field[I] + value


@qd.func
def func_read_field_if(I, value, field: qd.Tensor, cond: qd.template()):
    return field[I] if qd.static(cond) else value


@qd.func
def func_write_field_if(I, value, field: qd.Tensor, cond: qd.template()):
    if qd.static(cond):
        field[I] = value
    return value


@qd.func
def func_write_and_read_field_if(I, value, field: qd.Tensor, cond: qd.template()):
    if qd.static(cond):
        field[I] = value
    return field[I] if qd.static(cond) else value


@qd.kernel(fastcache=True)
def kernel_clear_external_force(dyn_state: DynState, rigid_config: qd.template()):
    func_clear_external_force(dyn_state, rigid_config)


@qd.func
def func_list_range_start(items_idx: qd.Tensor, i_item_start: int, i_item_end: int, i_b: int):
    """First index of the ascending index list items_idx[i_item_start:i_item_end] of one env when its indices are
    consecutive, -1 otherwise (0 for an empty slice).

    A sweep over a consecutive slice indexes its items directly, see func_list_item. The row list ascends by
    construction, and the dof list only where dof_range_start (rigid/data.py) says so, since the CPU skyline path
    reorders it.
    """
    i_item_range_start = 0
    if i_item_end > i_item_start:
        i_item_range_start = items_idx[i_item_start, i_b]
        if items_idx[i_item_end - 1, i_b] - i_item_range_start + 1 != i_item_end - i_item_start:
            i_item_range_start = -1
    return i_item_range_start


@qd.func
def func_list_item(items_idx: qd.Tensor, i_item_: int, i_item_start: int, i_item_range_start: int, i_b: int):
    """Item at position i_item_ of the slice of the index list items_idx starting at i_item_start, of one env: the
    offset from ``i_item_range_start`` of a consecutive slice (see func_list_range_start), the list entry otherwise."""
    i_item = i_item_range_start + i_item_
    if i_item_range_start < 0:
        i_item = items_idx[i_item_start + i_item_, i_b]
    return i_item
