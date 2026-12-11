"""
Rigid solver control, getter, and setter kernel functions.

This module contains Quadrants kernel functions for controlling rigid body simulations, including state
getters/setters, link position/quaternion manipulation, DOF control, and drone-specific operations.

These functions are used by the RigidSolver class to interface with the Quadrants
data structures for rigid body dynamics simulation.
"""

from enum import IntEnum

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.collider.data import ColliderState
from genesis.engine.solvers.rigid.constraint.data import ConstraintState
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.utils.data import eoa

from .forward_dynamics import func_refresh_links_invweight_and_meaninertia
from .misc import func_apply_link_external_wrench, func_equality_links, func_wakeup_island


class CONSTRAINT_TYPE(IntEnum):
    """Which sol_params table a solver-parameter setter targets."""

    GEOM = 0
    JOINT = 1
    EQUALITY = 2


@qd.kernel(fastcache=True)
def kernel_set_links_pos(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    pos: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_l_, i_b_ in qd.ndrange(links_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))):
        i_b = envs_idx[i_b_]
        i_l = links_idx[i_l_]
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l

        i_fr = dyn_info.links.fixed_root_idx[I_l]
        if i_fr != -1:
            for i in qd.static(range(3)):
                dyn_state.fixed_roots.pos[i_fr, i_b][i] = pos[i_b_, i_l_, i]
        else:
            i_q_start = dyn_info.links.q_start[I_l]
            for i in qd.static(range(3)):
                rigid_info.qpos[i_q_start + i, i_b] = pos[i_b_, i_l_, i]


@qd.kernel(fastcache=True)
def kernel_wake_up_entities_by_links(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Wake up the entities owning the specified links, along with the other entities of their hibernated islands.

    Waking up the whole island is necessary to clear its daisy-chain links, which would otherwise keep re-connecting
    the woken entities to their previous islands at the next island partition build."""
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_l_, i_b_ in qd.ndrange(
        links_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.is_hibernated))
    ):
        i_b = envs_idx[i_b_]
        i_l = links_idx[i_l_]
        if dyn_state.links.is_hibernated[i_l, i_b]:
            func_wakeup_island(
                constraint_state.island.links_island_idx[i_l, i_b],
                i_b,
                dyn_state,
                constraint_state,
                dyn_info,
                rigid_info,
                rigid_config,
            )


@qd.kernel(fastcache=True)
def kernel_wake_up_entities_held_by_links(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    collider_state: ColliderState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Wake up the hibernated islands resting on or constrained to the specified links.

    A fixed link never sleeps, so moving it wakes nothing by itself, while the links it holds would stay asleep where
    it was. They are found through the contacts a sleeper keeps (see n_contacts_hibernated in collider/data.py) and the
    equality constraints.
    """
    n_links = rigid_info.links_tree_idx.shape[0]
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        n_contacts_hibernated = collider_state.n_contacts_hibernated[i_b]
        for i_edge in range(n_contacts_hibernated + constraint_state.qd_n_equalities[i_b]):
            i_l1 = -1
            i_l2 = -1
            if i_edge < n_contacts_hibernated:
                i_c = collider_state.contact_sort_idx[i_edge, i_b]
                i_l1 = collider_state.contact_data.link_a_idx[i_c, i_b]
                i_l2 = collider_state.contact_data.link_b_idx[i_c, i_b]
            else:
                i_l1, i_l2 = func_equality_links(i_edge - n_contacts_hibernated, i_b, n_links, dyn_info, rigid_config)
            for i_l_ in range(links_idx.shape[0]):
                i_l = links_idx[i_l_]
                i_l_sleeper = -1
                if i_l1 == i_l:
                    i_l_sleeper = i_l2
                elif i_l2 == i_l:
                    i_l_sleeper = i_l1
                if i_l_sleeper >= 0:
                    if dyn_state.links.is_hibernated[i_l_sleeper, i_b]:
                        i_island = constraint_state.island.links_island_idx[i_l_sleeper, i_b]
                        func_wakeup_island(
                            i_island, i_b, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config
                        )


@qd.kernel(fastcache=True)
def kernel_wake_up_entities_by_dofs(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Wake up the component-island owning each specified DOF, so writing a sleeping link's position or velocity
    revives it (and clears its daisy chain) rather than being silently dropped. The by-DOF analogue of
    kernel_wake_up_entities_by_links, used by the DOF-level state setters."""
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_d_, i_b_ in qd.ndrange(
        dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.dofs.is_hibernated))
    ):
        i_b = envs_idx[i_b_]
        i_d = dofs_idx[i_d_]

        if dyn_state.dofs.is_hibernated[i_d, i_b]:
            func_wakeup_island(
                constraint_state.island.dofs_island_idx[i_d, i_b],
                i_b,
                dyn_state,
                constraint_state,
                dyn_info,
                rigid_info,
                rigid_config,
            )


@qd.kernel(fastcache=True)
def kernel_wake_up_entities_by_qs(
    qs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Wake up the entities owning the specified generalized coordinates (qs), located via the link whose q-range
    contains each qs. The by-qs analogue of kernel_wake_up_entities_by_links, used by set_qpos."""
    n_links = dyn_info.links.q_start.shape[0]
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_q_, i_b_ in qd.ndrange(
        qs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.is_hibernated))
    ):
        i_b = envs_idx[i_b_]
        i_q = qs_idx[i_q_]
        for i_l in range(n_links):
            I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
            if dyn_info.links.q_start[I_l] <= i_q and i_q < dyn_info.links.q_end[I_l]:
                if dyn_state.links.is_hibernated[i_l, i_b]:
                    func_wakeup_island(
                        constraint_state.island.links_island_idx[i_l, i_b],
                        i_b,
                        dyn_state,
                        constraint_state,
                        dyn_info,
                        rigid_info,
                        rigid_config,
                    )


@qd.kernel(fastcache=True)
def kernel_set_links_quat(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    quat: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_l_, i_b_ in qd.ndrange(links_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.quat))):
        i_b = envs_idx[i_b_]
        i_l = links_idx[i_l_]
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l

        i_fr = dyn_info.links.fixed_root_idx[I_l]
        if i_fr != -1:
            for i in qd.static(range(4)):
                dyn_state.fixed_roots.quat[i_fr, i_b][i] = quat[i_b_, i_l_, i]
        else:
            i_q_start = dyn_info.links.q_start[I_l]
            for i in qd.static(range(4)):
                rigid_info.qpos[i_q_start + i + 3, i_b] = quat[i_b_, i_l_, i]


@qd.func
def func_set_link_mass(
    i_l: int,
    i_b: int,
    inertial_mass: float,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
    is_inertia_scaled: qd.template(),
):
    """Set the mass of one link, scaling its inertia by the same factor if requested."""
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    if qd.static(is_inertia_scaled):
        ratio = inertial_mass / dyn_info.links.inertial_mass[I_l]
        for i, j in qd.static(qd.ndrange(3, 3)):
            dyn_info.links.inertial_i[I_l][i, j] = dyn_info.links.inertial_i[I_l][i, j] * ratio
    dyn_info.links.inertial_mass[I_l] = inertial_mass


@qd.func
def func_wakeup_links_island(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Wake up the constraint island of every hibernated link among those given, in every environment given."""
    if qd.static(rigid_config.use_hibernation):
        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_l_, i_b_ in qd.ndrange(
            links_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.is_hibernated))
        ):
            i_b = envs_idx[i_b_]
            i_l = links_idx[i_l_]
            if dyn_state.links.is_hibernated[i_l, i_b]:
                i_island = constraint_state.island.links_island_idx[i_l, i_b]
                func_wakeup_island(i_island, i_b, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_set_links_mass(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    mass: qd.types.ndarray(),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_inertia_scaled: qd.template(),
):
    # Waking here rather than from a kernel of its own: a setter that reaches a sleeping link is one launch, and the
    # inverse weights below are computed at the neutral configuration, which a sleeping link is not carried to.
    func_wakeup_links_island(links_idx, envs_idx, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)

    # Shared link info holds one value for every environment, so it is written once: scaling what is already there is
    # not idempotent, and a loop over the batch would apply the ratio once per environment.
    if qd.static(rigid_config.batch_links_info):
        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_l_, i_b_ in qd.ndrange(
            links_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.links.inertial_mass))
        ):
            func_set_link_mass(
                links_idx[i_l_], envs_idx[i_b_], mass[i_b_, i_l_], dyn_info, rigid_config, is_inertia_scaled
            )
    else:
        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_l_ in range(links_idx.shape[0]):
            func_set_link_mass(links_idx[i_l_], 0, mass[0, i_l_], dyn_info, rigid_config, is_inertia_scaled)

    # Each row and its solve are held as in kernel_refresh_invweight_and_meaninertia
    func_refresh_links_invweight_and_meaninertia(
        links_idx,
        envs_idx,
        constraint_state.grad,
        constraint_state.Mgrad,
        dyn_state,
        dyn_info,
        rigid_info,
        rigid_config,
        refresh_velocity=True,
    )


@qd.kernel(fastcache=True)
def kernel_set_links_COM(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    com: qd.types.ndarray(),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    func_wakeup_links_island(links_idx, envs_idx, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)

    # Shared link info holds one value for every environment, so it is written once. See kernel_set_links_mass.
    if qd.static(rigid_config.batch_links_info):
        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_l_, i_b_ in qd.ndrange(
            links_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.links.inertial_pos))
        ):
            for i in qd.static(range(3)):
                dyn_info.links.inertial_pos[links_idx[i_l_], envs_idx[i_b_]][i] = com[i_b_, i_l_, i]
    else:
        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_l_ in range(links_idx.shape[0]):
            for i in qd.static(range(3)):
                dyn_info.links.inertial_pos[links_idx[i_l_]][i] = com[0, i_l_, i]

    func_refresh_links_invweight_and_meaninertia(
        links_idx,
        envs_idx,
        constraint_state.grad,
        constraint_state.Mgrad,
        dyn_state,
        dyn_info,
        rigid_info,
        rigid_config,
        refresh_velocity=True,
    )


@qd.kernel(fastcache=True)
def kernel_set_links_inertia(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    inertia: qd.types.ndarray(),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    func_wakeup_links_island(links_idx, envs_idx, dyn_state, constraint_state, dyn_info, rigid_info, rigid_config)

    # Shared link info holds one value for every environment, so it is written once. See kernel_set_links_mass.
    if qd.static(rigid_config.batch_links_info):
        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_l_, i_b_ in qd.ndrange(
            links_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.links.inertial_i))
        ):
            for i, j in qd.static(qd.ndrange(3, 3)):
                dyn_info.links.inertial_i[links_idx[i_l_], envs_idx[i_b_]][i, j] = inertia[i_b_, i_l_, i, j]
    else:
        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_l_ in range(links_idx.shape[0]):
            for i, j in qd.static(qd.ndrange(3, 3)):
                dyn_info.links.inertial_i[links_idx[i_l_]][i, j] = inertia[0, i_l_, i, j]

    func_refresh_links_invweight_and_meaninertia(
        links_idx,
        envs_idx,
        constraint_state.grad,
        constraint_state.Mgrad,
        dyn_state,
        dyn_info,
        rigid_info,
        rigid_config,
        # An inertia moves no center of mass, so every velocity stands where it stood.
        refresh_velocity=False,
    )


@qd.kernel(fastcache=True)
def kernel_set_geoms_friction_ratio(
    geoms_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    friction_ratio: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_g_, i_b_ in qd.ndrange(
        geoms_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.geoms.friction_ratio))
    ):
        dyn_state.geoms.friction_ratio[geoms_idx[i_g_], envs_idx[i_b_]] = friction_ratio[i_b_, i_g_]


@qd.kernel(fastcache=True)
def kernel_set_qpos(
    qs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    qpos: qd.types.ndarray(),
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_q_, i_b_ in qd.ndrange(qs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(rigid_info.qpos))):
        rigid_info.qpos[qs_idx[i_q_], envs_idx[i_b_]] = qpos[i_b_, i_q_]


@qd.kernel(fastcache=True)
def kernel_set_global_sol_params(sol_params: qd.types.ndarray(), dyn_info: DynInfo, rigid_config: qd.template()):
    n_geoms = dyn_info.geoms.sol_params.shape[0]
    n_joints = dyn_info.joints.sol_params.shape[0]
    max_equalities = dyn_info.equalities.sol_params.shape[0]
    _B = dyn_info.equalities.sol_params.shape[1]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_g in range(n_geoms):
        for i in qd.static(range(7)):
            dyn_info.geoms.sol_params[i_g][i] = sol_params[i]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_j, i_b in qd.ndrange(n_joints, _B, axes=qd.static(eoa(dyn_info.joints.sol_params))):
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        for i in qd.static(range(7)):
            dyn_info.joints.sol_params[I_j][i] = sol_params[i]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_eq, i_b in qd.ndrange(max_equalities, _B, axes=qd.static(eoa(dyn_info.equalities.sol_params))):
        for i in qd.static(range(7)):
            dyn_info.equalities.sol_params[i_eq, i_b][i] = sol_params[i]


@qd.kernel(fastcache=True)
def kernel_set_sol_params(
    inputs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    sol_params: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
    constraint_type: qd.template(),
):
    if qd.static(constraint_type == CONSTRAINT_TYPE.GEOM):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_g_ in range(inputs_idx.shape[0]):
            for i in qd.static(range(7)):
                dyn_info.geoms.sol_params[inputs_idx[i_g_]][i] = sol_params[i_g_, i]
    if qd.static(constraint_type == CONSTRAINT_TYPE.JOINT):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        if qd.static(rigid_config.batch_joints_info):
            for i_j_, i_b_ in qd.ndrange(
                inputs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.joints.sol_params))
            ):
                for i in qd.static(range(7)):
                    dyn_info.joints.sol_params[inputs_idx[i_j_], envs_idx[i_b_]][i] = sol_params[i_b_, i_j_, i]
        else:
            for i_j_ in range(inputs_idx.shape[0]):
                for i in qd.static(range(7)):
                    dyn_info.joints.sol_params[inputs_idx[i_j_]][i] = sol_params[i_j_, i]
    if qd.static(constraint_type == CONSTRAINT_TYPE.EQUALITY):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_eq_, i_b_ in qd.ndrange(
            inputs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.equalities.sol_params))
        ):
            for i in qd.static(range(7)):
                dyn_info.equalities.sol_params[inputs_idx[i_eq_], envs_idx[i_b_]][i] = sol_params[i_b_, i_eq_, i]


@qd.kernel(fastcache=True)
def kernel_set_dofs_kp(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    kp: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    if qd.static(rigid_config.batch_dofs_info):
        for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.dofs.act_gain))):
            dyn_info.dofs.act_gain[dofs_idx[i_d_], envs_idx[i_b_]] = kp[i_b_, i_d_]
            dyn_info.dofs.act_bias[dofs_idx[i_d_], envs_idx[i_b_]][0] = 0.0
            dyn_info.dofs.act_bias[dofs_idx[i_d_], envs_idx[i_b_]][1] = -kp[i_b_, i_d_]
    else:
        for i_d_ in range(dofs_idx.shape[0]):
            dyn_info.dofs.act_gain[dofs_idx[i_d_]] = kp[i_d_]
            dyn_info.dofs.act_bias[dofs_idx[i_d_]][0] = 0.0
            dyn_info.dofs.act_bias[dofs_idx[i_d_]][1] = -kp[i_d_]


@qd.kernel(fastcache=True)
def kernel_set_dofs_kv(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    kv: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    if qd.static(rigid_config.batch_dofs_info):
        for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.dofs.act_bias))):
            dyn_info.dofs.act_bias[dofs_idx[i_d_], envs_idx[i_b_]][2] = -kv[i_b_, i_d_]
    else:
        for i_d_ in range(dofs_idx.shape[0]):
            dyn_info.dofs.act_bias[dofs_idx[i_d_]][2] = -kv[i_d_]


@qd.kernel(fastcache=True)
def kernel_set_dofs_act_gain(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    act_gain: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    if qd.static(rigid_config.batch_dofs_info):
        for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.dofs.act_gain))):
            dyn_info.dofs.act_gain[dofs_idx[i_d_], envs_idx[i_b_]] = act_gain[i_b_, i_d_]
    else:
        for i_d_ in range(dofs_idx.shape[0]):
            dyn_info.dofs.act_gain[dofs_idx[i_d_]] = act_gain[i_d_]


@qd.kernel(fastcache=True)
def kernel_set_dofs_act_bias(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    bias0: qd.types.ndarray(),
    bias1: qd.types.ndarray(),
    bias2: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    if qd.static(rigid_config.batch_dofs_info):
        for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.dofs.act_bias))):
            dyn_info.dofs.act_bias[dofs_idx[i_d_], envs_idx[i_b_]][0] = bias0[i_b_, i_d_]
            dyn_info.dofs.act_bias[dofs_idx[i_d_], envs_idx[i_b_]][1] = bias1[i_b_, i_d_]
            dyn_info.dofs.act_bias[dofs_idx[i_d_], envs_idx[i_b_]][2] = bias2[i_b_, i_d_]
    else:
        for i_d_ in range(dofs_idx.shape[0]):
            dyn_info.dofs.act_bias[dofs_idx[i_d_]][0] = bias0[i_d_]
            dyn_info.dofs.act_bias[dofs_idx[i_d_]][1] = bias1[i_d_]
            dyn_info.dofs.act_bias[dofs_idx[i_d_]][2] = bias2[i_d_]


@qd.kernel(fastcache=True)
def kernel_set_dofs_force_range(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    lower: qd.types.ndarray(),
    upper: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    if qd.static(rigid_config.batch_dofs_info):
        for i_d_, i_b_ in qd.ndrange(
            dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.dofs.force_range))
        ):
            dyn_info.dofs.force_range[dofs_idx[i_d_], envs_idx[i_b_]][0] = lower[i_b_, i_d_]
            dyn_info.dofs.force_range[dofs_idx[i_d_], envs_idx[i_b_]][1] = upper[i_b_, i_d_]
    else:
        for i_d_ in range(dofs_idx.shape[0]):
            dyn_info.dofs.force_range[dofs_idx[i_d_]][0] = lower[i_d_]
            dyn_info.dofs.force_range[dofs_idx[i_d_]][1] = upper[i_d_]


@qd.kernel(fastcache=True)
def kernel_set_dofs_stiffness(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    stiffness: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    if qd.static(rigid_config.batch_dofs_info):
        for i_d_, i_b_ in qd.ndrange(
            dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.dofs.stiffness))
        ):
            dyn_info.dofs.stiffness[dofs_idx[i_d_], envs_idx[i_b_]] = stiffness[i_b_, i_d_]
    else:
        for i_d_ in range(dofs_idx.shape[0]):
            dyn_info.dofs.stiffness[dofs_idx[i_d_]] = stiffness[i_d_]


@qd.kernel(fastcache=True)
def kernel_set_dofs_armature(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    armature: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    if qd.static(rigid_config.batch_dofs_info):
        for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.dofs.armature))):
            dyn_info.dofs.armature[dofs_idx[i_d_], envs_idx[i_b_]] = armature[i_b_, i_d_]
    else:
        for i_d_ in range(dofs_idx.shape[0]):
            dyn_info.dofs.armature[dofs_idx[i_d_]] = armature[i_d_]


@qd.kernel(fastcache=True)
def kernel_set_dofs_damping(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    damping: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    if qd.static(rigid_config.batch_dofs_info):
        for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.dofs.damping))):
            dyn_info.dofs.damping[dofs_idx[i_d_], envs_idx[i_b_]] = damping[i_b_, i_d_]
    else:
        for i_d_ in range(dofs_idx.shape[0]):
            dyn_info.dofs.damping[dofs_idx[i_d_]] = damping[i_d_]


@qd.kernel(fastcache=True)
def kernel_set_dofs_frictionloss(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    frictionloss: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    if qd.static(rigid_config.batch_dofs_info):
        for i_d_, i_b_ in qd.ndrange(
            dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.dofs.frictionloss))
        ):
            dyn_info.dofs.frictionloss[dofs_idx[i_d_], envs_idx[i_b_]] = frictionloss[i_b_, i_d_]
    else:
        for i_d_ in range(dofs_idx.shape[0]):
            dyn_info.dofs.frictionloss[dofs_idx[i_d_]] = frictionloss[i_d_]


@qd.kernel(fastcache=True)
def kernel_set_dofs_limit(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    lower: qd.types.ndarray(),
    upper: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    if qd.static(rigid_config.batch_dofs_info):
        for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_info.dofs.limit))):
            dyn_info.dofs.limit[dofs_idx[i_d_], envs_idx[i_b_]][0] = lower[i_b_, i_d_]
            dyn_info.dofs.limit[dofs_idx[i_d_], envs_idx[i_b_]][1] = upper[i_b_, i_d_]
    else:
        for i_d_ in range(dofs_idx.shape[0]):
            dyn_info.dofs.limit[dofs_idx[i_d_]][0] = lower[i_d_]
            dyn_info.dofs.limit[dofs_idx[i_d_]][1] = upper[i_d_]


@qd.kernel(fastcache=True)
def kernel_set_dofs_velocity(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    velocity: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.dofs.vel))):
        dyn_state.dofs.vel[dofs_idx[i_d_], envs_idx[i_b_]] = velocity[i_b_, i_d_]


@qd.kernel(fastcache=True)
def kernel_set_dofs_zero_velocity(
    dofs_idx: qd.types.ndarray(), envs_idx: qd.types.ndarray(), dyn_state: DynState, rigid_config: qd.template()
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.dofs.vel))):
        dyn_state.dofs.vel[dofs_idx[i_d_], envs_idx[i_b_]] = 0.0


@qd.kernel(fastcache=True)
def kernel_set_dofs_position(
    is_dof_set: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    position: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """
    Write the configuration of the joint of each link from the positions of its dofs, when one of them is set.

    `position` holds the position of every dof in each of the environments, the current one for a dof not set, since
    the three rotation dofs of a free or spherical joint make one quaternion. The positions of the dofs themselves are
    derived from the configuration by forward kinematics.
    """
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b_ in qd.ndrange(
        dyn_info.links.dof_start.shape[0], envs_idx.shape[0], axes=qd.static(eoa(rigid_info.qpos))
    ):
        i_b = envs_idx[i_b_]
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        i_d_start = dyn_info.links.dof_start[I_l]
        i_d_end = dyn_info.links.dof_end[I_l]
        has_dof_set = False
        for i_d in range(i_d_start, i_d_end):
            if is_dof_set[i_d]:
                has_dof_set = True
        if has_dof_set:
            i_q_start = dyn_info.links.q_start[I_l]
            i_j = dyn_info.links.joint_start[I_l]
            I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
            joint_type = dyn_info.joints.type[I_j]
            if joint_type == gs.JOINT_TYPE.FREE:
                xyz = qd.Vector(
                    [
                        position[i_b_, i_d_start + 3 + 0],
                        position[i_b_, i_d_start + 3 + 1],
                        position[i_b_, i_d_start + 3 + 2],
                    ],
                    dt=gs.qd_float,
                )
                quat = gu.qd_xyz_to_quat(xyz)
                for i in qd.static(range(3)):
                    rigid_info.qpos[i_q_start + i, i_b] = position[i_b_, i_d_start + i]
                for i in qd.static(range(4)):
                    rigid_info.qpos[i_q_start + 3 + i, i_b] = quat[i]
            elif joint_type == gs.JOINT_TYPE.SPHERICAL:
                xyz = qd.Vector(
                    [position[i_b_, i_d_start + 0], position[i_b_, i_d_start + 1], position[i_b_, i_d_start + 2]],
                    dt=gs.qd_float,
                )
                quat = gu.qd_xyz_to_quat(xyz)
                for i in qd.static(range(4)):
                    rigid_info.qpos[i_q_start + i, i_b] = quat[i]
            else:
                # (gs.JOINT_TYPE.REVOLUTE, gs.JOINT_TYPE.PRISMATIC)
                for i_d_ in range(i_d_end - i_d_start):
                    i_q = i_q_start + i_d_
                    rigid_info.qpos[i_q, i_b] = rigid_info.qpos0[i_q, i_b] + position[i_b_, i_d_start + i_d_]


@qd.kernel(fastcache=True)
def kernel_control_dofs_force(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    force: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.dofs.ctrl_mode))):
        dyn_state.dofs.ctrl_mode[dofs_idx[i_d_], envs_idx[i_b_]] = gs.CTRL_MODE.FORCE
        dyn_state.dofs.ctrl_force[dofs_idx[i_d_], envs_idx[i_b_]] = force[i_b_, i_d_]


@qd.kernel(fastcache=True)
def kernel_control_dofs_velocity(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    velocity: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.dofs.ctrl_mode))):
        i_d = dofs_idx[i_d_]
        i_b = envs_idx[i_b_]

        dyn_state.dofs.ctrl_mode[i_d, i_b] = gs.CTRL_MODE.VELOCITY
        dyn_state.dofs.ctrl_vel[i_d, i_b] = velocity[i_b_, i_d_]


@qd.kernel(fastcache=True)
def kernel_control_dofs_position(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    position: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.dofs.ctrl_mode))):
        i_d = dofs_idx[i_d_]
        i_b = envs_idx[i_b_]

        dyn_state.dofs.ctrl_mode[i_d, i_b] = gs.CTRL_MODE.POSITION
        dyn_state.dofs.ctrl_pos[i_d, i_b] = position[i_b_, i_d_]
        dyn_state.dofs.ctrl_vel[i_d, i_b] = 0.0


@qd.kernel(fastcache=True)
def kernel_control_dofs_position_velocity(
    dofs_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    position: qd.types.ndarray(),
    velocity: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_d_, i_b_ in qd.ndrange(dofs_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.dofs.ctrl_mode))):
        i_d = dofs_idx[i_d_]
        i_b = envs_idx[i_b_]

        dyn_state.dofs.ctrl_mode[i_d, i_b] = gs.CTRL_MODE.POSITION
        dyn_state.dofs.ctrl_pos[i_d, i_b] = position[i_b_, i_d_]
        dyn_state.dofs.ctrl_vel[i_d, i_b] = velocity[i_b_, i_d_]


@qd.func
def func_link_offset_shift(
    i_l: int, i_b: int, links_offset_pos: qd.types.ndarray(), links_offset_quat: qd.types.ndarray(), dyn_state: DynState
):
    """World-frame displacement from the authored link origin to the internal one.

    The offset tensors carry a leading environment axis only when the offset is environment-specific.
    """
    I_l = [i_b, i_l] if qd.static(len(links_offset_pos.shape) == 3) else i_l
    offset_pos = qd.Vector.zero(gs.qd_float, 3)
    for i in qd.static(range(3)):
        offset_pos[i] = links_offset_pos[I_l, i]
    offset_quat = qd.Vector.zero(gs.qd_float, 4)
    for i in qd.static(range(4)):
        offset_quat[i] = links_offset_quat[I_l, i]
    authored_quat = gu.qd_transform_quat_by_quat(gu.qd_inv_quat(offset_quat), dyn_state.links.quat[i_l, i_b])
    return gu.qd_transform_by_quat(offset_pos, authored_quat)


@qd.kernel(fastcache=True)
def kernel_get_links_vel(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    tensor: qd.types.ndarray(),
    links_offset_pos: qd.types.ndarray(),
    links_offset_quat: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_config: qd.template(),
    ref: qd.template(),
    is_relative: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l_, i_b_ in qd.ndrange(links_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.cd_vel))):
        i_l = links_idx[i_l_]
        i_b = envs_idx[i_b_]

        # This is the velocity in world coordinates expressed at global com-position
        vel = dyn_state.links.cd_vel[i_l, i_b]  # entity's CoM

        # Translate to get the velocity expressed at a different position if necessary link-position
        if qd.static(ref == gs.link_ref_frame.link_COM):
            vel = vel + dyn_state.links.cd_ang[i_l, i_b].cross(dyn_state.links.inertial_pos[i_l, i_b])
        if qd.static(ref == gs.link_ref_frame.link_origin):
            cpos = dyn_state.links.pos[i_l, i_b] - dyn_state.links.root_COM[i_l, i_b]
            if qd.static(is_relative):
                cpos = cpos - func_link_offset_shift(i_l, i_b, links_offset_pos, links_offset_quat, dyn_state)
            vel = vel + dyn_state.links.cd_ang[i_l, i_b].cross(cpos)

        for i in qd.static(range(3)):
            tensor[i_b_, i_l_, i] = vel[i]


@qd.kernel(fastcache=True)
def kernel_get_links_acc(
    links_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    tensor: qd.types.ndarray(),
    links_offset_pos: qd.types.ndarray(),
    links_offset_quat: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_config: qd.template(),
    is_relative: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l_, i_b_ in qd.ndrange(links_idx.shape[0], envs_idx.shape[0], axes=qd.static(eoa(dyn_state.links.pos))):
        i_l = links_idx[i_l_]
        i_b = envs_idx[i_b_]

        # Compute links spatial acceleration expressed at links origin in world coordinates
        cpos = dyn_state.links.pos[i_l, i_b] - dyn_state.links.root_COM[i_l, i_b]
        if qd.static(is_relative):
            cpos = cpos - func_link_offset_shift(i_l, i_b, links_offset_pos, links_offset_quat, dyn_state)
        acc_ang = dyn_state.links.cacc_ang[i_l, i_b]
        acc_lin = dyn_state.links.cacc_lin[i_l, i_b] + acc_ang.cross(cpos)

        # Compute links classical linear acceleration expressed at links origin in world coordinates
        ang = dyn_state.links.cd_ang[i_l, i_b]
        vel = dyn_state.links.cd_vel[i_l, i_b] + ang.cross(cpos)
        acc_classic_lin = acc_lin + ang.cross(vel)

        for i in qd.static(range(3)):
            tensor[i_b_, i_l_, i] = acc_classic_lin[i]


@qd.kernel(fastcache=True)
def kernel_get_terrain_height(
    envs_idx: qd.types.ndarray(),
    i_l: qd.i32,
    xy_scale: float,
    positions: qd.types.ndarray(),
    height_field: qd.types.ndarray(),
    heights: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_config: qd.template(),
    tilt_tol: float,
    is_per_env: qd.template(),
):
    # For a normalized quaternion, qx^2 + qy^2 equals sin(tilt / 2)^2, independent of yaw
    tilt_sin_half = qd.sin(0.5 * tilt_tol)
    tilt_sin_half_sq = tilt_sin_half * tilt_sin_half
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_b_, i_p in qd.ndrange(*heights.shape):
        i_b = envs_idx[i_b_]
        i_b_pos = i_b_ if qd.static(is_per_env) else 0
        link_pos = dyn_state.links.pos[i_l, i_b]
        link_quat = dyn_state.links.quat[i_l, i_b]
        query_pos = qd.Vector([positions[i_b_pos, i_p, 0], positions[i_b_pos, i_p, 1], link_pos[2]], dt=gs.qd_float)
        local_pos = gu.qd_inv_transform_by_trans_quat(query_pos, link_pos, link_quat)
        hf_x = local_pos[0] / xy_scale
        hf_y = local_pos[1] / xy_scale
        i_hf_x_last = height_field.shape[0] - 1
        i_hf_y_last = height_field.shape[1] - 1

        is_valid = (
            link_quat[1] * link_quat[1] + link_quat[2] * link_quat[2] <= tilt_sin_half_sq
            and hf_x >= -1.0
            and hf_x <= i_hf_x_last + 1
            and hf_y >= -1.0
            and hf_y <= i_hf_y_last + 1
        )
        if is_valid:
            hf_x = qd.math.clamp(hf_x, 0.0, qd.cast(i_hf_x_last, gs.qd_float))
            hf_y = qd.math.clamp(hf_y, 0.0, qd.cast(i_hf_y_last, gs.qd_float))
            i_hf_x = qd.min(qd.cast(qd.floor(hf_x), gs.qd_int), i_hf_x_last - 1)
            i_hf_y = qd.min(qd.cast(qd.floor(hf_y), gs.qd_int), i_hf_y_last - 1)
            frac_x = hf_x - i_hf_x
            frac_y = hf_y - i_hf_y

            h_00 = height_field[i_hf_x, i_hf_y]
            h_10 = height_field[i_hf_x + 1, i_hf_y]
            h_01 = height_field[i_hf_x, i_hf_y + 1]
            h_11 = height_field[i_hf_x + 1, i_hf_y + 1]
            if frac_x + frac_y <= 1.0:
                heights[i_b_, i_p] = h_00 + frac_x * (h_10 - h_00) + frac_y * (h_01 - h_00) + link_pos[2]
            else:
                heights[i_b_, i_p] = (
                    h_11 + (1.0 - frac_y) * (h_10 - h_11) + (1.0 - frac_x) * (h_01 - h_11) + link_pos[2]
                )
        else:
            heights[i_b_, i_p] = qd.math.nan


@qd.kernel(fastcache=True)
def kernel_set_drone_rpm(
    propellers_link_idx: qd.types.ndarray(),
    kf: float,
    km: float,
    propellers_rpm: qd.types.ndarray(),
    propellers_spin: qd.types.ndarray(),
    dyn_state: DynState,
    rigid_config: qd.template(),
    invert: qd.template(),
):
    """
    Set the RPM of propellers of a drone entity.

    This method should only be called by drone entities.
    """
    n_propellers = propellers_link_idx.shape[0]
    _B = propellers_rpm.shape[0]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b in range(_B):
        for i_prop in range(n_propellers):
            i_l = propellers_link_idx[i_prop]

            force = qd.Vector([0.0, 0.0, propellers_rpm[i_b, i_prop] ** 2 * kf], dt=gs.qd_float)
            torque = qd.Vector(
                [0.0, 0.0, propellers_rpm[i_b, i_prop] ** 2 * km * propellers_spin[i_prop]], dt=gs.qd_float
            )
            if qd.static(invert):
                torque = -torque

            func_apply_link_external_wrench(
                i_l,
                i_b,
                qd.Vector.zero(gs.qd_float, 3),
                force,
                torque,
                dyn_state,
                ref=gs.link_ref_frame.link_COM,
                is_local=True,
                has_pos=False,
            )


@qd.kernel(fastcache=True)
def kernel_set_geom_friction(i_g: int, friction: float, dyn_info: DynInfo):
    dyn_info.geoms.friction[i_g] = friction


@qd.kernel(fastcache=True)
def kernel_set_geom_friction_torsional(i_g: int, friction_torsional: float, dyn_info: DynInfo):
    dyn_info.geoms.friction_torsional[i_g] = friction_torsional


@qd.kernel(fastcache=True)
def kernel_set_geom_friction_rolling(i_g: int, friction_rolling: float, dyn_info: DynInfo):
    dyn_info.geoms.friction_rolling[i_g] = friction_rolling


@qd.kernel(fastcache=True)
def kernel_set_geoms_friction(
    geoms_idx: qd.types.ndarray(), friction: qd.types.ndarray(), dyn_info: DynInfo, rigid_config: qd.template()
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_g_ in range(geoms_idx.shape[0]):
        dyn_info.geoms.friction[geoms_idx[i_g_]] = friction[i_g_]


@qd.kernel(fastcache=True)
def kernel_set_geoms_friction_torsional(
    geoms_idx: qd.types.ndarray(),
    friction_torsional: qd.types.ndarray(),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_g_ in range(geoms_idx.shape[0]):
        dyn_info.geoms.friction_torsional[geoms_idx[i_g_]] = friction_torsional[i_g_]


@qd.kernel(fastcache=True)
def kernel_set_geoms_friction_rolling(
    geoms_idx: qd.types.ndarray(), friction_rolling: qd.types.ndarray(), dyn_info: DynInfo, rigid_config: qd.template()
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_g_ in range(geoms_idx.shape[0]):
        dyn_info.geoms.friction_rolling[geoms_idx[i_g_]] = friction_rolling[i_g_]
