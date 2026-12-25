"""
Broad-phase collision detection functions.

The broad phase runs at two levels. The geoms of a link keep their relative pose, so the bounding boxes of the links are
swept first, either by sweep-and-prune or all-vs-all over the valid link pairs, and the geom pairs are then tested only
under the link pairs whose boxes overlap, spread over the geoms of the larger link.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import RIGID_ERROR_CODE, DynInfo, DynState, EqualitiesInfo, RigidInfo
from genesis.utils.data import eoa

from .contact import func_collider_clear_per_env, func_is_link_pair_hibernated
from .data import ColliderInfo, ColliderState
from .utils import func_is_geom_boxes_overlap


@qd.func
def func_is_link_pair_bound(i_la: int, i_lb: int, i_b: int, equalities_info: EqualitiesInfo, rigid_info: RigidInfo):
    """Return whether a dynamic weld or screw constraint holds two links in an environment.

    The geometries of two links held that way may overlap by design (a nut on its bolt), so that they do not collide.
    """
    is_bound = False
    i_eq_start = rigid_info.n_equalities[None]
    for i_eq in range(i_eq_start, i_eq_start + equalities_info.n_dynamic_constraints[i_b]):
        eq_type = equalities_info.eq_type[i_eq, i_b]
        if eq_type == gs.EQUALITY_TYPE.WELD or eq_type == gs.EQUALITY_TYPE.SCREW:
            i_l1 = equalities_info.eq_obj1id[i_eq, i_b]
            i_l2 = equalities_info.eq_obj2id[i_eq, i_b]
            if (i_l1 == i_la and i_l2 == i_lb) or (i_l1 == i_lb and i_l2 == i_la):
                is_bound = True
    return is_bound


@qd.func
def func_is_link_pair_collidable(
    i_la: int,
    i_lb: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Return whether the geoms of two links of a valid link pair may collide in an environment at this step.

    The link pair is dropped when a dynamic weld or screw constraint holds the two links (see func_is_link_pair_bound),
    and with hibernation when both links stand still.
    """
    is_valid = not func_is_link_pair_bound(i_la, i_lb, i_b, dyn_info.equalities, rigid_info)

    # A pair standing still keeps its contacts from the last awake solve (see func_collider_clear_per_env), and an awake
    # link striking either one is the only motion that reaches them.
    if qd.static(rigid_config.use_hibernation):
        if rigid_info.n_awake_dofs[i_b] < dyn_state.dofs.is_hibernated.shape[0]:
            if func_is_link_pair_hibernated(i_la, i_lb, i_b, dyn_state, dyn_info, rigid_config):
                is_valid = False

    return is_valid


@qd.func
def func_collision_clear(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    is_masked: qd.template(),
):
    """Clear the contacts and the broad link pairs of the active environments, and fit the bounding box of every link.

    The contact cache of the broad pairs of the last broad phase whose bounding boxes no longer overlap is cleared too.
    The narrow phase writes the cache of the broad pairs alone, so a pair holding a cached normal was a broad pair of
    the last broad phase. Clearing those that left the overlap makes a later re-contact cold, at a cost scaling with the
    broad pair count instead of the valid pair count. Every split of an environment reads its broad pairs, so their
    count is reset by the link sweep that follows.
    """
    B = collider_state.n_contacts.shape[0]
    n_links = dyn_info.links.geom_start.shape[0]
    max_broad_pairs = collider_state.broad_pairs_idx.shape[0]

    # The pairs and links of an env are shared out over splits so that the GPU cores are kept busy whatever the env
    # count, as in func_narrowphase_contact_0, the first split clearing the contacts of the env
    n_splits = qd.max((collider_config.n_gpu_cores + B - 1) // B, 1)
    qd.loop_config(name="collision_clear", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_split, i_b in qd.ndrange(n_splits, B, axes=qd.static(eoa(collider_state.links_aabb_min))):
        is_active = True
        if qd.static(is_masked):
            is_active = qd.cast(envs_mask[i_b], qd.u1)
        if is_active:
            if i_split == 0:
                func_collider_clear_per_env(i_b, dyn_state, collider_state, dyn_info, rigid_info, rigid_config)
                collider_state.n_broad_link_pairs[i_b] = 0
            if qd.static(not rigid_config.enable_mujoco_compatibility):
                n_pairs = qd.min(collider_state.n_broad_pairs[i_b], max_broad_pairs)
                for i_pair_ in range(i_split * n_pairs // n_splits, (i_split + 1) * n_pairs // n_splits):
                    i_ga = collider_state.broad_pairs_idx[i_pair_, i_b][0]
                    i_gb = collider_state.broad_pairs_idx[i_pair_, i_b][1]
                    if not func_is_geom_boxes_overlap(i_ga, i_gb, i_b, dyn_state, dyn_info, rigid_info):
                        i_pair = collider_info.geom_pair_idx[i_ga, i_gb]
                        collider_state.contact_cache.normal[i_pair, i_b] = qd.Vector.zero(gs.qd_float, 3)
                        collider_state.contact_cache.depth_bound[i_pair, i_b] = 0.0

            # The box of a link is the box of the link frame moved with the link, which bounds its geoms since their
            # pose in the link is fixed. A link carrying no geom in an environment gets an empty box, which overlaps
            # nothing.
            for i_l in range(i_split * n_links // n_splits, (i_split + 1) * n_links // n_splits):
                I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                aabb_min = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
                aabb_max = qd.Vector([-qd.math.inf, -qd.math.inf, -qd.math.inf], dt=gs.qd_float)
                if dyn_info.links.geom_start[I_l] < dyn_info.links.geom_end[I_l]:
                    # The bounding box of a rotated box spans its moved center plus or minus its half sizes rotated by
                    # |R|
                    l_quat = dyn_state.links.quat[i_l, i_b]
                    aabb0_center = 0.5 * (collider_info.links_aabb0_max[i_l] + collider_info.links_aabb0_min[i_l])
                    aabb0_half_size = 0.5 * (collider_info.links_aabb0_max[i_l] - collider_info.links_aabb0_min[i_l])
                    center = gu.qd_transform_by_trans_quat(aabb0_center, dyn_state.links.pos[i_l, i_b], l_quat)
                    half_size = qd.abs(gu.qd_quat_to_R(l_quat, rigid_info.EPS[None])) @ aabb0_half_size
                    aabb_min = center - half_size
                    aabb_max = center + half_size
                collider_state.links_aabb_min[i_l, i_b] = aabb_min
                collider_state.links_aabb_max[i_l, i_b] = aabb_max


@qd.func
def func_add_broad_link_pair(
    i_la: int,
    i_lb: int,
    i_b: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
):
    """Record a link pair as a broad link pair of an environment when it is valid and the boxes of its links overlap."""
    i_lp = collider_info.link_pair_idx[i_la, i_lb]
    if i_lp != -1:
        is_link_aabbs_overlapping = not (
            (collider_state.links_aabb_max[i_la, i_b] <= collider_state.links_aabb_min[i_lb, i_b]).any()
            or (collider_state.links_aabb_min[i_la, i_b] >= collider_state.links_aabb_max[i_lb, i_b]).any()
        )
        if is_link_aabbs_overlapping:
            if func_is_link_pair_collidable(i_la, i_lb, i_b, dyn_state, dyn_info, rigid_info, rigid_config):
                # The list holds every valid link pair, so it cannot overflow
                i_lp_ = qd.atomic_add(collider_state.n_broad_link_pairs[i_b], 1)
                collider_state.broad_link_pairs_idx[i_lp_, i_b] = i_lp


@qd.func
def _func_broad_phase_links_sap(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
    is_masked: qd.template(),
):
    """Find the link pairs of the active environments whose boxes overlap by sweep-and-prune (SAP) along the x axis.

    The link boxes are kept sorted from one call to the next, so the insertion sort runs in near linear time.
    """
    n_links, B = collider_state.active_links_idx.shape

    qd.loop_config(name="sweep_links", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(B):
        is_active = True
        if qd.static(is_masked):
            is_active = qd.cast(envs_mask[i_b], qd.u1)
        if is_active:
            # See func_collision_clear
            collider_state.n_broad_pairs[i_b] = 0
            if collider_state.is_first_time[i_b]:
                for i_l in range(n_links):
                    collider_state.sort_buffer.link_idx[2 * i_l, i_b] = i_l
                    collider_state.sort_buffer.is_max[2 * i_l, i_b] = False
                    collider_state.sort_buffer.link_idx[2 * i_l + 1, i_b] = i_l
                    collider_state.sort_buffer.is_max[2 * i_l + 1, i_b] = True
                collider_state.is_first_time[i_b] = False

            for i_l_ in range(2 * n_links):
                i_l = collider_state.sort_buffer.link_idx[i_l_, i_b]
                if collider_state.sort_buffer.is_max[i_l_, i_b]:
                    collider_state.sort_buffer.value[i_l_, i_b] = collider_state.links_aabb_max[i_l, i_b][0]
                else:
                    collider_state.sort_buffer.value[i_l_, i_b] = collider_state.links_aabb_min[i_l, i_b][0]

            # Insertion sort, whose complexity is near linear on the nearly sorted boxes of the last call
            for i_l_ in range(1, 2 * n_links):
                key_value = collider_state.sort_buffer.value[i_l_, i_b]
                is_key_max = collider_state.sort_buffer.is_max[i_l_, i_b]
                i_l_key = collider_state.sort_buffer.link_idx[i_l_, i_b]
                j_l_ = i_l_
                for _ in range(i_l_):
                    if key_value >= collider_state.sort_buffer.value[j_l_ - 1, i_b]:
                        break
                    collider_state.sort_buffer.value[j_l_, i_b] = collider_state.sort_buffer.value[j_l_ - 1, i_b]
                    collider_state.sort_buffer.is_max[j_l_, i_b] = collider_state.sort_buffer.is_max[j_l_ - 1, i_b]
                    collider_state.sort_buffer.link_idx[j_l_, i_b] = collider_state.sort_buffer.link_idx[j_l_ - 1, i_b]
                    j_l_ = j_l_ - 1
                collider_state.sort_buffer.value[j_l_, i_b] = key_value
                collider_state.sort_buffer.is_max[j_l_, i_b] = is_key_max
                collider_state.sort_buffer.link_idx[j_l_, i_b] = i_l_key

            # Sweep the sorted boxes, an opening box being tested against every box still open
            n_active = 0
            for i_l_ in range(2 * n_links):
                i_l = collider_state.sort_buffer.link_idx[i_l_, i_b]
                if not collider_state.sort_buffer.is_max[i_l_, i_b]:
                    for j_l_ in range(n_active):
                        j_l = collider_state.active_links_idx[j_l_, i_b]
                        func_add_broad_link_pair(
                            i_l, j_l, i_b, dyn_state, collider_state, dyn_info, rigid_info, collider_info, rigid_config
                        )
                    collider_state.active_links_idx[n_active, i_b] = i_l
                    n_active = n_active + 1
                else:
                    # The empty box of a link carrying no geom closes before it opens, so it is never found open
                    is_removed = False
                    for j_l_ in range(n_active):
                        if is_removed:
                            collider_state.active_links_idx[j_l_ - 1, i_b] = collider_state.active_links_idx[j_l_, i_b]
                        elif collider_state.active_links_idx[j_l_, i_b] == i_l:
                            is_removed = True
                    if is_removed:
                        n_active = n_active - 1


@qd.func
def _func_broad_phase_links_all_vs_all(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
    is_masked: qd.template(),
):
    """Find the link pairs of the active environments whose boxes overlap by testing every valid link pair in parallel."""
    B = collider_state.n_contacts.shape[0]
    n_valid_link_pairs = collider_info.n_valid_link_pairs[None]

    qd.loop_config(name="traverse_valid_links", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_lp, i_b in qd.ndrange(n_valid_link_pairs, B, axes=qd.static(eoa(dyn_state.geoms.pos))):
        is_active = True
        if qd.static(is_masked):
            is_active = qd.cast(envs_mask[i_b], qd.u1)
        if is_active:
            # See func_collision_clear. No geom pair is ever a broad pair when no link pair is valid.
            if i_lp == 0:
                collider_state.n_broad_pairs[i_b] = 0
            link_pair = collider_info.valid_link_pairs_idx[i_lp]
            func_add_broad_link_pair(
                link_pair[0],
                link_pair[1],
                i_b,
                dyn_state,
                collider_state,
                dyn_info,
                rigid_info,
                collider_info,
                rigid_config,
            )


@qd.func
def func_broad_phase_geoms(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    is_masked: qd.template(),
    errno: qd.Tensor,
):
    """Find the geom pairs whose boxes overlap under the candidate link pairs of the active environments.

    Splits the active candidate link pairs of each environment across parallel workers on GPU to saturate the device at
    any batch size, and splits the outer link geoms as well when few link pairs are valid at small batch sizes.
    """
    B = collider_state.n_contacts.shape[0]
    max_broad_pairs = collider_state.broad_pairs_idx.shape[0]
    n_splits = qd.max(qd.min((8 * collider_config.n_gpu_cores + B - 1) // B, max_broad_pairs), 1)
    qd.loop_config(name="traverse_link_pairs_geoms", serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_split, i_b in qd.ndrange(n_splits, B, axes=qd.static(eoa(collider_state.broad_pairs_idx))):
        is_active = True
        if qd.static(is_masked):
            is_active = qd.cast(envs_mask[i_b], qd.u1)
        if is_active:
            n_lp = collider_state.n_broad_link_pairs[i_b]
            if n_lp > 0:
                n_lp_splits = qd.min(n_splits, n_lp)
                n_g_splits = n_splits // n_lp_splits
                if i_split < n_lp_splits * n_g_splits:
                    i_lp_split, i_g_split = i_split // n_g_splits, i_split % n_g_splits
                    for i_lp_ in range(i_lp_split * n_lp // n_lp_splits, (i_lp_split + 1) * n_lp // n_lp_splits):
                        i_lp = collider_state.broad_link_pairs_idx[i_lp_, i_b]
                        link_pair = collider_info.valid_link_pairs_idx[i_lp]
                        i_l = link_pair[0]
                        j_l = link_pair[1]
                        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                        J_l = [j_l, i_b] if qd.static(rigid_config.batch_links_info) else j_l
                        i_g_start = dyn_info.links.geom_start[I_l]
                        i_g_end = dyn_info.links.geom_end[I_l]
                        j_g_start = dyn_info.links.geom_start[J_l]
                        j_g_end = dyn_info.links.geom_end[J_l]
                        n_gi = i_g_end - i_g_start
                        j_l_aabb_min = collider_state.links_aabb_min[j_l, i_b]
                        j_l_aabb_max = collider_state.links_aabb_max[j_l, i_b]
                        for i_g in range(
                            i_g_start + i_g_split * n_gi // n_g_splits,
                            i_g_start + (i_g_split + 1) * n_gi // n_g_splits,
                        ):
                            is_overlapping_inner = True
                            if j_g_end - j_g_start > 1:
                                is_overlapping_inner = not (
                                    (dyn_state.geoms.aabb_max[i_g, i_b] <= j_l_aabb_min).any()
                                    or (dyn_state.geoms.aabb_min[i_g, i_b] >= j_l_aabb_max).any()
                                )
                            if is_overlapping_inner:
                                for j_g in range(j_g_start, j_g_end):
                                    i_ga = qd.min(i_g, j_g)
                                    i_gb = qd.max(i_g, j_g)
                                    if collider_info.geom_pair_idx[i_ga, i_gb] != -1:
                                        # A pair is stored by increasing geom type, then by index, the order every
                                        # narrow phase detection reads it in
                                        if dyn_info.geoms.type[i_ga] > dyn_info.geoms.type[i_gb]:
                                            i_ga, i_gb = i_gb, i_ga
                                        if func_is_geom_boxes_overlap(i_ga, i_gb, i_b, dyn_state, dyn_info, rigid_info):
                                            i_pair_ = qd.atomic_add(collider_state.n_broad_pairs[i_b], 1)
                                            if i_pair_ < collider_info.max_broad_pairs[None]:
                                                collider_state.broad_pairs_idx[i_pair_, i_b][0] = i_ga
                                                collider_state.broad_pairs_idx[i_pair_, i_b][1] = i_gb
                                            else:
                                                errno[i_b] = errno[i_b] | RIGID_ERROR_CODE.OVERFLOW_BROAD_PAIRS


@qd.func
def func_broad_phase(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    is_masked: qd.template(),
    errno: qd.Tensor,
):
    """Run the broad phase, sweeping the links with the traversal the rigid config selects then testing their geoms."""
    func_collision_clear(
        envs_mask,
        dyn_state,
        collider_state,
        dyn_info,
        rigid_info,
        collider_info,
        rigid_config,
        collider_config,
        is_masked,
    )
    if qd.static(rigid_config.broadphase_traversal == gs.broadphase_traversal.ALL_VS_ALL):
        _func_broad_phase_links_all_vs_all(
            envs_mask, dyn_state, collider_state, dyn_info, rigid_info, collider_info, rigid_config, is_masked
        )
    else:
        _func_broad_phase_links_sap(
            envs_mask, dyn_state, collider_state, dyn_info, rigid_info, collider_info, rigid_config, is_masked
        )
    func_broad_phase_geoms(
        envs_mask,
        dyn_state,
        collider_state,
        dyn_info,
        rigid_info,
        collider_info,
        rigid_config,
        collider_config,
        is_masked,
        errno,
    )
