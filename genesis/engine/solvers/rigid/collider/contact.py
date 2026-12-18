"""
Contact management and utility functions for the collider of the rigid solver.

This module contains functions for adding contacts, computing tolerances,
and managing contact data including reset/clear operations.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.data import RIGID_ERROR_CODE, DynInfo, DynState, RigidInfo
from genesis.grad.bridge import no_grad
from genesis.utils.misc import qd_isfinite

from .constants import CONTACT_ORDER
from .data import ColliderInfo, ColliderState, GJKState


@qd.func
def func_smooth_surface_point(
    i_g: int,
    normal_g: qd.types.vector(3),
    witness_pos: qd.types.vector(3),
    geom_pos: qd.types.vector(3),
    geom_quat: qd.types.vector(4),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    """Locate the point of a smooth geom deepest into the other side of a contact along its normal.

    The witness is the point of geom 'i_g' deepest into the other side as the detection reports it, or a point near
    it. The normal points from the other geom into geom 'i_g', and the pose must be in the frame of the contact.
    Returns whether the geom is smooth, then its surface point, the witness for a geom that is not smooth.
    """
    is_smooth = False
    surface_pos = witness_pos
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        geom_type = dyn_info.geoms.type[i_g]
        if geom_type == gs.GEOM_TYPE.SPHERE:
            is_smooth = True
            surface_pos = geom_pos - dyn_info.geoms.data[i_g][0] * normal_g
        elif geom_type == gs.GEOM_TYPE.ELLIPSOID:
            # In its frame, the point of the ellipsoid of outward normal -n is -(a^2 n_x, b^2 n_y, c^2 n_z) divided by
            # sqrt(a^2 n_x^2 + b^2 n_y^2 + c^2 n_z^2), which the Lagrangian of the support along -n gives
            is_smooth = True
            geom_data = dyn_info.geoms.data[i_g]
            semi_axes_sq = qd.Vector([geom_data[0] ** 2, geom_data[1] ** 2, geom_data[2] ** 2])
            normal_local = gu.qd_inv_transform_by_quat(normal_g, geom_quat)
            surface_local = -semi_axes_sq * normal_local / qd.sqrt(semi_axes_sq.dot(normal_local**2))
            surface_pos = gu.qd_transform_by_trans_quat(surface_local, geom_pos, geom_quat)
        elif geom_type == gs.GEOM_TYPE.CAPSULE or geom_type == gs.GEOM_TYPE.CYLINDER:
            # The surface point takes the axial coordinate of the witness, clamped to the segment of the axis along
            # local +z. A witness on a round cap or a rim projects beyond the segment and clamps to its end, so that
            # the axial coordinate holds on a cap as on the barrel, and a tilt of the normal leaves it in place. A
            # capsule sweeps a sphere along its axis, so that its surface point lies a radius from the axis along the
            # normal. A cylinder has its surface point a radius from the axis along the part of the normal across the
            # axis, which leaves a contact on its rim in the plane of its cap, as when it rests on its side or across a
            # crease. A normal along the axis of a cylinder marks a contact on a flat cap, which has no curvature to
            # refine: the axial coordinate alone cannot tell it from a contact on the rim.
            axis_dir = gu.qd_transform_by_quat_fast(qd.Vector([0.0, 0.0, 1.0]), geom_quat)
            normal_across = normal_g
            is_smooth = True
            if geom_type == gs.GEOM_TYPE.CYLINDER:
                normal_axial = normal_g.dot(axis_dir)
                is_smooth = qd.abs(normal_axial) < 0.5
                if is_smooth:
                    normal_across = (normal_g - normal_axial * axis_dir).normalized()
            if is_smooth:
                geom_data = dyn_info.geoms.data[i_g]
                half_length = 0.5 * geom_data[1]
                t_axial = qd.math.clamp((witness_pos - geom_pos).dot(axis_dir), -half_length, half_length)
                surface_pos = geom_pos + t_axial * axis_dir - geom_data[0] * normal_across
    return is_smooth, surface_pos


@qd.func
def func_apply_smooth_refinement(
    i_ga: int,
    i_gb: int,
    normal: qd.types.vector(3),
    penetration: float,
    contact_pos: qd.types.vector(3),
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    dyn_info: DynInfo,
    rigid_config: qd.template(),
    refine_b: qd.template() = True,
):
    """Reconstruct the position and the depth of a contact analytically from its smooth sides, if it has any.

    Minkowski portal refinement (MPR) and Gilbert-Johnson-Keerthi (GJK) approximate the curved surface of a smooth
    primitive by a polytope, so the position and the depth they report are both off, as is a contact of the
    multi-contact search brought back from the perturbed pose. Each smooth geom gives in closed form its surface point
    along the normal of the contact, and the surface of a side that is not smooth lies half the depth beyond the
    contact position: the depth becomes the distance between both surfaces along the normal, and the position their
    midpoint, or half that depth off the surface of a single smooth side once the depth is clamped. Its lever arm then
    lies along the normal, and the contacts holding a geom on several faces press it evenly, so that the constraint
    forces turn no resting geom. A contact of a closed-form detection comes out unchanged.

    The contact position must be the midpoint between both surfaces. A negative depth, of surfaces apart, comes out
    signed, and a non-negative one stays non-negative. The normal points from geom B to geom A, and the poses must be in
    the frame of the contact: the detection pose for a contact added directly, the unperturbed pose for a perturbed
    contact of the multi-contact search. Returns the contact position, then the depth.
    """
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        surface_a = contact_pos - 0.5 * penetration * normal
        surface_b = contact_pos + 0.5 * penetration * normal
        is_smooth_a = False
        is_smooth_b = False
        # A runtime loop over both sides would carry its locals across iterations, which the reverse pass of the
        # differentiable narrowphase cannot bound inside its loop over the contacts
        for i_side in qd.static(range(2 if refine_b else 1)):
            i_g, geom_pos, geom_quat, normal_g, witness_pos = i_ga, pos_a, quat_a, normal, surface_a
            if qd.static(i_side == 1):
                i_g, geom_pos, geom_quat, normal_g, witness_pos = i_gb, pos_b, quat_b, -normal, surface_b
            is_smooth, surface_pos = func_smooth_surface_point(
                i_g, normal_g, witness_pos, geom_pos, geom_quat, dyn_info, rigid_config
            )
            if is_smooth:
                if qd.static(i_side == 0):
                    is_smooth_a = True
                    surface_a = surface_pos
                else:
                    is_smooth_b = True
                    surface_b = surface_pos
        if is_smooth_a or is_smooth_b:
            penetration_refined = normal.dot(surface_b - surface_a)
            penetration = qd.select(penetration < 0.0, penetration_refined, qd.max(penetration_refined, 0.0))
            # The contact lies on the normal through the surface point of the smooth side, or halfway between both
            # surface points when both sides are smooth, so that it stays the same whichever geom of the pair is A
            contact_pos = 0.5 * (surface_a + surface_b)
            if not is_smooth_b:
                contact_pos = surface_a + 0.5 * penetration * normal
            elif not is_smooth_a:
                contact_pos = surface_b - 0.5 * penetration * normal
    return contact_pos, penetration


@qd.func
def func_rotaxis(
    i_axis_x: int, i_axis_y: int, i_axis_z: int, vec_in: qd.types.vector(3), sign_x: int, sign_y: int, sign_z: int
):
    vec_out = qd.Vector([0.0, 0.0, 0.0], dt=gs.qd_float)
    vec_out[0] = vec_in[i_axis_x] * sign_x
    vec_out[1] = vec_in[i_axis_y] * sign_y
    vec_out[2] = vec_in[i_axis_z] * sign_z
    return vec_out


@qd.func
def func_rotmatx(
    i_axis_x: int, i_axis_y: int, i_axis_z: int, R_in: qd.types.matrix(3, 3), sign_x: int, sign_y: int, sign_z: int
):
    R_out = qd.Matrix.zero(gs.qd_float, 3, 3)
    R_out[0, :] = R_in[i_axis_x, :] * sign_x
    R_out[1, :] = R_in[i_axis_y, :] * sign_y
    R_out[2, :] = R_in[i_axis_z, :] * sign_z
    return R_out


@qd.func
def func_collider_reset_per_env(i_b: int, collider_state: ColliderState):
    """Drop what the collision detection of env i_b carries over from the previous steps.

    The cache of contact normals and depth bounds warm-starts the next detection, which also runs as the first one.
    """
    collider_state.is_first_time[i_b] = True

    for i_pair in range(collider_state.contact_cache.normal.shape[0]):
        collider_state.contact_cache.normal[i_pair, i_b] = qd.Vector.zero(gs.qd_float, 3)
        collider_state.contact_cache.depth_bound[i_pair, i_b] = 0.0


@no_grad
@qd.kernel(fastcache=True)
def kernel_collider_reset(
    envs_idx: qd.types.ndarray(),
    collider_state: ColliderState,
    rigid_config: qd.template(),
):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        func_collider_reset_per_env(i_b, collider_state)


@no_grad
@qd.kernel(fastcache=True)
def kernel_masked_collider_reset(
    envs_mask: qd.types.ndarray(),
    is_first_time: qd.Tensor,
    contact_cache_normal: qd.Tensor,
    contact_cache_depth_bound: qd.Tensor,
    rigid_config: qd.template(),
):
    # The contact cache is env-first (see Collider._init_collision_fields), so running i_b outer keeps the mask
    # test warp-uniform, writes each masked environment's pairs contiguously, and folds is_first_time into one launch.
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b, i_pair in qd.ndrange(envs_mask.shape[0], contact_cache_normal.shape[0]):
        if envs_mask[i_b]:
            if i_pair == 0:
                is_first_time[i_b] = True
            contact_cache_normal[i_pair, i_b] = qd.Vector.zero(gs.qd_float, 3)
            contact_cache_depth_bound[i_pair, i_b] = 0.0


@no_grad
@qd.kernel(fastcache=True)
def kernel_get_links_net_contact_force(
    tensor: qd.types.ndarray(), collider_state: ColliderState, rigid_config: qd.template()
):
    """Sum the forces of the contacts of every link in every environment, the force on link_b_idx counted positive.

    The forces of a link are summed in the logical order of the contacts, which fixes the rounding of the sum whatever
    the layout the narrowphase left the contacts in.
    """
    B = tensor.shape[0]
    n_links = tensor.shape[1]

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_b, i_l in qd.ndrange(B, n_links):
        for i in qd.static(range(3)):
            tensor[i_b, i_l, i] = 0.0

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(B):
        for i_c_ in range(collider_state.n_contacts[i_b]):
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
            force = collider_state.contact_data.force[i_c, i_b]
            for i in qd.static(range(3)):
                tensor[i_b, i_la, i] = tensor[i_b, i_la, i] - force[i]
                tensor[i_b, i_lb, i] = tensor[i_b, i_lb, i] + force[i]


@qd.func
def func_is_link_pair_hibernated(
    i_la: int, i_lb: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_config: qd.template()
):
    """Check whether two links stand still in an environment: one sleeps and the other sleeps or is fixed.

    The broadphase skips such a pair and the clear pass keeps its contacts from the last solve it took part in.
    """
    I_la = [i_la, i_b] if qd.static(rigid_config.batch_links_info) else i_la
    I_lb = [i_lb, i_b] if qd.static(rigid_config.batch_links_info) else i_lb
    is_hibernated_a = dyn_state.links.is_hibernated[i_la, i_b]
    is_hibernated_b = dyn_state.links.is_hibernated[i_lb, i_b]
    return (is_hibernated_a and (is_hibernated_b or dyn_info.links.is_fixed[I_lb])) or (
        is_hibernated_b and dyn_info.links.is_fixed[I_la]
    )


@qd.func
def func_collider_clear_per_env(
    i_b: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    if qd.static(rigid_config.use_hibernation):
        # Advect the contacts of the sleepers: a pair standing still (func_is_link_pair_hibernated) stays where it is,
        # so its contact is kept at the front of the buffer with the force of the last solve it took part in (see
        # n_contacts_hibernated in collider/data.py for what reads the kept range). The contacts are first flagged on
        # their raw slot, in the sort key the narrowphase rewrites before reading it, then compacted in raw order: every
        # slot written to was already read, so no kept contact is overwritten. The kept range then lists them in their
        # last logical order (see func_sort_contacts_per_env), the raw order following the narrowphase's slot
        # allocation, which the GPU leaves to atomics. An env with no sleeper keeps none
        # (see n_awake_dofs in rigid/data.py).
        n_contacts_hibernated = 0
        if rigid_info.n_awake_dofs[i_b] < dyn_state.dofs.is_hibernated.shape[0]:
            n_raw_contacts = 0
            for i_c_ in range(collider_state.n_contacts[i_b]):
                n_raw_contacts = qd.max(n_raw_contacts, collider_state.contact_sort_idx[i_c_, i_b] + 1)
            for i_c in range(n_raw_contacts):
                collider_state.contact_sort_key[i_c, i_b] = 0.0
            for i_c_ in range(collider_state.n_contacts[i_b]):
                i_c = collider_state.contact_sort_idx[i_c_, i_b]
                i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
                i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
                if func_is_link_pair_hibernated(i_la, i_lb, i_b, dyn_state, dyn_info, rigid_config):
                    collider_state.contact_sort_key[i_c, i_b] = 1.0
            i_c_next = 0
            for i_c in range(n_raw_contacts):
                if collider_state.contact_sort_key[i_c, i_b] > 0.0:
                    # The key takes the compact slot, read back by the logical walk below
                    collider_state.contact_sort_key[i_c, i_b] = i_c_next + 1.0
                    if i_c != i_c_next:
                        # fmt: off
                        collider_state.contact_data.geom_a_idx[i_c_next, i_b] = (
                            collider_state.contact_data.geom_a_idx[i_c, i_b]
                        )
                        collider_state.contact_data.geom_b_idx[i_c_next, i_b] = (
                            collider_state.contact_data.geom_b_idx[i_c, i_b]
                        )
                        collider_state.contact_data.penetration[i_c_next, i_b] = (
                            collider_state.contact_data.penetration[i_c, i_b]
                        )
                        collider_state.contact_data.normal[i_c_next, i_b] = collider_state.contact_data.normal[i_c, i_b]
                        collider_state.contact_data.pos[i_c_next, i_b] = collider_state.contact_data.pos[i_c, i_b]
                        collider_state.contact_data.friction[i_c_next, i_b] = (
                            collider_state.contact_data.friction[i_c, i_b]
                        )
                        collider_state.contact_data.friction_torsional[i_c_next, i_b] = (
                            collider_state.contact_data.friction_torsional[i_c, i_b]
                        )
                        collider_state.contact_data.friction_rolling[i_c_next, i_b] = (
                            collider_state.contact_data.friction_rolling[i_c, i_b]
                        )
                        collider_state.contact_data.sol_params[i_c_next, i_b] = (
                            collider_state.contact_data.sol_params[i_c, i_b]
                        )
                        collider_state.contact_data.force[i_c_next, i_b] = collider_state.contact_data.force[i_c, i_b]
                        if qd.static(rigid_config.enable_torsional_friction):
                            collider_state.contact_data.torque[i_c_next, i_b] = (
                                collider_state.contact_data.torque[i_c, i_b]
                            )
                        collider_state.contact_data.link_a_idx[i_c_next, i_b] = (
                            collider_state.contact_data.link_a_idx[i_c, i_b]
                        )
                        collider_state.contact_data.link_b_idx[i_c_next, i_b] = (
                            collider_state.contact_data.link_b_idx[i_c, i_b]
                        )
                        # fmt: on
                    i_c_next = i_c_next + 1
            n_contacts_hibernated = i_c_next
            # The append cursor of the kept range never overtakes the logical position it reads, so the walk is in place
            i_c_next_ = 0
            for i_c_ in range(collider_state.n_contacts[i_b]):
                i_c = collider_state.contact_sort_idx[i_c_, i_b]
                slot_key = collider_state.contact_sort_key[i_c, i_b]
                if slot_key > 0.0:
                    collider_state.contact_sort_idx[i_c_next_, i_b] = qd.cast(slot_key, gs.qd_int) - 1
                    i_c_next_ = i_c_next_ + 1
        collider_state.n_contacts_hibernated[i_b] = n_contacts_hibernated

    for i_c in range(collider_state.n_contacts[i_b]):
        is_cleared = True
        if qd.static(rigid_config.use_hibernation):
            is_cleared = i_c >= collider_state.n_contacts_hibernated[i_b]
        if is_cleared:
            collider_state.contact_data.link_a_idx[i_c, i_b] = -1
            collider_state.contact_data.link_b_idx[i_c, i_b] = -1
            collider_state.contact_data.geom_a_idx[i_c, i_b] = -1
            collider_state.contact_data.geom_b_idx[i_c, i_b] = -1
            collider_state.contact_data.penetration[i_c, i_b] = 0.0
            collider_state.contact_data.pos[i_c, i_b] = qd.Vector.zero(gs.qd_float, 3)
            collider_state.contact_data.normal[i_c, i_b] = qd.Vector.zero(gs.qd_float, 3)
            collider_state.contact_data.force[i_c, i_b] = qd.Vector.zero(gs.qd_float, 3)
            if qd.static(rigid_config.enable_torsional_friction):
                collider_state.contact_data.torque[i_c, i_b] = qd.Vector.zero(gs.qd_float, 3)

    if qd.static(rigid_config.use_hibernation):
        collider_state.n_contacts[i_b] = collider_state.n_contacts_hibernated[i_b]
    else:
        collider_state.n_contacts_hibernated[i_b] = 0
        collider_state.n_contacts[i_b] = 0


@qd.func
def func_promote_woken_contacts_per_env(
    i_b: int, dyn_state: DynState, collider_state: ColliderState, dyn_info: DynInfo, rigid_config: qd.template()
):
    """Move the kept contacts of the links of env i_b that woke this step among the live contacts.

    A kept contact holds where its sleeper rests, and the narrowphase left the sleeper's pairs out while it slept, so
    the woken link would solve its wake step without its support otherwise. A contact is promoted once its pair no
    longer stands still (func_is_link_pair_hibernated). The promoted contact moves to the end of the kept range, which
    shrinks past it onto the first live slot (see n_contacts_hibernated in collider/data.py), and the kept contacts
    behind it close the gap in their order, so the getters keep listing the contacts of the links still asleep as they
    stood. The promoted contacts then take their place in the order of the live contacts.
    """
    n_contacts_hibernated = collider_state.n_contacts_hibernated[i_b]
    i_c_ = 0
    # Each visit either keeps a contact, moving on to the next one, or promotes it, which shrinks the kept range, so the
    # visits number the kept contacts exactly.
    # FIXME: quadrants#1225 - On Metal, a for bound read from a local that the body modifies, or from a copy of it, is
    # read again at every iteration. Reading the bound from the field instead costs one global load.
    for i_visit in range(collider_state.n_contacts_hibernated[i_b]):
        i_c = collider_state.contact_sort_idx[i_c_, i_b]
        i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
        i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
        if func_is_link_pair_hibernated(i_la, i_lb, i_b, dyn_state, dyn_info, rigid_config):
            i_c_ = i_c_ + 1
        else:
            n_contacts_hibernated = n_contacts_hibernated - 1
            for j_c_ in range(i_c_, n_contacts_hibernated):
                collider_state.contact_sort_idx[j_c_, i_b] = collider_state.contact_sort_idx[j_c_ + 1, i_b]
            collider_state.contact_sort_idx[n_contacts_hibernated, i_b] = i_c
    # The detection sorted the live contacts (see func_clamp_prune_contacts). The sort being stable, sorting the
    # promoted contacts ahead of them gives the order a single sort of all of them gives, ties included.
    if n_contacts_hibernated < collider_state.n_contacts_hibernated[i_b]:
        func_sort_contacts_per_env(
            i_b, n_contacts_hibernated, collider_state.n_contacts[i_b], dyn_state, collider_state
        )
    collider_state.n_contacts_hibernated[i_b] = n_contacts_hibernated


@qd.kernel(fastcache=True)
def kernel_collider_clear(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    reset_warm_start: qd.template(),
):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        if qd.static(reset_warm_start):
            func_collider_reset_per_env(i_b, collider_state)
        func_collider_clear_per_env(i_b, dyn_state, collider_state, dyn_info, rigid_info, rigid_config)


@qd.kernel(fastcache=True)
def kernel_masked_collider_clear(
    envs_mask: qd.types.ndarray(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    reset_warm_start: qd.template(),
):
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(envs_mask.shape[0]):
        if envs_mask[i_b]:
            if qd.static(reset_warm_start):
                func_collider_reset_per_env(i_b, collider_state)
            func_collider_clear_per_env(i_b, dyn_state, collider_state, dyn_info, rigid_info, rigid_config)


@no_grad
@qd.kernel(fastcache=True)
def kernel_collider_get_contact_points(
    envs_idx: qd.types.ndarray(ndim=1),
    iout: qd.types.ndarray(ndim=3),
    penetration: qd.types.ndarray(ndim=2),
    vout: qd.types.ndarray(ndim=4),
    collider_state: ColliderState,
    rigid_config: qd.template(),
):
    """Gather the sorted live contact geometry of the environments in 'envs_idx'."""
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_e_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_e_]
        for i_c_ in range(collider_state.n_contacts[i_b]):
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            iout[0, i_e_, i_c_] = collider_state.contact_data.link_a_idx[i_c, i_b]
            iout[1, i_e_, i_c_] = collider_state.contact_data.link_b_idx[i_c, i_b]
            iout[2, i_e_, i_c_] = collider_state.contact_data.geom_a_idx[i_c, i_b]
            iout[3, i_e_, i_c_] = collider_state.contact_data.geom_b_idx[i_c, i_b]
            penetration[i_e_, i_c_] = collider_state.contact_data.penetration[i_c, i_b]
            pos = collider_state.contact_data.pos[i_c, i_b]
            normal = collider_state.contact_data.normal[i_c, i_b]
            for i in qd.static(range(3)):
                vout[0, i_e_, i_c_, i] = pos[i]
                vout[1, i_e_, i_c_, i] = normal[i]


@no_grad
@qd.kernel(fastcache=True)
def kernel_collider_get_contact_forces(
    envs_idx: qd.types.ndarray(ndim=1),
    vout: qd.types.ndarray(ndim=4),
    collider_state: ColliderState,
    rigid_config: qd.template(),
):
    """Gather the sorted live contact forces (and torques) of the environments in 'envs_idx'."""
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_e_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_e_]
        for i_c_ in range(collider_state.n_contacts[i_b]):
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            force = collider_state.contact_data.force[i_c, i_b]
            for i in qd.static(range(3)):
                vout[0, i_e_, i_c_, i] = force[i]
            if qd.static(rigid_config.enable_torsional_friction):
                torque = collider_state.contact_data.torque[i_c, i_b]
                for i in qd.static(range(3)):
                    vout[1, i_e_, i_c_, i] = torque[i]


@qd.func
def func_add_contact(
    i_ga: int,
    i_gb: int,
    i_b: int,
    i_pair: int,
    normal: qd.types.vector(3),
    contact_pos: qd.types.vector(3),
    penetration: float,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    use_atomic: qd.template(),
    errno: qd.Tensor,
):
    """Append a contact to the buffer of an environment, returning its slot, or -1 when the buffer is full."""
    i_c = func_reserve_contacts(
        i_b,
        n_contacts_added=1,
        collider_state=collider_state,
        collider_info=collider_info,
        use_atomic=use_atomic,
        errno=errno,
    )
    i_c_added = -1
    if i_c < collider_info.max_raw_contacts[None]:
        i_c_added = i_c
        func_set_contact(
            i_ga,
            i_gb,
            i_b,
            i_c,
            i_pair,
            normal,
            contact_pos,
            penetration,
            dyn_state,
            collider_state,
            dyn_info,
            rigid_info,
            errno,
        )
    return i_c_added


@qd.func
def func_reserve_contacts(
    i_b: int,
    n_contacts_added: int,
    collider_state: ColliderState,
    collider_info: ColliderInfo,
    use_atomic: qd.template(),
    errno: qd.Tensor,
):
    """Reserve consecutive slots of the contact buffer of an environment, returning the first of them.

    The slots past the end of the buffer are flagged as an overflow, and the caller drops their contacts. Without
    atomics, the count of the buffer only grows by slots it holds.
    """
    i_c = 0
    if qd.static(use_atomic):
        i_c = qd.atomic_add(collider_state.n_contacts[i_b], n_contacts_added)
    else:
        i_c = collider_state.n_contacts[i_b]
    if i_c + n_contacts_added <= collider_info.max_raw_contacts[None]:
        if not qd.static(use_atomic):
            collider_state.n_contacts[i_b] = i_c + n_contacts_added
    else:
        errno[i_b] = errno[i_b] | RIGID_ERROR_CODE.OVERFLOW_RAW_CONTACTS
    return i_c


@qd.func
def func_set_contact(
    i_ga: int,
    i_gb: int,
    i_b: int,
    i_c: int,
    i_pair: int,
    normal: qd.types.vector(3),
    contact_pos: qd.types.vector(3),
    penetration: float,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    errno: qd.Tensor,
):
    """
    Set the contact data for the contact [i_c]. This is used for the backward pass, which parallelizes over the entire
    contact data, and for the split narrowphase multi-contact writes.
    """
    friction_a = dyn_info.geoms.friction[i_ga] * dyn_state.geoms.friction_ratio[i_ga, i_b]
    friction_b = dyn_info.geoms.friction[i_gb] * dyn_state.geoms.friction_ratio[i_gb, i_b]
    friction_torsional_a = dyn_info.geoms.friction_torsional[i_ga] * dyn_state.geoms.friction_ratio[i_ga, i_b]
    friction_torsional_b = dyn_info.geoms.friction_torsional[i_gb] * dyn_state.geoms.friction_ratio[i_gb, i_b]
    friction_rolling_a = dyn_info.geoms.friction_rolling[i_ga] * dyn_state.geoms.friction_ratio[i_ga, i_b]
    friction_rolling_b = dyn_info.geoms.friction_rolling[i_gb] * dyn_state.geoms.friction_ratio[i_gb, i_b]

    # Every contact the solver sees is written here, so a non-finite position, normal or penetration is flagged here
    # rather than several stages later as a force gone wrong. Flagged rather than dropped: a missing contact lets
    # geoms pass through each other just as silently.
    value_sum = contact_pos[0] + contact_pos[1] + contact_pos[2] + normal[0] + normal[1] + normal[2] + penetration
    if not qd_isfinite(value_sum):
        errno[i_b] = errno[i_b] | RIGID_ERROR_CODE.INVALID_CONTACT_NAN

    # b to a
    collider_state.contact_data.geom_a_idx[i_c, i_b] = i_ga
    collider_state.contact_data.geom_b_idx[i_c, i_b] = i_gb
    collider_state.contact_data.normal[i_c, i_b] = normal
    collider_state.contact_data.pos[i_c, i_b] = contact_pos
    collider_state.contact_data.penetration[i_c, i_b] = penetration
    collider_state.contact_data.friction[i_c, i_b] = qd.max(friction_a, friction_b)
    collider_state.contact_data.friction_torsional[i_c, i_b] = qd.max(friction_torsional_a, friction_torsional_b)
    collider_state.contact_data.friction_rolling[i_c, i_b] = qd.max(friction_rolling_a, friction_rolling_b)
    # The constraint time constant is floored on the mixed value rather than on each geom's own (see the geom
    # sanitize site in rigid_solver.py); 2.0 is TIME_CONSTANT_SAFETY_FACTOR (rigid_solver.py).
    sol_params = 0.5 * (dyn_info.geoms.sol_params[i_ga] + dyn_info.geoms.sol_params[i_gb])
    sol_params[0] = qd.max(sol_params[0], 2.0 * rigid_info.substep_dt[None])
    collider_state.contact_data.sol_params[i_c, i_b] = sol_params
    collider_state.contact_data.link_a_idx[i_c, i_b] = dyn_info.geoms.link_idx[i_ga]
    collider_state.contact_data.link_b_idx[i_c, i_b] = dyn_info.geoms.link_idx[i_gb]
    collider_state.contact_data.pair_idx[i_c, i_b] = i_pair


@qd.func
def func_add_diff_contact_input(
    i_ga: int,
    i_gb: int,
    i_b: int,
    i_c_: int,
    collider_state: ColliderState,
    gjk_state: GJKState,
    collider_info: ColliderInfo,
):
    i_c = collider_state.n_contacts[i_b]
    if i_c < collider_info.max_raw_contacts[None]:
        collider_state.diff_contact_input.geom_a_idx[i_c, i_b] = i_ga
        collider_state.diff_contact_input.geom_b_idx[i_c, i_b] = i_gb
        collider_state.diff_contact_input.v1_a_local[i_c, i_b] = gjk_state.diff_contact_input.v1_a_local[i_c_, i_b]
        collider_state.diff_contact_input.v2_a_local[i_c, i_b] = gjk_state.diff_contact_input.v2_a_local[i_c_, i_b]
        collider_state.diff_contact_input.v3_a_local[i_c, i_b] = gjk_state.diff_contact_input.v3_a_local[i_c_, i_b]
        collider_state.diff_contact_input.v1_b_local[i_c, i_b] = gjk_state.diff_contact_input.v1_b_local[i_c_, i_b]
        collider_state.diff_contact_input.v2_b_local[i_c, i_b] = gjk_state.diff_contact_input.v2_b_local[i_c_, i_b]
        collider_state.diff_contact_input.v3_b_local[i_c, i_b] = gjk_state.diff_contact_input.v3_b_local[i_c_, i_b]
        collider_state.diff_contact_input.support_a_local[i_c, i_b] = gjk_state.diff_contact_input.support_a_local[
            i_c_, i_b
        ]
        collider_state.diff_contact_input.support_b_local[i_c, i_b] = gjk_state.diff_contact_input.support_b_local[
            i_c_, i_b
        ]
        # The first contact point is the reference contact point
        collider_state.diff_contact_input.ref_idx[i_c, i_b] = i_c - i_c_
        collider_state.diff_contact_input.penetration_ref[i_c, i_b] = gjk_state.diff_contact_input.penetration_ref[
            i_c_, i_b
        ]


@qd.func
def func_compute_geom_rbound(i_g: int, dyn_info: DynInfo, rigid_info: RigidInfo):
    """Compute the bounding sphere radius for a geom, matching MuJoCo's geom_rbound."""
    geom_type = dyn_info.geoms.type[i_g]
    rbound = gs.qd_float(0.0)
    if geom_type == gs.GEOM_TYPE.SPHERE:
        rbound = dyn_info.geoms.data[i_g][0]
    elif geom_type == gs.GEOM_TYPE.CAPSULE:
        # radius + half_length (MuJoCo stores size as [radius, half_length])
        # Genesis stores data as [radius, full_length], so half_length = 0.5 * data[1]
        rbound = dyn_info.geoms.data[i_g][0] + 0.5 * dyn_info.geoms.data[i_g][1]
    elif geom_type == gs.GEOM_TYPE.ELLIPSOID:
        rbound = qd.max(dyn_info.geoms.data[i_g][0], qd.max(dyn_info.geoms.data[i_g][1], dyn_info.geoms.data[i_g][2]))
    elif geom_type == gs.GEOM_TYPE.BOX:
        size_x = dyn_info.geoms.data[i_g][0]
        size_y = dyn_info.geoms.data[i_g][1]
        size_z = dyn_info.geoms.data[i_g][2]
        rbound = qd.sqrt(size_x * size_x + size_y * size_y + size_z * size_z)
    else:
        # For mesh and other types, approximate as half AABB diagonal
        rbound = 0.5 * (rigid_info.geoms_AABB0[i_g, 7] - rigid_info.geoms_AABB0[i_g, 0]).norm()
    return rbound


@qd.func
def func_compute_geom_pair_scale(i_ga: int, i_gb: int, dyn_info: DynInfo, rigid_info: RigidInfo):
    # Intrinsic length scale of a geom pair: half the smaller geom's world-aligned bounding-box diagonal. The
    # original (rest-pose) AABB is used so the scale is a constant independent of the current orientation, which
    # makes sense since the size of the geometries is an intrinsic property. Multiply by a relative tolerance to
    # turn it into an absolute one.
    aabb_size_b = (rigid_info.geoms_AABB0[i_gb, 7] - rigid_info.geoms_AABB0[i_gb, 0]).norm()
    aabb_size = aabb_size_b
    if dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.PLANE:
        aabb_size_a = (rigid_info.geoms_AABB0[i_ga, 7] - rigid_info.geoms_AABB0[i_ga, 0]).norm()
        aabb_size = qd.min(aabb_size_a, aabb_size_b)

    return 0.5 * aabb_size


@qd.func
def func_compute_geom_pair_scale_mj(i_ga: int, i_gb: int, dyn_info: DynInfo, rigid_info: RigidInfo):
    """Geom-pair length scale matching MuJoCo's formula: min(rbound_a, rbound_b). Multiply by a relative tolerance
    to recover MuJoCo's absolute tolerance."""
    rbound_a = func_compute_geom_rbound(i_ga, dyn_info, rigid_info)
    rbound_b = func_compute_geom_rbound(i_gb, dyn_info, rigid_info)
    return qd.min(rbound_a, rbound_b)


@qd.func
def func_compute_mc_tolerance(
    i_ga: int,
    i_gb: int,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
):
    """Absolute multi-contact acceptance tolerance of a geom pair.

    Shared by every convex narrowphase arm so the accepted contact set stays backend-independent. The relative
    tolerance scales with the reference engine's pair scale under MuJoCo compatibility and with the intrinsic pair
    scale otherwise."""
    scale = func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)
    if qd.static(rigid_config.enable_mujoco_compatibility):
        scale = func_compute_geom_pair_scale_mj(i_ga, i_gb, dyn_info, rigid_info)
    return collider_info.MC_TOLERANCE[None] * scale


@qd.func
def func_contact_orthogonals(
    i_ga: int,
    i_gb: int,
    i_b: int,
    normal: qd.types.vector(3),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    EPS = rigid_info.EPS[None]

    axis_1 = qd.Vector.zero(gs.qd_float, 3)
    axis_2 = qd.Vector.zero(gs.qd_float, 3)

    if qd.static(rigid_config.enable_mujoco_compatibility):
        # Choose between world axes Y or Z to avoid colinearity issue
        world_axis = qd.Vector.zero(gs.qd_float, 3)
        if qd.abs(normal[1]) < 0.5:
            world_axis[1] = 1.0
        else:
            world_axis[2] = 1.0

        # Project axis on orthogonal plane to contact normal
        axis_1 = (world_axis - normal.dot(world_axis) * normal).normalized()

        # Complete orthonormal frame (matching MuJoCo's mju_makeFrame)
        axis_2 = normal.cross(axis_1)
        axis_1 = axis_2.cross(normal)
    else:
        # The reference geometry is the one that will have the largest impact on the position of the contact point.
        # Basically, the smallest one between the two, which can be approximated by the volume of their respective
        # bounding box. A terrain always comes as geom B, and the bounding box of a flat height field has no volume, so
        # geom A is the reference against a terrain whatever their sizes.
        i_g_ref = i_gb
        if dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.TERRAIN:
            i_g_ref = i_ga
        elif dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.PLANE:
            size_a = rigid_info.geoms_AABB0[i_ga, 7]
            volume_a = size_a[0] * size_a[1] * size_a[2]
            size_b = rigid_info.geoms_AABB0[i_gb, 7]
            volume_b = size_b[0] * size_b[1] * size_b[2]
            i_g_ref = i_ga if volume_a < volume_b else i_gb

        # The basis is built in the reference geom's local inertial frame, the physical anchor that does not depend on
        # the link origin, then rotated back to world. Building the orthogonals on the LOCAL normal keeps the
        # construction's branch decisions fixed to the geom, so a scene and any rigidly rotated copy of it perturb along
        # the same directions relative to the geometry and find the same manifold. The frame comes from the pose of the
        # geom, composed with the build-time offset between the geom and the inertial frame of its link, rather than
        # from the inertial pose of the link: the gradient of the contacts reaches the pose of the geom alone.
        i_l = dyn_info.geoms.link_idx[i_g_ref]
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        quat_geom_to_inertial = gu.qd_transform_quat_by_quat(
            dyn_info.links.inertial_quat[I_l], gu.qd_inv_quat(dyn_info.geoms.quat[i_g_ref])
        )
        quat_inertial = gu.qd_transform_quat_by_quat(quat_geom_to_inertial, dyn_state.geoms.quat[i_g_ref, i_b])
        rot = gu.qd_quat_to_R(quat_inertial, EPS)
        axis_1_local, axis_2_local = gu.qd_orthogonals(rot.transpose() @ normal)
        # Tilting along a principal direction can leave an entire edge at equal depth, allowing repeated contacts.
        # Diagonal directions break these ties on faces aligned with the inertial frame
        axis_1 = qd.sqrt(0.5) * (rot @ (axis_1_local + axis_2_local))
        axis_2 = qd.sqrt(0.5) * (rot @ (axis_2_local - axis_1_local))

    return axis_1, axis_2


@qd.func
def func_wrench_transfer(
    pos: qd.types.vector(3),
    normal: qd.types.vector(3),
    pos_1: qd.types.vector(3),
    normal_1: qd.types.vector(3),
    pos_2: qd.types.vector(3),
    normal_2: qd.types.vector(3),
    origin: qd.types.vector(3),
    metric: qd.types.matrix(3, 3),
):
    """Return the share of the second of two contacts carrying the force of a third, and the wrench this changes.

    The force of the contact moves onto the segment between the other two, at its point nearest the contact, which
    splits the force between them. Positions are measured relative to 'origin' in 'metric', the inverse of the second
    moment of the support about it, so that the nearest point counts distances relative to the extent of the support
    along them. A single other contact is passed twice. The changes of the force and of its moment about 'origin' that
    carrying it so makes come after the share.
    """
    edge = pos_2 - pos_1
    weight = gs.qd_float(0.0)
    length_sq = edge.dot(metric @ edge)
    if length_sq > 0.0:
        weight = qd.min(1.0, qd.max(0.0, (pos - pos_1).dot(metric @ edge) / length_sq))
    force_error = normal - (1.0 - weight) * normal_1 - weight * normal_2
    torque_error = (pos - origin).cross(normal) - (1.0 - weight) * (pos_1 - origin).cross(normal_1)
    torque_error = torque_error - weight * (pos_2 - origin).cross(normal_2)
    return weight, force_error, torque_error


@qd.func
def func_reduce_contacts_by_wrench(
    tid: int,
    n_contacts: int,
    max_contacts_kept: int,
    contacts: qd.template(),
    length_tol: float,
    block_dim: qd.template(),
):
    """Remove the contacts whose removal loses the least wrench, down to a cap.

    The contacts are held in 'contacts' (fields pos, normal, depth), a struct of buffers spread over the lanes of a
    block (see su.qd_lane_vector_get). Past 'max_contacts_kept', the contact whose removal loses the least goes next,
    its force carried by one or two of the contacts around it (see func_wrench_transfer): the least change of the total
    wrench of the contacts removed so far, relative to the extent of the support of all the contacts along each
    direction but never below 'length_tol', and the least depth that those miss, relative to the deepest contact. The
    contacts left keep their order at the front of the buffer, and their number is returned.

    The contacts left withstand the wrenches that all of them did as closely as their number allows. The total wrench
    pairs the removals whose changes cancel, the two ends of a line of contact say, so that the contacts left stay
    balanced. Contacts of zero depth carry no load at rest, so that they go before any contact pressed into the surface.
    Every lane of the block calls it with the same arguments but 'tid'.
    """
    N_DONORS = qd.static(6)
    # Costs closer than this to the least one tie, broken by the order of the contacts
    TIE_BAND = qd.static(0.01)
    N_ROWS = qd.static(contacts.depth.n)

    # The second moment of the contacts about their centroid, floored by the tolerance along every direction, measures
    # the extent of the support along each direction, and its counterpart the extent across each axis, which a moment
    # about that axis acts over, as the inertia of the contacts would
    origin = qd.Vector.zero(gs.qd_float, 3)
    depth_max = length_tol
    for i_c in range(n_contacts):
        origin = origin + su.qd_lane_slot_read(contacts.pos, i_c, block_dim) / n_contacts
        depth_max = qd.max(depth_max, su.qd_lane_slot_read(contacts.depth, i_c, block_dim))
    moment = length_tol**2 * qd.Matrix.identity(gs.qd_float, 3)
    for i_c in range(n_contacts):
        arm = su.qd_lane_slot_read(contacts.pos, i_c, block_dim) - origin
        moment = moment + arm.outer_product(arm) / n_contacts
    metric = moment.inverse()
    metric_torque = (moment.trace() * qd.Matrix.identity(gs.qd_float, 3) - moment).inverse()

    # The total change of the force and of its moment that the removed contacts made
    force_removed = qd.Vector.zero(gs.qd_float, 3)
    torque_removed = qd.Vector.zero(gs.qd_float, 3)
    # The costs of the contacts each lane holds, and the changes of the wrench their removals make. A cost of 1e30
    # stands for none, a finite sentinel under fast math.
    costs = qd.Vector([1e30] * N_ROWS, dt=gs.qd_float)
    changes = qd.Struct(
        force=qd.Matrix.zero(gs.qd_float, N_ROWS, 3),
        torque=qd.Matrix.zero(gs.qd_float, N_ROWS, 3),
    )
    is_reducing = n_contacts > max_contacts_kept
    # The loop runs over the capacity of the buffer rather than over 'n_contacts', which it decrements: Metal reads a
    # bound set from a local that the loop then changes at its latest value, so a loop over 'n_contacts' stops halfway
    for _ in range(N_ROWS * block_dim):
        # The rows past the contacts left hold none on any lane, which every lane skips alike
        n_live_rows = (n_contacts + block_dim - 1) // block_dim
        if is_reducing:
            # Each contact a lane holds is tried against its nearest contacts in position and normal, at the cost of the
            # total change of the wrench and of its depth shortfall
            for i_chunk_ in range(n_live_rows):
                i_c = i_chunk_ * block_dim + tid
                pos = su.qd_lane_local_get(contacts.pos, i_chunk_, block_dim)
                normal = su.qd_lane_local_get(contacts.normal, i_chunk_, block_dim)
                depth = su.qd_lane_local_get(contacts.depth, i_chunk_, block_dim)
                donors = qd.Vector([0] * N_DONORS, dt=gs.qd_int)
                distances = qd.Vector([1e30] * N_DONORS, dt=gs.qd_float)
                for j_c in range(n_contacts):
                    gap = su.qd_lane_slot_read(contacts.pos, j_c, block_dim) - pos
                    normal_j = su.qd_lane_slot_read(contacts.normal, j_c, block_dim)
                    distance = gap.dot(metric @ gap) + (normal_j - normal).norm_sqr()
                    k_c = j_c
                    if j_c != i_c:
                        for i in qd.static(range(N_DONORS)):
                            if distance < distances[i]:
                                distance, distances[i] = distances[i], distance
                                k_c, donors[i] = donors[i], k_c
                # Every lane reads the donors of its own contact, which a shuffle hands out from the lanes holding them
                # as they are needed, rather than copies of their rows that would spill to local memory
                cost_row = gs.qd_float(1e30)
                force_change_row = qd.Vector.zero(gs.qd_float, 3)
                torque_change_row = qd.Vector.zero(gs.qd_float, 3)
                for j_c_ in range(N_DONORS):
                    pos_1 = su.qd_lane_slot_gather(contacts.pos, donors[j_c_], block_dim)
                    normal_1 = su.qd_lane_slot_gather(contacts.normal, donors[j_c_], block_dim)
                    depth_1 = su.qd_lane_slot_gather(contacts.depth, donors[j_c_], block_dim)
                    for k_c_ in range(j_c_, N_DONORS):
                        pos_2 = su.qd_lane_slot_gather(contacts.pos, donors[k_c_], block_dim)
                        normal_2 = su.qd_lane_slot_gather(contacts.normal, donors[k_c_], block_dim)
                        depth_2 = su.qd_lane_slot_gather(contacts.depth, donors[k_c_], block_dim)
                        if i_c < n_contacts and distances[k_c_] < 1e30:
                            weight, force_error, torque_error = func_wrench_transfer(
                                pos, normal, pos_1, normal_1, pos_2, normal_2, origin, metric
                            )
                            shortfall = qd.max(0.0, depth - (1.0 - weight) * depth_1 - weight * depth_2)
                            force_total = force_removed + force_error
                            torque_total = torque_removed + torque_error
                            change = qd.sqrt(force_total.norm_sqr() + torque_total.dot(metric_torque @ torque_total))
                            cost = change + shortfall / depth_max
                            if cost < cost_row:
                                cost_row = cost
                                force_change_row = force_error
                                torque_change_row = torque_error
                su.qd_lane_local_set(costs, i_chunk_, cost_row, block_dim)
                su.qd_lane_local_set(changes.force, i_chunk_, force_change_row, block_dim)
                su.qd_lane_local_set(changes.torque, i_chunk_, torque_change_row, block_dim)

            # The first contact whose cost ties with the least one goes. The tie band keeps the choice between contacts
            # removed at nearly the same cost from switching with the rounding from one step to the next, which would
            # move a contact back and forth and turn a geom at rest.
            cost_min = gs.qd_float(1e30)
            for i_chunk_ in range(n_live_rows):
                cost_min = qd.min(cost_min, su.qd_lane_local_get(costs, i_chunk_, block_dim))
            if qd.static(block_dim > 1):
                cost_min = su.qd_block_min(cost_min)
            i_c_min = n_contacts
            for i_chunk_ in range(n_live_rows):
                i_c = i_chunk_ * block_dim + tid
                if i_c < i_c_min and su.qd_lane_local_get(costs, i_chunk_, block_dim) <= cost_min + TIE_BAND:
                    i_c_min = i_c
            if qd.static(block_dim > 1):
                i_c_min = su.qd_block_min(i_c_min)
            is_reducing = i_c_min < n_contacts
            if is_reducing:
                force_removed = force_removed + su.qd_lane_slot_read(changes.force, i_c_min, block_dim)
                torque_removed = torque_removed + su.qd_lane_slot_read(changes.torque, i_c_min, block_dim)
                for i_c in range(i_c_min, n_contacts - 1):
                    su.qd_lane_slot_write(
                        contacts.pos, i_c, su.qd_lane_slot_read(contacts.pos, i_c + 1, block_dim), tid, block_dim
                    )
                    su.qd_lane_slot_write(
                        contacts.normal, i_c, su.qd_lane_slot_read(contacts.normal, i_c + 1, block_dim), tid, block_dim
                    )
                    su.qd_lane_slot_write(
                        contacts.depth, i_c, su.qd_lane_slot_read(contacts.depth, i_c + 1, block_dim), tid, block_dim
                    )
                n_contacts = n_contacts - 1
                is_reducing = n_contacts > max_contacts_kept
    return n_contacts


@qd.func
def func_rotate_frame(
    pos: qd.types.vector(3), quat: qd.types.vector(4), contact_pos: qd.types.vector(3), quat_rot: qd.types.vector(4)
) -> tuple[qd.types.vector(3), qd.types.vector(4)]:
    """
    Instead of modifying dyn_state.geoms in place, this function takes thread-local
    pos/quat and returns the updated values.
    """
    quat_rotated = gu.qd_transform_quat_by_quat(quat, quat_rot)

    arm = contact_pos - pos
    vec = gu.qd_transform_by_quat(arm, quat_rot)
    pos_rotated = pos - (vec - arm)

    return pos_rotated, quat_rotated


@qd.func
def func_perturb_geom_pair(
    i_det: int,
    axis_1: qd.types.vector(3),
    axis_2: qd.types.vector(3),
    overlap_axes: qd.types.matrix(4, 3),
    contact_pos_0: qd.types.vector(3),
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
):
    """Rotate both geoms of a pair about contact 0 for one perturbed detection of multi-contact.

    Geom A turns by the rotation 'quat_rot' about the contact 0 position 'contact_pos_0', and geom B by its inverse.
    Under MuJoCo compatibility, the detections 'i_det' 1 to 4 turn about 'axis_1' then 'axis_2', by a negative then a
    positive angle. Otherwise detection i turns about row i - 1 of 'overlap_axes', which aims at a corner of the contact
    patch (see func_contact_overlap_axes), and a zero row leaves the detection without corner to target.

    Returns 'quat_rot', whether the detection has a corner to target, and the perturbed poses of geom A and geom B.
    """

    quat_rot = qd.Vector.zero(gs.qd_float, 4)
    has_target_corner = True
    if qd.static(rigid_config.enable_mujoco_compatibility):
        i_axis = (i_det - 1) // 2
        angle_sign = 2 * ((i_det - 1) % 2) - 1
        axis = axis_1 if i_axis == 0 else axis_2
        quat_rot = gu.qd_rotvec_to_quat(angle_sign * collider_info.MC_PERTURBATION[None] * axis)
    else:
        axis = qd.Vector.zero(gs.qd_float, 3)
        for i in qd.static(range(4)):
            if i_det == i + 1:
                axis = qd.Vector([overlap_axes[i, 0], overlap_axes[i, 1], overlap_axes[i, 2]])
        has_target_corner = axis.norm_sqr() > 0.0
        quat_rot = gu.qd_rotvec_to_quat(collider_info.MC_PERTURBATION[None] * axis)

    pos_a_perturbed, quat_a_perturbed = func_rotate_frame(pos_a, quat_a, contact_pos_0, quat_rot)
    pos_b_perturbed, quat_b_perturbed = func_rotate_frame(pos_b, quat_b, contact_pos_0, gu.qd_inv_quat(quat_rot))
    return quat_rot, has_target_corner, pos_a_perturbed, quat_a_perturbed, pos_b_perturbed, quat_b_perturbed


@qd.func
def func_contact_order_key(pos: qd.types.vector(3)):
    """Order a contact position along one generic direction, as a single scalar.

    Comparing components in turn tests each for equality, and in a frame attached to the geometry the contacts of one
    patch share components exactly - a box face puts two corners at the same local x - so the ordering follows the
    rounding of a mathematically tied quantity. Projecting on a direction no face of a box or regular prism is parallel
    to separates the points of a patch by a margin of their own spacing. The weights are successive powers of the
    golden ratio, as far from any rational direction as a pair of weights gets.
    """
    return pos[0] + 1.618033988749895 * pos[1] + 2.618033988749895 * pos[2]


@qd.func
def func_contact_frame_order_key(i_c: int, i_b: int, dyn_state: DynState, collider_state: ColliderState):
    """Order key of a contact position in the frame of its second geom (see func_contact_order_key)."""
    i_gb = collider_state.contact_data.geom_b_idx[i_c, i_b]
    return func_contact_order_key(
        gu.qd_inv_transform_by_quat(
            collider_state.contact_data.pos[i_c, i_b] - dyn_state.geoms.pos[i_gb, i_b], dyn_state.geoms.quat[i_gb, i_b]
        )
    )


@qd.func
def func_is_contact_sorted_before(
    i_ga: int, i_gb: int, key_i: float, i_c_: int, j_ga: int, j_gb: int, key_j: float, j_c_: int
):
    """Whether a contact sorts before another in the order of func_sort_contacts_per_env.

    Each contact is given by its geoms, its frame order key (see func_contact_frame_order_key) and its position in the
    input of the sort, which orders two contacts of the same geoms at the same key, so that the sort is stable.
    """
    return i_ga < j_ga or (
        i_ga == j_ga and (i_gb < j_gb or (i_gb == j_gb and (key_i < key_j or (not key_j < key_i and i_c_ < j_c_))))
    )


@qd.func
def func_sort_contacts_per_env(
    i_b: int, i_c_start: int, i_c_end: int, dyn_state: DynState, collider_state: ColliderState
):
    """Insertion-sort contact_sort_idx[i_c_start : i_c_end] of one env by a deterministic order.

    The order is (geom_a_idx, geom_b_idx, then the contact position along one direction in the frame of geom i_gb), a
    pure function of contact data, so it is independent of the racy atomic_add narrowphase layout. The position is taken
    in that frame because a world coordinate carries the orientation of the whole scene, which makes the order of a
    scene and of a rigidly rotated copy of it differ. Geom i_gb carries the frame since the pair is canonically ordered
    by geom type and a plane, whose frame stays put while the scene turns, sorts first. Leading with the geom pair keeps
    each pair's contacts contiguous, so the frame is fixed across every position comparison the sort reaches. The
    position reduces to one scalar there, see func_contact_order_key. Tied contacts keep their input order, so every
    sort of the same contacts gives the same order (see func_sort_contacts_coop_per_env).

    The sort runs in time linear in the contacts plus the pairs out of order, which the prune leaves few of.
    """
    # The key of the contact at position i_c_ - 1, carried from the previous insertion, so that a contact already in
    # place costs one key. The first iteration of the inner loop computes the key of the contact inserted, the others
    # the keys of the contacts it passes, at one call site.
    key_prev = gs.qd_float(0.0)
    for i_c_ in range(i_c_start, i_c_end):
        i_c = collider_state.contact_sort_idx[i_c_, i_b]
        i_ga = collider_state.contact_data.geom_a_idx[i_c, i_b]
        i_gb = collider_state.contact_data.geom_b_idx[i_c, i_b]
        key_i = gs.qd_float(0.0)
        i_c_dest_ = i_c_
        for j_c_rev_ in range(i_c_ - i_c_start + 1):
            j_c = i_c
            j_ga = i_ga
            j_gb = i_gb
            if j_c_rev_ > 0:
                j_c = collider_state.contact_sort_idx[i_c_ - j_c_rev_, i_b]
                j_ga = collider_state.contact_data.geom_a_idx[j_c, i_b]
                j_gb = collider_state.contact_data.geom_b_idx[j_c, i_b]
            # A contact passed needs its key only when its geoms tie with those of the contact inserted
            key_j = key_prev
            if j_c_rev_ == 0 or (j_c_rev_ > 1 and j_ga == i_ga and j_gb == i_gb):
                # Reusing the keys of phase 1 of the prune would take an array of their own over every contact, as
                # phase 2 overwrites them (see func_clamp_prune_contacts) and this sort also runs without the prune.
                key_j = func_contact_frame_order_key(j_c, i_b, dyn_state, collider_state)
            if j_c_rev_ == 0:
                key_i = key_j
            else:
                if not func_is_contact_sorted_before(i_ga, i_gb, key_i, i_c_, j_ga, j_gb, key_j, i_c_ - j_c_rev_):
                    break
                collider_state.contact_sort_idx[i_c_ - j_c_rev_ + 1, i_b] = j_c
                i_c_dest_ = i_c_ - j_c_rev_
        collider_state.contact_sort_idx[i_c_dest_, i_b] = i_c
        # A contact left in place is the one at position i_c_, which the next insertion compares first
        if i_c_dest_ == i_c_:
            key_prev = key_i


@qd.func
def func_sort_contacts_coop_per_env(i_b: int, i_lane: int, i_c_start: int, i_c_end: int, collider_state: ColliderState):
    """Sort the contact indices contact_sort_idx[i_c_start : i_c_end] of one env in place with the 32 lanes of a warp.

    The order is the one func_sort_contacts_per_env gives, tied contacts keeping their input order. contact_sort_key
    holds the frame order key of every contact at its index. A range already in order is left as it is, and the others
    are sorted by a bitonic network.
    """
    N_LANES = qd.static(32)
    n_contacts = i_c_end - i_c_start
    for i_chunk_ in range((n_contacts + N_LANES - 1) // N_LANES):
        i_c_ = i_chunk_ * N_LANES + i_lane
        if i_c_ < n_contacts:
            i_c = collider_state.contact_sort_idx[i_c_start + i_c_, i_b]
            collider_state.contact_sort_input_idx[i_c, i_b] = i_c_
    qd.simt.subgroup.sync()

    # The prune usually leaves the contacts in order already, which one comparison per pair of neighbors finds. The same
    # comparison then serves the steps of the bitonic network, the input positions of the contacts ordering those their
    # keys tie, so that the comparison is inlined once.
    n_levels = 0
    for i_bit in range(31):
        if (1 << i_bit) < n_contacts:
            n_levels = i_bit + 1
    # The first pass checks the order and each next one is a step of the network (see func_clamp_prune_contacts_coop for
    # the pairing of the slots at each step)
    is_unsorted = False
    for i_step_ in range(1 + n_levels * (n_levels + 1) // 2):
        if i_step_ == 0 or is_unsorted:
            i_level = 0
            i_step = 0
            if i_step_ > 0:
                i_flat = i_step_ - 1
                for j_level in range(n_levels):
                    if i_flat >= 0 and i_flat <= j_level:
                        i_level = j_level
                        i_step = i_flat
                    i_flat = i_flat - (j_level + 1)
            slot_mask = 1 << (i_level - i_step)
            if i_step == 0:
                slot_mask = (2 << i_level) - 1
            i_bit_pair = i_level - i_step
            n_cmps = n_contacts - 1
            if i_step_ > 0:
                n_cmps = 1 << (n_levels - 1)
            is_unsorted_lane = False
            for i_chunk_ in range((n_cmps + N_LANES - 1) // N_LANES):
                # The check compares each contact with the one before it, the network the slots of each comparator
                i_cmp = i_chunk_ * N_LANES + i_lane
                i_c_ = i_cmp
                j_c_ = i_cmp + 1
                if i_step_ > 0:
                    i_c_ = ((i_cmp >> i_bit_pair) << (i_bit_pair + 1)) | (i_cmp & ((1 << i_bit_pair) - 1))
                    j_c_ = i_c_ ^ slot_mask
                if i_cmp < n_cmps and j_c_ < n_contacts:
                    i_c = collider_state.contact_sort_idx[i_c_start + i_c_, i_b]
                    j_c = collider_state.contact_sort_idx[i_c_start + j_c_, i_b]
                    j_ga = collider_state.contact_data.geom_a_idx[j_c, i_b]
                    j_gb = collider_state.contact_data.geom_b_idx[j_c, i_b]
                    key_j = collider_state.contact_sort_key[j_c, i_b]
                    j_c_input_ = collider_state.contact_sort_input_idx[j_c, i_b]
                    i_ga = collider_state.contact_data.geom_a_idx[i_c, i_b]
                    i_gb = collider_state.contact_data.geom_b_idx[i_c, i_b]
                    key_i = collider_state.contact_sort_key[i_c, i_b]
                    i_c_input_ = collider_state.contact_sort_input_idx[i_c, i_b]
                    # The comparison asks whether the later contact sorts before the earlier one
                    if func_is_contact_sorted_before(j_ga, j_gb, key_j, j_c_input_, i_ga, i_gb, key_i, i_c_input_):
                        is_unsorted_lane = True
                        if i_step_ > 0:
                            collider_state.contact_sort_idx[i_c_start + i_c_, i_b] = j_c
                            collider_state.contact_sort_idx[i_c_start + j_c_, i_b] = i_c
            if i_step_ == 0:
                is_unsorted = su.qd_block_any(is_unsorted_lane)
            qd.simt.subgroup.sync()


@qd.func
def func_contact_order_get(i_b: int, i_c_: int, collider_state: ColliderState, order: qd.template()):
    """Read the contact at position 'i_c_' of the ordering sorted by func_contact_heapsort in the given order."""
    i_c = 0
    if qd.static(order == CONTACT_ORDER.POSITION):
        i_c = collider_state.contact_lex_idx[i_c_, i_b]
    else:
        i_c = collider_state.contact_sort_idx[i_c_, i_b]
    return i_c


@qd.func
def func_contact_order_set(i_b: int, i_c_: int, i_c: int, collider_state: ColliderState, order: qd.template()):
    """Write the contact at position 'i_c_' of the ordering sorted by func_contact_heapsort in the given order."""
    if qd.static(order == CONTACT_ORDER.POSITION):
        collider_state.contact_lex_idx[i_c_, i_b] = i_c
    else:
        collider_state.contact_sort_idx[i_c_, i_b] = i_c


@qd.func
def func_contact_is_after(i_b: int, i_c: int, j_c: int, collider_state: ColliderState, order: qd.template()):
    """Whether contact 'i_c' sorts after contact 'j_c' in the given order (see CONTACT_ORDER), ties broken by index.

    The intrinsic order compares the whole data of the contacts, their positions and normals last, so that only
    identical contacts tie, whose order does not matter. Its first keys already separate all other contacts, so the
    others are read only when those tie, sparing the sort the latency of their reads.
    """
    # Sort key of each contact, compared lexicographically, in two stages read one after the other
    keys = qd.Matrix.zero(gs.qd_float, 2, 3)
    for i_side, k_c in qd.static(enumerate((i_c, j_c))):
        key = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(order == CONTACT_ORDER.LINK_PAIR):
            i_la = collider_state.contact_data.link_a_idx[k_c, i_b]
            i_lb = collider_state.contact_data.link_b_idx[k_c, i_b]
            key[0], key[1], key[2] = qd.min(i_la, i_lb), qd.max(i_la, i_lb), k_c
        elif qd.static(order == CONTACT_ORDER.INTRINSIC):
            key[0] = collider_state.contact_data.geom_a_idx[k_c, i_b]
            key[1] = collider_state.contact_data.geom_b_idx[k_c, i_b]
            key[2] = collider_state.contact_proj_v[k_c, i_b]
        else:
            key[0], key[1], key[2] = (
                collider_state.contact_sort_key[k_c, i_b],
                collider_state.contact_proj_v[k_c, i_b],
                k_c,
            )
        for i in qd.static(range(3)):
            keys[i_side, i] = key[i]
    is_after = False
    is_tied = True
    for i in qd.static(range(3)):
        if is_tied:
            if keys[0, i] > keys[1, i]:
                is_after = True
                is_tied = False
            elif keys[0, i] < keys[1, i]:
                is_tied = False
    if qd.static(order == CONTACT_ORDER.INTRINSIC):
        if is_tied:
            keys_tail = qd.Matrix.zero(gs.qd_float, 2, 7)
            for i_side, k_c in qd.static(enumerate((i_c, j_c))):
                pos = collider_state.contact_data.pos[k_c, i_b]
                normal = collider_state.contact_data.normal[k_c, i_b]
                keys_tail[i_side, 0] = collider_state.contact_data.penetration[k_c, i_b]
                for i in qd.static(range(3)):
                    keys_tail[i_side, 1 + i] = pos[i]
                    keys_tail[i_side, 4 + i] = normal[i]
            for i in qd.static(range(7)):
                if is_tied:
                    if keys_tail[0, i] > keys_tail[1, i]:
                        is_after = True
                        is_tied = False
                    elif keys_tail[0, i] < keys_tail[1, i]:
                        is_tied = False
    return is_after


@qd.func
def func_contact_heapsort(i_b: int, i_c_start: int, i_c_end: int, collider_state: ColliderState, order: qd.template()):
    """Sort a range of contacts in place by heapsort, in linearithmic time and without extra memory.

    In the POSITION order (see CONTACT_ORDER), the bucket-logical indices in 'contact_lex_idx' are sorted by the
    projections of the contacts on the plane, held in 'contact_sort_key' and 'contact_proj_v'. Otherwise the contact
    indices in 'contact_sort_idx' are sorted by link pair, or by their intrinsic data with the frame-local order key
    held in 'contact_proj_v' at the contact index. Position alone would leave coincident contacts of different geoms
    (adjacent ring wedges touching the pole at one shared point) tied, in an order that changes from run to run.
    """
    n_contacts = i_c_end - i_c_start
    # The first n_contacts // 2 rounds sift each internal node down to build the max-heap, the next n_contacts - 1
    # rounds move its root behind the shrinking heap and sift the new root down. A single sift serves both.
    for i_round in range(n_contacts // 2 + n_contacts - 1):
        i_c_ = n_contacts // 2 - 1 - i_round
        n_contacts_heap = n_contacts
        if i_round >= n_contacts // 2:
            i_c_ = 0
            n_contacts_heap = n_contacts - 1 - (i_round - n_contacts // 2)
            i_c_top = func_contact_order_get(i_b, i_c_start, collider_state, order)
            i_c_last = func_contact_order_get(i_b, i_c_start + n_contacts_heap, collider_state, order)
            func_contact_order_set(i_b, i_c_start, i_c_last, collider_state, order)
            func_contact_order_set(i_b, i_c_start + n_contacts_heap, i_c_top, collider_state, order)
        i_c = func_contact_order_get(i_b, i_c_start + i_c_, collider_state, order)
        # The sift descends one level of the heap per step
        for i_level in range(n_contacts_heap):
            if 2 * i_c_ + 1 >= n_contacts_heap:
                break
            # Each step compares the later child with the earlier one, then the larger child with the node, both in
            # one loop so that the comparison is inlined once
            j_c_ = 2 * i_c_ + 1
            j_c = func_contact_order_get(i_b, i_c_start + j_c_, collider_state, order)
            k_c = j_c
            if j_c_ + 1 < n_contacts_heap:
                k_c = func_contact_order_get(i_b, i_c_start + j_c_ + 1, collider_state, order)
            is_after = False
            for i_cmp in range(2):
                i_c_lhs, i_c_rhs = k_c, j_c
                if i_cmp == 1:
                    i_c_lhs, i_c_rhs = j_c, i_c
                is_after = False
                if i_cmp == 1 or j_c_ + 1 < n_contacts_heap:
                    is_after = func_contact_is_after(i_b, i_c_lhs, i_c_rhs, collider_state, order)
                if i_cmp == 0 and is_after:
                    j_c_ += 1
                    j_c = k_c
            if is_after:
                func_contact_order_set(i_b, i_c_start + i_c_, j_c, collider_state, order)
                i_c_ = j_c_
            else:
                break
        func_contact_order_set(i_b, i_c_start + i_c_, i_c, collider_state, order)


@qd.func
def func_contact_sort_key(i_la: int, i_lb: int, i_ga: int, i_gb: int, frame_key: float):
    """Leading keys of a contact in the order of phase 1 of the contact pruning (see func_contact_is_before).

    Returns the link pair, the geom pair and the frame order key 'frame_key' of the contact between geoms 'i_ga' and
    'i_gb' of links 'i_la' and 'i_lb'.
    """
    return qd.Struct(
        i_l_min=qd.min(i_la, i_lb),
        i_l_max=qd.max(i_la, i_lb),
        i_ga=i_ga,
        i_gb=i_gb,
        frame_key=frame_key,
    )


@qd.func
def func_contact_is_before(
    i_b: int, i_c: int, j_c: int, key_i: qd.template(), key_j: qd.template(), collider_state: ColliderState
):
    """Whether one contact sorts before another in the order of phase 1 of the contact pruning.

    Contacts are ordered by link pair, then geom pair, then frame order key ('contact_proj_v', see
    func_contact_frame_order_key), then intrinsic order (see func_contact_is_after), the lower index going first among
    identical contacts. The link indices are compared themselves, as a key packing them loses exactness and lets
    distinct pairs interleave in the order of their contact indices, which the racy atomic slot reservation of the
    narrowphase sets. 'key_i' and 'key_j' are the leading keys of both contacts (see func_contact_sort_key), and the
    intrinsic order alone reads the contact data.

    Returns whether contact 'i_c' of environment 'i_b' sorts before contact 'j_c'.
    """
    is_before = False
    is_tied = False
    if key_i.i_l_min != key_j.i_l_min:
        is_before = key_i.i_l_min < key_j.i_l_min
    elif key_i.i_l_max != key_j.i_l_max:
        is_before = key_i.i_l_max < key_j.i_l_max
    elif key_i.i_ga != key_j.i_ga:
        is_before = key_i.i_ga < key_j.i_ga
    elif key_i.i_gb != key_j.i_gb:
        is_before = key_i.i_gb < key_j.i_gb
    elif key_i.frame_key < key_j.frame_key:
        is_before = True
    elif not key_j.frame_key < key_i.frame_key:
        is_tied = True
    if is_tied:
        # One loop runs both comparisons, so that the comparison is inlined once
        is_after_ji = False
        is_after_ij = False
        for i_cmp in range(2):
            i_c_lhs, i_c_rhs = j_c, i_c
            if i_cmp == 1:
                i_c_lhs, i_c_rhs = i_c, j_c
            is_after = func_contact_is_after(i_b, i_c_lhs, i_c_rhs, collider_state, CONTACT_ORDER.INTRINSIC)
            if i_cmp == 0:
                is_after_ji = is_after
            else:
                is_after_ij = is_after
        is_before = is_after_ji or (i_c < j_c and not is_after_ij)
    return is_before


@qd.func
def func_contact_link_pair_end(i_b: int, i_c_start: int, n_contacts: int, collider_state: ColliderState):
    """End of the bucket of contacts sharing the link pair of the contact at 'i_c_start', sorted by link pair.

    Bucket boundaries are derived from the link ids, which the sort groups contiguously.
    """
    i_c_head = collider_state.contact_sort_idx[i_c_start, i_b]
    i_la_head = collider_state.contact_data.link_a_idx[i_c_head, i_b]
    i_lb_head = collider_state.contact_data.link_b_idx[i_c_head, i_b]
    i_c_end = i_c_start + 1
    for i_c_ in range(i_c_start + 1, n_contacts):
        i_c = collider_state.contact_sort_idx[i_c_, i_b]
        i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
        i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
        if qd.min(i_la, i_lb) != qd.min(i_la_head, i_lb_head) or qd.max(i_la, i_lb) != qd.max(i_la_head, i_lb_head):
            break
        i_c_end = i_c_ + 1
    return i_c_end


@qd.func
def func_contact_patch_end(i_b: int, i_c_start: int, n_contacts: int, collider_state: ColliderState, cos_tol: float):
    """Find the end of the patch that a contact opens, in a bucket of contacts grouped by func_contact_group_by_normal.

    The patch of the contact at 'i_c_start', among the first 'n_contacts' contacts, runs up to the first contact of
    another link pair or whose normal leaves the axis of its own by an angle of cosine below 'cos_tol'. A contact of a
    later patch agrees with no earlier first contact, or it would have joined its patch.
    """
    i_c_head = collider_state.contact_sort_idx[i_c_start, i_b]
    normal_head = collider_state.contact_data.normal[i_c_head, i_b]
    i_c_pair_end = func_contact_link_pair_end(i_b, i_c_start, n_contacts, collider_state)
    i_c_end = i_c_pair_end
    for i_c_ in range(i_c_start + 1, i_c_pair_end):
        i_c = collider_state.contact_sort_idx[i_c_, i_b]
        if i_c_ < i_c_end and qd.abs(collider_state.contact_data.normal[i_c, i_b].dot(normal_head)) < cos_tol:
            i_c_end = i_c_
    return i_c_end


@qd.func
def func_contact_patch_end_coop(
    i_lane: int,
    i_b: int,
    i_c_start: int,
    n_contacts: int,
    collider_state: ColliderState,
    cos_tol: float,
    is_patch: qd.template(),
):
    """End of the bucket or of the patch that a contact opens, found by the 32 lanes of a block together.

    The bucket of the contact at 'i_c_start', among the first 'n_contacts' contacts sorted by link pair, ends at the
    first contact of another link pair, as func_contact_link_pair_end finds it. The patch ('is_patch' set) ends there
    too, or earlier at the first contact whose normal leaves the axis of its own by an angle of cosine below 'cos_tol',
    as func_contact_patch_end finds it. The lanes test 32 contacts at a time, so that the walk waits on one read of the
    contacts per 32 of them instead of one per contact. Every lane receives the end.
    """
    i_c_head = collider_state.contact_sort_idx[i_c_start, i_b]
    i_la_head = collider_state.contact_data.link_a_idx[i_c_head, i_b]
    i_lb_head = collider_state.contact_data.link_b_idx[i_c_head, i_b]
    i_l_min_head = qd.min(i_la_head, i_lb_head)
    i_l_max_head = qd.max(i_la_head, i_lb_head)
    normal_head = collider_state.contact_data.normal[i_c_head, i_b]
    i_c_end = n_contacts
    for i_chunk_ in range((n_contacts - i_c_start - 1 + 31) // 32):
        if i_c_end == n_contacts:
            i_c_ = i_c_start + 1 + i_chunk_ * 32 + i_lane
            i_c_end_lane = n_contacts
            if i_c_ < n_contacts:
                i_c = collider_state.contact_sort_idx[i_c_, i_b]
                i_la = collider_state.contact_data.link_a_idx[i_c, i_b]
                i_lb = collider_state.contact_data.link_b_idx[i_c, i_b]
                is_end = qd.min(i_la, i_lb) != i_l_min_head or qd.max(i_la, i_lb) != i_l_max_head
                if qd.static(is_patch):
                    is_end = is_end or qd.abs(collider_state.contact_data.normal[i_c, i_b].dot(normal_head)) < cos_tol
                if is_end:
                    i_c_end_lane = i_c_
            i_c_end = su.qd_block_min(i_c_end_lane)
    return i_c_end


@qd.func
def func_contact_group_by_normal(i_b: int, i_c_start: int, i_c_end: int, collider_state: ColliderState, cos_tol: float):
    """Group a link-pair bucket of contacts into patches of agreeing normals, keeping their order within each patch.

    A patch holds the contacts whose normals lie along the axis of its first contact within an angle of cosine
    'cos_tol', and the support polygon prunes within a patch only: a contact along another normal transmits a wrench
    the others do not span. Each contact of the bucket between 'i_c_start' and 'i_c_end' joins the first patch it
    agrees with, in the order of the bucket, which ends up sorted by patch, each patch running up to
    func_contact_patch_end.
    """
    # The bucket-logical offsets of the first contacts of the patches go to contact_hull_idx, free until the support
    # polygon is built, the patch of each contact to contact_sort_key at its index, free once the bucket is sorted, and
    # the bucket gathered patch by patch to contact_lex_idx, free alike
    n_patches = 0
    for i_c_ in range(i_c_start, i_c_end):
        i_c = collider_state.contact_sort_idx[i_c_, i_b]
        normal = collider_state.contact_data.normal[i_c, i_b]
        j_c_patch_ = -1
        for i_patch in range(n_patches):
            if j_c_patch_ < 0:
                j_c_head_ = collider_state.contact_hull_idx[i_c_start + i_patch, i_b]
                i_c_head = collider_state.contact_sort_idx[i_c_start + j_c_head_, i_b]
                if qd.abs(collider_state.contact_data.normal[i_c_head, i_b].dot(normal)) >= cos_tol:
                    j_c_patch_ = j_c_head_
        if j_c_patch_ < 0:
            j_c_patch_ = i_c_ - i_c_start
            collider_state.contact_hull_idx[i_c_start + n_patches, i_b] = j_c_patch_
            n_patches += 1
        collider_state.contact_sort_key[i_c, i_b] = j_c_patch_
    i_c_next_ = i_c_start
    for i_patch in range(n_patches):
        j_c_head_ = collider_state.contact_hull_idx[i_c_start + i_patch, i_b]
        for i_c_ in range(i_c_start + j_c_head_, i_c_end):
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            if qd.cast(collider_state.contact_sort_key[i_c, i_b], gs.qd_int) == j_c_head_:
                collider_state.contact_lex_idx[i_c_next_, i_b] = i_c
                i_c_next_ += 1
    for i_c_ in range(i_c_start, i_c_end):
        collider_state.contact_sort_idx[i_c_, i_b] = collider_state.contact_lex_idx[i_c_, i_b]


@qd.func
def func_contact_group_by_normal_coop(
    i_lane: int, i_b: int, i_c_start: int, i_c_end: int, collider_state: ColliderState, cos_tol: float
) -> bool:
    """Warp-parallel counterpart of func_contact_group_by_normal for buckets up to 64 contacts.

    Returns whether any resulting patch holds at least 3 contacts (only those patches can prune contacts in phase 2).
    Always writes the grouped permutation back to contact_sort_idx so non-transitive normal agreement cannot expose a
    spurious 3-contact run when another bucket triggers phase 2. Falls back to lane 0 for buckets exceeding 64 contacts.
    """
    N_LANES = qd.static(32)
    n_bucket = i_c_end - i_c_start
    has_large_patch = False
    if n_bucket <= 2 * N_LANES:
        is_rem_0 = i_lane < n_bucket
        is_rem_1 = (i_lane + N_LANES) < n_bucket
        i_c_0 = 0
        i_c_1 = 0
        normal_0 = qd.Vector.zero(gs.qd_float, 3)
        normal_1 = qd.Vector.zero(gs.qd_float, 3)
        if is_rem_0:
            i_c_0 = collider_state.contact_sort_idx[i_c_start + i_lane, i_b]
            normal_0 = collider_state.contact_data.normal[i_c_0, i_b]
        if is_rem_1:
            i_c_1 = collider_state.contact_sort_idx[i_c_start + i_lane + N_LANES, i_b]
            normal_1 = collider_state.contact_data.normal[i_c_1, i_b]
        i_c_out_0_ = 0
        i_c_out_1_ = 0
        i_c_out_ = i_c_start
        for _ in range(n_bucket):
            if i_c_out_ >= i_c_end:
                break
            i_lane_head_0 = su.qd_block_min(i_lane if is_rem_0 else N_LANES)
            normal_head = qd.Vector.zero(gs.qd_float, 3)
            if i_lane_head_0 < N_LANES:
                for j in qd.static(range(3)):
                    normal_head[j] = su.qd_block_shuffle(normal_0[j], i_lane_head_0)
            else:
                i_lane_head_1 = su.qd_block_min(i_lane if is_rem_1 else N_LANES)
                for j in qd.static(range(3)):
                    normal_head[j] = su.qd_block_shuffle(normal_1[j], i_lane_head_1)
            is_hit_0 = is_rem_0 and (qd.abs(normal_0.dot(normal_head)) >= cos_tol)
            is_hit_1 = is_rem_1 and (qd.abs(normal_1.dot(normal_head)) >= cos_tol)
            n_hit_incl_0, n_hit_0 = su.qd_block_scan(1 if is_hit_0 else 0)
            if is_hit_0:
                i_c_out_0_ = i_c_out_ + n_hit_incl_0 - 1
                is_rem_0 = False
            i_c_out_ = i_c_out_ + n_hit_0
            n_hit_incl_1, n_hit_1 = su.qd_block_scan(1 if is_hit_1 else 0)
            if is_hit_1:
                i_c_out_1_ = i_c_out_ + n_hit_incl_1 - 1
                is_rem_1 = False
            i_c_out_ = i_c_out_ + n_hit_1
            if n_hit_0 + n_hit_1 >= 3:
                has_large_patch = True
        if i_lane < n_bucket:
            collider_state.contact_sort_idx[i_c_out_0_, i_b] = i_c_0
        if (i_lane + N_LANES) < n_bucket:
            collider_state.contact_sort_idx[i_c_out_1_, i_b] = i_c_1
    else:
        has_large_patch = True
        if i_lane == 0:
            func_contact_group_by_normal(i_b, i_c_start, i_c_end, collider_state, cos_tol)
    qd.simt.subgroup.sync()
    return has_large_patch


@qd.func
def func_contact_hull_vertex_pos(
    i_b: int, i_c_start: int, j_c_: int, n_contacts_hull: int, collider_state: ColliderState
):
    """Projected position of the hull vertex 'j_c_', counted cyclically, whether removed or not.

    A removed vertex keeps its contact index encoded as negative (see func_contact_support_hull).
    """
    hull_entry = collider_state.contact_hull_idx[i_c_start + (j_c_ + n_contacts_hull) % n_contacts_hull, i_b]
    i_c_ = hull_entry if hull_entry >= 0 else -1 - hull_entry
    return qd.Vector([collider_state.contact_sort_key[i_c_, i_b], collider_state.contact_proj_v[i_c_, i_b]])


@qd.func
def func_contact_support_hull(
    i_b: int,
    i_c_start: int,
    i_c_end: int,
    collider_state: ColliderState,
    tol: float,
    rounding: float,
    eps: float,
    sort_positions: bool,
):
    """Find the support polygon of a patch of coplanar contacts, as the vertices of their convex hull in the plane.

    The contacts of the patch, identified by their bucket-logical indices in [i_c_start, i_c_end), are projected
    beforehand on the plane, with their coordinates in 'contact_sort_key' and 'contact_proj_v'. They are sorted
    lexicographically in 'contact_lex_idx' (see func_contact_heapsort), unless 'sort_positions' is unset because the
    caller sorted them already, and Andrew's monotone chain keeps the vertices of their exact convex hull. A single pass
    along the hull then drops some of the vertices whose removal shrinks the hull by less than the fraction 'tol' of its
    area, the points of its edges among them. The hull visits the points of an edge in their order along it, while the
    sort does not as soon as the edge is nearly parallel to the first sort axis, so a tolerance on the turns of the
    chain itself would drop a corner in place of a point of the edge. Every step is linear in the number of contacts
    but the sort, which is linearithmic.

    'rounding' is the length within which points of the patch count as lying on one line, relative to the size of the
    patch so that the outcome does not depend on where it stands. 'eps' bounds the relative rounding error of the float
    type (see gs.EPS).

    Return the simplified hull size and the deepest original corner's bucket-logical index (-1 if absent). Hull
    vertices are stored in 'contact_hull_idx' from 'i_c_start' on.
    """
    if sort_positions:
        func_contact_heapsort(i_b, i_c_start, i_c_end, collider_state, CONTACT_ORDER.POSITION)

    # Track the top two hull-stack entries in locals rather than re-reading the just-written contact_hull_idx slots.
    # On Apple Metal, reading a slot written in the previous iteration can return a stale value (a compiler bug), so
    # the re-read is avoided and only the deeper entry is reloaded.
    n_contacts_patch = i_c_end - i_c_start
    n_contacts_hull = 0
    i_c_top_ = qd.i32(-1)
    i_c_below_ = qd.i32(-1)
    for i_pass in range(2):
        # The lower chain walks the sorted contacts forward, the upper one backward from the second to last, down to
        # the leftmost one, which already sits at the bottom of the stack
        n_contacts_hull_base = 0 if i_pass == 0 else n_contacts_hull
        for i_step in range(n_contacts_patch if i_pass == 0 else n_contacts_patch - 1):
            j_c_ = i_c_start + i_step if i_pass == 0 else i_c_end - 2 - i_step
            i_c_ = collider_state.contact_lex_idx[j_c_, i_b]
            pos = qd.Vector([collider_state.contact_sort_key[i_c_, i_b], collider_state.contact_proj_v[i_c_, i_b]])
            # Each step pops a point of the stack, which holds at most the points of the patch
            for i_pop in range(n_contacts_patch):
                if n_contacts_hull < n_contacts_hull_base + 2 - i_pass:
                    break
                pos_below = qd.Vector(
                    [collider_state.contact_sort_key[i_c_below_, i_b], collider_state.contact_proj_v[i_c_below_, i_b]]
                )
                pos_top = qd.Vector(
                    [collider_state.contact_sort_key[i_c_top_, i_b], collider_state.contact_proj_v[i_c_top_, i_b]]
                )
                dir_top, dir = pos_top - pos_below, pos - pos_below
                # Under fused multiply-add contraction, the difference of two equal products evaluates to the rounding
                # error of one of them, of either sign, so coincident and collinear points would turn either way
                # depending on the compiler. A turn within the rounding error of its products counts as none.
                cross_lhs = dir_top[0] * dir[1]
                cross_rhs = dir_top[1] * dir[0]
                if cross_lhs - cross_rhs <= 2.0 * eps * (qd.abs(cross_lhs) + qd.abs(cross_rhs)):
                    n_contacts_hull -= 1
                    i_c_top_ = i_c_below_
                    if n_contacts_hull >= 2:
                        i_c_below_ = collider_state.contact_hull_idx[i_c_start + n_contacts_hull - 2, i_b]
                else:
                    break
            # The upper chain ends at the leftmost point, which opens the lower one, so that it only pops the points
            # its return makes redundant, its duplicates included. The n_contacts_hull < n_contacts_patch guard bounds
            # the stack to the patch size.
            if (i_pass == 0 or i_step < n_contacts_patch - 2) and n_contacts_hull < n_contacts_patch:
                collider_state.contact_hull_idx[i_c_start + n_contacts_hull, i_b] = i_c_
                i_c_below_ = i_c_top_
                i_c_top_ = i_c_
                n_contacts_hull = n_contacts_hull + 1

    # Area-based removal limits each lost triangle to 'tol' of the original hull area. Removing local minima keeps
    # adjacent corners for the next pass. Projected positions order near-equal losses (see area_rounding below).
    # Negative contact indices mark removed corners while their neighbours still read them during the pass.
    hull_area_doubled = gs.qd_float(0.0)
    hull_perimeter = gs.qd_float(0.0)
    # Collinear edge points follow the deep-interior rule. Preserve the deepest corner during area simplification
    i_c_deepest_ = -1
    penetration_max = gs.qd_float(-1.0)
    pos_prev = func_contact_hull_vertex_pos(i_b, i_c_start, n_contacts_hull - 1, n_contacts_hull, collider_state)
    for j_c_ in range(n_contacts_hull):
        pos = func_contact_hull_vertex_pos(i_b, i_c_start, j_c_, n_contacts_hull, collider_state)
        pos_next = func_contact_hull_vertex_pos(i_b, i_c_start, j_c_ + 1, n_contacts_hull, collider_state)
        hull_area_doubled += pos[0] * pos_next[1] - pos[1] * pos_next[0]
        hull_perimeter += (pos_next - pos).norm()
        dir_in, dir_out = pos - pos_prev, pos_next - pos
        area_corner = qd.abs(dir_in[0] * dir_out[1] - dir_in[1] * dir_out[0])
        if n_contacts_hull <= 2 or area_corner > rounding * (dir_in.norm() + dir_out.norm()):
            i_c_ = collider_state.contact_hull_idx[i_c_start + j_c_, i_b]
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
            penetration = collider_state.contact_data.penetration[i_c, i_b]
            if penetration > penetration_max:
                penetration_max = penetration
                i_c_deepest_ = i_c_
        pos_prev = pos
    area_tol = tol * qd.abs(hull_area_doubled)
    # Near-equal area losses use the projected positions to keep corner selection stable under positional rounding.
    area_rounding = rounding * hull_perimeter

    # A hull whose doubled area is within 'rounding' times its perimeter is a segment, every point within rounding of
    # one line. Its support is its two ends, the two vertices farthest apart, which a sweep to the farthest vertex from
    # any one, then from that one, finds. The turns along it, all of rounding size, would decide nothing.
    is_hull_segment = n_contacts_hull > 2 and qd.abs(hull_area_doubled) <= rounding * hull_perimeter
    if is_hull_segment:
        j_c1_ = 0
        j_c2_ = 0
        for i_sweep in qd.static(range(2)):
            pos_from = func_contact_hull_vertex_pos(i_b, i_c_start, j_c1_, n_contacts_hull, collider_state)
            dist_sq_max = gs.qd_float(-1.0)
            for j_c_ in range(n_contacts_hull):
                dist_sq = (
                    func_contact_hull_vertex_pos(i_b, i_c_start, j_c_, n_contacts_hull, collider_state) - pos_from
                ).norm_sqr()
                if dist_sq > dist_sq_max:
                    dist_sq_max = dist_sq
                    j_c2_ = j_c_
            if qd.static(i_sweep == 0):
                j_c1_ = j_c2_
        i_c1_ = collider_state.contact_hull_idx[i_c_start + j_c1_, i_b]
        i_c2_ = collider_state.contact_hull_idx[i_c_start + j_c2_, i_b]
        collider_state.contact_hull_idx[i_c_start, i_b] = i_c1_
        collider_state.contact_hull_idx[i_c_start + 1, i_b] = i_c2_
        n_contacts_hull = 2
    # A vertex turning by less than 'rounding' along its edges is collinear with its neighbours and goes whatever the
    # area it carries, while a genuine triangle keeps its three vertices, each carrying its whole area. Collinear
    # vertices obey the rule that spares one of two neighbours too: copies of one point a few roundings apart, which
    # overlapping geoms report, are each collinear with the other, and removing both would remove their corner. The
    # pass repeats until it removes nothing, each pass taking its losses on the hull as it found it, through a window
    # sliding along the hull over the vertex, its two neighbours and the next one, and the losses of the first three.
    n_contacts_kept = n_contacts_hull
    is_converged = False
    for i_pass in range(n_contacts_hull):
        if not is_converged and n_contacts_kept > 2:
            poss = qd.Matrix.zero(gs.qd_float, 5, 2)
            losses = qd.Vector.zero(gs.qd_float, 3)
            for i in qd.static(range(5)):
                pos = func_contact_hull_vertex_pos(i_b, i_c_start, i - 2, n_contacts_kept, collider_state)
                poss[i, 0], poss[i, 1] = pos[0], pos[1]
            for i in qd.static(range(3)):
                dir_in = qd.Vector([poss[i + 1, 0] - poss[i, 0], poss[i + 1, 1] - poss[i, 1]])
                dir_out = qd.Vector([poss[i + 2, 0] - poss[i + 1, 0], poss[i + 2, 1] - poss[i + 1, 1]])
                losses[i] = qd.abs(dir_in[0] * dir_out[1] - dir_in[1] * dir_out[0])
            for i in qd.static(range(4)):
                poss[i, 0], poss[i, 1] = poss[i + 1, 0], poss[i + 1, 1]
            for j_c_ in range(n_contacts_kept):
                dir_in = qd.Vector([poss[1, 0] - poss[0, 0], poss[1, 1] - poss[0, 1]])
                dir_out = qd.Vector([poss[2, 0] - poss[1, 0], poss[2, 1] - poss[1, 1]])
                is_between = dir_in.dot(dir_out) > 0.0
                is_vertex_collinear = losses[1] <= rounding * (dir_in.norm() + dir_out.norm())
                is_least = True
                for i in qd.static((0, 2)):
                    # Removal eligibility takes precedence over positional tie-breaking.
                    is_tie = qd.abs(losses[1] - losses[i]) <= area_rounding
                    is_tie = is_tie and ((losses[1] <= area_tol) == (losses[i] <= area_tol))
                    is_before = poss[1, 0] < poss[i, 0] or (poss[1, 0] <= poss[i, 0] and poss[1, 1] < poss[i, 1])
                    is_least = is_least and ((not is_tie and losses[1] < losses[i]) or (is_tie and is_before))
                if is_between and is_least and (is_vertex_collinear or losses[1] <= area_tol):
                    i_c_ = collider_state.contact_hull_idx[i_c_start + j_c_, i_b]
                    collider_state.contact_hull_idx[i_c_start + j_c_, i_b] = -1 - i_c_
                pos_last = func_contact_hull_vertex_pos(i_b, i_c_start, j_c_ + 3, n_contacts_kept, collider_state)
                for i in qd.static(range(3)):
                    poss[i, 0], poss[i, 1] = poss[i + 1, 0], poss[i + 1, 1]
                poss[3, 0], poss[3, 1] = pos_last[0], pos_last[1]
                losses[0], losses[1] = losses[1], losses[2]
                dir_in_2 = qd.Vector([poss[2, 0] - poss[1, 0], poss[2, 1] - poss[1, 1]])
                dir_out_2 = qd.Vector([poss[3, 0] - poss[2, 0], poss[3, 1] - poss[2, 1]])
                losses[2] = qd.abs(dir_in_2[0] * dir_out_2[1] - dir_in_2[1] * dir_out_2[0])
            n_left = 0
            for j_c_ in range(n_contacts_kept):
                i_c_ = collider_state.contact_hull_idx[i_c_start + j_c_, i_b]
                if i_c_ >= 0:
                    collider_state.contact_hull_idx[i_c_start + n_left, i_b] = i_c_
                    n_left += 1
            is_converged = n_left == n_contacts_kept
            n_contacts_kept = n_left
    return n_contacts_kept, i_c_deepest_


@qd.func
def func_contact_patch_basis(normal: qd.types.vector(3)):
    """Orthonormal basis of the plane of a contact patch of unit normal 'normal'.

    The first axis is the world axis least aligned with the normal, projected onto the plane and normalized, the
    second one is the normal crossed with the first one. The world axis follows the normal alone, so every lane that
    holds the same normal gets the same basis.
    """
    normal_abs = qd.abs(normal)
    axis = qd.Vector([1.0, 0.0, 0.0], dt=gs.qd_float)
    if normal_abs[1] < normal_abs[0] and normal_abs[1] < normal_abs[2]:
        axis = qd.Vector([0.0, 1.0, 0.0])
    elif normal_abs[2] < normal_abs[0] and normal_abs[2] <= normal_abs[1]:
        axis = qd.Vector([0.0, 0.0, 1.0])
    axis_u = axis - axis.dot(normal) * normal
    axis_u /= axis_u.norm()
    return axis_u, normal.cross(axis_u)


@qd.func
def func_clamp_prune_contacts(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    is_masked: qd.template(),
    errno: qd.Tensor,
):
    """Clamp + (optional) link-pair pruning, in one per-env loop pass.

    Builds a logical-to-physical contact permutation in contact_sort_idx rather than rewriting contact_data. After this
    func runs, downstream consumers read the contact at sorted position i_c_ by indirecting through
    contact_data.X[contact_sort_idx[i_c_, i_b], i_b]. The physical layout of contact_data is left intact.

    Phases per env (gated at compile time by collider_config):
    - Always: clamp n_contacts to max_raw_contacts; initialise contact_sort_idx to the identity.
    - If has_prunable_contacts and not requires_grad: prune redundant contacts via 2D convex hull on the
      contact-patch plane (skipped at runtime when contact_pruning_tolerance is 0). Drops are realised by compacting
      contact_sort_idx rather than contact_data.
    - Always: clamp the surviving n_contacts to max_contacts (the budget sizing the contact constraint buffers) and
      flag OVERFLOW_CONTACTS in errno, which halts the simulation at the next errno check.
    - Always: sort the surviving live contacts in a deterministic order, independent of the racy atomic_add layout of
      the narrowphase (see func_sort_contacts_per_env).

    The pruning logic groups contacts by canonical (min(link_a_idx, link_b_idx), max(link_a_idx, link_b_idx)), splits
    each bucket into patches of normals lying along one axis (see func_contact_group_by_normal) and, for each patch of
    >= 3 contacts whose positions lie in a single plane (perpendicular to the patch's folded mean normal), keeps the 2D
    convex hull vertices and the deepest original corner beyond rounding tolerance. Patches whose positions span
    multiple planes are left untouched. Surviving contacts retain their normals. The patch mean normal sets the
    projection direction.

    The ``tol`` parameter bounds the angle in radians between the normals of a patch, and the coplanarity gate as a
    dimensionless slop fraction:
      max |out-of-plane offset| / in-plane radius <= tol.

    Phases (per env, scratch sized to max_raw_contacts):
    1. Group by canonical link-pair: heapsort ``contact_sort_idx`` by (min_link, max_link), then each bucket by the
       intrinsic data of its contacts (see CONTACT_ORDER), then group each bucket into patches.
    2. Per patch of >= 3 contacts: compute mean normal (folded to a common hemisphere). Check the coplanarity of the
       contact positions. If they share a plane, project to (u, v) and find their support polygon (see
       func_contact_support_hull). Mark survivors in contact_is_kept[] (indexed by bucket-logical position).
    3. Compact: squeeze dropped slots out of ``contact_sort_idx`` and update ``n_contacts``.
    """
    B = collider_state.n_contacts.shape[0]
    max_raw_contacts = collider_info.max_raw_contacts[None]
    max_contacts = collider_info.max_contacts[None]
    tol = collider_info.contact_pruning_tolerance[None]
    # The normals of a patch lie along the axis of its first contact within the angle 'tol' (see
    # func_contact_group_by_normal)
    cos_tol = 1.0 - 0.5 * tol * tol
    PRUNE_DEEP_PENETRATION_RATIO = collider_info.PRUNE_DEEP_PENETRATION_RATIO[None]
    EPS = rigid_info.EPS[None]

    qd.loop_config(name="clamp_prune_contacts", serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(B):
        is_active = True
        if qd.static(is_masked):
            is_active = qd.cast(envs_mask[i_b], qd.u1)
        if is_active:
            n_contacts = qd.min(collider_state.n_contacts[i_b], max_raw_contacts)
            collider_state.n_contacts[i_b] = n_contacts
            # The kept contacts of the sleepers lead the buffer in the order func_collider_clear_per_env gave them, and
            # the prune runs on the live contacts after them (see n_contacts_hibernated in collider/data.py)
            i_c_start = collider_state.n_contacts_hibernated[i_b]

            # Identity permutation of the live contacts. Required so downstream consumers can always indirect through
            # contact_sort_idx, even when pruning is inactive.
            for i_c in range(i_c_start, n_contacts):
                collider_state.contact_sort_idx[i_c, i_b] = i_c

            # === Pruning phase (link-pair support polygon). Gated by static config: only emitted when the
            # scene has multi-geom links / nonconvex / terrain, and not in autodiff mode. Skipped at runtime
            # when contact_pruning_tolerance is 0.
            if qd.static(collider_config.has_prunable_contacts and not rigid_config.requires_grad):
                if n_contacts - i_c_start >= 3 and tol > gs.qd_float(0.0):
                    # Phase 1: sort contact_sort_idx by canonical (min_link, max_link) pair. It already holds the
                    # identity from the unconditional init above.
                    func_contact_heapsort(i_b, i_c_start, n_contacts, collider_state, CONTACT_ORDER.LINK_PAIR)

                    # Deterministic within-bucket order. The sort above only orders by link pair, so contacts sharing
                    # one keep the non-deterministic physical layout (atomic_add slot reservation, multi-pass
                    # narrowphase). Sorting each bucket by the intrinsic data of its contacts makes the sums over the
                    # bucket and the survivor set reproducible. The frame-local order key of each contact is held in
                    # contact_proj_v at its index, so every bucket is sorted before the walk below, whose projections
                    # overwrite these keys. A single contact is already in order. The bucket is then grouped into
                    # patches, which the walk below prunes one by one (see func_contact_group_by_normal).
                    j_c_start = i_c_start
                    for i_bucket in range(n_contacts - i_c_start):
                        if j_c_start >= n_contacts:
                            break
                        j_c_end = func_contact_link_pair_end(i_b, j_c_start, n_contacts, collider_state)
                        if j_c_end - j_c_start >= 2:
                            for j_c_ in range(j_c_start, j_c_end):
                                i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                collider_state.contact_proj_v[i_c, i_b] = func_contact_frame_order_key(
                                    i_c, i_b, dyn_state, collider_state
                                )
                            func_contact_heapsort(i_b, j_c_start, j_c_end, collider_state, CONTACT_ORDER.INTRINSIC)
                        if func_contact_patch_end(i_b, j_c_start, n_contacts, collider_state, cos_tol) < j_c_end:
                            func_contact_group_by_normal(i_b, j_c_start, j_c_end, collider_state, cos_tol)
                        j_c_start = j_c_end

                    # Default: keep everything. Patches that pass the gates flip their entries to drop and then mark
                    # only hull-vertex contacts as keep again.
                    for i_c_ in range(n_contacts):
                        collider_state.contact_is_kept[i_c_, i_b] = 1

                    # Phase 2: walk the patches of each link pair (logical-contiguous after the sorts above).
                    j_c_start = i_c_start
                    for i_patch in range(n_contacts - i_c_start):
                        if j_c_start >= n_contacts:
                            break
                        j_c_end = func_contact_patch_end(i_b, j_c_start, n_contacts, collider_state, cos_tol)
                        n_contacts_patch = j_c_end - j_c_start

                        if n_contacts_patch >= 3:
                            i_c_head = collider_state.contact_sort_idx[j_c_start, i_b]

                            # Mean normal (folded to the hemisphere of contact at j_c_start) and centroid.
                            normal_ref = collider_state.contact_data.normal[i_c_head, i_b]
                            mean_normal = qd.Vector.zero(gs.qd_float, 3)
                            centroid = qd.Vector.zero(gs.qd_float, 3)
                            for j_c_ in range(j_c_start, j_c_end):
                                i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                normal_c = collider_state.contact_data.normal[i_c, i_b]
                                sign = gs.qd_float(1.0)
                                if normal_ref.dot(normal_c) < 0.0:
                                    sign = -1.0
                                mean_normal += sign * normal_c
                                centroid += collider_state.contact_data.pos[i_c, i_b]
                            centroid *= 1.0 / n_contacts_patch
                            mean_normal_norm = mean_normal.norm()

                            # Hoisted out so the hull-build branch below can read it (quadrants scopes per if).
                            radius_sq_max = gs.qd_float(0.0)

                            is_coplanar = mean_normal_norm > EPS
                            if is_coplanar:
                                mean_normal /= mean_normal_norm

                                # Coplanarity: positions must lie in a single plane perpendicular to the mean normal.
                                # No per-contact normal check: a contact whose normal is diagonal (e.g. an edge-vs-edge
                                # contact at a corner of the contact patch) still participates in the 2D hull because
                                # its position is a vertex of the patch. Dropping a collinear-edge contact in the same
                                # patch is justified by the positional support polygon regardless of that contact's
                                # normal direction.
                                offset_max = gs.qd_float(0.0)
                                for j_c_ in range(j_c_start, j_c_end):
                                    i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                    delta = collider_state.contact_data.pos[i_c, i_b] - centroid
                                    offset = qd.abs(delta.dot(mean_normal))
                                    if offset > offset_max:
                                        offset_max = offset
                                    radius_sq = delta.norm_sqr() - offset**2
                                    if radius_sq > radius_sq_max:
                                        radius_sq_max = radius_sq

                                if offset_max > tol * qd.sqrt(radius_sq_max):
                                    is_coplanar = False

                            if is_coplanar:
                                axis_u, axis_v = func_contact_patch_basis(mean_normal)

                                # Project patch contacts to (u, v). contact_sort_key holds u, contact_proj_v holds v.
                                # Both are indexed by bucket-logical position so the (u, v) sort below reads them
                                # without another indirection. The projections are taken relative to the centroid, so
                                # that their rounding scales with the patch rather than with its distance to the
                                # origin, which the area of the support polygon would otherwise cancel down to.
                                for j_c_ in range(j_c_start, j_c_end):
                                    i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                    delta = collider_state.contact_data.pos[i_c, i_b] - centroid
                                    collider_state.contact_sort_key[j_c_, i_b] = delta.dot(axis_u)
                                    collider_state.contact_proj_v[j_c_, i_b] = delta.dot(axis_v)

                                for j_c_ in range(j_c_start, j_c_end):
                                    collider_state.contact_lex_idx[j_c_, i_b] = j_c_
                                n_contacts_hull, j_c_deepest_ = func_contact_support_hull(
                                    i_b,
                                    j_c_start,
                                    j_c_end,
                                    collider_state,
                                    tol,
                                    rounding=qd.sqrt(EPS * radius_sq_max),
                                    eps=EPS,
                                    sort_positions=True,
                                )

                                # Overwrite contact_is_kept[j_c_start..j_c_end) with the final drop/keep flags: drop
                                # everything, then mark hull vertices keep.
                                for j_c_ in range(j_c_start, j_c_end):
                                    collider_state.contact_is_kept[j_c_, i_b] = 0
                                for k_c_ in range(n_contacts_hull):
                                    j_c_ = collider_state.contact_hull_idx[j_c_start + k_c_, i_b]
                                    collider_state.contact_is_kept[j_c_, i_b] = 1

                                # Restore non-hull contacts whose penetration is much deeper than the hull boundary's
                                # average. The support-polygon argument says interior contacts are wrench-redundant
                                # only when ALL contacts share the same normal and penetration; a contact with
                                # substantially higher penetration than the hull's average represents a distinct
                                # physical support (the handle of a fork resting beyond its tines, the deep middle of a
                                # long geom) and dropping it lets the geom sink into the surface. The 3x factor is well
                                # above the typical ~1.x penetration spread on transient/rocking faces (so
                                # non-uniform-penetration buckets like irregular mesh contacts keep only the hull) but
                                # well below the deep interior penetrations seen when a non-flat geom rests inside its
                                # convex envelope (so genuine deep supports are restored).
                                hull_penetration_max = gs.qd_float(0.0)
                                for k_c_ in range(n_contacts_hull):
                                    j_c_ = collider_state.contact_hull_idx[j_c_start + k_c_, i_b]
                                    i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                    penetration = collider_state.contact_data.penetration[i_c, i_b]
                                    if penetration > hull_penetration_max:
                                        hull_penetration_max = penetration
                                # Preserve the deepest corner when simplifying the hull. Estimate the rounding of the
                                # penetration from the two surface witnesses and the patch radius.
                                if j_c_deepest_ >= 0:
                                    i_c_deepest = collider_state.contact_sort_idx[j_c_deepest_, i_b]
                                    penetration_max = collider_state.contact_data.penetration[i_c_deepest, i_b]
                                    penetration_rounding = EPS * (
                                        2.0 * collider_state.contact_data.pos[i_c_deepest, i_b].norm()
                                        + penetration_max
                                        + 2.0 * qd.sqrt(radius_sq_max)
                                    )
                                    if penetration_max > hull_penetration_max + penetration_rounding:
                                        collider_state.contact_is_kept[j_c_deepest_, i_b] = 1
                                deep_keep_threshold = PRUNE_DEEP_PENETRATION_RATIO * hull_penetration_max
                                for j_c_ in range(j_c_start, j_c_end):
                                    if collider_state.contact_is_kept[j_c_, i_b] == 0:
                                        i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                        if collider_state.contact_data.penetration[i_c, i_b] > deep_keep_threshold:
                                            collider_state.contact_is_kept[j_c_, i_b] = 1

                        j_c_start = j_c_end

                    # Phase 3: compact contact_sort_idx by squeezing out dropped slots.
                    i_c_next_ = i_c_start
                    for i_c_ in range(i_c_start, n_contacts):
                        if collider_state.contact_is_kept[i_c_, i_b] != 0:
                            if i_c_next_ != i_c_:
                                collider_state.contact_sort_idx[i_c_next_, i_b] = collider_state.contact_sort_idx[
                                    i_c_, i_b
                                ]
                            i_c_next_ = i_c_next_ + 1
                    collider_state.n_contacts[i_b] = i_c_next_

            # The contact constraint buffers are sized to 4 * max_contacts, so any surviving contact beyond that budget
            # would write out of bounds. Clamp and flag the env: check_errno halts the simulation with a request to
            # increase 'max_contacts'.
            if collider_state.n_contacts[i_b] > max_contacts:
                collider_state.n_contacts[i_b] = max_contacts
                errno[i_b] = errno[i_b] | RIGID_ERROR_CODE.OVERFLOW_CONTACTS

            func_sort_contacts_per_env(i_b, i_c_start, collider_state.n_contacts[i_b], dyn_state, collider_state)


@qd.func
def func_clamp_prune_contacts_coop(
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
    """GPU-only cooperative variant of func_clamp_prune_contacts, running each env on a block of warps or on one warp.

    Same clamp + prune algorithm, under the same gates, and same contract (mandatory clamp + identity-init
    contact_sort_idx + phase-3 compact) as func_clamp_prune_contacts, the deterministic sort of the surviving live
    contacts included.
    Difference from func_clamp_prune_contacts: the warps running an env split its work:
      - PARALLEL over contacts, every thread: per-contact init and the phase-1 sort.
      - PARALLEL over contacts, the lanes of one warp: bucket and patch ends, the phase-3 compact and the final sort.
      - PARALLEL over patches, one warp each: mean-normal / centroid reductions, coplanarity reduction, in-plane
        projection writes and lexicographic ranks.
      - PARALLEL over patches, one thread each: support polygon, hull-mark and deep-penetration restore.
      - SERIAL on lane 0: grouping of a bucket of several patches.
    """
    B = collider_state.n_contacts.shape[0]
    max_raw_contacts = collider_info.max_raw_contacts[None]
    max_contacts = collider_info.max_contacts[None]
    tol = collider_info.contact_pruning_tolerance[None]
    # See func_clamp_prune_contacts
    cos_tol = 1.0 - 0.5 * tol * tol
    PRUNE_DEEP_PENETRATION_RATIO = collider_info.PRUNE_DEEP_PENETRATION_RATIO[None]
    EPS = rigid_info.EPS[None]
    # The prune runs under the gates of func_clamp_prune_contacts
    has_pruning = qd.static(collider_config.has_prunable_contacts and not rigid_config.requires_grad)

    # A block of N_WARPS warps of N_LANES lanes runs one env: the warps sort its contacts together, then share out the
    # patches of a round, each warp computing the statistics of its patches with its own lanes, and each lane of the
    # block building the support polygon of one patch. A batch filling the GPU with blocks several times over runs an
    # env on each warp instead, its warp barriers standing for those of the block, so that the envs of a few contacts,
    # the bulk of most scenes, keep the warps of the block busy. Each such env takes a quarter of the shared arrays.
    N_LANES = qd.static(32)
    N_WARPS = qd.static(4)
    # Contacts whose sort keys the block holds in shared memory, two per thread (see phase 1)
    MAX_CONTACTS_STAGED = qd.static(2 * N_LANES * N_WARPS)
    n_envs_group = N_WARPS
    if B < collider_config.n_gpu_cores // 8:
        n_envs_group = 1
    n_groups = (B + n_envs_group - 1) // n_envs_group
    n_warps = N_WARPS // n_envs_group
    n_threads = N_LANES * n_warps
    qd.loop_config(name="clamp_prune_contacts_coop", block_dim=N_LANES * N_WARPS)
    for i_group, tid in qd.ndrange(n_groups, N_LANES * N_WARPS):
        i_lane = tid % N_LANES
        i_warp_block = tid // N_LANES
        sh_patches = qd.Struct(
            start=qd.simt.block.SharedArray((N_LANES * N_WARPS,), gs.qd_int),
            end=qd.simt.block.SharedArray((N_LANES * N_WARPS,), gs.qd_int),
            is_hull=qd.simt.block.SharedArray((N_LANES * N_WARPS,), gs.qd_int),
            radius_sq_max=qd.simt.block.SharedArray((N_LANES * N_WARPS,), gs.qd_float),
            n_patches_round=qd.simt.block.SharedArray((N_WARPS,), gs.qd_int),
            round_end=qd.simt.block.SharedArray((N_WARPS,), gs.qd_int),
        )
        sh_sort = qd.Struct(
            geoms_idx=qd.simt.block.SharedArray((MAX_CONTACTS_STAGED, 2), gs.qd_int),
            frame_key=qd.simt.block.SharedArray((MAX_CONTACTS_STAGED,), gs.qd_float),
            contacts_idx=qd.simt.block.SharedArray((MAX_CONTACTS_STAGED,), gs.qd_int),
        )
        i_region = i_warp_block // n_warps
        i_b = i_group * n_envs_group + i_region
        i_warp = i_warp_block % n_warps
        i_thread = i_warp * N_LANES + i_lane
        # The shared arrays an env takes: a quarter of each for an env of one warp, all of them otherwise
        max_contacts_staged = MAX_CONTACTS_STAGED // n_envs_group
        i_sh_sort = i_region * max_contacts_staged
        i_sh_patch = i_region * n_threads
        is_active = i_b < B
        if qd.static(is_masked):
            if is_active:
                is_active = qd.cast(envs_mask[i_b], qd.u1)
        if is_active:
            n_contacts = qd.min(collider_state.n_contacts[i_b], max_raw_contacts)
            i_c_start = collider_state.n_contacts_hibernated[i_b]
            # The end of the live contacts after the prune, which the lanes of the first warp alone know once it
            # compacts. That warp writes the contact count once, at the end.
            i_c_end = n_contacts

            # PARALLEL: clamp+init. Mirrors the fused kernel's unconditional init block: every env (including those
            # with fewer than 3 live contacts, where the prune/sort branch below is skipped) needs contact_sort_idx
            # set to identity over the live contacts so downstream consumers that always indirect through
            # contact_sort_idx (constraint solver, sensors) read valid permutations rather than stale data from the
            # previous step. contact_is_kept is set here for the same reason.
            for i_chunk_ in range((n_contacts - i_c_start + n_threads - 1) // n_threads):
                i_c = i_c_start + i_chunk_ * n_threads + i_thread
                if i_c < n_contacts:
                    if qd.static(has_pruning):
                        collider_state.contact_is_kept[i_c, i_b] = 1
                    collider_state.contact_sort_idx[i_c, i_b] = i_c

            n_contacts_live = n_contacts - i_c_start
            is_pruned = False
            if qd.static(has_pruning):
                is_pruned = n_contacts_live >= 3 and tol > gs.qd_float(0.0)
            # See phase 1
            is_staged = is_pruned and n_contacts_live <= max_contacts_staged and B > 1
            # The frame order keys of the contacts, computed at one call site over two passes. The first computes
            # the key of every live contact, which phase 1 sorts by, staging each contact with its geoms and its key
            # in a slot of the shared arrays. The second computes again the keys of the contacts surviving the
            # prune, phase 2 overwriting contact_sort_key with its projections, for the final sort.
            for i_pass in range(2):
                n_keys = 0
                n_threads_pass = n_threads
                i_thread_pass = i_thread
                is_pass_run = False
                if i_pass == 0:
                    n_keys = n_contacts_live
                    is_pass_run = n_contacts_live >= 2
                else:
                    if i_warp == 0 and is_pruned:
                        n_keys = qd.min(i_c_end, max_contacts) - i_c_start
                        n_threads_pass = N_LANES
                        i_thread_pass = i_lane
                        is_pass_run = n_keys >= 2
                if is_pass_run:
                    for i_chunk_ in range((n_keys + n_threads_pass - 1) // n_threads_pass):
                        i_c_ = i_chunk_ * n_threads_pass + i_thread_pass
                        if i_c_ < n_keys:
                            i_c = i_c_start + i_c_
                            if i_pass == 1:
                                i_c = collider_state.contact_sort_idx[i_c_start + i_c_, i_b]
                            i_ga = collider_state.contact_data.geom_a_idx[i_c, i_b]
                            i_gb = collider_state.contact_data.geom_b_idx[i_c, i_b]
                            frame_key = func_contact_frame_order_key(i_c, i_b, dyn_state, collider_state)
                            collider_state.contact_sort_key[i_c, i_b] = frame_key
                            # Phase 1 and the intrinsic order read the key there (see func_contact_is_after)
                            if qd.static(has_pruning):
                                collider_state.contact_proj_v[i_c, i_b] = frame_key
                            if i_pass == 0 and is_staged:
                                sh_sort.geoms_idx[i_sh_sort + i_c_, 0] = i_ga
                                sh_sort.geoms_idx[i_sh_sort + i_c_, 1] = i_gb
                                sh_sort.frame_key[i_sh_sort + i_c_] = frame_key
                                sh_sort.contacts_idx[i_sh_sort + i_c_] = i_c
                    if i_pass == 1:
                        qd.simt.subgroup.sync()
                # Always sync after pass 0 so warps finish reading n_contacts and initializing contact_sort_idx
                # before warp 0 updates n_contacts or sorts.
                if i_pass == 0:
                    su.qd_warps_sync(n_warps)
                if qd.static(has_pruning):
                    if i_pass == 0 and is_pruned:
                        # Phase 1: contacts in a deterministic order, grouped by link pair then sorted within each
                        # pair (see func_clamp_prune_contacts). The threads sort the live contacts in place by a
                        # bitonic network, whose every step puts the earlier contact of a pair of slots in the lower
                        # slot: the first step of a level pairs each slot with its mirror in a block of twice the
                        # size of the previous level, and the following ones pair slots half as far apart each time.
                        # The live contacts are padded with slots that sort after every contact up to a power of
                        # two, which never move under such steps, so that the pairs reaching them are skipped. The
                        # contacts of an env lie one environment stride apart in memory, so that the reads of a
                        # block share no cache line as soon as there are several envs. While they fit, the block
                        # reads their geom pairs and frame order keys once into shared memory, sorts them there,
                        # then writes the permutation back. The intrinsic order of tied keys reads the contact data
                        # still. A larger capacity measured slower on phase 2, whose reads go through the cache.
                        n_levels = 0
                        for i_bit in range(31):
                            if (1 << i_bit) < n_contacts_live:
                                n_levels = i_bit + 1
                        for i_level in range(n_levels):
                            for i_step in range(i_level + 1):
                                slot_mask = 1 << (i_level - i_step)
                                if i_step == 0:
                                    slot_mask = (2 << i_level) - 1
                                # The lower slot of each pair has the bit of the pair distance cleared, so that the
                                # threads take the pairs directly by inserting a cleared bit at that position into
                                # their comparator index
                                i_bit_pair = i_level - i_step
                                for i_chunk_ in range(((1 << (n_levels - 1)) + n_threads - 1) // n_threads):
                                    i_cmp = i_chunk_ * n_threads + i_thread
                                    i_c_ = ((i_cmp >> i_bit_pair) << (i_bit_pair + 1)) | (
                                        i_cmp & ((1 << i_bit_pair) - 1)
                                    )
                                    j_c_ = i_c_ ^ slot_mask
                                    if j_c_ < n_contacts_live:
                                        i_c = 0
                                        j_c = 0
                                        key_i = func_contact_sort_key(0, 0, 0, 0, gs.qd_float(0.0))
                                        key_j = func_contact_sort_key(0, 0, 0, 0, gs.qd_float(0.0))
                                        for i_side in range(2):
                                            k_c_ = i_c_ if i_side == 0 else j_c_
                                            k_c = 0
                                            i_la = 0
                                            i_lb = 0
                                            i_ga = 0
                                            i_gb = 0
                                            frame_key = gs.qd_float(0.0)
                                            if is_staged:
                                                # A contact touches the links of its geoms, which every env shares
                                                k_c = sh_sort.contacts_idx[i_sh_sort + k_c_]
                                                i_ga = sh_sort.geoms_idx[i_sh_sort + k_c_, 0]
                                                i_gb = sh_sort.geoms_idx[i_sh_sort + k_c_, 1]
                                                i_la = dyn_info.geoms.link_idx[i_ga]
                                                i_lb = dyn_info.geoms.link_idx[i_gb]
                                                frame_key = sh_sort.frame_key[i_sh_sort + k_c_]
                                            else:
                                                k_c = collider_state.contact_sort_idx[i_c_start + k_c_, i_b]
                                                i_la = collider_state.contact_data.link_a_idx[k_c, i_b]
                                                i_lb = collider_state.contact_data.link_b_idx[k_c, i_b]
                                                i_ga = collider_state.contact_data.geom_a_idx[k_c, i_b]
                                                i_gb = collider_state.contact_data.geom_b_idx[k_c, i_b]
                                                frame_key = collider_state.contact_proj_v[k_c, i_b]
                                            key = func_contact_sort_key(i_la, i_lb, i_ga, i_gb, frame_key)
                                            if i_side == 0:
                                                i_c = k_c
                                                key_i = key
                                            else:
                                                j_c = k_c
                                                key_j = key
                                        if func_contact_is_before(i_b, j_c, i_c, key_j, key_i, collider_state):
                                            if is_staged:
                                                sh_sort.contacts_idx[i_sh_sort + i_c_] = j_c
                                                sh_sort.contacts_idx[i_sh_sort + j_c_] = i_c
                                                for i in qd.static(range(2)):
                                                    i_g = sh_sort.geoms_idx[i_sh_sort + i_c_, i]
                                                    sh_sort.geoms_idx[i_sh_sort + i_c_, i] = sh_sort.geoms_idx[
                                                        i_sh_sort + j_c_, i
                                                    ]
                                                    sh_sort.geoms_idx[i_sh_sort + j_c_, i] = i_g
                                                sh_sort.frame_key[i_sh_sort + i_c_] = key_j.frame_key
                                                sh_sort.frame_key[i_sh_sort + j_c_] = key_i.frame_key
                                            else:
                                                collider_state.contact_sort_idx[i_c_start + i_c_, i_b] = j_c
                                                collider_state.contact_sort_idx[i_c_start + j_c_, i_b] = i_c
                                su.qd_warps_sync(n_warps)
                        if is_staged:
                            for i_chunk_ in range((n_contacts_live + n_threads - 1) // n_threads):
                                i_c_ = i_chunk_ * n_threads + i_thread
                                if i_c_ < n_contacts_live:
                                    collider_state.contact_sort_idx[i_c_start + i_c_, i_b] = sh_sort.contacts_idx[
                                        i_sh_sort + i_c_
                                    ]
                            su.qd_warps_sync(n_warps)

                        # Group the contacts of each link pair into patches (see func_contact_group_by_normal). Skip
                        # phase 2, phase 3, and pass-1 key recomputation altogether when no patch reaches 3 contacts.
                        if i_warp == 0:
                            has_prunable_patch = False
                            j_c_start = i_c_start
                            for i_bucket in range(n_contacts - i_c_start):
                                if j_c_start >= n_contacts:
                                    break
                                j_c_patch_end = func_contact_patch_end_coop(
                                    i_lane, i_b, j_c_start, n_contacts, collider_state, cos_tol, is_patch=True
                                )
                                j_c_end = j_c_patch_end
                                is_multi_patch_bucket = False
                                if j_c_patch_end < n_contacts:
                                    i_c_head = collider_state.contact_sort_idx[j_c_start, i_b]
                                    i_c_after = collider_state.contact_sort_idx[j_c_patch_end, i_b]
                                    i_la_head = collider_state.contact_data.link_a_idx[i_c_head, i_b]
                                    i_lb_head = collider_state.contact_data.link_b_idx[i_c_head, i_b]
                                    i_la_after = collider_state.contact_data.link_a_idx[i_c_after, i_b]
                                    i_lb_after = collider_state.contact_data.link_b_idx[i_c_after, i_b]
                                    if qd.min(i_la_after, i_lb_after) == qd.min(i_la_head, i_lb_head) and qd.max(
                                        i_la_after, i_lb_after
                                    ) == qd.max(i_la_head, i_lb_head):
                                        is_multi_patch_bucket = True
                                        j_c_end = func_contact_patch_end_coop(
                                            i_lane,
                                            i_b,
                                            j_c_patch_end,
                                            n_contacts,
                                            collider_state,
                                            cos_tol,
                                            is_patch=False,
                                        )
                                        if func_contact_group_by_normal_coop(
                                            i_lane, i_b, j_c_start, j_c_end, collider_state, cos_tol
                                        ):
                                            has_prunable_patch = True
                                if not is_multi_patch_bucket and j_c_end - j_c_start >= 3:
                                    has_prunable_patch = True
                                j_c_start = j_c_end
                            if i_lane == 0:
                                sh_patches.n_patches_round[i_region] = 1 if has_prunable_patch else 0
                        su.qd_warps_sync(n_warps)
                        if sh_patches.n_patches_round[i_region] == 0:
                            is_pruned = False
                        if is_pruned:
                            # Phase 2: the patches are taken in rounds of up to one per thread. The first warp finds the
                            # patches of a round, each warp computes the mean normal, the centroid, the coplanarity
                            # check, the projections and the lexicographic ranks of its share of them with its own
                            # lanes, then each thread builds the support polygon of one patch and restores its deep
                            # contacts, a serial chain of reads that the patches of a round run side by side. Each patch
                            # writes the scratch of its own range of contacts alone.
                            j_c_next = i_c_start
                            for i_round in range(n_contacts - i_c_start):
                                if j_c_next >= n_contacts:
                                    break
                                if i_warp == 0:
                                    j_c_start = j_c_next
                                    n_patches_round = 0
                                    for i_patch in range(n_threads):
                                        if j_c_start >= n_contacts:
                                            break
                                        j_c_end = func_contact_patch_end_coop(
                                            i_lane, i_b, j_c_start, n_contacts, collider_state, cos_tol, is_patch=True
                                        )
                                        if i_lane == 0:
                                            sh_patches.start[i_sh_patch + n_patches_round] = j_c_start
                                            sh_patches.end[i_sh_patch + n_patches_round] = j_c_end
                                        n_patches_round += 1
                                        j_c_start = j_c_end
                                    if i_lane == 0:
                                        sh_patches.n_patches_round[i_region] = n_patches_round
                                        sh_patches.round_end[i_region] = j_c_start
                                su.qd_warps_sync(n_warps)
                                n_patches_round = sh_patches.n_patches_round[i_region]
                                j_c_next = sh_patches.round_end[i_region]

                                for i_chunk_ in range((n_patches_round + n_warps - 1) // n_warps):
                                    i_patch = i_chunk_ * n_warps + i_warp
                                    if i_patch < n_patches_round:
                                        j_c_start = sh_patches.start[i_sh_patch + i_patch]
                                        j_c_end = sh_patches.end[i_sh_patch + i_patch]
                                        n_contacts_patch = j_c_end - j_c_start
                                        is_hull = False
                                        radius_sq_max = gs.qd_float(0.0)

                                        if n_contacts_patch >= 3:
                                            i_c_head = collider_state.contact_sort_idx[j_c_start, i_b]
                                            normal_ref = collider_state.contact_data.normal[i_c_head, i_b]
                                            mean_normal_lane = qd.Vector.zero(gs.qd_float, 3)
                                            centroid_lane = qd.Vector.zero(gs.qd_float, 3)
                                            for j_chunk_ in range((n_contacts_patch + N_LANES - 1) // N_LANES):
                                                j_c_ = j_c_start + j_chunk_ * N_LANES + i_lane
                                                if j_c_ < j_c_end:
                                                    i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                                    normal_c = collider_state.contact_data.normal[i_c, i_b]
                                                    sign = gs.qd_float(1.0)
                                                    if normal_ref.dot(normal_c) < 0.0:
                                                        sign = -1.0
                                                    mean_normal_lane += sign * normal_c
                                                    centroid_lane += collider_state.contact_data.pos[i_c, i_b]

                                            mean_normal = qd.Vector.zero(gs.qd_float, 3)
                                            centroid = qd.Vector.zero(gs.qd_float, 3)
                                            for i in qd.static(range(3)):
                                                mean_normal[i] = su.qd_block_sum(mean_normal_lane[i])
                                                centroid[i] = su.qd_block_sum(centroid_lane[i])

                                            # Every lane holds the sums lane 0 does (see qd_block_sum in utils/simt.py),
                                            # so the post-reduce math runs on all 32 lanes and agrees bit for bit across
                                            # them.
                                            centroid *= 1.0 / n_contacts_patch
                                            mean_normal_norm = mean_normal.norm()

                                            is_coplanar = mean_normal_norm > EPS
                                            if is_coplanar:
                                                mean_normal /= mean_normal_norm

                                                # COOP coplanarity check (stage 3). Each lane strides [j_c_start +
                                                # i_lane, j_c_end) by N_LANES, locally tracking offset_max /
                                                # radius_sq_max. Wasted work per warp is at most
                                                # n_contacts_patch/N_LANES. The upstream algo no longer checks
                                                # per-contact normals (a contact with a diagonal normal at the corner of
                                                # a patch still participates in the 2D hull because its position is a
                                                # vertex), so we only do the coplanarity gate here.
                                                offset_max_lane = gs.qd_float(0.0)
                                                radius_sq_max_lane = gs.qd_float(0.0)
                                                for j_chunk_ in range((n_contacts_patch + N_LANES - 1) // N_LANES):
                                                    j_c_ = j_c_start + j_chunk_ * N_LANES + i_lane
                                                    if j_c_ < j_c_end:
                                                        i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                                        delta = collider_state.contact_data.pos[i_c, i_b] - centroid
                                                        offset = qd.abs(delta.dot(mean_normal))
                                                        if offset > offset_max_lane:
                                                            offset_max_lane = offset
                                                        radius_sq = delta.norm_sqr() - offset**2
                                                        if radius_sq > radius_sq_max_lane:
                                                            radius_sq_max_lane = radius_sq

                                                offset_max = su.qd_block_max(offset_max_lane)
                                                radius_sq_max = su.qd_block_max(radius_sq_max_lane)

                                                if offset_max > tol * qd.sqrt(radius_sq_max):
                                                    is_coplanar = False

                                            if is_coplanar:
                                                # Every lane computes the same basis from the mean normal the reduce
                                                # broadcast to it
                                                axis_u, axis_v = func_contact_patch_basis(mean_normal)

                                                # COOP projection relative to the centroid (see
                                                # func_clamp_prune_contacts): 32 lanes stride writes to contact_sort_key
                                                # + contact_proj_v.
                                                for j_chunk_ in range((n_contacts_patch + N_LANES - 1) // N_LANES):
                                                    j_c_ = j_c_start + j_chunk_ * N_LANES + i_lane
                                                    if j_c_ < j_c_end:
                                                        i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                                        delta = collider_state.contact_data.pos[i_c, i_b] - centroid
                                                        collider_state.contact_sort_key[j_c_, i_b] = delta.dot(axis_u)
                                                        collider_state.contact_proj_v[j_c_, i_b] = delta.dot(axis_v)

                                                # COOP mark-drop: stride writes to contact_is_kept[i_c].
                                                for j_chunk_ in range((n_contacts_patch + N_LANES - 1) // N_LANES):
                                                    j_c_ = j_c_start + j_chunk_ * N_LANES + i_lane
                                                    if j_c_ < j_c_end:
                                                        i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                                        collider_state.contact_is_kept[i_c, i_b] = 0

                                                # COOP lexicographic order of the projections (see
                                                # func_contact_support_hull): each lane ranks its contacts among those
                                                # of the bucket
                                                qd.simt.subgroup.sync()
                                                for j_chunk_ in range((n_contacts_patch + N_LANES - 1) // N_LANES):
                                                    j_c_ = j_c_start + j_chunk_ * N_LANES + i_lane
                                                    if j_c_ < j_c_end:
                                                        j_c_rank_ = j_c_start
                                                        pos_u = collider_state.contact_sort_key[j_c_, i_b]
                                                        pos_v = collider_state.contact_proj_v[j_c_, i_b]
                                                        for k_c_ in range(j_c_start, j_c_end):
                                                            pos_u_k = collider_state.contact_sort_key[k_c_, i_b]
                                                            pos_v_k = collider_state.contact_proj_v[k_c_, i_b]
                                                            if pos_u_k < pos_u or (
                                                                pos_u_k <= pos_u
                                                                and (
                                                                    pos_v_k < pos_v
                                                                    or (pos_v_k <= pos_v and k_c_ < j_c_)
                                                                )
                                                            ):
                                                                j_c_rank_ += 1
                                                        collider_state.contact_lex_idx[j_c_rank_, i_b] = j_c_

                                                # SYNC between coop writes (contact_sort_key, contact_proj_v,
                                                # contact_lex_idx, contact_is_kept[i_c]) and the hull build that reads
                                                # them.
                                                qd.simt.subgroup.sync()

                                            is_hull = is_coplanar

                                        if i_lane == 0:
                                            sh_patches.is_hull[i_sh_patch + i_patch] = 1 if is_hull else 0
                                            sh_patches.radius_sq_max[i_sh_patch + i_patch] = radius_sq_max
                                su.qd_warps_sync(n_warps)

                                # Consecutive patches go to different warps, which step through their diverging hull
                                # builds independently, whereas the lanes of one warp step through them in turn
                                i_patch_hull = i_lane * n_warps + i_warp
                                j_c_start_lane = 0
                                j_c_end_lane = 0
                                is_hull_lane = False
                                radius_sq_max_patch = gs.qd_float(0.0)
                                if i_patch_hull < n_patches_round:
                                    j_c_start_lane = sh_patches.start[i_sh_patch + i_patch_hull]
                                    j_c_end_lane = sh_patches.end[i_sh_patch + i_patch_hull]
                                    is_hull_lane = sh_patches.is_hull[i_sh_patch + i_patch_hull] != 0
                                    radius_sq_max_patch = sh_patches.radius_sq_max[i_sh_patch + i_patch_hull]
                                if is_hull_lane:
                                    n_contacts_hull, j_c_deepest_ = func_contact_support_hull(
                                        i_b,
                                        j_c_start_lane,
                                        j_c_end_lane,
                                        collider_state,
                                        tol,
                                        rounding=qd.sqrt(EPS * radius_sq_max_patch),
                                        eps=EPS,
                                        sort_positions=False,
                                    )

                                    for k_c_ in range(n_contacts_hull):
                                        j_c_ = collider_state.contact_hull_idx[j_c_start_lane + k_c_, i_b]
                                        i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                        collider_state.contact_is_kept[i_c, i_b] = 1

                                    # Deep-penetration restore. See func_clamp_prune_contacts for the rationale.
                                    # contact_is_kept is indexed by contact here (see phase 3), so the hull and bucket
                                    # positions translate through contact_sort_idx.
                                    hull_penetration_max = gs.qd_float(0.0)
                                    for k_c_ in range(n_contacts_hull):
                                        j_c_ = collider_state.contact_hull_idx[j_c_start_lane + k_c_, i_b]
                                        i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                        penetration = collider_state.contact_data.penetration[i_c, i_b]
                                        if penetration > hull_penetration_max:
                                            hull_penetration_max = penetration
                                    # See the rounding of the penetration in func_clamp_prune_contacts
                                    if j_c_deepest_ >= 0:
                                        i_c_deepest = collider_state.contact_sort_idx[j_c_deepest_, i_b]
                                        penetration_max = collider_state.contact_data.penetration[i_c_deepest, i_b]
                                        penetration_rounding = EPS * (
                                            2.0 * collider_state.contact_data.pos[i_c_deepest, i_b].norm()
                                            + penetration_max
                                            + 2.0 * qd.sqrt(radius_sq_max_patch)
                                        )
                                        if penetration_max > hull_penetration_max + penetration_rounding:
                                            collider_state.contact_is_kept[i_c_deepest, i_b] = 1
                                    deep_keep_threshold = PRUNE_DEEP_PENETRATION_RATIO * hull_penetration_max
                                    for j_c_ in range(j_c_start_lane, j_c_end_lane):
                                        i_c = collider_state.contact_sort_idx[j_c_, i_b]
                                        if collider_state.contact_is_kept[i_c, i_b] == 0:
                                            if collider_state.contact_data.penetration[i_c, i_b] > deep_keep_threshold:
                                                collider_state.contact_is_kept[i_c, i_b] = 1
                                su.qd_warps_sync(n_warps)

                            # Phase 3 (compact): squeeze dropped slots out of contact_sort_idx and update n_contacts.
                            # The survivors keep the order phase 1 and the per-bucket sort leave them in, which is what
                            # holds a scene and a rotated copy of it to the same reported contacts. contact_is_kept is
                            # indexed physically, so the read indirects through the permutation while the write compacts
                            # it in place. The lanes take 32 slots at a time, each survivor writing at its rank among
                            # them, which trails every slot not read yet. Fewer contacts than a patch prunes keep their
                            # identity permutation, which needs no compaction. The last round of phase 2 already synced.
                            if i_warp == 0:
                                i_c_next_ = i_c_start
                                for i_chunk_ in range((n_contacts - i_c_start + N_LANES - 1) // N_LANES):
                                    i_c_ = i_chunk_ * N_LANES + i_lane
                                    i_c = 0
                                    is_kept = 0
                                    if i_c_ < n_contacts - i_c_start:
                                        i_c = collider_state.contact_sort_idx[i_c_start + i_c_, i_b]
                                        if collider_state.contact_is_kept[i_c, i_b] != 0:
                                            is_kept = 1
                                    n_kept_incl, n_kept_chunk = su.qd_block_scan(is_kept)
                                    if is_kept != 0:
                                        collider_state.contact_sort_idx[i_c_next_ + n_kept_incl - 1, i_b] = i_c
                                    i_c_next_ += n_kept_chunk
                                i_c_end = i_c_next_

            # The contact constraint buffers are sized to 4 * max_contacts, so any surviving contact beyond that
            # budget would write out of bounds. Clamp and flag the env: check_errno halts the simulation with a
            # request to increase 'max_contacts'. The first warp ends the prune alone, the order of the contacts
            # included, so that no barrier of the block follows the compaction it runs. Without prune, the contacts
            # hold the identity permutation. A single live contact is in order already.
            if i_warp == 0:
                i_c_end_clamped = qd.min(i_c_end, max_contacts)
                if i_lane == 0:
                    collider_state.n_contacts[i_b] = i_c_end_clamped
                    if i_c_end > max_contacts:
                        errno[i_b] = errno[i_b] | RIGID_ERROR_CODE.OVERFLOW_CONTACTS
                if i_c_end_clamped - i_c_start >= 2:
                    qd.simt.subgroup.sync()
                    func_sort_contacts_coop_per_env(i_b, i_lane, i_c_start, i_c_end_clamped, collider_state)


@qd.kernel(fastcache=True)
def kernel_set_upstream_grad(
    pos_grad: qd.types.ndarray(),
    normal_grad: qd.types.ndarray(),
    penetration_grad: qd.types.ndarray(),
    collider_state: ColliderState,
):
    B = pos_grad.shape[0]
    n_slots = pos_grad.shape[1]
    for i_b, i_c_ in qd.ndrange(B, n_slots):
        # The upstream gradients follow the logical order of the contacts that get_contacts returns, which
        # contact_sort_idx maps to the physical slots of contact_data.
        i_c = i_c_
        if i_c_ < collider_state.n_contacts[i_b]:
            i_c = collider_state.contact_sort_idx[i_c_, i_b]
        for i in qd.static(range(3)):
            collider_state.contact_data.pos.grad[i_c, i_b][i] = pos_grad[i_b, i_c_, i]
            collider_state.contact_data.normal.grad[i_c, i_b][i] = normal_grad[i_b, i_c_, i]
        collider_state.contact_data.penetration.grad[i_c, i_b] = penetration_grad[i_b, i_c_]
