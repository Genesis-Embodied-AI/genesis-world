import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.utils import sdf as sdf_utils

from .data import PlannerWorldInfo, PlannerWorldState


@qd.kernel(fastcache=True)
def kernel_snapshot_world(
    envs_idx: qd.types.ndarray(),
    obstacle_geoms_idx: qd.types.ndarray(),
    dyn_state: DynState,
    planner_world: PlannerWorldState,
    rigid_info: RigidInfo,
    planner_world_info: PlannerWorldInfo,
    rigid_config: qd.template(),
):
    """Freeze the poses, bounding boxes, and shape flags of obstacle geoms for one plan."""
    n_geoms = obstacle_geoms_idx.shape[0]
    n_envs = envs_idx.shape[0]
    for _ in range(1):
        planner_world.n_geoms[None] = n_geoms

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_gw in range(n_geoms):
        i_g = obstacle_geoms_idx[i_gw]
        planner_world.geoms_idx[i_gw] = i_g
        planner_world.geoms_max_band[i_gw] = planner_world_info.geoms_max_band[i_g]
        planner_world.geoms_is_convex[i_gw] = planner_world_info.geoms_is_convex[i_g]
        planner_world.geoms_is_plane[i_gw] = planner_world_info.geoms_is_plane[i_g]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_gw, i_b_ in qd.ndrange(n_geoms, n_envs):
        i_g = obstacle_geoms_idx[i_gw]
        i_b = envs_idx[i_b_]
        g_pos = dyn_state.geoms.pos[i_g, i_b]
        g_quat = dyn_state.geoms.quat[i_g, i_b]
        planner_world.geoms_pos[i_gw, i_b] = g_pos
        planner_world.geoms_quat[i_gw, i_b] = g_quat

        aabb_min = gu.qd_transform_by_trans_quat(rigid_info.geoms_AABB0[i_g, 0], g_pos, g_quat)
        aabb_max = aabb_min
        for i_corner in range(1, 8):
            corner = gu.qd_transform_by_trans_quat(rigid_info.geoms_AABB0[i_g, i_corner], g_pos, g_quat)
            aabb_min = qd.min(aabb_min, corner)
            aabb_max = qd.max(aabb_max, corner)
        planner_world.geoms_aabb_min[i_gw, i_b] = aabb_min
        planner_world.geoms_aabb_max[i_gw, i_b] = aabb_max
        planner_world.geoms_is_active[i_gw, i_b] = True


@qd.func
def func_is_outside_world_aabb(
    i_gw: int,
    i_b: int,
    x: qd.types.vector(3),
    band: float,
    planner_world: PlannerWorldState,
):
    """Return whether a world point lies outside the expanded bounding box of a snapshot obstacle."""
    aabb_min = planner_world.geoms_aabb_min[i_gw, i_b]
    aabb_max = planner_world.geoms_aabb_max[i_gw, i_b]
    delta = qd.max(qd.max(aabb_min - x, x - aabb_max), 0.0)
    return delta.norm_sqr() > band * band


@qd.func
def func_world_signed_distance(
    i_gw: int,
    i_b: int,
    x: qd.types.vector(3),
    planner_world: PlannerWorldState,
    dyn_info: DynInfo,
    sdf_info: sdf_utils.SDFInfo,
    planner_config: qd.template(),
):
    """Signed distance from a world point to one snapshot obstacle geom.

    Uses closed-form analytic expressions for box, capsule, cylinder, sphere, and plane, and the signed distance field
    (SDF) grid for meshes and terrains when present.
    """
    i_g = planner_world.geoms_idx[i_gw]
    g_pos = planner_world.geoms_pos[i_gw, i_b]
    g_quat = planner_world.geoms_quat[i_gw, i_b]
    geom_type = dyn_info.geoms.type[i_g]
    geom_data = dyn_info.geoms.data[i_g]

    sd = gs.qd_float(0.0)
    if geom_type == gs.GEOM_TYPE.SPHERE:
        sd = (x - g_pos).norm() - geom_data[0]
    elif geom_type == gs.GEOM_TYPE.PLANE:
        x_local = gu.qd_inv_transform_by_trans_quat(x, g_pos, g_quat)
        plane_normal = gs.qd_vec3(geom_data[0], geom_data[1], geom_data[2])
        sd = x_local.dot(plane_normal)
    elif geom_type == gs.GEOM_TYPE.BOX:
        x_local = gu.qd_inv_transform_by_trans_quat(x, g_pos, g_quat)
        half = gs.qd_vec3(0.5 * geom_data[0], 0.5 * geom_data[1], 0.5 * geom_data[2])
        delta_box = qd.abs(x_local) - half
        delta_out = qd.max(delta_box, 0.0)
        sd = delta_out.norm() + qd.min(qd.max(delta_box[0], qd.max(delta_box[1], delta_box[2])), 0.0)
    elif geom_type == gs.GEOM_TYPE.CAPSULE:
        x_local = gu.qd_inv_transform_by_trans_quat(x, g_pos, g_quat)
        halflength = 0.5 * geom_data[1]
        x_local[2] = x_local[2] - qd.math.clamp(x_local[2], -halflength, halflength)
        sd = x_local.norm() - geom_data[0]
    elif geom_type == gs.GEOM_TYPE.CYLINDER:
        x_local = gu.qd_inv_transform_by_trans_quat(x, g_pos, g_quat)
        radius = geom_data[0]
        halflength = 0.5 * geom_data[1]
        d_radial = qd.sqrt(x_local[0] ** 2 + x_local[1] ** 2) - radius
        d_axial = qd.abs(x_local[2]) - halflength
        sd = qd.min(qd.max(d_radial, d_axial), 0.0) + qd.sqrt(qd.max(d_radial, 0.0) ** 2 + qd.max(d_axial, 0.0) ** 2)
    else:
        if qd.static(planner_config.has_sdf_obstacles):
            sd = sdf_utils.func_world_local(i_g, x, g_pos, g_quat, dyn_info.geoms, sdf_info)
    return sd


@qd.func
def func_world_signed_distance_gradient(
    i_gw: int,
    i_b: int,
    x: qd.types.vector(3),
    planner_world: PlannerWorldState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: sdf_utils.SDFInfo,
    collider_config: qd.template(),
    planner_config: qd.template(),
):
    """Compute the unit-norm world-frame signed distance gradient pointing away from an obstacle geom."""
    EPS = rigid_info.EPS[None]
    i_g = planner_world.geoms_idx[i_gw]
    g_pos = planner_world.geoms_pos[i_gw, i_b]
    g_quat = planner_world.geoms_quat[i_gw, i_b]
    geom_type = dyn_info.geoms.type[i_g]
    geom_data = dyn_info.geoms.data[i_g]

    grad = gs.qd_vec3(0.0, 0.0, 1.0)
    if geom_type == gs.GEOM_TYPE.SPHERE:
        delta = x - g_pos
        delta_norm = delta.norm()
        if delta_norm > EPS:
            grad = delta / delta_norm
    elif geom_type == gs.GEOM_TYPE.PLANE:
        plane_normal = gs.qd_vec3(geom_data[0], geom_data[1], geom_data[2])
        grad = gu.qd_transform_by_quat(plane_normal, g_quat)
    elif geom_type == gs.GEOM_TYPE.BOX:
        x_local = gu.qd_inv_transform_by_trans_quat(x, g_pos, g_quat)
        half = gs.qd_vec3(0.5 * geom_data[0], 0.5 * geom_data[1], 0.5 * geom_data[2])
        delta_box = qd.abs(x_local) - half
        grad_local = gs.qd_vec3(0.0, 0.0, 0.0)
        if qd.max(delta_box[0], qd.max(delta_box[1], delta_box[2])) > 0.0:
            delta_out = qd.max(delta_box, 0.0)
            grad_local = delta_out / qd.max(delta_out.norm(), EPS)
        else:
            i_face = 0
            if delta_box[1] > delta_box[i_face]:
                i_face = 1
            if delta_box[2] > delta_box[i_face]:
                i_face = 2
            grad_local[i_face] = 1.0
        for i in qd.static(range(3)):
            if x_local[i] < 0.0:
                grad_local[i] = -grad_local[i]
        grad = gu.qd_transform_by_quat(grad_local, g_quat)
    elif geom_type == gs.GEOM_TYPE.CAPSULE:
        x_local = gu.qd_inv_transform_by_trans_quat(x, g_pos, g_quat)
        halflength = 0.5 * geom_data[1]
        x_local[2] = x_local[2] - qd.math.clamp(x_local[2], -halflength, halflength)
        x_norm = x_local.norm()
        if x_norm > EPS:
            grad = gu.qd_transform_by_quat(x_local / x_norm, g_quat)
    elif geom_type == gs.GEOM_TYPE.CYLINDER:
        x_local = gu.qd_inv_transform_by_trans_quat(x, g_pos, g_quat)
        radius = geom_data[0]
        halflength = 0.5 * geom_data[1]
        r_norm = qd.sqrt(x_local[0] ** 2 + x_local[1] ** 2)
        d_radial = r_norm - radius
        d_axial = qd.abs(x_local[2]) - halflength
        grad_local = gs.qd_vec3(0.0, 0.0, 1.0 if x_local[2] > 0.0 else -1.0)
        if d_radial > qd.max(d_axial, 0.0) and r_norm > EPS:
            grad_local = gs.qd_vec3(x_local[0] / r_norm, x_local[1] / r_norm, 0.0)
        grad = gu.qd_transform_by_quat(grad_local, g_quat)
    else:
        if qd.static(planner_config.has_sdf_obstacles):
            grad = sdf_utils.func_grad_world_local(
                i_g, x, g_pos, g_quat, dyn_info.geoms, rigid_info, sdf_info, collider_config
            )
            grad_norm = grad.norm()
            if grad_norm > EPS:
                grad = grad / grad_norm
    return grad
