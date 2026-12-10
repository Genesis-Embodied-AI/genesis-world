"""
Support function utilities for GJK algorithm.

This module contains support point computation functions used by both GJK and EPA algorithms.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo
from . import support_field
from .data import ColliderState, GJKInfo, GJKState
from .support_field import SupportFieldInfo


@qd.func
def func_support_mesh(
    i_g: int,
    i_b: int,
    i_side: int,
    direction: qd.types.vector(3),
    pos: qd.types.vector(3),
    quat: qd.types.vector(4),
    gjk_state: GJKState,
    dyn_info: DynInfo,
    gjk_info: GJKInfo,
):
    """
    Find the support point on a mesh in the given direction.
    """
    d_mesh = gu.qd_transform_by_quat(direction, gu.qd_inv_quat(quat))

    # Exhaustively search for the vertex with maximum dot product
    fmax = -gjk_info.FLOAT_MAX[None]
    i_v_max = 0

    i_v_start = dyn_info.geoms.vert_start[i_g]
    i_v_end = dyn_info.geoms.vert_end[i_g]

    # Use the previous maximum vertex if it is within the current range
    i_v_max_prev = gjk_state.support_mesh_prev_vertex_id[i_side, i_b]
    if (i_v_max_prev >= i_v_start) and (i_v_max_prev < i_v_end):
        pos_local = dyn_info.verts.init_pos[i_v_max_prev]
        fmax = d_mesh.dot(pos_local)
        i_v_max = i_v_max_prev

    for i_v in range(i_v_start, i_v_end):
        pos_local = dyn_info.verts.init_pos[i_v]
        vdot = d_mesh.dot(pos_local)
        if vdot > fmax:
            fmax = vdot
            i_v_max = i_v

    v = dyn_info.verts.init_pos[i_v_max]
    vid = i_v_max

    gjk_state.support_mesh_prev_vertex_id[i_side, i_b] = vid

    v_world = gu.qd_transform_by_trans_quat(v, pos, quat)
    return v_world, v, vid


@qd.func
def func_support_driver(
    i_g: int,
    i_b: int,
    i_side: int,
    direction: qd.types.vector(3),
    pos: qd.types.vector(3),
    quat: qd.types.vector(4),
    collider_state: ColliderState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    shrink_sphere: bool,
):
    """
    @ shrink_sphere: If True, use point and line support for sphere and capsule.
    """
    v = qd.Vector.zero(gs.qd_float, 3)
    v_ = qd.Vector.zero(gs.qd_float, 3)
    vid = -1

    geom_type = dyn_info.geoms.type[i_g]
    if geom_type == gs.GEOM_TYPE.SPHERE:
        v, v_, vid = support_field._func_support_sphere(i_g, direction, pos, quat, dyn_info, shrink_sphere)
    elif geom_type == gs.GEOM_TYPE.ELLIPSOID:
        v = support_field._func_support_ellipsoid(i_g, direction, pos, quat, dyn_info)
    elif geom_type == gs.GEOM_TYPE.CAPSULE:
        v = support_field._func_support_capsule(i_g, direction, pos, quat, dyn_info, shrink_sphere)
    elif geom_type == gs.GEOM_TYPE.CYLINDER:
        v = support_field._func_support_cylinder(i_g, direction, pos, quat, dyn_info, shrink_sphere)
    elif geom_type == gs.GEOM_TYPE.BOX:
        v, v_, vid = support_field._func_support_box(i_g, direction, pos, quat, dyn_info)
    elif geom_type == gs.GEOM_TYPE.TERRAIN:
        if qd.static(collider_config.has_terrain):
            v, vid = support_field._func_support_prism(i_b, direction, collider_state)
    elif qd.static(rigid_config.enable_mujoco_compatibility):
        # If mujoco-compatible, do exhaustive search for the vertex
        if geom_type == gs.GEOM_TYPE.MESH:
            v, v_, vid = func_support_mesh(i_g, i_b, i_side, direction, pos, quat, gjk_state, dyn_info, gjk_info)
        else:
            v, v_, vid = support_field._func_support_world(
                i_g, direction, pos, quat, dyn_info, support_field_info, exhaustive=True
            )
    else:
        v, v_, vid = support_field._func_support_world(
            i_g, direction, pos, quat, dyn_info, support_field_info, exhaustive=False
        )
    return v, v_, vid


@qd.func
def func_support(
    i_ga: int,
    i_gb: int,
    i_b: int,
    dir: qd.types.vector(3),
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    collider_state: ColliderState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    shrink_sphere: bool,
):
    """
    Find support points on the two objects using [dir].

    Parameters:
    ----------
    dir: qd.types.vector(3)
        The direction in which to find the support points, from [ga] (obj 1) to [gb] (obj 2).
    """
    support_point_obj1 = gs.qd_vec3(0, 0, 0)
    support_point_obj2 = gs.qd_vec3(0, 0, 0)
    support_point_localpos1 = gs.qd_vec3(0, 0, 0)
    support_point_localpos2 = gs.qd_vec3(0, 0, 0)
    support_point_id_obj1 = -1
    support_point_id_obj2 = -1

    for i_side in range(2):
        d = dir if i_side == 0 else -dir
        i_g = i_ga if i_side == 0 else i_gb
        pos = pos_a if i_side == 0 else pos_b
        quat = quat_a if i_side == 0 else quat_b

        support_pos, support_localpos, support_id = func_support_driver(
            i_g,
            i_b,
            i_side,
            d,
            pos,
            quat,
            collider_state,
            gjk_state,
            dyn_info,
            gjk_info,
            support_field_info,
            rigid_config,
            collider_config,
            shrink_sphere,
        )

        if i_side == 0:
            support_point_obj1 = support_pos
            support_point_id_obj1 = support_id
            support_point_localpos1 = support_localpos
        else:
            support_point_obj2 = support_pos
            support_point_id_obj2 = support_id
            support_point_localpos2 = support_localpos

    support_point_minkowski = support_point_obj1 - support_point_obj2

    return (
        support_point_obj1,
        support_point_obj2,
        support_point_localpos1,
        support_point_localpos2,
        support_point_id_obj1,
        support_point_id_obj2,
        support_point_minkowski,
    )
