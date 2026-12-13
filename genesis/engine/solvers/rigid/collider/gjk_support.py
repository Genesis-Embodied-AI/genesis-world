"""
Support function utilities for GJK algorithm.

This module contains support point computation functions used by both GJK and EPA algorithms.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo
from . import support_field
from .data import ColliderState, GJKInfo, GJKState, MDVertex
from .support_field import SupportFieldInfo


@qd.func
def func_support_mesh(
    i_g: int,
    i_wk: int,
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
    dot_max = -gjk_info.FLOAT_MAX[None]
    i_v_max = 0

    i_v_start = dyn_info.geoms.vert_start[i_g]
    i_v_end = dyn_info.geoms.vert_end[i_g]

    # Use the previous maximum vertex if it is within the current range
    i_v_max_prev = gjk_state.support_mesh_prev_vertex_idx[i_side, i_wk]
    if (i_v_max_prev >= i_v_start) and (i_v_max_prev < i_v_end):
        pos_local = dyn_info.verts.init_pos[i_v_max_prev]
        dot_max = d_mesh.dot(pos_local)
        i_v_max = i_v_max_prev

    for i_v in range(i_v_start, i_v_end):
        pos_local = dyn_info.verts.init_pos[i_v]
        dot = d_mesh.dot(pos_local)
        if dot > dot_max:
            dot_max = dot
            i_v_max = i_v

    v_local = dyn_info.verts.init_pos[i_v_max]

    gjk_state.support_mesh_prev_vertex_idx[i_side, i_wk] = i_v_max

    v = gu.qd_transform_by_trans_quat(v_local, pos, quat)
    return v, v_local, i_v_max


@qd.func
def func_support_driver(
    i_g: int,
    i_wk: int,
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
    check_tie: qd.template() = False,
    shrink_sphere: bool = False,
):
    """
    @ shrink_sphere: If True, use point and line support for sphere and capsule.
    """
    v = qd.Vector.zero(gs.qd_float, 3)
    v_local = qd.Vector.zero(gs.qd_float, 3)
    i_v = -1
    is_tied = False

    geom_type = dyn_info.geoms.type[i_g]
    if geom_type == gs.GEOM_TYPE.SPHERE:
        v, v_local, i_v = support_field._func_support_sphere(i_g, direction, pos, quat, dyn_info, shrink_sphere)
    elif geom_type == gs.GEOM_TYPE.ELLIPSOID:
        v = support_field._func_support_ellipsoid(i_g, direction, pos, quat, dyn_info)
    elif geom_type == gs.GEOM_TYPE.CAPSULE:
        v = support_field._func_support_capsule(i_g, direction, pos, quat, dyn_info, shrink_sphere)
    elif geom_type == gs.GEOM_TYPE.CYLINDER:
        v = support_field._func_support_cylinder(i_g, direction, pos, quat, dyn_info, shrink_sphere)
    elif geom_type == gs.GEOM_TYPE.BOX:
        v, v_local, i_v, is_tied = support_field._func_support_box(i_g, direction, pos, quat, dyn_info)
    elif geom_type == gs.GEOM_TYPE.TERRAIN:
        if qd.static(collider_config.has_terrain):
            v, i_v = support_field._func_support_prism(i_wk, direction, collider_state)
    elif qd.static(rigid_config.enable_mujoco_compatibility):
        # If mujoco-compatible, do exhaustive search for the vertex
        if geom_type == gs.GEOM_TYPE.MESH:
            v, v_local, i_v = func_support_mesh(i_g, i_wk, i_side, direction, pos, quat, gjk_state, dyn_info, gjk_info)
        else:
            v, v_local, i_v = support_field._func_support_world(
                i_g, direction, pos, quat, dyn_info, support_field_info, scan_all=True
            )
    elif qd.static(check_tie):
        v, v_local, i_v, is_tied = support_field._func_support_world_with_tie(
            i_g, direction, pos, quat, dyn_info, support_field_info
        )
    else:
        v, v_local, i_v = support_field._func_support_world(i_g, direction, pos, quat, dyn_info, support_field_info)
    return v, v_local, i_v, is_tied


@qd.func
def func_support(
    i_ga: int,
    i_gb: int,
    i_wk: int,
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
    Find support points on the two geoms using [dir].

    Parameters:
    ----------
    dir: qd.types.vector(3)
        The direction in which to find the support points, from geom a to geom b.
    """
    v_a = gs.qd_vec3(0, 0, 0)
    v_b = gs.qd_vec3(0, 0, 0)
    v_a_local = gs.qd_vec3(0, 0, 0)
    v_b_local = gs.qd_vec3(0, 0, 0)
    i_va = -1
    i_vb = -1

    for i_side in range(2):
        d = dir if i_side == 0 else -dir
        i_g = i_ga if i_side == 0 else i_gb
        pos = pos_a if i_side == 0 else pos_b
        quat = quat_a if i_side == 0 else quat_b

        v, v_local, i_v, _ = func_support_driver(
            i_g,
            i_wk,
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
            check_tie=False,
            shrink_sphere=shrink_sphere,
        )

        if i_side == 0:
            v_a = v
            i_va = i_v
            v_a_local = v_local
        else:
            v_b = v
            i_vb = i_v
            v_b_local = v_local

    return qd.Struct(
        pos_a=v_a,
        pos_b=v_b,
        local_pos_a=v_a_local,
        local_pos_b=v_b_local,
        vert_a_idx=i_va,
        vert_b_idx=i_vb,
        mink=v_a - v_b,
    )


@qd.func
def func_write_md_vertex(
    i_dst: int,
    i_wk: int,
    vert: qd.template(),
    dst: MDVertex,
    overlap_only: qd.template() = False,
):
    dst.mink[i_dst, i_wk] = vert.mink
    if qd.static(not overlap_only):
        dst.pos_a[i_dst, i_wk] = vert.pos_a
        dst.pos_b[i_dst, i_wk] = vert.pos_b
        dst.local_pos_a[i_dst, i_wk] = vert.local_pos_a
        dst.local_pos_b[i_dst, i_wk] = vert.local_pos_b
        dst.vert_a_idx[i_dst, i_wk] = vert.vert_a_idx
        dst.vert_b_idx[i_dst, i_wk] = vert.vert_b_idx


@qd.func
def func_copy_md_vertex(
    i_dst: int,
    i_src: int,
    i_wk: int,
    dst: MDVertex,
    src: MDVertex,
    overlap_only: qd.template() = False,
):
    dst.mink[i_dst, i_wk] = src.mink[i_src, i_wk]
    if qd.static(not overlap_only):
        dst.pos_a[i_dst, i_wk] = src.pos_a[i_src, i_wk]
        dst.pos_b[i_dst, i_wk] = src.pos_b[i_src, i_wk]
        dst.local_pos_a[i_dst, i_wk] = src.local_pos_a[i_src, i_wk]
        dst.local_pos_b[i_dst, i_wk] = src.local_pos_b[i_src, i_wk]
        dst.vert_a_idx[i_dst, i_wk] = src.vert_a_idx[i_src, i_wk]
        dst.vert_b_idx[i_dst, i_wk] = src.vert_b_idx[i_src, i_wk]
