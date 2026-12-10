"""
Utility functions for GJK/EPA algorithms.

This module contains shared utility functions used by both GJK and EPA algorithms.
"""

import quadrants as qd

import genesis as gs
from .constants import RETURN_CODE
from .data import GJKInfo
from .utils import func_det3


@qd.func
def func_ray_triangle_intersection(
    ray_v1: qd.types.vector(3),
    ray_v2: qd.types.vector(3),
    tri_v1: qd.types.vector(3),
    tri_v2: qd.types.vector(3),
    tri_v3: qd.types.vector(3),
):
    """
    Check if the ray intersects the triangle.

    Returns
    -------
    int
        True if the ray intersects the triangle, otherwise False.
    """
    ray = ray_v2 - ray_v1

    # Signed volumes of the tetrahedrons formed by the ray and triangle edges
    volumes = gs.qd_vec3(0.0, 0.0, 0.0)
    for i_edge in range(3):
        v1, v2 = gs.qd_vec3(0.0, 0.0, 0.0), gs.qd_vec3(0.0, 0.0, 0.0)
        if i_edge == 0:
            v1, v2 = tri_v1 - ray_v1, tri_v2 - ray_v1
        if i_edge == 1:
            v1, v2 = tri_v2 - ray_v1, tri_v3 - ray_v1
        elif i_edge == 2:
            v1, v2 = tri_v3 - ray_v1, tri_v1 - ray_v1
        volumes[i_edge] = func_det3(v1, v2, ray)

    return (volumes >= 0.0).all() or (volumes <= 0.0).all()


@qd.func
def func_triangle_affine_coords(
    point: qd.types.vector(3), tri_v1: qd.types.vector(3), tri_v2: qd.types.vector(3), tri_v3: qd.types.vector(3)
):
    """
    Compute the affine coordinates of the point with respect to the triangle.
    """
    edge_1 = tri_v2 - tri_v1
    edge_2 = tri_v3 - tri_v1
    point_local = point - tri_v1
    minors = edge_1.cross(edge_2)
    minors[1] = -minors[1]

    # Exclude one of the axes with the largest projection using the minors of the above linear system. The scan is
    # unrolled so that every read of [minors] carries a compile-time index.
    # FIXME: On the Metal backend, reading a fixed-size vector at a run-time index inside a dynamic loop returns 0.0
    # while the comparisons in that same iteration see the correct values. Here that zero became the divisor of the
    # affine coordinates, so a well-conditioned face yielded an infinite contact position. Restore the dynamic loop
    # (with a 'break') once the backend indexes such a vector correctly.
    minor_max = gs.qd_float(0.0)
    j_axis, k_axis = gs.qd_int(0), gs.qd_int(0)
    minors_abs = qd.abs(minors)
    is_found = False
    for i in qd.static(range(3)):
        j, k = (i + 1) % 3, (i + 2) % 3
        if i == 1:
            j, k = k, j
        if not is_found and minors_abs[i] >= minors_abs[(i + 1) % 3] and minors_abs[i] >= minors_abs[(i + 2) % 3]:
            # Remove the i-th row
            is_found = True
            minor_max = minors[i]
            j_axis, k_axis = j, k

    # Relative coordinates avoid cancellation between products of translated vertices
    lambda_2 = (point_local[j_axis] * edge_2[k_axis] - point_local[k_axis] * edge_2[j_axis]) / minor_max
    lambda_3 = (edge_1[j_axis] * point_local[k_axis] - edge_1[k_axis] * point_local[j_axis]) / minor_max
    return gs.qd_vec3(1.0 - lambda_2 - lambda_3, lambda_2, lambda_3)


@qd.func
def func_point_triangle_intersection(
    point: qd.types.vector(3),
    tri_v1: qd.types.vector(3),
    tri_v2: qd.types.vector(3),
    tri_v3: qd.types.vector(3),
    gjk_info: GJKInfo,
):
    """
    Check if the point is inside the triangle.
    """
    is_inside = False
    # Compute the affine coordinates of the point with respect to the triangle
    lambda_ = func_triangle_affine_coords(point, tri_v1, tri_v2, tri_v3)

    # If any of the affine coordinates is negative, the point is outside the triangle
    if (lambda_ >= 0).all():
        # Check if the point predicted by the affine coordinates is equal to the point itself
        point_pred = tri_v1 * lambda_[0] + tri_v2 * lambda_[1] + tri_v3 * lambda_[2]
        diff = point_pred - point
        is_inside = diff.norm_sqr() < gjk_info.FLOAT_MIN_SQ[None]

    return is_inside


@qd.func
def func_point_plane_same_side(
    point: qd.types.vector(3), plane_v1: qd.types.vector(3), plane_v2: qd.types.vector(3), plane_v3: qd.types.vector(3)
):
    """
    Check if the point is on the same side of the plane as the origin.
    """
    # Compute the normal of the plane
    edge_1 = plane_v2 - plane_v1
    edge_2 = plane_v3 - plane_v1
    normal = edge_1.cross(edge_2)

    diff1 = point - plane_v1
    dot1 = normal.dot(diff1)

    # origin - plane_v1
    diff2 = -plane_v1
    dot2 = normal.dot(diff2)

    return RETURN_CODE.SUCCESS if dot1 * dot2 > 0 else RETURN_CODE.FAIL


@qd.func
def func_origin_tetra_intersection(
    tet_v1: qd.types.vector(3), tet_v2: qd.types.vector(3), tet_v3: qd.types.vector(3), tet_v4: qd.types.vector(3)
):
    """
    Check if the origin is inside the tetrahedron.
    """
    status = RETURN_CODE.SUCCESS
    for i_f in range(4):
        v1, v2, v3, v4 = tet_v1, tet_v2, tet_v3, tet_v4
        if i_f == 1:
            v1, v2, v3, v4 = tet_v2, tet_v3, tet_v4, tet_v1
        elif i_f == 2:
            v1, v2, v3, v4 = tet_v3, tet_v4, tet_v1, tet_v2
        elif i_f == 3:
            v1, v2, v3, v4 = tet_v4, tet_v1, tet_v2, tet_v3
        status = func_point_plane_same_side(v1, v2, v3, v4)
        if status == RETURN_CODE.FAIL:
            break
    return status


@qd.func
def func_project_origin_to_plane(
    v1: qd.types.vector(3), v2: qd.types.vector(3), v3: qd.types.vector(3), gjk_info: GJKInfo
):
    """
    Project the origin onto the plane defined by the simplex vertices.
    """
    point, status = gs.qd_vec3(0, 0, 0), RETURN_CODE.SUCCESS

    edge_12 = v2 - v1
    edge_13 = v3 - v1
    edge_23 = v3 - v2

    for i_v in range(3):
        normal = gs.qd_vec3(0, 0, 0)
        v = gs.qd_vec3(0, 0, 0)
        if i_v == 0:
            # Normal = (v1 - v2) x (v3 - v2)
            normal = edge_23.cross(edge_12)
            v = v2
        elif i_v == 1:
            # Normal = (v2 - v1) x (v3 - v1)
            normal = edge_12.cross(edge_13)
            v = v1
        else:
            # Normal = (v1 - v3) x (v2 - v3)
            normal = edge_13.cross(edge_23)
            v = v3
        dot = normal.dot(v)
        normal_sq = normal.norm_sqr()
        if normal_sq == 0:
            # Zero normal, cannot project.
            status = RETURN_CODE.FAIL
            break
        elif normal_sq > gjk_info.FLOAT_MIN[None]:
            point = normal * (dot / normal_sq)
            status = RETURN_CODE.SUCCESS
            break

        # Last fallback if no valid normal was found
        if i_v == 2:
            # If the normal is still unreliable, cannot project.
            if normal_sq < gjk_info.FLOAT_MIN[None]:
                status = RETURN_CODE.FAIL
            else:
                point = normal * (dot / normal_sq)
                status = RETURN_CODE.SUCCESS

    return point, status
