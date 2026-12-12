"""Exact and interval geometric predicates for mesh intersection and subdivision."""

import numba as nb
import numpy as np

from genesis.utils.misc import unique_rows


def integer_coordinates(coordinates: np.ndarray) -> tuple[np.ndarray, int]:
    """Represent finite binary float coordinates by integer numerators and one positive denominator."""
    ratios = [float(value).as_integer_ratio() for value in coordinates.flat]
    denominator = max((den for num, den in ratios), default=1)
    numerators = np.array([num * (denominator // den) for num, den in ratios], dtype=object).reshape(coordinates.shape)
    return numerators, denominator


@nb.njit(cache=True, inline="always")
def plane_value(origin, normal, products, point, epsilon, underflow):
    """Evaluate a triangle plane at point and bound the floating-point error."""
    w0, w1, w2 = point[0] - origin[0], point[1] - origin[1], point[2] - origin[2]
    distance = normal[0] * w0 + normal[1] * w1 + normal[2] * w2
    # Bound each determinant term separately so thin triangles retain useful precision.
    permanent = products[0] * abs(w0) + products[1] * abs(w1) + products[2] * abs(w2)
    error = 64.0 * epsilon * permanent + underflow * (1.0 + abs(w0) + abs(w1) + abs(w2))
    return distance, error


@nb.njit(cache=True, inline="always")
def plane_terms(first, second, third):
    """Return unnormalized cross-product normal and absolute product terms for error bounds."""
    u_x, u_y, u_z = second[0] - first[0], second[1] - first[1], second[2] - first[2]
    v_x, v_y, v_z = third[0] - first[0], third[1] - first[1], third[2] - first[2]
    normal = (u_y * v_z - u_z * v_y, u_z * v_x - u_x * v_z, u_x * v_y - u_y * v_x)
    products = (abs(u_y * v_z) + abs(u_z * v_y), abs(u_z * v_x) + abs(u_x * v_z), abs(u_x * v_y) + abs(u_y * v_x))
    return normal, products


@nb.njit(cache=True)
def triangle_planes(triangles):
    """Return triangle normals and absolute cross-product terms for error estimates."""
    normals = np.empty((len(triangles), 3))
    products = np.empty((len(triangles), 3))
    for i_t in range(len(triangles)):
        normal, terms = plane_terms(triangles[i_t, 0], triangles[i_t, 1], triangles[i_t, 2])
        normals[i_t] = normal
        products[i_t] = terms
    return normals, products


def orientation_bounds(first, second, third, fourth):
    """Evaluate orientation batches with floating error bounds or exact integer arithmetic."""
    u, v, w = second - first, third - first, fourth - first
    normal = np.cross(u, v)
    value = (normal * w).sum(axis=-1)
    if value.dtype == object:
        return value, np.zeros(value.shape, dtype=object)
    products = abs(u[..., [1, 2, 0]] * v[..., [2, 0, 1]]) + abs(u[..., [2, 0, 1]] * v[..., [1, 2, 0]])
    info = np.finfo(value.dtype)
    error = 64 * info.eps * (products * abs(w)).sum(axis=-1)
    error += 64 * info.tiny * (1 + abs(w).sum(axis=-1))
    return value, error


@nb.njit(cache=True, inline="always")
def orientation_interval_2d(lower, upper, a, b, c, x, y):
    """Enclose 2D projected orientation with outward-rounded interval arithmetic."""
    ux0 = np.nextafter(lower[b, x] - upper[a, x], -np.inf)
    ux1 = np.nextafter(upper[b, x] - lower[a, x], np.inf)
    uy0 = np.nextafter(lower[b, y] - upper[a, y], -np.inf)
    uy1 = np.nextafter(upper[b, y] - lower[a, y], np.inf)
    vx0 = np.nextafter(lower[c, x] - upper[a, x], -np.inf)
    vx1 = np.nextafter(upper[c, x] - lower[a, x], np.inf)
    vy0 = np.nextafter(lower[c, y] - upper[a, y], -np.inf)
    vy1 = np.nextafter(upper[c, y] - lower[a, y], np.inf)
    first = (ux0 * vy0, ux0 * vy1, ux1 * vy0, ux1 * vy1)
    second = (uy0 * vx0, uy0 * vx1, uy1 * vx0, uy1 * vx1)
    for i_c in range(4):
        if not np.isfinite(first[i_c]) or not np.isfinite(second[i_c]):
            return -np.inf, np.inf
    low = np.nextafter(min(first), -np.inf) - np.nextafter(max(second), np.inf)
    high = np.nextafter(max(first), np.inf) - np.nextafter(min(second), -np.inf)
    return np.nextafter(low, -np.inf), np.nextafter(high, np.inf)


def orientation_2d_exact(a, b, c, x: int, y: int) -> int:
    """Return the exact 2D orientation determinant for three homogeneous points."""
    return (b[x] * a[3] - a[x] * b[3]) * (c[y] * a[3] - a[y] * c[3]) - (b[y] * a[3] - a[y] * b[3]) * (
        c[x] * a[3] - a[x] * c[3]
    )


def compare_points_exact(a, b) -> int:
    """Compare two homogeneous 3D points lexicographically."""
    for axis in range(3):
        difference = a[axis] * b[3] - b[axis] * a[3]
        if difference:
            return 1 if difference > 0 else -1
    return 0


def exact_triangle_normals_and_axes(
    exact_list: list[list[int]], faces_list: list[list[int]]
) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    """Compute exact integer triangle normals and dominant projection axes with deterministic tie-breaking."""
    normals_list: list[tuple[int, int, int]] = []
    axes = np.empty(len(faces_list), dtype=np.int64)
    for i_f, (i_v1, i_v2, i_v3) in enumerate(faces_list):
        ax, ay, az = exact_list[i_v1]
        bx, by, bz = exact_list[i_v2]
        cx, cy, cz = exact_list[i_v3]
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        normals_list.append((nx, ny, nz))
        abx, aby, abz = abs(nx), abs(ny), abs(nz)
        axes[i_f] = 0 if (abx >= aby and abx >= abz) else (1 if aby >= abz else 2)
    return normals_list, axes


def intersection_defects(graph, faces: np.ndarray) -> set[tuple[int, int]]:
    """Return face pairs in an intersection graph that represent self-intersection defects."""
    result = {(int(a), int(b)) for a, b in graph.face_pair_idx if len(set(faces[a]) & set(faces[b])) != 2}
    result.update((int(a), int(b)) for _, a, b in graph.point_contacts if not set(faces[a]) & set(faces[b]))
    result.update(tuple(map(int, pair)) for pair in graph.coplanar_overlap_idx)
    result.update(tuple(map(int, pair)) for pair in graph.unresolved_pair_idx)
    return result
