"""Shared CPU Numba 3D geometry primitives for triangle distances and half-space clipping."""

import numba as nb
import numpy as np


@nb.njit(inline="always")
def _dot3(ux, uy, uz, vx, vy, vz):
    return ux * vx + uy * vy + uz * vz


@nb.njit(cache=True)
def cross3(a, b):
    """Return the 3D cross product of two length-3 vectors."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@nb.njit(inline="always")
def box_gap2(p, lo, hi):
    """Return the squared Euclidean distance from a point to an axis-aligned bounding box."""
    gap_sq = 0.0
    for i_axis in range(3):
        gap = max(lo[i_axis] - p[i_axis], p[i_axis] - hi[i_axis], 0.0)
        gap_sq += gap * gap
    return gap_sq


@nb.njit(cache=True)
def _clip_plane_count(src, n, dist_buf, nx, ny, nz, offset):
    for i_v in range(n):
        dist_buf[i_v] = src[i_v, 0] * nx + src[i_v, 1] * ny + src[i_v, 2] * nz - offset
    n_inside = 0
    n_crossings = 0
    for i_v in range(n):
        distance = dist_buf[i_v]
        next_distance = dist_buf[0 if i_v + 1 == n else i_v + 1]
        n_inside += distance <= 0.0
        n_crossings += (distance < 0.0 and next_distance > 0.0) or (distance > 0.0 and next_distance < 0.0)
    return n_inside, n_crossings


@nb.njit(cache=True)
def _clip_plane_write(src, n, dst, dist_buf):
    i_out = 0
    for i_v in range(n):
        j_v = 0 if i_v + 1 == n else i_v + 1
        distance, next_distance = dist_buf[i_v], dist_buf[j_v]
        if distance <= 0.0:
            dst[i_out, 0] = src[i_v, 0]
            dst[i_out, 1] = src[i_v, 1]
            dst[i_out, 2] = src[i_v, 2]
            i_out += 1
        if (distance < 0.0 and next_distance > 0.0) or (distance > 0.0 and next_distance < 0.0):
            fraction = distance / (distance - next_distance)
            dst[i_out, 0] = src[i_v, 0] + fraction * (src[j_v, 0] - src[i_v, 0])
            dst[i_out, 1] = src[i_v, 1] + fraction * (src[j_v, 1] - src[i_v, 1])
            dst[i_out, 2] = src[i_v, 2] + fraction * (src[j_v, 2] - src[i_v, 2])
            i_out += 1
    return i_out


@nb.njit(cache=True)
def _clip_plane_buf(src, n, dst, dist_buf, nx, ny, nz, offset):
    """Clip src[:n] into dst, sizing dst and dist_buf to the classified count. Return (dst, dist_buf, count)."""
    if n == 0:
        return dst, dist_buf, 0
    if n > len(dist_buf):
        dist_buf = np.empty(n)
    n_inside, n_crossings = _clip_plane_count(src, n, dist_buf, nx, ny, nz, offset)
    if n_inside == n:
        return dst, dist_buf, -1
    if n_inside == 0:
        return dst, dist_buf, 0
    n_out = n_inside + n_crossings
    if n_out > len(dst):
        dst = np.empty((n_out, 3))
    return dst, dist_buf, _clip_plane_write(src, n, dst, dist_buf)


@nb.njit(cache=True)
def clip_plane(poly, normal, offset):
    """Return the polygon inside normal @ point <= offset, preserving its winding."""
    n = len(poly)
    if n == 0:
        return poly
    distances = np.empty(n)
    n_inside, n_crossings = _clip_plane_count(poly, n, distances, normal[0], normal[1], normal[2], offset)
    if n_inside == n:
        return poly
    if n_inside == 0:
        return poly[:0]
    result = np.empty((n_inside + n_crossings, 3))
    _clip_plane_write(poly, n, result, distances)
    return result


@nb.njit(cache=True)
def point_triangle_dist_sq(p, a, b, c):
    """Return the squared distance from a point to a triangle by feature Voronoi regions."""
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    acx, acy, acz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    apx, apy, apz = p[0] - a[0], p[1] - a[1], p[2] - a[2]
    d1 = _dot3(abx, aby, abz, apx, apy, apz)
    d2 = _dot3(acx, acy, acz, apx, apy, apz)
    if d1 <= 0.0 and d2 <= 0.0:
        return _dot3(apx, apy, apz, apx, apy, apz)
    bpx, bpy, bpz = p[0] - b[0], p[1] - b[1], p[2] - b[2]
    d3 = _dot3(abx, aby, abz, bpx, bpy, bpz)
    d4 = _dot3(acx, acy, acz, bpx, bpy, bpz)
    if d3 >= 0.0 and d4 <= d3:
        return _dot3(bpx, bpy, bpz, bpx, bpy, bpz)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        qx, qy, qz = apx - v * abx, apy - v * aby, apz - v * abz
        return _dot3(qx, qy, qz, qx, qy, qz)
    cpx, cpy, cpz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
    d5 = _dot3(abx, aby, abz, cpx, cpy, cpz)
    d6 = _dot3(acx, acy, acz, cpx, cpy, cpz)
    if d6 >= 0.0 and d5 <= d6:
        return _dot3(cpx, cpy, cpz, cpx, cpy, cpz)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        qx, qy, qz = apx - w * acx, apy - w * acy, apz - w * acz
        return _dot3(qx, qy, qz, qx, qy, qz)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        qx, qy, qz = bpx - w * (c[0] - b[0]), bpy - w * (c[1] - b[1]), bpz - w * (c[2] - b[2])
        return _dot3(qx, qy, qz, qx, qy, qz)
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    qx, qy, qz = apx - abx * v - acx * w, apy - aby * v - acy * w, apz - abz * v - acz * w
    return _dot3(qx, qy, qz, qx, qy, qz)


def integer_coordinates(coordinates: np.ndarray) -> tuple[np.ndarray, int]:
    """Represent finite binary float coordinates by integer numerators and one positive denominator."""
    ratios = [float(value).as_integer_ratio() for value in coordinates.flat]
    denominator = max((den for _, den in ratios), default=1)
    numerators = np.array([num * (denominator // den) for num, den in ratios], dtype=object).reshape(coordinates.shape)
    return numerators, denominator
