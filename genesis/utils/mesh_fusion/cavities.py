"""Classify enclosed voids by inscribed-ball radius and fill narrow cavities."""

import heapq
from fractions import Fraction
from typing import NamedTuple

import igl
import numpy as np

from .bvh import build_bvh, squared_distance_bvh
from .geometry import integer_coordinates
from .needles import face_components


def _symbolic_winding(triangles, normals, coefficients, denominator, initial=None, initial_count=0):
    """Count signed ray crossings at a polynomial point in a positive infinitesimal, divided by denominator."""
    # A nonzero quadratic in k has at most two roots, so moment-curve directions eventually avoid every edge.
    c0 = coefficients[0]
    n_c = len(coefficients)
    max_attempts = 6 * len(triangles) + 4 if triangles is not None else 1
    attempt = 0
    while attempt < max_attempts:
        if attempt == 0 and initial is not None:
            cand_tris, cand_nrms = initial
            count = initial_count
        else:
            cand_tris, cand_nrms = triangles, normals
            count = 0
        ambiguous = False
        if attempt < 3:
            ax = attempt
            x, y = (ax + 1) % 3, (ax + 2) % 3
            for triangle, normal in zip(cand_tris, cand_nrms):
                facing = normal[ax]
                if facing == 0:
                    continue
                t0 = triangle[0]
                n0, n1, n2 = normal[0], normal[1], normal[2]
                d0 = (
                    n0 * (t0[0] * denominator - c0[0])
                    + n1 * (t0[1] * denominator - c0[1])
                    + n2 * (t0[2] * denominator - c0[2])
                )
                if d0 != 0:
                    distance = 1 if d0 > 0 else -1
                else:
                    distance = 0
                    for coeff in coefficients[1:]:
                        v = -(n0 * coeff[0] + n1 * coeff[1] + n2 * coeff[2])
                        if v != 0:
                            distance = 1 if v > 0 else -1
                            break
                if distance * facing < 0:
                    continue
                has_pos = False
                has_neg = False
                has_zero = False
                for edge in range(3):
                    a = triangle[edge]
                    b = triangle[(edge + 1) % 3]
                    dx = b[x] - a[x]
                    dy = b[y] - a[y]
                    v0 = (a[x] * b[y] - a[y] * b[x]) * denominator + dx * c0[y] - dy * c0[x]
                    if v0 != 0:
                        s = 1 if v0 > 0 else -1
                    else:
                        s = 0
                        for coeff in coefficients[1:]:
                            vo = dx * coeff[y] - dy * coeff[x]
                            if vo != 0:
                                s = 1 if vo > 0 else -1
                                break
                    if s > 0:
                        has_pos = True
                    elif s < 0:
                        has_neg = True
                    else:
                        has_zero = True
                    if has_pos and has_neg:
                        break
                if has_pos and has_neg:
                    continue
                if has_zero:
                    ambiguous = True
                    break
                assert distance != 0, "A symbolic cell sample must leave every boundary it meets."
                count += 1 if facing > 0 else -1
        else:
            direction = (1, attempt - 2, (attempt - 2) ** 2)
            for triangle, normal in zip(cand_tris, cand_nrms):
                facing = normal[0] * direction[0] + normal[1] * direction[1] + normal[2] * direction[2]
                if facing == 0:
                    continue
                dist_terms = (
                    sum(normal[axis] * (triangle[0][axis] * denominator - c0[axis]) for axis in range(3)),
                ) + tuple(
                    -sum(normal[axis] * coefficient[axis] for axis in range(3)) for coefficient in coefficients[1:]
                )
                distance = next((1 if v > 0 else -1 for v in dist_terms if v != 0), 0)
                if distance * facing < 0:
                    continue
                signs = []
                for edge in range(3):
                    a, b = triangle[edge], triangle[(edge + 1) % 3]
                    delta = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
                    values = [0] * n_c
                    for axis in range(3):
                        x, y = (axis + 1) % 3, (axis + 2) % 3
                        values[0] += direction[axis] * (
                            (a[x] * b[y] - a[y] * b[x]) * denominator + delta[x] * c0[y] - delta[y] * c0[x]
                        )
                        for order in range(1, n_c):
                            values[order] += direction[axis] * (
                                delta[x] * coefficients[order][y] - delta[y] * coefficients[order][x]
                            )
                    signs.append(next((1 if v > 0 else -1 for v in values if v != 0), 0))
                if min(signs) < 0 < max(signs):
                    continue
                if 0 in signs:
                    ambiguous = True
                    break
                assert distance != 0, "A symbolic cell sample must leave every boundary it meets."
                count += 1 if facing > 0 else -1
        if not ambiguous:
            return count
        attempt += 1
    raise AssertionError("No generic ray direction found for a symbolic sample.")


def _slab_excludes_ball(vertices, normal, diameter_squared):
    projections = [
        Fraction(sum(normal[axis] * int(point[axis]) for axis in range(3)), int(point[3])) for point in vertices
    ]
    width = max(projections) - min(projections)
    return width * width < diameter_squared * sum(value * value for value in normal)


def _point_triangle_distance_ratio(point, triangle):
    a, b, c = triangle
    u, v, delta = b - a, c - a, point - a
    u_sq, uv, v_sq = sum(u * u), sum(u * v), sum(v * v)
    du, dv = sum(delta * u), sum(delta * v)
    determinant = u_sq * v_sq - uv * uv
    first, second = v_sq * du - uv * dv, u_sq * dv - uv * du
    if determinant and first >= 0 and second >= 0 and first + second <= determinant:
        return sum(delta * delta) * determinant - first * du - second * dv, determinant
    best_numerator, best_denominator = None, 1
    for start, end in ((a, b), (b, c), (c, a)):
        edge, displacement = end - start, point - start
        length_squared = sum(edge * edge)
        projection = sum(displacement * edge)
        if not length_squared or projection <= 0:
            numerator, denominator = sum(displacement * displacement), 1
        elif projection >= length_squared:
            displacement = point - end
            numerator, denominator = sum(displacement * displacement), 1
        else:
            numerator = sum(displacement * displacement) * length_squared - projection * projection
            denominator = length_squared
        if best_numerator is None or numerator * best_denominator < best_numerator * denominator:
            best_numerator, best_denominator = numerator, denominator
    return best_numerator, best_denominator


def _clearance_winding(vertices, faces, center, squared_radius):
    """Return exact winding when the requested positive clearance holds, otherwise None."""
    coordinates, scale = integer_coordinates(np.concatenate((vertices, center[None])))
    point = coordinates[-1]
    triangles = coordinates[:-1][faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    threshold = squared_radius * scale * scale
    radius_numerator, radius_denominator = threshold.numerator, threshold.denominator
    for triangle, normal in zip(triangles, normals):
        a, _b, _c = triangle
        delta = point - a
        normal_squared = sum(value * value for value in normal)
        plane = sum(x * y for x, y in zip(normal, delta))
        if normal_squared and plane * plane * radius_denominator >= radius_numerator * normal_squared:
            continue
        distance_numerator, distance_denominator = _point_triangle_distance_ratio(point, triangle)
        if distance_numerator * radius_denominator < radius_numerator * distance_denominator:
            return None
    triangles = [tuple(tuple(vertex) for vertex in triangle) for triangle in triangles]
    normals = [tuple(normal) for normal in normals]
    return _symbolic_winding(triangles, normals, (tuple(point),), 1)


class SearchCell(NamedTuple):
    priority: float
    serial: int
    lower: np.ndarray
    upper: np.ndarray


def holds_ball(verts: np.ndarray, faces: np.ndarray, diameter: float, *, max_cells: int = 100000) -> bool:
    """Decide whether an inward cavity boundary contains the requested ball using exact certificates.

    Floating queries propose witnesses and order cells. Increase max_cells to spend more time on difficult
    cavities. Budget or representable-coordinate exhaustion raises RuntimeError when the fit remains unresolved.
    """
    if diameter <= 0.0 or not np.isfinite(diameter) or max_cells < 1:
        raise ValueError("Positive finite diameter and cell budget required.")
    used, inverse = np.unique(faces, return_inverse=True)
    verts, faces = verts[used], inverse.reshape(faces.shape)
    points = verts
    radius = Fraction(float(diameter)) / 2
    diameter_squared = 4 * radius * radius
    coordinates, scale = integer_coordinates(points)
    homogeneous = np.column_stack((coordinates, np.full(len(points), scale, dtype=object)))
    relative = points - points.mean(axis=0)
    covariance = relative.T @ relative
    if np.isfinite(covariance).all():
        _, axes = np.linalg.eigh(covariance)
        widths = np.ptp(relative @ axes, axis=0)
        for axis in np.flatnonzero(widths <= np.nextafter(diameter, np.inf)):
            ratios = [float(value).as_integer_ratio() for value in axes[:, axis]]
            denominator = max(value[1] for value in ratios)
            normal = [numerator * (denominator // divisor) for numerator, divisor in ratios]
            if _slab_excludes_ball(homogeneous, normal, diameter_squared):
                return False
    exact_lower = [Fraction(float(value)) + radius for value in points.min(axis=0)]
    exact_upper = [Fraction(float(value)) - radius for value in points.max(axis=0)]
    if any(low > high for low, high in zip(exact_lower, exact_upper)):
        return False
    lower = np.array([float(value) for value in exact_lower])
    upper = np.array([float(value) for value in exact_upper])
    for axis in range(3):
        if Fraction(float(lower[axis])) > exact_lower[axis]:
            lower[axis] = np.nextafter(lower[axis], -np.inf)
        if Fraction(float(upper[axis])) < exact_upper[axis]:
            upper[axis] = np.nextafter(upper[axis], np.inf)
    midpoint = np.array([float((Fraction(float(low)) + Fraction(float(high))) / 2) for low, high in zip(lower, upper)])
    grid = np.meshgrid(*[(low, middle, high) for low, middle, high in zip(lower, midpoint, upper)], indexing="ij")
    seeds = np.unique(np.stack(grid, axis=-1).reshape((-1, 3)), axis=0)
    seeds = np.concatenate((midpoint[None], seeds[np.any(seeds != midpoint, axis=1)]))
    for seed in seeds:
        winding = _clearance_winding(verts, faces, seed, radius * radius)
        if winding is not None and winding < 0:
            return True
    # Scale proposal queries to avoid overflow. Certificates still use the original coordinates.
    query_exponent = int(np.frexp(np.max(np.abs(verts)))[1])
    query_vertices = np.ldexp(verts, -query_exponent)
    query_radius_squared = radius * radius * Fraction(2) ** (-2 * query_exponent)
    query_tris = query_vertices[faces]
    query_bvh = build_bvh(query_tris.min(axis=1), query_tris.max(axis=1))
    del query_tris
    pending = [SearchCell(-np.inf, 0, lower, upper)]
    serial = tested = 0
    checked_faces = set()
    while pending:
        if tested == max_cells:
            raise RuntimeError("The cavity ball search exhausted its cell budget without a decision.")
        cells = [heapq.heappop(pending) for _ in range(min(len(pending), 128, max_cells - tested))]
        centers = np.array(
            [
                [float((Fraction(float(low)) + Fraction(float(high))) / 2) for low, high in zip(cell.lower, cell.upper)]
                for cell in cells
            ]
        )
        query_centers = np.ldexp(centers, -query_exponent)
        dist_sq, closest_faces = squared_distance_bvh(query_centers, query_vertices, faces, query_bvh)
        winding = igl.winding_number(query_vertices, faces, query_centers)
        for i_cell, cell in enumerate(cells):
            tested += 1
            center = centers[i_cell]
            exact_center = tuple(Fraction(float(value)) for value in center)
            extent_squared = sum(
                max(value - Fraction(float(low)), Fraction(float(high)) - value) ** 2
                for value, low, high in zip(exact_center, cell.lower, cell.upper)
            )
            if winding[i_cell] < -0.5 and (
                not np.isfinite(dist_sq[i_cell]) or Fraction(float(dist_sq[i_cell])) >= query_radius_squared
            ):
                exact_winding = _clearance_winding(verts, faces, center, radius * radius)
                if exact_winding is not None and exact_winding < 0:
                    return True
            face = closest_faces[i_cell]
            if face not in checked_faces:
                checked_faces.add(face)
                triangle = coordinates[faces[face]]
                first, second = triangle[1] - triangle[0], triangle[2] - triangle[0]
                normal = [
                    first[(axis + 1) % 3] * second[(axis + 2) % 3] - first[(axis + 2) % 3] * second[(axis + 1) % 3]
                    for axis in range(3)
                ]
                if _slab_excludes_ball(homogeneous, normal, diameter_squared):
                    return False
            triangle, denominator = integer_coordinates(np.concatenate((verts[faces[face]], center[None])))
            numerator, divisor = _point_triangle_distance_ratio(triangle[-1], triangle[:-1])
            distance_upper_squared = Fraction(numerator, divisor * denominator * denominator)
            # Squaring sqrt(distance) + sqrt(extent) < radius requires a positive remainder first.
            difference = radius * radius - distance_upper_squared - extent_squared
            if difference > 0 and difference * difference > 4 * distance_upper_squared * extent_squared:
                continue
            if winding[i_cell] >= -0.5 and extent_squared > 0:
                exact_winding = _clearance_winding(verts, faces, center, extent_squared)
                if exact_winding is not None and exact_winding >= 0:
                    continue
            split_axis = None
            for axis in np.argsort(-(cell.upper - cell.lower)):
                if cell.lower[axis] < center[axis] < cell.upper[axis]:
                    split_axis = axis
                    break
            if split_axis is None:
                raise RuntimeError("The cavity ball search reached floating-point resolution without a decision.")
            for side in range(2):
                lower, upper = cell.lower.copy(), cell.upper.copy()
                if side == 0:
                    upper[split_axis] = center[split_axis]
                else:
                    lower[split_axis] = center[split_axis]
                serial += 1
                priority = -dist_sq[i_cell] if np.isfinite(dist_sq[i_cell]) else 0.0
                heapq.heappush(pending, SearchCell(priority, serial, lower, upper))
    return False


def closed_shell_components(faces):
    """Separate closed oriented shells at contact edges, or return None if unresolved."""
    directed_edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape((-1, 2))
    lo = np.minimum(directed_edges[:, 0], directed_edges[:, 1])
    hi = np.maximum(directed_edges[:, 0], directed_edges[:, 1])
    max_v = int(hi.max()) + 1 if len(hi) else 1
    # Connect only across degree-2 edges so shells touching along a seam stay separate.
    components = face_components(faces, only_degree2=True)
    comp_rep = np.repeat(components, 3)
    n_comp = int(components.max()) + 1 if len(components) else 1
    if max_v < (1 << 21) and n_comp < (1 << 20):
        skeys = (comp_rep << 42) | (lo << 21) | hi
        _, shell_inverse, shell_counts = np.unique(skeys, return_inverse=True, return_counts=True)
    else:
        shell_edges = np.column_stack((comp_rep, lo, hi))
        _, shell_inverse, shell_counts = np.unique(shell_edges, axis=0, return_inverse=True, return_counts=True)
    # Reject open or non-manifold shells where an edge is not shared by exactly two faces
    if np.any(shell_counts != 2):
        return None
    signs = np.where(directed_edges[:, 0] < directed_edges[:, 1], 1, -1)
    if np.any(np.bincount(shell_inverse, weights=signs)):
        return None
    return components


def fill_cavities(verts: np.ndarray, faces: np.ndarray, max_gap: float):
    """Fill cavities unable to hold a ball of diameter max_gap, preserving positive-volume shells."""
    if len(faces) == 0:
        return verts, faces
    components = closed_shell_components(faces)
    if components is None:
        raise ValueError("Cavity classification requires closed, consistently oriented shells.")
    n_shells = components.max() + 1
    shells_faces = [faces[components == i_s] for i_s in range(n_shells)]
    # Certified float64 fast-path: if every shell is strictly positive-volume, there are no cavities to fill.
    eps64 = np.finfo(np.float64).eps
    tiny64 = np.finfo(np.float64).tiny
    is_all_pos = True
    with np.errstate(over="ignore", invalid="ignore"):
        for shell in shells_faces:
            raw_tris = verts[shell]
            origin = raw_tris[0, 0]
            rel_tris = raw_tris - origin
            det = np.einsum("ij,ij->i", rel_tris[:, 0], np.cross(rel_tris[:, 1], rel_tris[:, 2]))
            abs_tris = np.abs(rel_tris) + 2.0 * eps64 * (np.abs(raw_tris) + np.abs(origin))
            cx = abs_tris[:, 1, 1] * abs_tris[:, 2, 2] + abs_tris[:, 1, 2] * abs_tris[:, 2, 1]
            cy = abs_tris[:, 1, 2] * abs_tris[:, 2, 0] + abs_tris[:, 1, 0] * abs_tris[:, 2, 2]
            cz = abs_tris[:, 1, 0] * abs_tris[:, 2, 1] + abs_tris[:, 1, 1] * abs_tris[:, 2, 0]
            per_tri_abs = abs_tris[:, 0, 0] * cx + abs_tris[:, 0, 1] * cy + abs_tris[:, 0, 2] * cz
            vol = float(det.sum())
            err = float(per_tri_abs.sum()) * (64.0 + len(det)) * eps64 + 64.0 * tiny64 * len(det)
            if not (np.isfinite(vol) and np.isfinite(err) and vol > err):
                is_all_pos = False
                break
    if is_all_pos:
        return verts, faces
    coordinates, _ = integer_coordinates(verts)
    origins = np.stack([coordinates[shell[0, 0]] for shell in shells_faces])
    triangles = coordinates[faces] - origins[components, None]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    volume6 = (triangles[:, 0] * normals).sum(axis=1)
    volumes = np.zeros(n_shells, dtype=object)
    np.add.at(volumes, components, volume6)
    # A cavity excludes solid islands. Its direct children contribute distance and winding obstacles.
    parents = np.full(n_shells, -1)
    bounds_lo = np.stack([verts[shell].min(axis=(0, 1)) for shell in shells_faces])
    bounds_hi = np.stack([verts[shell].max(axis=(0, 1)) for shell in shells_faces])
    order = np.argsort(np.abs(volumes), kind="stable")
    shell_triangles = [coordinates[shell].tolist() for shell in shells_faces]
    shell_normals = [normals[components == i_s].tolist() for i_s in range(n_shells)]
    for i_order, i_s in enumerate(order):
        triangle = coordinates[shells_faces[i_s][0]]
        normal = np.array(shell_normals[i_s][0], dtype=object)
        inward = -normal if volumes[i_s] > 0 else normal
        # Move into the enclosed shell first. Independent higher-order directions avoid contact planes.
        coefficients = (
            tuple(triangle.sum(axis=0)),
            tuple(3 * inward),
            tuple(3 * (triangle[1] - triangle[0])),
            tuple(3 * (triangle[2] - triangle[0])),
        )
        for j_s in order[i_order + 1 :]:
            if (bounds_lo[j_s] > bounds_lo[i_s]).any() or (bounds_hi[j_s] < bounds_hi[i_s]).any():
                continue
            if _symbolic_winding(shell_triangles[j_s], shell_normals[j_s], coefficients, 3) != 0:
                parents[i_s] = j_s
                break
    is_kept = np.ones(n_shells, dtype=bool)
    for i_s in np.flatnonzero(volumes < 0.0):
        children = np.flatnonzero(parents == i_s)
        boundary = np.concatenate([shells_faces[i_s]] + [shells_faces[j_s] for j_s in children])
        is_kept[i_s] = holds_ball(verts, boundary, max_gap)
        if not is_kept[i_s]:
            is_kept[children] = False
    if is_kept.all():
        return verts, faces
    faces = faces[is_kept[components]]
    used, inverse = np.unique(faces, return_inverse=True)
    return verts[used], inverse.reshape(faces.shape)
