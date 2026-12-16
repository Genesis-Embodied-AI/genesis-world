"""Classify enclosed voids by inscribed-ball radius and fill narrow cavities."""

import heapq
from fractions import Fraction
from math import isqrt
from typing import NamedTuple

import igl
import numpy as np

from .bvh import build_bvh, squared_distance_bvh
from .exact.predicates import integer_coordinates
from .exact.selection import _symbolic_winding
from .needles import face_components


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


def fill_thin_exact_cavities(vertices, faces, diameter):
    """Remove inward rational-coordinate shells certified too thin to hold the requested ball.

    Vertices are homogeneous integer (X, Y, Z, W) rows with positive W. A shell is removed only
    when its exact orientation is inward and a geometric certificate excludes the requested ball.
    Shells whose bounds can contain a nonnegative-volume shell are retained for the full cavity
    classifier. Edge contacts are separated only when they yield closed, consistently oriented shells.
    Unresolved nonmanifold boundaries are retained. This prepass avoids rounding away thin cavities.
    """
    if diameter <= 0.0 or not np.isfinite(diameter):
        raise ValueError("The ball diameter must be finite and positive.")
    if not len(faces):
        return faces
    components = closed_shell_components(faces)
    if components is None:
        return faces
    n_shells = components.max() + 1
    if n_shells == 1:
        return faces
    comp_order = np.argsort(components, kind="mergesort")
    comp_splits = np.cumsum(np.bincount(components, minlength=n_shells))[:-1]
    shells_faces = np.split(faces[comp_order], comp_splits)
    shells_vertices = [np.unique(shell) for shell in shells_faces]
    # Fast float64 certified signed-volume filter: skips big-int volume computation on certified shells.
    used_all = np.unique(faces)
    v_float = np.empty((len(vertices), 3), dtype=np.float64)
    pts_used = vertices[used_all]
    v_float[used_all] = np.array(
        [[int(p[0]) / int(p[3]), int(p[1]) / int(p[3]), int(p[2]) / int(p[3])] for p in pts_used], dtype=np.float64
    )
    is_definitely_positive = np.zeros(n_shells, dtype=bool)
    is_definitely_inward = np.zeros(n_shells, dtype=bool)
    f_lo = np.empty((n_shells, 3), dtype=np.float64)
    f_hi = np.empty((n_shells, 3), dtype=np.float64)
    eps64 = np.finfo(np.float64).eps
    for i_s in range(n_shells):
        shell_verts = v_float[shells_vertices[i_s]]
        f_lo[i_s] = shell_verts.min(axis=0)
        f_hi[i_s] = shell_verts.max(axis=0)
        origin = shell_verts[0]
        raw_tris = v_float[shells_faces[i_s]]
        tris = raw_tris - origin
        v1, v2, v3 = tris[:, 0], tris[:, 1], tris[:, 2]
        det = np.einsum("ij,ij->i", np.cross(v1, v2), v3)
        # Propagate 0.5-ULP vertex rounding (proportional to |raw_tris| + |origin|) + arithmetic & summation rounding.
        len1 = np.linalg.norm(v1, axis=1)
        len2 = np.linalg.norm(v2, axis=1)
        len3 = np.linalg.norm(v3, axis=1)
        err1 = 2.0 * eps64 * (np.linalg.norm(raw_tris[:, 0], axis=1) + np.linalg.norm(origin))
        err2 = 2.0 * eps64 * (np.linalg.norm(raw_tris[:, 1], axis=1) + np.linalg.norm(origin))
        err3 = 2.0 * eps64 * (np.linalg.norm(raw_tris[:, 2], axis=1) + np.linalg.norm(origin))
        tri_bound = (
            (err1 * len2 * len3 + len1 * err2 * len3 + len1 * len2 * err3)
            + (64.0 + len(det)) * eps64 * (len1 * len2 * len3)
            + 64.0 * np.finfo(np.float64).tiny
        )
        bound = tri_bound.sum()
        vol6 = det.sum()
        if np.isfinite(vol6) and np.isfinite(bound):
            if vol6 > bound:
                is_definitely_positive[i_s] = True
            elif vol6 < -bound:
                is_definitely_inward[i_s] = True
    if is_definitely_positive.all():
        return faces

    def _exact_shell_terms(shell):
        terms = []
        for v1, v2, v3 in vertices[shell]:
            determinant = sum(
                int(v1[axis])
                * (
                    int(v2[(axis + 1) % 3]) * int(v3[(axis + 2) % 3])
                    - int(v2[(axis + 2) % 3]) * int(v3[(axis + 1) % 3])
                )
                for axis in range(3)
            )
            terms.append((determinant, int(v1[3]) * int(v2[3]) * int(v3[3])))
        return terms

    def _sum_exact_fractions(terms):
        frac_terms = [Fraction(numerator, denominator) for numerator, denominator in terms]
        while len(frac_terms) > 1:
            frac_terms = [frac_terms[i_t] + frac_terms[i_t + 1] for i_t in range(0, len(frac_terms) - 1, 2)] + (
                frac_terms[-1:] if len(frac_terms) % 2 else []
            )
        return frac_terms[0]

    is_inward = is_definitely_inward.copy()
    inward_volumes: list[Fraction | None] = [None] * n_shells
    inward_terms: list[list[tuple[int, int]] | None] = [None] * n_shells
    for i_s, shell in enumerate(shells_faces):
        if is_definitely_positive[i_s] or is_definitely_inward[i_s]:
            continue
        terms = _exact_shell_terms(shell)
        exponent = max(abs(numerator).bit_length() - denominator.bit_length() for numerator, denominator in terms)
        shift = max(0, 128 - exponent)
        volume_lower = sum((numerator << shift) // denominator for numerator, denominator in terms)
        if volume_lower > 0:
            continue
        volume_upper = sum(-((-(numerator << shift)) // denominator) for numerator, denominator in terms)
        if volume_upper < 0:
            is_inward[i_s] = True
            inward_terms[i_s] = terms
            continue
        exact_vol = _sum_exact_fractions(terms)
        if exact_vol < 0:
            is_inward[i_s] = True
            inward_volumes[i_s] = exact_vol
    is_kept = np.ones(n_shells, dtype=bool)
    diameter_squared = Fraction.from_float(float(diameter)) ** 2
    for i_s in range(n_shells):
        if not is_inward[i_s]:
            continue
        # Filling an enclosing cavity also removes its solid islands. Defer any potential nesting to fill_cavities.
        lo_s = np.nextafter(f_lo[i_s], -np.inf)
        hi_s = np.nextafter(f_hi[i_s], np.inf)
        is_nested = False
        for j_s in range(n_shells):
            if j_s == i_s or is_inward[j_s]:
                continue
            if np.all(lo_s <= f_lo[j_s]) and np.all(f_hi[j_s] <= hi_s):
                is_nested = True
                break
        if is_nested:
            continue
        # Floating PCA proposes a direction only. The width certificate below uses the original rational vertices.
        rounded = v_float[shells_vertices[i_s]]
        relative = rounded - rounded.mean(axis=0)
        covariance = relative.T @ relative
        if not np.isfinite(covariance).all():
            continue
        _, axes = np.linalg.eigh(covariance)
        ratios = [float(value).as_integer_ratio() for value in axes[:, 0]]
        scale = max(denominator for numerator, denominator in ratios)
        normal = [numerator * (scale // denominator) for numerator, denominator in ratios]
        # Every point in the enclosed void lies within this slab. Equality permits a tangent ball.
        if _slab_excludes_ball(vertices[shells_vertices[i_s]], normal, diameter_squared):
            is_kept[i_s] = False
            continue
        # Compute exact rational volume only for cavities that survive the slab check and need the radius bound.
        volume = inward_volumes[i_s]
        if volume is None:
            terms = inward_terms[i_s] if inward_terms[i_s] is not None else _exact_shell_terms(shells_faces[i_s])
            volume = _sum_exact_fractions(terms)
            inward_volumes[i_s] = volume
        # In a convex void containing a ball of radius r, the pyramids from its
        # center to every face give 3*volume >= r*surface_area. A lower bound on
        # area therefore gives a conservative upper bound on the possible radius.
        area2_lower = Fraction(0)
        planes = []
        for v1, v2, v3 in vertices[shells_faces[i_s]]:
            first = [int(v2[k]) * int(v1[3]) - int(v1[k]) * int(v2[3]) for k in range(3)]
            second = [int(v3[k]) * int(v1[3]) - int(v1[k]) * int(v3[3]) for k in range(3)]
            normal = [
                first[(k + 1) % 3] * second[(k + 2) % 3] - first[(k + 2) % 3] * second[(k + 1) % 3] for k in range(3)
            ]
            denominator = int(v1[3]) ** 2 * int(v2[3]) * int(v3[3])
            area2_lower += Fraction(isqrt(sum(value * value for value in normal)), denominator)
            planes.append((v1, normal))
        if 2 * abs(volume) >= Fraction.from_float(float(diameter)) * area2_lower:
            continue
        # The radius bound requires convexity. Inward planes must contain every
        # vertex on their positive side. Uncertain/nonconvex cavities are retained.
        if all(
            sum(normal[k] * (int(point[k]) * int(origin[3]) - int(origin[k]) * int(point[3])) for k in range(3)) >= 0
            for origin, normal in planes
            for point in vertices[shells_vertices[i_s]]
        ):
            is_kept[i_s] = False
    return faces[is_kept[components]] if not is_kept.all() else faces
