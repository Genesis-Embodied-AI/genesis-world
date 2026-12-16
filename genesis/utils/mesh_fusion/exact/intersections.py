"""Triangle intersection graph construction and buried-region culling."""

from math import gcd
from typing import NamedTuple

import numba as nb
import numpy as np

from ..bvh import bvh_stack_depth, overlapping_triangle_pairs
from .predicates import (
    integer_coordinates,
    orientation_bounds,
    plane_terms,
    plane_value,
    triangle_planes,
)


class IntersectionGraph(NamedTuple):
    """Shared segments and isolated points for face subdivision.

    Point contacts store a graph vertex index and two face indices. Endpoint provenance uses an original edge and
    opposing face, with face -1 for original vertices and face -2 for edge-edge contacts. Edge-edge contacts also
    store their other original edge in opposing_edge_idx. Unused opposing edges are (-1, -1).
    coplanar_overlap_idx lists face pairs with positive-area overlap, whose boundary segments carry that face pair.
    """

    vertices: np.ndarray
    segments: np.ndarray
    face_pair_idx: np.ndarray
    edge_vertex_idx: np.ndarray
    opposing_face_idx: np.ndarray
    unresolved_pair_idx: np.ndarray
    point_contacts: np.ndarray
    opposing_edge_idx: np.ndarray
    coplanar_overlap_idx: np.ndarray


@nb.njit(cache=True)
def triangle_intersection_candidates(triangles, owner_idx):
    """Find cross-surface pairs not separated by boxes, face planes or inward edge planes.

    Floating-point uncertainty retains a pair. Coplanar overlap tests and intersection construction remain the
    consumer's responsibility. Surface owners are integer labels, one per triangle. Results are deterministic.
    """
    pairs = overlapping_triangle_pairs(triangles, owner_idx)
    normals, products = triangle_planes(triangles)
    is_kept = np.ones(len(pairs), dtype=np.bool_)
    epsilon = np.finfo(triangles.dtype).eps
    underflow = 64.0 * np.finfo(triangles.dtype).tiny
    for i_p in range(len(pairs)):
        for side in range(2):
            i_fa, i_fb = pairs[i_p, side], pairs[i_p, 1 - side]
            is_pos, is_neg = True, True
            for corner in range(3):
                distance, error = plane_value(
                    triangles[i_fa, 0], normals[i_fa], products[i_fa], triangles[i_fb, corner], epsilon, underflow
                )
                is_pos = is_pos and np.isfinite(distance) and distance > error
                is_neg = is_neg and np.isfinite(distance) and distance < -error
            if is_pos or is_neg:
                is_kept[i_p] = False
                break
    for i_p in range(len(pairs)):
        if not is_kept[i_p]:
            continue
        for side in range(2):
            i_fa, i_fb = pairs[i_p, side], pairs[i_p, 1 - side]
            for edge in range(3):
                following = (edge + 1) % 3
                e_x = triangles[i_fa, following, 0] - triangles[i_fa, edge, 0]
                e_y = triangles[i_fa, following, 1] - triangles[i_fa, edge, 1]
                e_z = triangles[i_fa, following, 2] - triangles[i_fa, edge, 2]
                a_x = normals[i_fa, 1] * e_z - normals[i_fa, 2] * e_y
                a_y = normals[i_fa, 2] * e_x - normals[i_fa, 0] * e_z
                a_z = normals[i_fa, 0] * e_y - normals[i_fa, 1] * e_x
                p_x = products[i_fa, 1] * abs(e_z) + products[i_fa, 2] * abs(e_y)
                p_y = products[i_fa, 2] * abs(e_x) + products[i_fa, 0] * abs(e_z)
                p_z = products[i_fa, 0] * abs(e_y) + products[i_fa, 1] * abs(e_x)
                is_neg = True
                for corner in range(3):
                    w_x = triangles[i_fb, corner, 0] - triangles[i_fa, edge, 0]
                    w_y = triangles[i_fb, corner, 1] - triangles[i_fa, edge, 1]
                    w_z = triangles[i_fb, corner, 2] - triangles[i_fa, edge, 2]
                    distance = a_x * w_x + a_y * w_y + a_z * w_z
                    # The triangle lies in its inward edge plane's nonnegative halfspace. Propagate the
                    # cross-product error through both the edge multiplication and the point displacement.
                    permanent = p_x * abs(w_x) + p_y * abs(w_y) + p_z * abs(w_z)
                    error = 256.0 * epsilon * permanent
                    error += underflow * (1.0 + abs(e_x) + abs(e_y) + abs(e_z)) * (1.0 + abs(w_x) + abs(w_y) + abs(w_z))
                    is_neg = is_neg and np.isfinite(distance) and distance < -error
                if is_neg:
                    is_kept[i_p] = False
                    break
            if not is_kept[i_p]:
                break
    return pairs[is_kept]


@nb.njit(cache=True)
def _intersect_triangle_pairs(
    verts, faces, pairs, plane_values, plane_errors, edge_results, seed, construction_retries
):
    """Construct certified transverse segments with shared edge-face identities, retaining ambiguous pairs."""
    triangles = np.empty((len(faces), 3, 3), dtype=verts.dtype)
    for i_f in range(len(faces)):
        for corner in range(3):
            vertex = faces[i_f, corner]
            for axis in range(3):
                triangles[i_f, corner, axis] = verts[vertex, axis]
    normals, products = triangle_planes(triangles)
    epsilon = np.finfo(verts.dtype).eps
    underflow = 64.0 * np.finfo(verts.dtype).tiny
    points = []
    edges = []
    other_edges = []
    targets = []
    segments = []
    resolved = []
    unresolved = []
    events = {}
    point_contacts = seed.point_contacts
    coplanar_overlap_idx = seed.coplanar_overlap_idx
    if len(seed.vertices) > 0 or len(seed.segments) > 0:
        for i_v in range(len(seed.vertices)):
            points.append((seed.vertices[i_v, 0], seed.vertices[i_v, 1], seed.vertices[i_v, 2]))
            edges.append((seed.edge_vertex_idx[i_v, 0], seed.edge_vertex_idx[i_v, 1]))
            targets.append(seed.opposing_face_idx[i_v])
            other_edges.append((seed.opposing_edge_idx[i_v, 0], seed.opposing_edge_idx[i_v, 1]))
            events[
                (
                    seed.edge_vertex_idx[i_v, 0],
                    seed.edge_vertex_idx[i_v, 1],
                    seed.opposing_face_idx[i_v],
                    seed.opposing_edge_idx[i_v, 0],
                    seed.opposing_edge_idx[i_v, 1],
                )
            ] = i_v
        for i_s in range(len(seed.segments)):
            segments.append((seed.segments[i_s, 0], seed.segments[i_s, 1]))
            resolved.append((seed.face_pair_idx[i_s, 0], seed.face_pair_idx[i_s, 1]))
    for i_pair in range(len(pairs)):
        face_a_idx, face_b = pairs[i_pair, 0], pairs[i_pair, 1]
        shared = np.zeros((2, 3), dtype=np.bool_)
        common = []
        for a in range(3):
            for b in range(3):
                if faces[face_a_idx, a] == faces[face_b, b]:
                    shared[0, a], shared[1, b] = True, True
                    common.append(faces[face_a_idx, a])
        if len(common) >= 3:
            unresolved.append((face_a_idx, face_b))
            continue
        distances = np.empty((2, 3))
        distance_errors = np.zeros((2, 3))
        ambiguous = False
        separated = False
        for side in range(2):
            source, target = pairs[i_pair, side], pairs[i_pair, 1 - side]
            positive, negative = True, True
            for corner in range(3):
                if shared[side, corner]:
                    distances[side, corner] = 0.0
                    continue
                if len(plane_values) == 0:
                    distance, error = plane_value(
                        triangles[target, 0],
                        normals[target],
                        products[target],
                        triangles[source, corner],
                        epsilon,
                        underflow,
                    )
                else:
                    distance, error = plane_values[i_pair, side, corner], plane_errors[i_pair, side, corner]
                distances[side, corner] = distance
                distance_errors[side, corner] = error
                ambiguous = ambiguous or not np.isfinite(distance) or not np.isfinite(error) or abs(distance) <= error
                positive = positive and np.isfinite(distance) and distance > error
                negative = negative and np.isfinite(distance) and distance < -error
            # A shared vertex already belongs to both face subdivisions. An isolated contact needs no cut.
            separated = separated or (len(common) < 2 and (positive or negative))
        if separated:
            continue
        if ambiguous:
            unresolved.append((face_a_idx, face_b))
            continue
        cut_edges = np.empty((2, 2), dtype=np.int64)
        cut_points = np.empty((2, 3))
        cut_targets = np.empty(2, dtype=np.int64)
        cut_refine = np.zeros(2, dtype=np.bool_)
        count = len(common)
        for slot in range(count):
            vertex = common[slot]
            cut_edges[slot, 0], cut_edges[slot, 1] = vertex, vertex
            cut_targets[slot] = -1
            cut_points[slot] = verts[vertex]
        for side in range(2):
            source, target = pairs[i_pair, side], pairs[i_pair, 1 - side]
            for edge in range(3):
                following = (edge + 1) % 3
                if shared[side, edge] or shared[side, following]:
                    continue
                if (distances[side, edge] > 0.0) == (distances[side, following] > 0.0):
                    continue
                first, second = edge, following
                if faces[source, first] > faces[source, second]:
                    first, second = second, first
                v0, v1 = faces[source, first], faces[source, second]
                if len(edge_results) == 0:
                    positive, negative = False, False
                    uncertain = False
                    # A crossing edge meets the triangle interior when all three edge orientations agree.
                    for target_edge in range(3):
                        p0, p1 = triangles[target, target_edge], triangles[target, (target_edge + 1) % 3]
                        normal, terms = plane_terms(verts[v0], verts[v1], p0)
                        value, error = plane_value(verts[v0], normal, terms, p1, epsilon, underflow)
                        uncertain = uncertain or not np.isfinite(value) or not np.isfinite(error) or abs(value) <= error
                        positive = positive or (np.isfinite(value) and value > error)
                        negative = negative or (np.isfinite(value) and value < -error)
                    if positive and negative:
                        continue
                    if uncertain:
                        ambiguous = True
                        break
                else:
                    result = edge_results[i_pair, side, edge]
                    if result < 0:
                        continue
                    if result == 0:
                        ambiguous = True
                        break
                a, b = abs(distances[side, first]), abs(distances[side, second])
                scale = max(a, b)
                a, b = a / scale, b / scale
                error_a = distance_errors[side, first] / scale
                error_b = distance_errors[side, second] / scale
                total = a + b
                if total <= error_a + error_b:
                    ambiguous = True
                    break
                # Certified signs do not bound interpolation accuracy near a coplanar edge.
                weight_error = (b * error_a + a * error_b) / (total * (total - error_a - error_b))
                refine = False
                for axis in range(3):
                    magnitude = max(abs(verts[v0, axis]), abs(verts[v1, axis]))
                    if magnitude > 0.0:
                        extent = abs(verts[v1, axis] / magnitude - verts[v0, axis] / magnitude)
                        refine = refine or weight_error * extent > 16 * np.finfo(np.float64).eps
                if refine and construction_retries is None:
                    ambiguous = True
                    break
                # Subtracting one weight from 1 loses the small weight near an endpoint.
                weight_first, weight_second = b / (a + b), a / (a + b)
                if weight_first <= 0.0 or weight_second <= 0.0:
                    ambiguous = True
                    break
                assert count < 2
                cut_edges[count, 0], cut_edges[count, 1] = v0, v1
                cut_targets[count] = target
                cut_refine[count] = refine
                for axis in range(3):
                    value = weight_first * verts[v0, axis] + weight_second * verts[v1, axis]
                    cut_points[count, axis] = value
                    ambiguous = ambiguous or not np.isfinite(value)
                count += 1
            if ambiguous:
                break
        if ambiguous:
            unresolved.append((face_a_idx, face_b))
            continue
        if count < 2:
            continue
        assert count == 2
        ids = np.empty(2, dtype=np.int64)
        for slot in range(2):
            target = cut_targets[slot]
            key = (cut_edges[slot, 0], cut_edges[slot, 1], target, -1, -1)
            if key not in events:
                events[key] = len(points)
                if construction_retries is not None and cut_refine[slot]:
                    construction_retries.append(len(points))
                points.append((cut_points[slot, 0], cut_points[slot, 1], cut_points[slot, 2]))
                edges.append((key[0], key[1]))
                targets.append(target)
                other_edges.append((-1, -1))
            ids[slot] = events[key]
        segments.append((ids[0], ids[1]))
        resolved.append((face_a_idx, face_b))
    vertices_out = np.empty((len(points), 3))
    edges_out = np.empty((len(points), 2), dtype=np.int64)
    targets_out = np.empty(len(points), dtype=np.int64)
    other_edges_out = np.empty((len(points), 2), dtype=np.int64)
    for i_p in range(len(points)):
        vertices_out[i_p] = points[i_p]
        edges_out[i_p] = edges[i_p]
        targets_out[i_p] = targets[i_p]
        other_edges_out[i_p] = other_edges[i_p]
    segments_out = np.empty((len(segments), 2), dtype=np.int64)
    resolved_out = np.empty((len(segments), 2), dtype=np.int64)
    for i_s in range(len(segments)):
        segments_out[i_s] = segments[i_s]
        resolved_out[i_s] = resolved[i_s]
    unresolved_out = np.empty((len(unresolved), 2), dtype=np.int64)
    for i_u in range(len(unresolved)):
        unresolved_out[i_u] = unresolved[i_u]
    return IntersectionGraph(
        vertices_out,
        segments_out,
        resolved_out,
        edges_out,
        targets_out,
        unresolved_out,
        point_contacts,
        other_edges_out,
        coplanar_overlap_idx,
    )


def intersect_triangle_pairs(verts, faces, pairs, *, integer_verts=None, denominator=1, exact_normals=None):
    """Construct shared segments, point contacts and coplanar overlap boundaries, retaining degenerate pairs.

    Coincident input vertices must share an index. Endpoint coordinates are rounded, while their original vertex,
    edge and face identities retain the information needed for exact subdivision predicates.
    """
    construction_retries = nb.typed.List.empty_list(nb.int64)
    empty_graph = IntersectionGraph(
        np.empty((0, 3), dtype=np.float64),
        np.empty((0, 2), dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
        np.empty(0, dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
        np.empty((0, 3), dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
    )
    graph = _intersect_triangle_pairs(
        verts,
        faces,
        pairs,
        np.empty((0, 2, 3), dtype=np.float64),
        np.empty((0, 2, 3), dtype=np.float64),
        np.empty((0, 2, 3), dtype=np.int8),
        empty_graph,
        construction_retries,
    )
    for exact in (False, True):
        if not len(graph.unresolved_pair_idx):
            break
        if not exact and np.finfo(np.longdouble).eps >= np.finfo(verts.dtype).eps:
            continue
        if exact and not np.isfinite(verts).all():
            break
        if exact:
            if integer_verts is None:
                integer_verts, denominator = integer_coordinates(verts)
            if np.finfo(np.longdouble).eps < np.finfo(verts.dtype).eps:
                graph = _resolve_contact_segments(
                    verts, integer_verts, denominator, faces, graph, exact_normals=exact_normals
                )
                break
        retry = graph.unresolved_pair_idx
        triangles = integer_verts[faces] if exact else verts[faces].astype(np.longdouble)
        values = np.empty((len(retry), 2, 3))
        errors = np.empty_like(values)
        shared = np.zeros((len(retry), 2, 3), dtype=bool)
        with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
            for side in range(2):
                source, target = retry[:, side], retry[:, 1 - side]
                t_tgt = triangles[target]
                t_src = triangles[source]
                value, error = orientation_bounds(t_tgt[:, 0, None], t_tgt[:, 1, None], t_tgt[:, 2, None], t_src)
                scale = np.max(abs(value), axis=1, keepdims=True)
                scale = np.where(scale == 0, 1, scale)
                # Normalize before conversion so determinants outside the float64 exponent range remain usable.
                values[:, side] = value / scale
                errors[:, side] = error / scale
                errors[:, side] += 8 * np.finfo(float).eps * abs(values[:, side]) + np.finfo(float).tiny
                shared[:, side] = (faces[source, :, None] == faces[target, None, :]).any(axis=2)
            finite = np.isfinite(values) & np.isfinite(errors)
            positive, negative = finite & (values > errors), finite & (values < -errors)
            certain = ((positive | negative) | shared).all(axis=(1, 2))
            shared_count = shared[:, 0].sum(axis=1)
            separated = (shared_count < 2) & (
                ((positive | shared).all(axis=2) | (negative | shared).all(axis=2)).any(axis=1)
            )
            ready = certain & ~separated & (shared_count < 3)
            edge_results = np.zeros((len(retry), 2, 3), dtype=np.int8)
            for side in range(2):
                for edge in range(3):
                    following = (edge + 1) % 3
                    crossing = (positive[:, side, edge] & negative[:, side, following]) | (
                        negative[:, side, edge] & positive[:, side, following]
                    )
                    selected = np.flatnonzero(ready & crossing & ~shared[:, side, edge] & ~shared[:, side, following])
                    if not len(selected):
                        continue
                    source, target = retry[selected, side], retry[selected, 1 - side]
                    x0, x1 = triangles[source, edge], triangles[source, following]
                    t_tgt = triangles[target]
                    positive_edge = np.zeros(len(selected), dtype=bool)
                    negative_edge = np.zeros(len(selected), dtype=bool)
                    uncertain = np.zeros(len(selected), dtype=bool)
                    for target_edge in range(3):
                        value, error = orientation_bounds(
                            x0, x1, t_tgt[:, target_edge], t_tgt[:, (target_edge + 1) % 3]
                        )
                        finite = np.ones(len(value), dtype=bool) if exact else np.isfinite(value) & np.isfinite(error)
                        positive_edge |= finite & (value > error)
                        negative_edge |= finite & (value < -error)
                        uncertain |= ~finite | (abs(value) <= error)
                    outside = positive_edge & negative_edge
                    edge_results[selected[~uncertain & ~outside], side, edge] = 1
                    edge_results[selected[outside], side, edge] = -1
        graph = _intersect_triangle_pairs(
            verts, faces, retry, values, errors, edge_results, graph, construction_retries
        )
        if exact and len(graph.unresolved_pair_idx):
            graph = _resolve_contact_segments(
                verts, integer_verts, denominator, faces, graph, exact_normals=exact_normals
            )
    pending = np.array(construction_retries, dtype=np.int64)
    for exact in (False, True):
        if not len(pending):
            break
        if not exact and np.finfo(np.longdouble).eps >= np.finfo(verts.dtype).eps:
            continue
        edges = graph.edge_vertex_idx[pending]
        targets = faces[graph.opposing_face_idx[pending]]
        indices = np.column_stack((edges, targets))
        if exact:
            if integer_verts is None:
                geometry, denominator = integer_coordinates(verts[indices])
            else:
                geometry = integer_verts[indices]
        else:
            geometry = verts[indices].astype(np.longdouble)
        a, b = geometry[:, 0], geometry[:, 1]
        value, error = orientation_bounds(
            geometry[:, 2, None], geometry[:, 3, None], geometry[:, 4, None], geometry[:, :2]
        )
        if exact:
            divisor = (value[:, 0] - value[:, 1]) * denominator
            assert np.all(divisor != 0)
            graph.vertices[pending] = (b * value[:, 0, None] - a * value[:, 1, None]) / divisor[:, None]
            break
        with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
            scale = np.max(abs(value), axis=1, keepdims=True)
            distance = abs(value) / scale
            error = error / scale
            total = distance.sum(axis=1)
            weight_error = (distance[:, 1] * error[:, 0] + distance[:, 0] * error[:, 1]) / (
                total * (total - error.sum(axis=1))
            )
            magnitude = np.maximum(abs(a), abs(b))
            extent = abs(a / np.where(magnitude == 0, 1, magnitude) - b / np.where(magnitude == 0, 1, magnitude))
            accurate = (
                np.isfinite(weight_error)
                & (total > error.sum(axis=1))
                & np.all(weight_error[:, None] * extent <= 16 * np.finfo(float).eps, axis=1)
            )
            points = (distance[:, 1, None] / total[:, None]) * a + (distance[:, 0, None] / total[:, None]) * b
            accurate &= np.isfinite(points).all(axis=1)
        graph.vertices[pending[accurate]] = points[accurate]
        pending = pending[~accurate]
    return graph


@nb.njit(cache=True)
def buried_regions(
    triangles, normals, products, points, regions, radii, excluded, labels, face_order, starts, ends, lower, upper, bvh
):
    """Return a boolean mask of regions strictly enclosed inside a non-excluded solid."""
    epsilon = np.finfo(triangles.dtype).eps
    underflow = 64 * np.finfo(triangles.dtype).tiny
    n_regions = len(regions)
    n_corners = regions.shape[1]
    n_excl = excluded.shape[1]
    buried = np.zeros(n_regions, dtype=np.bool_)
    stack = np.empty(bvh_stack_depth(len(bvh.order)), dtype=np.int64)
    has_radii = len(radii) > 0
    for face in range(n_regions):
        v0 = regions[face, 0]
        if has_radii:
            r0 = radii[v0, 0]
            r1 = radii[v0, 1]
            r2 = radii[v0, 2]
            rlo0 = points[v0, 0] - r0
            rhi0 = points[v0, 0] + r0
            rlo1 = points[v0, 1] - r1
            rhi1 = points[v0, 1] + r1
            rlo2 = points[v0, 2] - r2
            rhi2 = points[v0, 2] + r2
            for corner in range(1, n_corners):
                v = regions[face, corner]
                a0 = points[v, 0] - radii[v, 0]
                b0 = points[v, 0] + radii[v, 0]
                a1 = points[v, 1] - radii[v, 1]
                b1 = points[v, 1] + radii[v, 1]
                a2 = points[v, 2] - radii[v, 2]
                b2 = points[v, 2] + radii[v, 2]
                rlo0 = min(rlo0, a0)
                rhi0 = max(rhi0, b0)
                rlo1 = min(rlo1, a1)
                rhi1 = max(rhi1, b1)
                rlo2 = min(rlo2, a2)
                rhi2 = max(rhi2, b2)
        else:
            rlo0 = rhi0 = points[v0, 0]
            rlo1 = rhi1 = points[v0, 1]
            rlo2 = rhi2 = points[v0, 2]
            for corner in range(1, n_corners):
                v = regions[face, corner]
                p0, p1, p2 = points[v, 0], points[v, 1], points[v, 2]
                if p0 < rlo0:
                    rlo0 = p0
                elif p0 > rhi0:
                    rhi0 = p0
                if p1 < rlo1:
                    rlo1 = p1
                elif p1 > rhi1:
                    rhi1 = p1
                if p2 < rlo2:
                    rlo2 = p2
                elif p2 > rhi2:
                    rhi2 = p2
        stack[0] = 0
        sp = 1
        while sp > 0 and not buried[face]:
            sp -= 1
            node = stack[sp]
            if (
                rlo0 <= bvh.lower[node, 0]
                or rhi0 >= bvh.upper[node, 0]
                or rlo1 <= bvh.lower[node, 1]
                or rhi1 >= bvh.upper[node, 1]
                or rlo2 <= bvh.lower[node, 2]
                or rhi2 >= bvh.upper[node, 2]
            ):
                continue
            child = bvh.left[node]
            if child >= 0:
                stack[sp] = child
                stack[sp + 1] = child + 1
                sp += 2
                continue
            for slot in range(bvh.start[node], bvh.end[node]):
                i_owner = bvh.order[slot]
                is_skip = False
                ol = labels[i_owner]
                for column in range(n_excl):
                    if ol == excluded[face, column]:
                        is_skip = True
                        break
                if is_skip:
                    continue
                if (
                    rlo0 <= lower[i_owner, 0]
                    or rhi0 >= upper[i_owner, 0]
                    or rlo1 <= lower[i_owner, 1]
                    or rhi1 >= upper[i_owner, 1]
                    or rlo2 <= lower[i_owner, 2]
                    or rhi2 >= upper[i_owner, 2]
                ):
                    continue
                is_enclosed = True
                for index in range(starts[i_owner], ends[i_owner]):
                    plane = face_order[index]
                    for corner in range(n_corners):
                        vertex = regions[face, corner]
                        value, error = plane_value(
                            triangles[plane, 0], normals[plane], products[plane], points[vertex], epsilon, underflow
                        )
                        if has_radii:
                            error += (abs(normals[plane, 0]) + 64 * epsilon * products[plane, 0] + underflow) * radii[
                                vertex, 0
                            ]
                            error += (abs(normals[plane, 1]) + 64 * epsilon * products[plane, 1] + underflow) * radii[
                                vertex, 1
                            ]
                            error += (abs(normals[plane, 2]) + 64 * epsilon * products[plane, 2] + underflow) * radii[
                                vertex, 2
                            ]
                        if not np.isfinite(value) or not np.isfinite(error) or value >= -error:
                            is_enclosed = False
                            break
                    if not is_enclosed:
                        break
                if is_enclosed:
                    buried[face] = True
                    break
    return buried


class PlaneGroups(NamedTuple):
    """Representative exact support faces grouped by ascending solid owner label."""

    order: np.ndarray
    starts: np.ndarray
    ends: np.ndarray


class ExactEndpoint(NamedTuple):
    numerator: tuple[int, int, int]
    denominator: int
    edge: tuple[int, int]
    opposing_face_idx: int
    opposing_edge: tuple[int, int]


def _exact_section(vertex_ids, coordinates, distances, target):
    endpoints = []
    for corner in range(3):
        dc = distances[corner]
        if dc == 0:
            vertex = vertex_ids[corner]
            c0 = coordinates[corner]
            endpoints.append(ExactEndpoint((c0[0], c0[1], c0[2]), 1, (vertex, vertex), -1, (-1, -1)))
        following = 0 if corner == 2 else corner + 1
        df = distances[following]
        if (dc > 0 and df < 0) or (dc < 0 and df > 0):
            first, second = corner, following
            if vertex_ids[first] > vertex_ids[second]:
                first, second = second, first
            a, b = abs(distances[first]), abs(distances[second])
            c_first = coordinates[first]
            c_second = coordinates[second]
            numerator = (
                b * c_first[0] + a * c_second[0],
                b * c_first[1] + a * c_second[1],
                b * c_first[2] + a * c_second[2],
            )
            endpoints.append(ExactEndpoint(numerator, a + b, (vertex_ids[first], vertex_ids[second]), target, (-1, -1)))
    return endpoints


def _coincident_endpoint(first, second):
    if first.opposing_face_idx == -1 and second.opposing_face_idx == -1:
        return first if first.edge < second.edge else second
    if first.opposing_face_idx == -1:
        return first
    if second.opposing_face_idx == -1:
        return second
    edge, other = sorted((first.edge, second.edge))
    return ExactEndpoint(first.numerator, first.denominator, edge, -2, other)


@nb.njit(cache=True)
def _append_contacts(
    graph,
    coordinates,
    edges,
    targets,
    other_edges,
    segment_refs,
    segment_pairs,
    point_refs,
    point_pairs,
    unresolved,
    coplanar_overlap_idx,
):
    """Merge resolved exact contact vertices, segments, and points into the intersection graph."""
    events = {}
    for i_v in range(len(graph.vertices)):
        events[
            (
                graph.edge_vertex_idx[i_v, 0],
                graph.edge_vertex_idx[i_v, 1],
                graph.opposing_face_idx[i_v],
                graph.opposing_edge_idx[i_v, 0],
                graph.opposing_edge_idx[i_v, 1],
            )
        ] = i_v
    mapping = np.empty(len(coordinates), dtype=np.int64)
    is_fresh = np.zeros(len(coordinates), dtype=np.bool_)
    count = len(graph.vertices)
    for i_c in range(len(coordinates)):
        key = (edges[i_c, 0], edges[i_c, 1], targets[i_c], other_edges[i_c, 0], other_edges[i_c, 1])
        if key not in events:
            events[key] = count
            count += 1
            is_fresh[i_c] = True
        mapping[i_c] = events[key]
    vertices_out = np.empty((count, 3))
    edges_out = np.empty((count, 2), dtype=np.int64)
    targets_out = np.empty(count, dtype=np.int64)
    other_out = np.empty((count, 2), dtype=np.int64)
    n = len(graph.vertices)
    vertices_out[:n], edges_out[:n] = graph.vertices, graph.edge_vertex_idx
    targets_out[:n], other_out[:n] = graph.opposing_face_idx, graph.opposing_edge_idx
    for i_c in range(len(coordinates)):
        if is_fresh[i_c]:
            i_dst = mapping[i_c]
            vertices_out[i_dst], edges_out[i_dst] = coordinates[i_c], edges[i_c]
            targets_out[i_dst], other_out[i_dst] = targets[i_c], other_edges[i_c]
    segments_out = np.empty((len(graph.segments) + len(segment_refs), 2), dtype=np.int64)
    segments_out[: len(graph.segments)] = graph.segments
    for i_s in range(len(segment_refs)):
        for slot in range(2):
            segments_out[len(graph.segments) + i_s, slot] = mapping[segment_refs[i_s, slot]]
    points_out = np.empty((len(graph.point_contacts) + len(point_refs), 3), dtype=np.int64)
    points_out[: len(graph.point_contacts)] = graph.point_contacts
    for i_p in range(len(point_refs)):
        i_dst = len(graph.point_contacts) + i_p
        points_out[i_dst, 0] = mapping[point_refs[i_p]]
        points_out[i_dst, 1], points_out[i_dst, 2] = point_pairs[i_p, 0], point_pairs[i_p, 1]
    return IntersectionGraph(
        vertices_out,
        segments_out,
        np.concatenate((graph.face_pair_idx, segment_pairs)),
        edges_out,
        targets_out,
        unresolved,
        points_out,
        other_out,
        np.concatenate((graph.coplanar_overlap_idx, coplanar_overlap_idx)),
    )


def _resolve_contact_segments(verts, integer_verts, denominator, faces, graph, *, exact_normals=None):
    """Resolve unresolved touching or coplanar triangle pairs using exact integer arithmetic."""
    pairs = graph.unresolved_pair_idx
    unique_f, pair_local = np.unique(pairs, return_inverse=True)
    pair_local = pair_local.reshape((-1, 2))
    local_faces = faces[unique_f]
    local_tris = integer_verts[local_faces]
    if exact_normals is not None:
        local_normals = exact_normals[unique_f]
    else:
        local_normals = np.cross(local_tris[:, 1] - local_tris[:, 0], local_tris[:, 2] - local_tris[:, 0])
    lt_list = local_tris.tolist()
    ln_list = local_normals.tolist()
    lf_list = local_faces.tolist()
    pairs_l = pairs.tolist()
    pl_list = pair_local.tolist()
    endpoints = []
    segments, segment_pairs, points, point_pairs, unresolved, coplanar_overlap_idx = [], [], [], [], [], []
    for (face_a_idx, face_b), (la, lb) in zip(pairs_l, pl_list):
        na0, na1, na2 = ln_list[la]
        nb0, nb1, nb2 = ln_list[lb]
        if (na0 == 0 and na1 == 0 and na2 == 0) or (nb0 == 0 and nb1 == 0 and nb2 == 0):
            unresolved.append((face_a_idx, face_b))
            continue
        ta = lt_list[la]
        tb = lt_list[lb]
        tb0x, tb0y, tb0z = tb[0]
        d0a = (ta[0][0] - tb0x) * nb0 + (ta[0][1] - tb0y) * nb1 + (ta[0][2] - tb0z) * nb2
        d1a = (ta[1][0] - tb0x) * nb0 + (ta[1][1] - tb0y) * nb1 + (ta[1][2] - tb0z) * nb2
        d2a = (ta[2][0] - tb0x) * nb0 + (ta[2][1] - tb0y) * nb1 + (ta[2][2] - tb0z) * nb2
        if d0a == 0 and d1a == 0 and d2a == 0:
            boundary, area = _coplanar_boundary((lf_list[la], lf_list[lb]), (ta, tb), (na0, na1, na2))
            start = len(endpoints)
            endpoints.extend(boundary)
            if len(boundary) == 1:
                points.append(start)
                point_pairs.append((face_a_idx, face_b))
            elif len(boundary) > 1:
                for slot in range(len(boundary) if area else len(boundary) - 1):
                    segments.append((start + slot, start + (slot + 1) % len(boundary)))
                    segment_pairs.append((face_a_idx, face_b))
                if area:
                    coplanar_overlap_idx.append((face_a_idx, face_b))
            continue
        if (d0a > 0 and d1a > 0 and d2a > 0) or (d0a < 0 and d1a < 0 and d2a < 0):
            continue
        ta0x, ta0y, ta0z = ta[0]
        d0b = (tb[0][0] - ta0x) * na0 + (tb[0][1] - ta0y) * na1 + (tb[0][2] - ta0z) * na2
        d1b = (tb[1][0] - ta0x) * na0 + (tb[1][1] - ta0y) * na1 + (tb[1][2] - ta0z) * na2
        d2b = (tb[2][0] - ta0x) * na0 + (tb[2][1] - ta0y) * na1 + (tb[2][2] - ta0z) * na2
        if (d0b > 0 and d1b > 0 and d2b > 0) or (d0b < 0 and d1b < 0 and d2b < 0):
            continue
        first = _exact_section(lf_list[la], ta, (d0a, d1a, d2a), face_b)
        second = _exact_section(lf_list[lb], tb, (d0b, d1b, d2b), face_a_idx)
        if not first or not second:
            continue
        assert len(first) <= 2 and len(second) <= 2
        origin = first[0]
        axis = 0
        for point in first + second:
            difference = [
                point.numerator[d] * origin.denominator - origin.numerator[d] * point.denominator for d in range(3)
            ]
            if any(difference):
                axis = next(d for d in range(3) if difference[d] != 0)
                break
        for section in (first, second):
            if len(section) == 1:
                section.append(section[0])
            if (
                section[0].numerator[axis] * section[1].denominator
                > section[1].numerator[axis] * section[0].denominator
            ):
                section.reverse()
        low_delta = first[0].numerator[axis] * second[0].denominator - second[0].numerator[axis] * first[0].denominator
        high_delta = first[1].numerator[axis] * second[1].denominator - second[1].numerator[axis] * first[1].denominator
        low = first[0] if low_delta > 0 else second[0]
        high = first[1] if high_delta < 0 else second[1]
        if low_delta == 0:
            low = _coincident_endpoint(first[0], second[0])
        if high_delta == 0:
            high = _coincident_endpoint(first[1], second[1])
        overlap = high.numerator[axis] * low.denominator - low.numerator[axis] * high.denominator
        if overlap < 0:
            continue
        if overlap == 0:
            endpoint = _coincident_endpoint(low, high)
            points.append(len(endpoints))
            point_pairs.append((face_a_idx, face_b))
            endpoints.append(endpoint)
        else:
            segments.append((len(endpoints), len(endpoints) + 1))
            segment_pairs.append((face_a_idx, face_b))
            endpoints.extend((low, high))
    coordinates = np.empty((len(endpoints), 3))
    edges = np.empty((len(endpoints), 2), dtype=np.int64)
    targets = np.empty(len(endpoints), dtype=np.int64)
    other_edges = np.empty((len(endpoints), 2), dtype=np.int64)
    for i_ep, endpoint in enumerate(endpoints):
        edges[i_ep], targets[i_ep], other_edges[i_ep] = (
            endpoint.edge,
            endpoint.opposing_face_idx,
            endpoint.opposing_edge,
        )
        if endpoint.opposing_face_idx == -1:
            coordinates[i_ep] = verts[endpoint.edge[0]]
        else:
            divisor = endpoint.denominator * denominator
            coordinates[i_ep] = [value / divisor for value in endpoint.numerator]
    return _append_contacts(
        graph,
        coordinates,
        edges,
        targets,
        other_edges,
        np.array(segments, dtype=np.int64).reshape((-1, 2)),
        np.array(segment_pairs, dtype=np.int64).reshape((-1, 2)),
        np.array(points, dtype=np.int64),
        np.array(point_pairs, dtype=np.int64).reshape((-1, 2)),
        np.array(unresolved, dtype=np.int64).reshape((-1, 2)),
        np.array(coplanar_overlap_idx, dtype=np.int64).reshape((-1, 2)),
    )


def _coplanar_boundary(vertex_ids, triangles, normal):
    """Compute the exact convex intersection polygon of two coplanar triangles projected along the dominant axis."""
    ax1, ax2, ax3 = abs(normal[0]), abs(normal[1]), abs(normal[2])
    axis = 0 if (ax1 >= ax2 and ax1 >= ax3) else (1 if ax2 >= ax3 else 2)
    x, y = (axis + 1) % 3, (axis + 2) % 3
    candidates = []
    for side in range(2):
        target = triangles[1 - side]
        t0, t1, t2 = target[0], target[1], target[2]
        ux, uy = t1[x] - t0[x], t1[y] - t0[y]
        vx, vy = t2[x] - t0[x], t2[y] - t0[y]
        positive = ux * vy - uy * vx > 0
        e_dx = (t1[x] - t0[x], t2[x] - t1[x], t0[x] - t2[x])
        e_dy = (t1[y] - t0[y], t2[y] - t1[y], t0[y] - t2[y])
        src_tri = triangles[side]
        src_v_idx = vertex_ids[side]
        for corner in range(3):
            point = src_tri[corner]
            px, py = point[x], point[y]
            is_inside = True
            for edge in range(3):
                te = target[edge]
                value = e_dx[edge] * (py - te[y]) - e_dy[edge] * (px - te[x])
                if (positive and value < 0) or (not positive and value > 0):
                    is_inside = False
                    break
            if is_inside:
                vertex = src_v_idx[corner]
                candidates.append(ExactEndpoint((point[0], point[1], point[2]), 1, (vertex, vertex), -1, (-1, -1)))
    t_a, t_b = triangles[0], triangles[1]
    va_idx, vb_idx = vertex_ids[0], vertex_ids[1]
    for a in range(3):
        a_next = 0 if a == 2 else a + 1
        p, end = t_a[a], t_a[a_next]
        dir_x, dir_y = end[x] - p[x], end[y] - p[y]
        px, py = p[x], p[y]
        for b in range(3):
            b_next = 0 if b == 2 else b + 1
            q, q_end = t_b[b], t_b[b_next]
            oth_x, oth_y = q_end[x] - q[x], q_end[y] - q[y]
            disp_x, disp_y = q[x] - px, q[y] - py
            divisor = dir_x * oth_y - dir_y * oth_x
            first = disp_x * oth_y - disp_y * oth_x
            second = disp_x * dir_y - disp_y * dir_x
            if divisor < 0:
                divisor, first, second = -divisor, -first, -second
            # Endpoint and collinear intersections are already represented by contained original vertices.
            if 0 < first < divisor and 0 < second < divisor:
                u0, u1 = va_idx[a], va_idx[a_next]
                edge_a = (u0, u1) if u0 < u1 else (u1, u0)
                w0, w1 = vb_idx[b], vb_idx[b_next]
                edge_b = (w0, w1) if w0 < w1 else (w1, w0)
                edge, opposing = (edge_a, edge_b) if edge_a < edge_b else (edge_b, edge_a)
                df = divisor - first
                numerator = (df * p[0] + first * end[0], df * p[1] + first * end[1], df * p[2] + first * end[2])
                candidates.append(ExactEndpoint(numerator, divisor, edge, -2, opposing))
    unique = {}
    for point in candidates:
        divisor = gcd(*point.numerator, point.denominator)
        key = tuple(value // divisor for value in point.numerator) + (point.denominator // divisor,)
        if key not in unique or (
            point.opposing_face_idx == -1 and (unique[key].opposing_face_idx != -1 or point.edge < unique[key].edge)
        ):
            unique[key] = point
    ordered = list(unique.values())
    for i_pt in range(1, len(ordered)):
        point = ordered[i_pt]
        j_pt = i_pt
        while j_pt > 0:
            previous = ordered[j_pt - 1]
            dx = point.numerator[x] * previous.denominator - previous.numerator[x] * point.denominator
            dy = point.numerator[y] * previous.denominator - previous.numerator[y] * point.denominator
            if dx > 0 or (dx == 0 and dy >= 0):
                break
            ordered[j_pt] = previous
            j_pt -= 1
        ordered[j_pt] = point
    if len(ordered) < 3:
        return ordered, False
    chains = []
    for sequence in (ordered, ordered[::-1]):
        chain = []
        for point in sequence:
            while len(chain) > 1:
                a, b = chain[-2:]
                ux = b.numerator[x] * a.denominator - a.numerator[x] * b.denominator
                uy = b.numerator[y] * a.denominator - a.numerator[y] * b.denominator
                vx = point.numerator[x] * a.denominator - a.numerator[x] * point.denominator
                vy = point.numerator[y] * a.denominator - a.numerator[y] * point.denominator
                if ux * vy - uy * vx >= 0:
                    break
                chain.pop()
            chain.append(point)
        chains.append(chain)
    if len(chains[0]) == len(ordered) and len(chains[1]) == len(ordered):
        return ordered, False
    return chains[0][:-1] + chains[1][:-1], True
