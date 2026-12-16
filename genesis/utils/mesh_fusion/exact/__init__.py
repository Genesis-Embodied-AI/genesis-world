"""Exact outer boundary of the union of closed triangle meshes."""

from collections.abc import Sequence
from math import gcd

import numpy as np

from ..bvh import build_bvh
from ..types import ExactBoundary
from .arrangement import (
    arrange_intersections,
    boundary_cycles,
    boundary_regions,
)
from .intersections import (
    PlaneGroups,
    buried_regions,
    intersect_triangle_pairs,
    triangle_intersection_candidates,
)
from .predicates import exact_triangle_normals_and_axes, integer_coordinates, triangle_planes
from .selection import SelectionPrecomp, select_boundary_regions
from .triangulation import coalesce_regions


def union_boundary(meshes: Sequence[tuple[np.ndarray, np.ndarray]]) -> ExactBoundary:
    """Return the exact outer boundary of the union of closed triangle meshes."""
    # Deduplicate mesh vertices directly (~7x fewer rows than deduplicating all 3*F triangle corners)
    verts_list: list[np.ndarray] = []
    faces_list_arr: list[np.ndarray] = []
    owners_list_arr: list[np.ndarray] = []
    vert_offset = 0
    for i_mesh, (mesh_verts, mesh_faces) in enumerate(meshes):
        if not len(mesh_faces):
            continue
        verts_list.append(mesh_verts)
        faces_list_arr.append(mesh_faces + vert_offset)
        owners_list_arr.append(np.full(len(mesh_faces), i_mesh, dtype=np.int64))
        vert_offset += len(mesh_verts)
    cat_verts = np.concatenate(verts_list, axis=0)
    cat_faces = np.concatenate(faces_list_arr, axis=0)
    used_verts = np.unique(cat_faces)
    if len(used_verts) < len(cat_verts):
        vert_remap = np.full(len(cat_verts), -1, dtype=np.int64)
        vert_remap[used_verts] = np.arange(len(used_verts), dtype=np.int64)
        cat_verts = cat_verts[used_verts]
        cat_faces = vert_remap[cat_faces]
    verts, inverse = np.unique(cat_verts, axis=0, return_inverse=True)
    faces = inverse[cat_faces]
    triangles = verts[faces]
    owner_idx = np.concatenate(owners_list_arr)
    exact, scale = integer_coordinates(verts)
    exact_list = exact.tolist()
    faces_list = faces.tolist()
    normals_list, axes = exact_triangle_normals_and_axes(exact_list, faces_list)
    if any(n == (0, 0, 0) for n in normals_list):
        raise ValueError("Solid union requires nondegenerate triangles.")
    normals = np.array(normals_list, dtype=object).reshape((-1, 3))
    scale_int = int(scale)
    owners_list = owner_idx.tolist()
    tri_normals, tri_products = triangle_planes(triangles)
    # Float64 normal+offset quantization skips exact gcd on faces already unique within their owner
    plane_quant_scale = 1e4
    # Skip offsets that could overflow the integer plane key.
    plane_quant_max = 1e11
    with np.errstate(over="ignore", invalid="ignore"):
        tn_len = np.linalg.norm(tri_normals, axis=1)
        is_ok_n = np.isfinite(tn_len) & (tn_len > 0.0)
        tn_inv = np.where(is_ok_n, 1.0 / np.where(is_ok_n, tn_len, 1.0), 0.0)
        tn_u = tri_normals * tn_inv[:, None]
        td_u = np.einsum("ij,ij->i", triangles[:, 0], tn_u)
        is_ok_d = is_ok_n & np.isfinite(td_u) & (np.abs(td_u) < plane_quant_max)
        qx = (
            np.where(is_ok_d, np.rint(np.where(is_ok_d, tn_u[:, 0] * plane_quant_scale, 0.0)), 0.0)
            .astype(np.int64)
            .tolist()
        )
        qy = (
            np.where(is_ok_d, np.rint(np.where(is_ok_d, tn_u[:, 1] * plane_quant_scale, 0.0)), 0.0)
            .astype(np.int64)
            .tolist()
        )
        qz = (
            np.where(is_ok_d, np.rint(np.where(is_ok_d, tn_u[:, 2] * plane_quant_scale, 0.0)), 0.0)
            .astype(np.int64)
            .tolist()
        )
        qd = np.where(is_ok_d, np.rint(np.where(is_ok_d, td_u * plane_quant_scale, 0.0)), 0.0).astype(np.int64).tolist()
    # Count coarse buckets per owner to identify potential coplanar duplicates within each owner
    bucket_first = {}
    representatives = []
    exact_owner_seen = {}
    axes_list = axes.tolist()
    planes = [None] * len(faces)
    for i_f in range(len(faces)):
        i_owner = owners_list[i_f]
        bkey = (i_owner, qx[i_f], qy[i_f], qz[i_f], qd[i_f])
        first_idx = bucket_first.get(bkey)
        if first_idx is None:
            bucket_first[bkey] = i_f
            representatives.append(i_f)
        else:
            # Same coarse bucket within one owner: verify coplanarity by exact cross-multiplication without gcd
            seen_list = exact_owner_seen.get(bkey)
            if seen_list is None:
                nx_first, ny_first, nz_first = normals_list[first_idx]
                px, py, pz = exact_list[faces_list[first_idx][0]]
                d_first = -(nx_first * px + ny_first * py + nz_first * pz)
                seen_list = [(nx_first, ny_first, nz_first, d_first, axes_list[first_idx])]
                exact_owner_seen[bkey] = seen_list
            nx, ny, nz = normals_list[i_f]
            px, py, pz = exact_list[faces_list[i_f][0]]
            d = -(nx * px + ny * py + nz * pz)
            is_dup = False
            for ax_s, ay_s, az_s, d_s, axis_s in seen_list:
                pk = ax_s if axis_s == 0 else (ay_s if axis_s == 1 else az_s)
                qk = nx if axis_s == 0 else (ny if axis_s == 1 else nz)
                if (
                    (pk > 0) == (qk > 0)
                    and pk * nx == qk * ax_s
                    and pk * ny == qk * ay_s
                    and pk * nz == qk * az_s
                    and pk * d == qk * d_s
                ):
                    is_dup = True
                    break
            if not is_dup:
                seen_list.append((nx, ny, nz, d, axes_list[i_f]))
                representatives.append(i_f)
    order = np.array(representatives, dtype=np.int64)
    labels, owner_inv_idx = np.unique(owner_idx, return_inverse=True)
    plane_groups = PlaneGroups(
        order,
        np.searchsorted(owner_idx[order], labels, side="left"),
        np.searchsorted(owner_idx[order], labels, side="right"),
    )
    face_order = np.argsort(owner_inv_idx, kind="stable")
    ends = np.cumsum(np.bincount(owner_inv_idx))
    starts = np.concatenate((np.zeros(1, dtype=np.int64), ends[:-1]))
    face_lower, face_upper = triangles.min(axis=1), triangles.max(axis=1)
    lower = np.minimum.reduceat(face_lower[face_order], starts)
    upper = np.maximum.reduceat(face_upper[face_order], starts)
    owner_bvh = build_bvh(lower, upper)
    precomp = SelectionPrecomp(
        tri_normals=tri_normals,
        tri_products=tri_products,
        labels=labels,
        face_order=face_order,
        starts=starts,
        ends=ends,
        face_lower=face_lower,
        face_upper=face_upper,
        lower=lower,
        upper=upper,
        owner_bvh=owner_bvh,
    )
    buried = buried_regions(
        triangles,
        tri_normals,
        tri_products,
        triangles.reshape((-1, 3)),
        np.arange(3 * len(triangles), dtype=np.int64).reshape((-1, 3)),
        np.empty((0, 3), dtype=np.float64),
        owner_idx[:, None],
        labels,
        plane_groups.order,
        plane_groups.starts,
        plane_groups.ends,
        lower,
        upper,
        owner_bvh,
    )
    active = np.flatnonzero(~buried)
    pairs = active[triangle_intersection_candidates(triangles[active], owner_idx[active])]
    graph = intersect_triangle_pairs(verts, faces, pairs, integer_verts=exact, denominator=scale, exact_normals=normals)
    if len(graph.segments):
        seg_radii = 64 * np.finfo(float).eps * np.max(abs(verts[graph.edge_vertex_idx]), axis=1) + np.finfo(float).tiny
        seg_radii[graph.opposing_face_idx == -1] = 0
        hidden = buried_regions(
            triangles,
            tri_normals,
            tri_products,
            graph.vertices,
            graph.segments,
            seg_radii,
            owner_idx[graph.face_pair_idx],
            labels,
            plane_groups.order,
            plane_groups.starts,
            plane_groups.ends,
            lower,
            upper,
            owner_bvh,
        )
        graph = graph._replace(segments=graph.segments[~hidden], face_pair_idx=graph.face_pair_idx[~hidden])
    arrangement, arr_rounded = arrange_intersections(
        verts, faces, graph, active, exact, scale, normals, axes, exact_list=exact_list, normals_list=normals_list
    )
    cycles = boundary_cycles(arrangement, arr_rounded, axes)
    regions = boundary_regions(arrangement, arr_rounded, cycles, axes)
    selected = select_boundary_regions(
        verts,
        faces,
        owner_idx,
        arrangement,
        arr_rounded,
        cycles,
        axes,
        exact,
        scale,
        normals,
        exact_list=exact_list,
        normals_list=normals_list,
        precomp=precomp,
    )
    for region in selected.tolist():
        src = int(cycles.face_idx[region])
        if planes[src] is None:
            nx, ny, nz = normals_list[src]
            p0, p1, p2 = exact_list[faces_list[src][0]]
            a, b, c = nx, ny, nz
            d = -(nx * p0 + ny * p1 + nz * p2)
            bits = a | b | c | d
            lsb = bits & -bits
            if lsb > 1:
                sh = lsb.bit_length() - 1
                a >>= sh
                b >>= sh
                c >>= sh
                d >>= sh
            div = gcd(a, b, c, d)
            planes[src] = (a // div, b // div, c // div, d // div) if div > 1 else (a, b, c, d)
    output_faces, source_face_idx = coalesce_regions(arrangement, arr_rounded, cycles, regions, selected, planes)
    used, inverse = np.unique(output_faces, return_inverse=True)
    out_verts = arrangement.vertices[used].copy()
    if scale_int != 1 and len(out_verts):
        out_verts[:, 3] = out_verts[:, 3] * scale_int
        # Reduce common powers of 2 so output homogeneous coordinates stay compact
        ov_list = out_verts.tolist()
        reduced = []
        for x0, x1, x2, w in ov_list:
            bits = x0 | x1 | x2 | w
            lsb = bits & -bits
            if lsb > 1:
                sh = lsb.bit_length() - 1
                reduced.append((x0 >> sh, x1 >> sh, x2 >> sh, w >> sh))
            else:
                reduced.append((x0, x1, x2, w))
        out_verts = np.array(reduced, dtype=object).reshape((-1, 4))
    return ExactBoundary(out_verts, inverse.reshape((-1, 3)), source_face_idx)
