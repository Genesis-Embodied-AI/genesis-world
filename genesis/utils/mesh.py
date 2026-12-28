import importlib.metadata
import inspect
import math
import os
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, fields
from functools import lru_cache, partial, wraps
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import coacd
import igl
import Imath
import numba as nb
import numpy as np
import OpenEXR
import skimage
import tetgen
import trimesh
from PIL import Image

import genesis as gs
from genesis.constants import TEXTURE_MAP_TYPE
from genesis.typing import PositiveVec3FType, UnitIntervalVec4Type

from . import geom as gu, serialization
from .assets import get_asset_path
from .cache import (
    CACHE_FORMAT_VERSION,
    OwnedCache,
    SizeCappedCache,
    get_cvx_cache_dir,
    get_exr_path,
    get_hashkey,
    get_ptc_cache_dir,
    get_remesh_cache_dir,
    get_tet_cache_dir,
    get_wt_cache_dir,
    get_wth_cache_dir,
    register_cache_clear,
)
from .misc import get_assets_dir, get_src_dir, unique_rows

if TYPE_CHECKING:
    from genesis.vis.camera import Camera

# Largest coordinate discrepancy, as a fraction of the bounding-box diagonal, under which two meshes are considered
# identical by the on-disk caches. Orders of magnitude below the spacing of genuinely distinct geometry, and orders of
# magnitude above the last-significant-digit noise separating two exports of the same model.
MESH_CACHE_MATCH_RTOL = 1e-6
# Bumped when watertighten output changes for a fixed (mesh, aggressiveness): forces a cache miss on stale entries.
WT_CACHE_VERSION = 11
# Bumped when the closed surface of a non-convex collision mesh changes for a fixed mesh: forces a cache miss.
FUSE_CACHE_VERSION = 4
# Widest gap bridged between the parts of a non-convex collision mesh, relative to its bounding box diagonal and at
# most an absolute width. Parts of one object meant to touch leave far narrower cracks, while its slots are far wider.
FUSE_MAX_GAP_RTOL = 0.01
FUSE_MAX_GAP_ATOL = 1e-3
# Distance under which a point counts as lying on a convex hull, relative to the largest coordinate of the points about
# their mean. Far above the rounding of double precision, and far below that of single precision.
HULL_RTOL = 1e-10
# Bumped when the wall-thickness estimate changes for a fixed mesh and parameters: forces a cache miss on stale entries.
WTH_CACHE_VERSION = 3
# Bumped when the particles sampled for a fixed key change or when the layout of an entry does: forces a cache miss on
# stale entries.
PTC_CACHE_VERSION = 3
MESH_REPAIR_ERROR_THRESHOLD = 0.01
# Vertex welding quantum: co-located vertices are authored with identical coordinates, so a tight absolute quantum
# absorbs sub-nanometer parsing noise while keeping genuinely distinct vertices separate.
VERT_WELD_QUANTIZE_FACTOR = 1e-8
Y_UP_TRANSFORM = np.asarray(  # translation on the bottom row
    [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32
)
DEFAULT_PLANE_TEXTURE_PATH = "textures/checker.png"  # use checkerboard texture by default
# The GPU interpolates the attributes of a triangle in low precision, so a triangle hundreds of meters wide makes the
# edges of its texture flicker and shift under a rounding change of the camera pose. Cells of this size keep them still.
PLANE_MAX_CELL_SIZE = 50.0
# Number of rays cast to estimate the wall thickness of a mesh, whatever its number of faces. The fraction of the
# surface thinner than the estimate departs from the quantile asked by an error decreasing as its inverse square root.
WALL_THICKNESS_N_RAYS = 4096
# Latitude and longitude sections of the collision mesh of a capsule.
COLLISION_CAPSULE_COUNT = (16, 16)
# Number of triangles per leaf of the bounding volume hierarchy used by 'cast_rays' and 'check_bvh_intersection'
BVH_LEAF_SIZE = 4
# Dihedral-angle norm bounds (||n1 + n2|| = 2 cos(theta / 2)) separating coplanar (<= 0.8 deg), smooth curved
# (0.8 deg..46 deg), and sharp polyhedral (>= 46 deg) edges. Shared by curved-mesh SDF sizing and non-convex routing.
CURVED_EDGE_NORM_LO = float(2.0 * np.cos(0.5 * np.radians(46.0)))
CURVED_EDGE_NORM_HI = float(2.0 * np.cos(0.5 * np.radians(0.8)))


def color_f32_to_u8(color) -> np.ndarray:
    return np.round(np.asarray(color, dtype=np.float32) * 255.0).astype(np.uint8)


def color_u8_to_f32(color) -> np.ndarray:
    return np.asarray(color, dtype=np.uint8).astype(np.float32) / 255.0


def color_to_rgba(color: "tuple[float, ...] | np.ndarray") -> np.ndarray:
    """Return one or more colors of one to four channels as RGBA colors.

    A gray or gray-alpha color spans the three color channels, as an image of one or two channels does, and the alpha
    is 1.0 for a color without one.

    Parameters
    ----------
    color : tuple[float, ...] | np.ndarray
        Color or array of colors along the last axis (gray, gray-alpha, RGB or RGBA), with channels within [0.0, 1.0].
    """
    if isinstance(color, np.ndarray):
        n_channels = color.shape[-1]
        rgba = np.ones((*color.shape[:-1], 4), dtype=gs.np_float)
        rgba[..., :3] = color[..., :3] if n_channels >= 3 else color[..., :1]
        if n_channels in (2, 4):
            rgba[..., 3] = color[..., -1]
        return rgba
    rgba = np.ones(4, dtype=gs.np_float)
    rgba[:3] = color[:3] if len(color) >= 3 else color[:1]
    if len(color) in (2, 4):
        rgba[3] = color[-1]
    return rgba


def hsv_to_rgb(hue: np.ndarray, saturation: float, value: float) -> np.ndarray:
    """Convert colors given by hue, saturation and value, each in [0, 1], to RGB in [0, 1].

    Parameters
    ----------
    hue : np.ndarray
        The hue of each color.
    saturation : float
        The saturation of every color.
    value : float
        The value of every color.

    Returns
    -------
    rgb : np.ndarray
        The RGB channels of each color, along a trailing axis.
    """
    sector = np.floor(hue * 6.0)
    fraction = hue * 6.0 - sector
    sector = sector.astype(np.int32) % 6
    p = value * (1.0 - saturation)
    q = value * (1.0 - fraction * saturation)
    t = value * (1.0 - (1.0 - fraction) * saturation)
    red = np.choose(sector, (value, q, p, p, t, value))
    green = np.choose(sector, (t, value, value, q, p, p))
    blue = np.choose(sector, (p, p, t, value, value, q))
    return np.stack((red, green, blue), axis=-1)


def glossiness_to_roughness(glossiness: float) -> float:
    return (2 / (glossiness + 2)) ** (1.0 / 4.0)


def get_signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    """Compute the volume a closed triangle mesh encloses, positive when its faces wind outward.

    'verts' holds the positions of the vertices and 'faces' the indices of the vertices of each triangle. The volume is
    the sum of the signed volumes of the tetrahedra each face spans with the centroid of the vertices (divergence
    theorem).
    """
    # The volume is computed alone, which spares the division by the volume that the center of mass of a mesh
    # enclosing no volume would require. The vertices are centered first: the volume of a closed mesh does not depend on
    # its position, while the products of coordinates far from the origin cancel at the scale of those coordinates.
    tris = (verts - verts.mean(axis=0))[faces]
    return np.einsum("ij,ij->", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])) / 6.0


def get_shell_volumes(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-face connected-component labels and per-component signed volumes."""
    n_comp, comp_idx = igl.facet_components(faces)
    if n_comp == 0:
        return comp_idx, np.empty(0, dtype=np.float64)
    tris = verts[faces]
    centers = np.zeros((n_comp, 3), dtype=np.float64)
    np.add.at(centers, comp_idx, tris.mean(axis=1))
    centers /= np.bincount(comp_idx, minlength=n_comp)[:, None]
    rel = tris - centers[comp_idx, None]
    vols = np.einsum("ij,ij->i", rel[:, 0], np.cross(rel[:, 1], rel[:, 2])) / 6.0
    return comp_idx, np.bincount(comp_idx, weights=vols, minlength=n_comp)


def get_tris_height(tris: np.ndarray) -> np.ndarray:
    """Return the height of each triangle over its longest edge."""
    normals_len = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    return normals_len / np.maximum(np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2).max(axis=1), 1e-300)


def get_faces_inner(
    verts: np.ndarray, faces: np.ndarray, res: float, faces_idx: np.ndarray | None = None
) -> np.ndarray:
    """Flag the faces of a closed triangle mesh with solid or empty space on both sides.

    Each side is probed at the smallest of 1e-3 times the size of the face and the resolution, so a slit or a fin
    narrower than the resolution counts as a face with solid or empty space on both sides. A face thinner than the
    resolution is not judged. Only the faces of 'faces_idx' are judged if given.
    """
    if faces_idx is None:
        faces_idx = np.arange(len(faces))
    faces_is_inner = np.zeros(len(faces), dtype=bool)
    if not len(faces_idx):
        return faces_is_inner
    tris = verts[faces[faces_idx]]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas2 = np.linalg.norm(normals, axis=1)
    # A face thinner than the resolution has no side measurable at that scale
    is_judged = areas2 > res * np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2).max(axis=1)
    faces_idx, tris, normals, areas2 = faces_idx[is_judged], tris[is_judged], normals[is_judged], areas2[is_judged]
    if not len(faces_idx):
        return faces_is_inner
    probes_dist = np.minimum(1e-3 * np.sqrt(0.5 * areas2), res)
    probes_offset = (probes_dist / areas2)[:, None] * normals
    centers = tris.mean(axis=1)
    probes = np.concatenate([centers + probes_offset, centers - probes_offset])
    probes_is_out = np.arange(len(probes)) < len(centers)
    # A few probes cost less to settle exactly than to approximate first
    if len(probes) <= 2048:
        is_in = igl.winding_number(verts, faces, probes) > 0.5
        wrong = np.flatnonzero(np.where(probes_is_out, is_in, ~is_in))
        faces_is_inner[faces_idx[wrong % len(centers)]] = True
        return faces_is_inner
    w = igl.fast_winding_number(verts, faces, probes)
    n_c = len(centers)
    w_out, w_in = w[:n_c], w[n_c:]
    # The fast winding number is unreliable next to small or needle faces, and wherever it jumps by far less than one
    # across a face, so both probes of those faces are settled exactly. Elsewhere only a probe whose fast winding number
    # lies near the threshold is.
    e0 = tris[:, 1] - tris[:, 0]
    e1 = tris[:, 2] - tris[:, 1]
    e2 = tris[:, 0] - tris[:, 2]
    max_e2 = np.maximum(np.maximum((e0**2).sum(axis=1), (e1**2).sum(axis=1)), (e2**2).sum(axis=1))
    both_mask = (
        (areas2 < 2.0 * (10.0 * res) ** 2)
        | (areas2**2 < (0.1 * res) ** 2 * max_e2)
        | (w_out < -0.5)
        | (w_in > 1.5)
        | (w_in - w_out < 0.15)
    )
    need_out = both_mask | (w_out > 0.45)
    need_in = both_mask | (w_in < 0.55)
    idx_out = np.flatnonzero(need_out)
    idx_in = np.flatnonzero(need_in)
    if len(idx_out) or len(idx_in):
        idx = np.concatenate([idx_out, n_c + idx_in])
        is_in = igl.winding_number(verts, faces, probes[idx]) > 0.5
        wrong = np.where(idx < n_c, is_in, ~is_in)
        faces_is_inner[faces_idx[idx[wrong] % n_c]] = True
    return faces_is_inner


def compute_signed_distance(points: np.ndarray, verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return the distance of points to the surface of a mesh, negative inside the volume it encloses.

    The sign is the one of the winding number of the mesh around each point, so it is meaningful for a watertight mesh
    alone.

    Parameters
    ----------
    points : np.ndarray
        The points, one per row.
    verts : np.ndarray
        The vertices of the mesh, one per row.
    faces : np.ndarray
        The vertex indices of each triangle of the mesh, one triangle per row.
    """
    signed_dist, _, closest, _ = igl.signed_distance(
        points, verts, faces, sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER
    )
    # The magnitude that igl returns is scaled by the winding number, which the fast algorithm approximates, so the
    # distance comes from the closest point
    dist = np.linalg.norm(points - closest, axis=1)
    return np.where(signed_dist < 0.0, -dist, dist)


@nb.jit(nopython=True, cache=True)
def _get_tris_pairs_intersect(tris: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    pairs_is_intersecting = np.zeros(len(pairs), dtype=np.bool_)
    for i_p in range(len(pairs)):
        pairs_is_intersecting[i_p] = _tris_intersect(tris[pairs[i_p, 0]], tris[pairs[i_p, 1]])
    return pairs_is_intersecting


def get_faces_crossing(verts: np.ndarray, faces: np.ndarray, res: float) -> np.ndarray:
    """Flag the faces of a pair crossing each other by more than the resolution.

    Each point where an edge of one face pierces the other face lies at some distance from the edges of the face it
    pierces, and a pair is flagged when that distance exceeds the resolution at one of its points. Two faces touching
    along an edge or at a point, or crossing within the resolution of their boundary, are left alone.
    """
    faces_is_crossing = np.zeros(len(faces), dtype=bool)
    tris = verts[faces]
    tris_lower, tris_upper = tris.min(axis=1), tris.max(axis=1)
    pairs_a, pairs_b, _ = query_bvh_box_pairs(
        tris_lower, tris_upper, tris_lower, tris_upper, build_bvh(tris_lower, tris_upper), 0.0
    )
    # Two faces sharing a vertex meet there by construction, which a crossing test cannot tell from a crossing
    is_candidate = (pairs_a < pairs_b) & ~(faces[pairs_a][:, :, None] == faces[pairs_b][:, None, :]).any(axis=(1, 2))
    pairs = np.stack([pairs_a[is_candidate], pairs_b[is_candidate]], axis=1)
    pairs = pairs[_get_tris_pairs_intersect(tris, pairs)]
    if not len(pairs):
        return faces_is_crossing
    depth = np.zeros(len(pairs))
    for i_s, j_s in ((0, 1), (1, 0)):
        tris_edges, tris_face = tris[pairs[:, i_s]], tris[pairs[:, j_s]]
        normals = np.cross(tris_face[:, 1] - tris_face[:, 0], tris_face[:, 2] - tris_face[:, 0])
        normals_len = np.maximum(np.linalg.norm(normals, axis=1), 1e-300)
        for k in range(3):
            p0, p1 = tris_edges[:, k], tris_edges[:, (k + 1) % 3]
            d0 = np.einsum("ij,ij->i", p0 - tris_face[:, 0], normals)
            d1 = np.einsum("ij,ij->i", p1 - tris_face[:, 0], normals)
            is_crossing = (d0 * d1 <= 0.0) & (d0 != d1)
            x = p0 + (d0 / np.where(is_crossing, d0 - d1, 1.0))[:, None] * (p1 - p0)
            edges_dist = np.full(len(pairs), np.inf)
            for j in range(3):
                edge = tris_face[:, (j + 1) % 3] - tris_face[:, j]
                dist = np.einsum("ij,ij->i", np.cross(edge, x - tris_face[:, j]), normals) / normals_len
                edges_dist = np.minimum(edges_dist, dist / np.linalg.norm(edge, axis=1))
            depth = np.maximum(depth, np.where(is_crossing, edges_dist, 0.0))
    pairs = pairs[depth > res]
    faces_is_crossing[pairs.ravel()] = True
    return faces_is_crossing


def get_solid_surface_defect(verts: np.ndarray, faces: np.ndarray) -> str | None:
    """Describe what keeps a triangle mesh from being the surface of solids, judged at its resolution.

    The surface of solids is closed, every edge shared by two faces running it in opposite directions, every face has
    the solid on its inner side alone, and no two faces cross each other. The resolution is 1e-5 times the size of the
    mesh: a face thinner than it, or a crossing within it of the boundary of the faces, goes unjudged.

    Parameters
    ----------
    verts : np.ndarray
        Positions of the vertices.
    faces : np.ndarray
        Indices of the vertices of each triangle.

    Returns
    -------
    defect : str | None
        Description of the first defect found, or None if the mesh is the surface of solids.
    """
    n_verts = len(verts)
    edges_key = (faces * n_verts + np.roll(faces, -1, axis=1)).ravel()
    twins_key = (np.roll(faces, -1, axis=1) * n_verts + faces).ravel()
    edges_key_sorted = np.sort(edges_key)
    if (np.diff(edges_key_sorted) == 0).any() or not np.isin(twins_key, edges_key_sorted).all():
        return "it is not closed, or its faces are not wound consistently"
    res = 1e-5 * np.linalg.norm(np.ptp(verts, axis=0))
    if get_faces_inner(verts, faces, res).any():
        return "some faces have solid or empty space on both sides, as overlapping parts or slits leave"
    if get_faces_crossing(verts, faces, res).any():
        return "some faces cross each other"
    return None


@nb.jit(nopython=True, cache=True)
def _exact_product(a: float, b: float) -> tuple[float, float]:
    """Return the exact product of two numbers, as the sum of its rounded value and its rounding error."""
    # Each factor is split in two halves of 26 bits, whose products are exact
    a_scaled, b_scaled = (2.0**27 + 1.0) * a, (2.0**27 + 1.0) * b
    a_high, b_high = a_scaled - (a_scaled - a), b_scaled - (b_scaled - b)
    a_low, b_low = a - a_high, b - b_high
    prod = a * b
    return prod, a_low * b_low - (((prod - a_high * b_high) - a_low * b_high) - a_high * b_low)


@nb.jit(nopython=True, cache=True)
def _get_plane_side(points: np.ndarray, i_v1: int, i_v2: int, i_v3: int, i_p: int) -> float:
    """Return the determinant of a triangle and a point, positive if the point is outside its plane, with an exact sign.

    It is the distance of the point to the plane times twice the area of the triangle, up to rounding. The coordinates
    must be multiples of 2^-50 within [-1, 1], so that their differences are exact.
    """
    # Tuples, to allocate no array unless the exact sum is needed
    x, y, z = points[i_v1, 0], points[i_v1, 1], points[i_v1, 2]
    u = (points[i_v2, 0] - x, points[i_v2, 1] - y, points[i_v2, 2] - z)
    v = (points[i_v3, 0] - x, points[i_v3, 1] - y, points[i_v3, 2] - z)
    w = (points[i_p, 0] - x, points[i_p, 1] - y, points[i_p, 2] - z)
    det, magnitude = 0.0, 0.0
    for k in range(3):
        k_1, k_2 = (k + 1) % 3, (k + 2) % 3
        prod_1, prod_2 = u[k_1] * v[k_2], u[k_2] * v[k_1]
        det += (prod_1 - prod_2) * w[k]
        magnitude += (abs(prod_1) + abs(prod_2)) * abs(w[k])
    # The rounding errors of 'det' add up to less than 8 * 2^-53 * magnitude
    if abs(det) > 8.0 * 2.0**-53 * magnitude:
        return det

    # Exact sum of the six triple products, as terms of increasing magnitude that do not overlap, so that the last
    # nonzero one carries the sign. Every product and sum is split in its rounded value and its rounding error.
    terms = np.zeros(24)
    n_terms = 0
    for k in range(3):
        k_1, k_2 = (k + 1) % 3, (k + 2) % 3
        for a, b in ((u[k_1], v[k_2]), (-u[k_2], v[k_1])):
            prod, prod_err = _exact_product(a, b)
            for c in (prod_err, prod):
                value, value_err = _exact_product(c, w[k])
                for term in (value_err, value):
                    for i in range(n_terms):
                        total = term + terms[i]
                        term_rounded = total - terms[i]
                        terms[i] = (term - term_rounded) + (terms[i] - (total - term_rounded))
                        term = total
                    terms[n_terms] = term
                    n_terms += 1
    for i in range(n_terms - 1, -1, -1):
        if abs(terms[i]) > 0.0:
            return terms[i]
    return 0.0


@nb.jit(nopython=True, cache=True)
def point_triangle_dist2(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return the squared distance between a point and a triangle, which may be degenerate.

    Parameters
    ----------
    p : np.ndarray
        Position of the point.
    a : np.ndarray
        Position of the first vertex of the triangle.
    b : np.ndarray
        Position of the second vertex of the triangle.
    c : np.ndarray
        Position of the third vertex of the triangle.

    Returns
    -------
    dist2 : float
        Squared distance from the point to the closest point of the triangle.
    """
    # The distance to every edge is evaluated, rather than selecting the closest feature from barycentric coordinates.
    # These coordinates are lost to rounding on a thin triangle, which may then select a feature far from the point.
    # Vectors are spelled out by component, since small arrays are allocated on the heap.
    ab_x, ab_y, ab_z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    ac_x, ac_y, ac_z = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    normal_x, normal_y, normal_z = ab_y * ac_z - ab_z * ac_y, ab_z * ac_x - ab_x * ac_z, ab_x * ac_y - ab_y * ac_x
    dist2_min, offset_x, offset_y, offset_z = np.inf, 0.0, 0.0, 0.0
    is_above = True
    for start, end in ((a, b), (b, c), (c, a)):
        edge_x, edge_y, edge_z = end[0] - start[0], end[1] - start[1], end[2] - start[2]
        x, y, z = p[0] - start[0], p[1] - start[1], p[2] - start[2]
        is_above &= (
            (edge_y * z - edge_z * y) * normal_x
            + (edge_z * x - edge_x * z) * normal_y
            + (edge_x * y - edge_y * x) * normal_z
        ) >= 0.0
        edge_len2 = edge_x**2 + edge_y**2 + edge_z**2
        if edge_len2 > 0.0:
            t = min(max((x * edge_x + y * edge_y + z * edge_z) / edge_len2, 0.0), 1.0)
            x, y, z = x - t * edge_x, y - t * edge_y, z - t * edge_z
        dist2 = x**2 + y**2 + z**2
        if dist2 < dist2_min:
            dist2_min, offset_x, offset_y, offset_z = dist2, x, y, z
    normal_len2 = normal_x**2 + normal_y**2 + normal_z**2
    if is_above and normal_len2 > 0.0:
        # The distance to the plane is measured from the closest point of the edges rather than from a vertex, since the
        # rounding error of the normal, large on a thin triangle, scales with the distance to the reference point.
        side = offset_x * normal_x + offset_y * normal_y + offset_z * normal_z
        dist2_min = min(dist2_min, side**2 / normal_len2)
    return dist2_min


@nb.jit(nopython=True, cache=True)
def _get_farthest_face(
    points: np.ndarray, faces: np.ndarray, faces_area2: np.ndarray, faces_idx: np.ndarray, i_p: int, eps: float
) -> tuple[int, float]:
    """Return the face whose plane a point lies farthest outside of among candidates, and its distance to this plane.

    The face is -1 if the point is outside of no plane, or within 'eps' of a face whose plane it is outside of.
    """
    i_best, dist_best = -1, 0.0
    for i_f in faces_idx:
        side = _get_plane_side(points, faces[i_f, 0], faces[i_f, 1], faces[i_f, 2], i_p)
        if side > dist_best * faces_area2[i_f]:
            i_best, dist_best = i_f, side / max(faces_area2[i_f], 1e-300)
    if i_best < 0 or dist_best > eps:
        return i_best, dist_best

    # The distance to the faces is judged rather than the distance to their planes, since a point beyond a sharp edge
    # can be far from the hull while nearly in the plane of both faces of this edge.
    for i_f in faces_idx:
        i_v0, i_v1, i_v2 = faces[i_f, 0], faces[i_f, 1], faces[i_f, 2]
        if _get_plane_side(points, i_v0, i_v1, i_v2, i_p) <= 0.0:
            continue
        if point_triangle_dist2(points[i_p], points[i_v0], points[i_v1], points[i_v2]) <= eps**2:
            return -1, 0.0
    return i_best, dist_best


@nb.jit(nopython=True, cache=True)
def _quickhull(points: np.ndarray, eps: float) -> np.ndarray:
    """Return the faces of the convex hull of points spanning a volume, wound outward, as indices into the points.

    A point within 'eps' of the hull may be left out of its vertices. Return no face if the points are coplanar up to
    about 'eps'. See '_get_plane_side' for the coordinates expected.
    """
    n_points = len(points)
    faces_empty = np.empty((0, 3), dtype=np.int64)
    if n_points < 4:
        return faces_empty

    # Initial tetrahedron: the two points farthest apart along an axis, the point farthest from their line, and the
    # point farthest from the plane of the three
    i_0, i_1, span = 0, 0, -1.0
    for k in range(3):
        i_lo, i_hi = np.argmin(points[:, k]), np.argmax(points[:, k])
        if points[i_hi, k] - points[i_lo, k] > span:
            i_0, i_1, span = i_lo, i_hi, points[i_hi, k] - points[i_lo, k]
    if span <= eps:
        return faces_empty
    axis = points[i_1] - points[i_0]
    axis /= np.sqrt(axis @ axis)
    i_2, dist_max = -1, eps
    for i in range(n_points):
        # Cross product, since subtracting the squared distance along the axis would round off the width of a needle
        rel = np.cross(points[i] - points[i_0], axis)
        dist = np.sqrt(rel @ rel)
        if dist > dist_max:
            i_2, dist_max = i, dist
    if i_2 < 0:
        return faces_empty
    normal = np.cross(points[i_1] - points[i_0], points[i_2] - points[i_0])
    i_3, side_max = -1, eps * np.sqrt(normal @ normal)
    for i in range(n_points):
        side = abs(_get_plane_side(points, i_0, i_1, i_2, i))
        if side > side_max:
            i_3, side_max = i, side
    if i_3 < 0:
        return faces_empty
    if _get_plane_side(points, i_0, i_1, i_2, i_3) > 0.0:
        i_1, i_2 = i_2, i_1

    # A hull of h vertices has 2h - 4 faces and a fan of new faces is at most as large, and the slots of the faces a fan
    # replaces are reused, so twice the faces of a hull of all the points never run out
    capacity = 4 * n_points + 8
    faces = np.empty((capacity, 3), dtype=np.int64)
    faces_adjacent = np.empty((capacity, 3), dtype=np.int64)
    faces_area2 = np.empty(capacity)
    faces_is_alive = np.zeros(capacity, dtype=np.bool_)
    # Points outside a face, as a linked list per face, with the farthest one
    faces_head = np.full(capacity, -1, dtype=np.int64)
    faces_far = np.full(capacity, -1, dtype=np.int64)
    faces_far_dist = np.zeros(capacity)
    points_next = np.full(n_points, -1, dtype=np.int64)

    tetra = ((i_0, i_1, i_2), (i_0, i_3, i_1), (i_1, i_3, i_2), (i_2, i_3, i_0))
    for i_f in range(4):
        a, b, c = tetra[i_f]
        faces[i_f, 0], faces[i_f, 1], faces[i_f, 2] = a, b, c
        normal = np.cross(points[b] - points[a], points[c] - points[a])
        faces_area2[i_f] = np.sqrt(normal @ normal)
        faces_is_alive[i_f] = True
    # Edge k of a face runs from its vertex k to its vertex k + 1, and borders the face across it
    for i_f in range(4):
        for k in range(3):
            a, b = faces[i_f, k], faces[i_f, (k + 1) % 3]
            for j_f in range(4):
                for l in range(3):
                    if faces[j_f, l] == b and faces[j_f, (l + 1) % 3] == a:
                        faces_adjacent[i_f, k] = j_f
    n_faces = 4

    tetra_faces = np.arange(4)
    for i in range(n_points):
        i_best, dist_best = _get_farthest_face(points, faces, faces_area2, tetra_faces, i, eps)
        if i_best >= 0:
            points_next[i] = faces_head[i_best]
            faces_head[i_best] = i
            if dist_best > faces_far_dist[i_best]:
                faces_far[i_best], faces_far_dist[i_best] = i, dist_best

    # Faces with points outside them, the last pushed processed first. A face is pushed when it gets its first point,
    # unless its slot is still pending from a face it replaced.
    pending = np.empty(capacity, dtype=np.int64)
    faces_is_pending = faces_head >= 0
    pending_init = np.flatnonzero(faces_is_pending)
    n_pending = len(pending_init)
    pending[:n_pending] = pending_init
    faces_is_visible = np.zeros(capacity, dtype=np.bool_)
    stack = np.empty(capacity, dtype=np.int64)
    visible = np.empty(capacity, dtype=np.int64)
    horizon = np.empty((capacity, 3), dtype=np.int64)
    new_by_start = np.full(n_points, -1, dtype=np.int64)
    new_faces = np.empty(capacity, dtype=np.int64)
    faces_free = np.empty(capacity, dtype=np.int64)
    n_free = 0
    while n_pending > 0:
        # Grow the hull to the farthest point outside a pending face
        n_pending -= 1
        i_face = pending[n_pending]
        faces_is_pending[i_face] = False
        # A pending face may have died, and its slot been reused by a face without points
        if not faces_is_alive[i_face] or faces_far[i_face] < 0:
            continue
        eye = faces_far[i_face]

        # Faces seeing the point, walked from the face it lies outside of across their edges, and the horizon: the
        # edges of the visible faces bordering a face that does not see it, in the order of the walk
        n_visible, n_horizon = 0, 0
        stack[0] = i_face
        n_stack = 1
        faces_is_visible[i_face] = True
        while n_stack > 0:
            n_stack -= 1
            i_f = stack[n_stack]
            visible[n_visible] = i_f
            n_visible += 1
            for k in range(3):
                j_f = faces_adjacent[i_f, k]
                if faces_is_visible[j_f]:
                    continue
                # Exact sign and no tolerance, so that the visible faces form one patch bordered by a single loop. A
                # misjudged face among nearly coplanar ones can split the loop, which leaves the hull open.
                if _get_plane_side(points, faces[j_f, 0], faces[j_f, 1], faces[j_f, 2], eye) > 0.0:
                    faces_is_visible[j_f] = True
                    stack[n_stack] = j_f
                    n_stack += 1
                else:
                    horizon[n_horizon, 0] = faces[i_f, k]
                    horizon[n_horizon, 1] = faces[i_f, (k + 1) % 3]
                    horizon[n_horizon, 2] = j_f
                    n_horizon += 1

        # One new face per horizon edge, joining it to the point
        for i_h in range(n_horizon):
            a, b, j_f = horizon[i_h, 0], horizon[i_h, 1], horizon[i_h, 2]
            if n_free > 0:
                n_free -= 1
                i_f = faces_free[n_free]
            else:
                i_f = n_faces
                n_faces += 1
            new_faces[i_h] = i_f
            faces[i_f, 0], faces[i_f, 1], faces[i_f, 2] = a, b, eye
            normal = np.cross(points[b] - points[a], points[eye] - points[a])
            faces_area2[i_f] = np.sqrt(normal @ normal)
            faces_is_alive[i_f] = True
            faces_head[i_f], faces_far[i_f], faces_far_dist[i_f] = -1, -1, 0.0
            faces_adjacent[i_f, 0] = j_f
            for l in range(3):
                if faces_adjacent[j_f, l] >= 0 and faces[j_f, l] == b and faces[j_f, (l + 1) % 3] == a:
                    faces_adjacent[j_f, l] = i_f
            assert new_by_start[a] < 0, "Two edges of the horizon start at the same vertex."
            new_by_start[a] = i_f
        for i_h in range(n_horizon):
            i_f = new_faces[i_h]
            b = faces[i_f, 1]
            # Edge (b, eye) borders the new face starting at b, across its edge (eye, b)
            faces_adjacent[i_f, 1] = new_by_start[b]
            faces_adjacent[new_by_start[b], 2] = i_f
        for i_h in range(n_horizon):
            new_by_start[horizon[i_h, 0]] = -1

        # The points outside the visible faces move to the new face they lie farthest outside of
        fan_faces = new_faces[:n_horizon]
        for i_v in range(n_visible):
            i_f = visible[i_v]
            faces_is_alive[i_f] = False
            faces_is_visible[i_f] = False
            i = faces_head[i_f]
            while i >= 0:
                i_next = points_next[i]
                if i != eye:
                    i_best, dist_best = _get_farthest_face(points, faces, faces_area2, fan_faces, i, eps)
                    if i_best >= 0:
                        if not faces_is_pending[i_best]:
                            faces_is_pending[i_best] = True
                            pending[n_pending] = i_best
                            n_pending += 1
                        points_next[i] = faces_head[i_best]
                        faces_head[i_best] = i
                        if dist_best > faces_far_dist[i_best]:
                            faces_far[i_best], faces_far_dist[i_best] = i, dist_best
                i = i_next
            faces_free[n_free] = i_f
            n_free += 1

    n_alive = 0
    for i_f in range(n_faces):
        n_alive += faces_is_alive[i_f]
    faces_hull = np.empty((n_alive, 3), dtype=np.int64)
    n_alive = 0
    for i_f in range(n_faces):
        if faces_is_alive[i_f]:
            faces_hull[n_alive] = faces[i_f]
            n_alive += 1
    return faces_hull


@nb.jit(nopython=True, cache=True)
def _convex_hull_2d(points: np.ndarray, order: np.ndarray, eps: float) -> np.ndarray:
    """Return the vertices of the convex hull of points in a plane, counterclockwise, as indices into the points.

    The points are walked in the order given, sorted along x then y. Points within 'eps' of an edge of the hull count as
    lying on it and are left out (monotone chain).
    """
    chain = np.empty(2 * len(points) + 1, dtype=np.int64)
    n_chain = 0
    # Lower chain left to right, then upper chain right to left, each turning left at every vertex
    for i_pass in range(2):
        n_start = n_chain
        for i_k in range(len(order)):
            i = order[i_k] if i_pass == 0 else order[len(order) - 1 - i_k]
            while n_chain - n_start >= 2:
                a, b = points[chain[n_chain - 2]], points[chain[n_chain - 1]]
                cross = (b[0] - a[0]) * (points[i, 1] - a[1]) - (b[1] - a[1]) * (points[i, 0] - a[0])
                if cross > eps * np.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2):
                    break
                n_chain -= 1
            chain[n_chain] = i
            n_chain += 1
        # The last vertex of a chain starts the next one
        n_chain -= 1
    return chain[:n_chain].copy()


def get_convex_hull_faces(verts: np.ndarray) -> np.ndarray:
    """Return the faces of the convex hull of points spanning a volume, wound outward, as indices into the points.

    No face is thinner than 1e-10 times the largest coordinate of the points about their mean. To this end, points
    outside of the hull by about this distance may be left out of its vertices. Return no face if the points are
    coplanar up to about this distance.
    """
    # Double precision whatever the input, since the sign of '_get_plane_side' is exact only in it
    verts = np.asarray(verts, dtype=np.float64)
    verts_centered = verts - verts.mean(axis=0)
    scale = np.abs(verts_centered).max(initial=0.0)
    if scale <= 0.0:
        return np.empty((0, 3), dtype=np.int64)
    # Rounded to multiples of 2^-50 (see '_get_plane_side')
    points = np.ascontiguousarray(np.round(verts_centered / scale * 2.0**50) / 2.0**50)

    # The normal of a face thinner than the tolerance is unreliable. The vertex opposite to its longest edge is redundant
    # within the tolerance, so the hull is built again without it.
    verts_idx = np.arange(len(points))
    while True:
        faces = verts_idx[_quickhull(points[verts_idx], eps=HULL_RTOL)]
        slivers = faces[get_tris_height(points[faces]) < HULL_RTOL]
        if not len(slivers):
            return faces
        lengths = np.linalg.norm(points[np.roll(slivers, -1, axis=1)] - points[slivers], axis=-1)
        redundant = set()
        for face, k in zip(slivers, lengths.argmax(axis=1)):
            # Skipped if an end of the edge is already left out, otherwise two nearly equal vertices would both go
            if redundant.isdisjoint((face[k], face[(k + 1) % 3])):
                redundant.add(face[(k + 2) % 3])
        verts_idx = np.setdiff1d(faces, tuple(redundant))


def get_convex_polygon(points: np.ndarray) -> np.ndarray:
    """Return the vertices of the convex hull of points in a plane, counterclockwise, as indices into the points."""
    scale = np.abs(points - points.mean(axis=0)).max(initial=0.0)
    return _convex_hull_2d(np.ascontiguousarray(points), np.lexsort(points.T[::-1]), HULL_RTOL * scale)


def convex_hull(tmesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Compute the convex hull of a mesh, with its faces wound outward, or both sides of its outline if it is flat.

    The vertices are coplanar when the thickness of their cloud relative to its extent is below the tolerance trimesh
    merges vertices with, since the rounding of the coordinates alone already spreads the vertices of a flat mesh above
    machine precision. The hull of collinear vertices has no face.
    """
    verts = np.asarray(tmesh.vertices)
    verts_centered = verts - verts.mean(axis=0)
    _, singular_values, frame = np.linalg.svd(verts_centered, full_matrices=False)
    if len(verts) >= 4 and singular_values[-1] > trimesh.tol.merge * singular_values[0]:
        faces = get_convex_hull_faces(verts)
    elif len(verts) >= 3 and singular_values[1] > trimesh.tol.merge * singular_values[0]:
        outline = get_convex_polygon(verts_centered @ frame[:2].T)
        fan = np.stack((np.full(len(outline) - 2, outline[0]), outline[1:-1], outline[2:]), axis=1)
        faces = np.concatenate((fan, fan[:, ::-1]))
    else:
        faces = np.empty((0, 3), dtype=np.int64)
    verts_idx, faces = np.unique(faces, return_inverse=True)
    return trimesh.Trimesh(verts[verts_idx], faces.reshape((-1, 3)), process=False)


class BoxBVH(NamedTuple):
    """Preorder binary bounding-volume hierarchy over 3D axis-aligned boxes."""

    order: np.ndarray
    """Permutation of input box indices of shape (n_boxes,)."""
    lower: np.ndarray
    """Lower bounding-box corners of every node (root at index 0) of shape (n_nodes, 3)."""
    upper: np.ndarray
    """Upper bounding-box corners of every node (root at index 0) of shape (n_nodes, 3)."""
    start: np.ndarray
    """Inclusive start offset into ``order`` for each node of shape (n_nodes,)."""
    end: np.ndarray
    """Exclusive end offset into ``order`` for each node of shape (n_nodes,)."""
    left: np.ndarray
    """Left child index for each internal node (right child is ``left + 1``), or ``-1`` for leaves."""


class TrisBVH(NamedTuple):
    """Median-split binary bounding volume hierarchy over a set of triangles."""

    tris: np.ndarray
    """Triangle vertices of shape (n_tris, 3, 3)."""
    bvh: BoxBVH
    """Axis-aligned bounding-box hierarchy over the triangles."""


@nb.jit(nopython=True, inline="always")
def bvh_stack_depth(n_items: int) -> int:
    """Return the exact traversal stack bound for a balanced median-split BoxBVH."""
    depth = 1
    cap = n_items
    while cap > BVH_LEAF_SIZE:
        cap = (cap + 1) // 2
        depth += 1
    return depth


@nb.jit(nopython=True, cache=True)
def build_bvh(lower: np.ndarray, upper: np.ndarray) -> BoxBVH:
    """Build a median-split binary BVH over axis-aligned boxes [lower, upper]."""
    n_boxes = len(lower)
    order = np.arange(n_boxes, dtype=np.int64)
    if n_boxes == 0:
        return BoxBVH(
            order,
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    # Exact node count and depth of a median-split tree: at each level, all split spans have size k or k + 1
    span_size = n_boxes
    n_small, n_large = 1, 0
    n_total_nodes = 0
    max_depth = 0
    while n_small + n_large > 0:
        n_total_nodes += n_small + n_large
        max_depth += 1
        next_size = span_size // 2
        next_small = 0
        next_large = 0
        if span_size > BVH_LEAF_SIZE:
            left_s = span_size // 2
            right_s = span_size - left_s
            next_small += n_small * ((left_s == next_size) + (right_s == next_size))
            next_large += n_small * ((left_s != next_size) + (right_s != next_size))
        if n_large > 0 and span_size + 1 > BVH_LEAF_SIZE:
            left_l = (span_size + 1) // 2
            right_l = (span_size + 1) - left_l
            next_small += n_large * ((left_l == next_size) + (right_l == next_size))
            next_large += n_large * ((left_l != next_size) + (right_l != next_size))
        span_size = next_size
        n_small, n_large = next_small, next_large

    nodes_lower = np.empty((n_total_nodes, 3), dtype=np.float64)
    nodes_upper = np.empty((n_total_nodes, 3), dtype=np.float64)
    nodes_start = np.empty(n_total_nodes, dtype=np.int64)
    nodes_end = np.empty(n_total_nodes, dtype=np.int64)
    nodes_left = np.full(n_total_nodes, -1, dtype=np.int64)
    centers = 0.5 * (lower + upper)
    nodes_start[0] = 0
    nodes_end[0] = n_boxes
    stack = np.empty(max_depth + 1, dtype=np.int64)
    stack[0] = 0
    n_stack = 1
    n_nodes = 1
    while n_stack > 0:
        n_stack -= 1
        i_n = stack[n_stack]
        i_start, i_end = nodes_start[i_n], nodes_end[i_n]
        first = order[i_start]
        lo_x, lo_y, lo_z = lower[first, 0], lower[first, 1], lower[first, 2]
        hi_x, hi_y, hi_z = upper[first, 0], upper[first, 1], upper[first, 2]
        for i_k in range(i_start + 1, i_end):
            i_box = order[i_k]
            lo_x = min(lo_x, lower[i_box, 0])
            lo_y = min(lo_y, lower[i_box, 1])
            lo_z = min(lo_z, lower[i_box, 2])
            hi_x = max(hi_x, upper[i_box, 0])
            hi_y = max(hi_y, upper[i_box, 1])
            hi_z = max(hi_z, upper[i_box, 2])
        nodes_lower[i_n, 0], nodes_lower[i_n, 1], nodes_lower[i_n, 2] = lo_x, lo_y, lo_z
        nodes_upper[i_n, 0], nodes_upper[i_n, 1], nodes_upper[i_n, 2] = hi_x, hi_y, hi_z
        if i_end - i_start <= BVH_LEAF_SIZE:
            continue
        axis = 0
        span = hi_x - lo_x
        if hi_y - lo_y > span:
            axis = 1
            span = hi_y - lo_y
        if hi_z - lo_z > span:
            axis = 2
        mid = (i_start + i_end) // 2
        # Quickselect partition of order[i_start:i_end] around mid along the longest axis
        p_lo, p_hi = i_start, i_end - 1
        while p_lo < p_hi:
            pivot = centers[order[(p_lo + p_hi) // 2], axis]
            i_l, i_r = p_lo, p_hi
            while i_l <= i_r:
                while centers[order[i_l], axis] < pivot:
                    i_l += 1
                while centers[order[i_r], axis] > pivot:
                    i_r -= 1
                if i_l <= i_r:
                    order[i_l], order[i_r] = order[i_r], order[i_l]
                    i_l += 1
                    i_r -= 1
            if i_r < mid:
                p_lo = i_l
            if mid < i_l:
                p_hi = i_r
        i_left = n_nodes
        n_nodes += 2
        nodes_left[i_n] = i_left
        nodes_start[i_left], nodes_end[i_left] = i_start, mid
        nodes_start[i_left + 1], nodes_end[i_left + 1] = mid, i_end
        stack[n_stack] = i_left
        stack[n_stack + 1] = i_left + 1
        n_stack += 2
    return BoxBVH(order, nodes_lower, nodes_upper, nodes_start, nodes_end, nodes_left)


@nb.jit(nopython=True, cache=True)
def query_bvh_box_pairs(
    lo_a: np.ndarray,
    hi_a: np.ndarray,
    lo_b: np.ndarray,
    hi_b: np.ndarray,
    bvh_b: BoxBVH,
    pad: float,
    max_pairs: int = 0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return index pairs ``(i_a, i_b)`` whose AABBs overlap within ``pad`` using ``bvh_b``.

    When ``max_pairs > 0`` and the number of overlapping pairs exceeds ``max_pairs``, stop early and return
    empty arrays with ``is_capped=True``. The pairs are counted in a first pass, so that they fill arrays of their exact
    size in the second.
    """
    n_a = len(lo_a)
    order, nodes_lo, nodes_hi, nodes_start, nodes_end, nodes_left = bvh_b
    if n_a == 0 or len(nodes_lo) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), False
    stack = np.empty(bvh_stack_depth(len(order)), dtype=np.int64)
    has_pairs = np.zeros(n_a, dtype=np.bool_)
    n_pairs = 0
    for i_pass in range(2):
        if i_pass == 1:
            out_a = np.empty(n_pairs, dtype=np.int64)
            out_b = np.empty(n_pairs, dtype=np.int64)
            n_pairs = 0
        for i_a in range(n_a):
            if i_pass == 1 and not has_pairs[i_a]:
                continue
            ax0, ay0, az0 = lo_a[i_a, 0] - pad, lo_a[i_a, 1] - pad, lo_a[i_a, 2] - pad
            ax1, ay1, az1 = hi_a[i_a, 0] + pad, hi_a[i_a, 1] + pad, hi_a[i_a, 2] + pad
            stack[0] = 0
            sp = 1
            while sp > 0:
                sp -= 1
                node = stack[sp]
                if (
                    nodes_hi[node, 0] < ax0
                    or nodes_lo[node, 0] > ax1
                    or nodes_hi[node, 1] < ay0
                    or nodes_lo[node, 1] > ay1
                    or nodes_hi[node, 2] < az0
                    or nodes_lo[node, 2] > az1
                ):
                    continue
                left = nodes_left[node]
                if left >= 0:
                    stack[sp] = left
                    stack[sp + 1] = left + 1
                    sp += 2
                    continue
                for k in range(nodes_start[node], nodes_end[node]):
                    i_b = order[k]
                    if (
                        hi_b[i_b, 0] >= ax0
                        and lo_b[i_b, 0] <= ax1
                        and hi_b[i_b, 1] >= ay0
                        and lo_b[i_b, 1] <= ay1
                        and hi_b[i_b, 2] >= az0
                        and lo_b[i_b, 2] <= az1
                    ):
                        if i_pass == 1:
                            out_a[n_pairs] = i_a
                            out_b[n_pairs] = i_b
                        has_pairs[i_a] = True
                        n_pairs += 1
                        if i_pass == 0 and max_pairs > 0 and n_pairs > max_pairs:
                            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), True
    return out_a, out_b, False


@nb.jit(nopython=True, cache=True)
def _cast_rays_bvh(
    rays_start: np.ndarray,
    rays_dir: np.ndarray,
    rays_tri_idx_skip: np.ndarray,
    bvh: TrisBVH,
) -> np.ndarray:
    tris, box_bvh = bvh
    eps = np.finfo(np.float64).eps
    order, nodes_lower, nodes_upper, nodes_start, nodes_end, nodes_left = box_bvh
    rays_dist = np.full(len(rays_start), np.inf)
    if len(nodes_lower) == 0:
        return rays_dist
    nodes_stack = np.empty(bvh_stack_depth(len(order)), dtype=np.int64)
    for i_r in range(len(rays_start)):
        start, ray_dir = rays_start[i_r], rays_dir[i_r]

        # Ray frame of the watertight ray-triangle test (see 'ray_projection' in genesis/utils/raycast_qd.py)
        kz = 0
        if abs(ray_dir[1]) > abs(ray_dir[0]):
            kz = 1
        if abs(ray_dir[2]) > abs(ray_dir[kz]):
            kz = 2
        kx = (kz + 1) % 3
        ky = (kx + 1) % 3
        if ray_dir[kz] < 0.0:
            kx, ky = ky, kx
        # A direction of zero length defines no ray, which crosses no triangle
        if ray_dir[kz] == 0.0:
            continue
        shear_x, shear_y, shear_z = ray_dir[kx] / ray_dir[kz], ray_dir[ky] / ray_dir[kz], 1.0 / ray_dir[kz]
        # The direction is floored only to keep its inverse finite (see 'ray_aabb_intersection' in raycast_qd.py)
        dir_inv = np.where(ray_dir < 0.0, -1.0, 1.0) / np.maximum(np.abs(ray_dir), eps**2)

        dist_min = np.inf
        nodes_stack[0] = 0
        n_stack = 1
        while n_stack > 0:
            n_stack -= 1
            i_n = nodes_stack[n_stack]

            # Slab test of the box of the node, widened by its rounding so that no box the ray touches is culled
            t_near, t_far = 0.0, np.inf
            for i in range(3):
                t_lower = (nodes_lower[i_n, i] - start[i]) * dir_inv[i]
                t_upper = (nodes_upper[i_n, i] - start[i]) * dir_inv[i]
                t_near = max(t_near, min(t_lower, t_upper))
                t_far = min(t_far, max(t_lower, t_upper))
            if t_near * (1.0 - 2.0 * eps) > t_far * (1.0 + 2.0 * eps) or t_near > dist_min:
                continue
            i_l = nodes_left[i_n]
            if i_l >= 0:
                nodes_stack[n_stack] = i_l
                nodes_stack[n_stack + 1] = i_l + 1
                n_stack += 2
                continue

            # Watertight ray-triangle test (see 'ray_triangle_intersection' in genesis/utils/raycast_qd.py)
            for i_k in range(nodes_start[i_n], nodes_end[i_n]):
                i_t = order[i_k]
                if i_t == rays_tri_idx_skip[i_r]:
                    continue
                # Coordinates of the vertices in the ray frame, held in registers: an array allocated per
                # triangle would dominate the cost of the test.
                along_0 = tris[i_t, 0, kz] - start[kz]
                along_1 = tris[i_t, 1, kz] - start[kz]
                along_2 = tris[i_t, 2, kz] - start[kz]
                x_0 = tris[i_t, 0, kx] - start[kx] - shear_x * along_0
                x_1 = tris[i_t, 1, kx] - start[kx] - shear_x * along_1
                x_2 = tris[i_t, 2, kx] - start[kx] - shear_x * along_2
                y_0 = tris[i_t, 0, ky] - start[ky] - shear_y * along_0
                y_1 = tris[i_t, 1, ky] - start[ky] - shear_y * along_1
                y_2 = tris[i_t, 2, ky] - start[ky] - shear_y * along_2
                area_0, area_1, area_2 = y_1 * x_2 - x_1 * y_2, y_2 * x_0 - x_2 * y_0, y_0 * x_1 - x_0 * y_1
                norm_x = math.sqrt(x_0**2 + x_1**2 + x_2**2)
                norm_y = math.sqrt(y_0**2 + y_1**2 + y_2**2)
                area_bound = 2.0 * eps * norm_x * norm_y
                has_neg = area_0 < -area_bound or area_1 < -area_bound or area_2 < -area_bound
                has_pos = area_0 > area_bound or area_1 > area_bound or area_2 > area_bound
                det = area_0 + area_1 + area_2
                if not (has_neg and has_pos) and det != 0.0:
                    dist = shear_z * (area_0 * along_0 + area_1 * along_1 + area_2 * along_2) / det
                    if 0.0 < dist < dist_min:
                        dist_min = dist
        rays_dist[i_r] = dist_min
    return rays_dist


def build_tris_bvh(tris: np.ndarray) -> TrisBVH:
    """Build a bounding volume hierarchy over a set of triangles."""
    return TrisBVH(tris=tris, bvh=build_bvh(tris.min(axis=1), tris.max(axis=1)))


def cast_rays(
    tris: np.ndarray, rays_start: np.ndarray, rays_dir: np.ndarray, rays_tri_idx_skip: np.ndarray
) -> np.ndarray:
    """Compute the distance along each ray to the first triangle it crosses, infinite for a ray crossing none.

    'tris' holds the vertices of each triangle, and 'rays_start' and 'rays_dir' the origin and the direction of each
    ray, the distance being expressed in units of the direction. Each ray ignores the triangle of index
    'rays_tri_idx_skip', typically the one it starts from, -1 ignoring none, and counts crossings at positive distance
    alone. A ray crossing an edge or a vertex shared by several triangles crosses all of them, so it never slips through
    a closed surface.
    """
    return _cast_rays_bvh(rays_start, rays_dir, rays_tri_idx_skip, build_tris_bvh(tris))


@nb.jit(nopython=True, cache=True)
def _tris_intersect(tri_a: np.ndarray, tri_b: np.ndarray) -> bool:
    for k in range(3):
        if tri_a[:, k].max() < tri_b[:, k].min() or tri_b[:, k].max() < tri_a[:, k].min():
            return False

    # Shift to tri_b[0] to avoid cancellation when triangles lie far from the origin
    a_rel = tri_a - tri_b[0]
    b_rel = tri_b - tri_b[0]
    scale = max(np.abs(a_rel).max(), np.abs(b_rel).max())

    # Signed distances of triangle A vertices to the plane of triangle B
    n_b = np.cross(b_rel[1], b_rel[2])
    n_b_sq = np.dot(n_b, n_b)
    if n_b_sq == 0.0:
        return False
    s_a = a_rel @ n_b
    s_a = np.where(np.abs(s_a) <= 1e-12 * np.abs(n_b).sum() * scale, 0.0, s_a)
    if (s_a > 0.0).all() or (s_a < 0.0).all():
        return False

    # Signed distances of triangle B vertices to the plane of triangle A
    n_a = np.cross(a_rel[1] - a_rel[0], a_rel[2] - a_rel[0])
    n_a_sq = np.dot(n_a, n_a)
    if n_a_sq == 0.0:
        return False
    s_b = (b_rel - a_rel[0]) @ n_a
    s_b = np.where(np.abs(s_b) <= 1e-12 * np.abs(n_a).sum() * scale, 0.0, s_b)
    if (s_b > 0.0).all() or (s_b < 0.0).all():
        return False

    line_dir = np.cross(n_a, n_b)
    if np.dot(line_dir, line_dir) <= 1e-24 * n_a_sq * n_b_sq:
        # Coplanar triangles: project onto the two axes orthogonal to the dominant normal component
        k_drop = int(np.argmax(np.abs(n_b)))
        kx, ky = (k_drop + 1) % 3, (k_drop + 2) % 3
        a_2d = np.stack((a_rel[:, kx], a_rel[:, ky]), axis=1)
        b_2d = np.stack((b_rel[:, kx], b_rel[:, ky]), axis=1)
        for i in range(3):
            p0, p1 = a_2d[i], a_2d[(i + 1) % 3]
            dp = p1 - p0
            for j in range(3):
                q0, q1 = b_2d[j], b_2d[(j + 1) % 3]
                dq = q1 - q0
                o1 = dp[0] * (q0[1] - p0[1]) - dp[1] * (q0[0] - p0[0])
                o2 = dp[0] * (q1[1] - p0[1]) - dp[1] * (q1[0] - p0[0])
                o3 = dq[0] * (p0[1] - q0[1]) - dq[1] * (p0[0] - q0[0])
                o4 = dq[0] * (p1[1] - q0[1]) - dq[1] * (p1[0] - q0[0])
                if o1 * o2 < 0.0 and o3 * o4 < 0.0:
                    return True
                for orient, e0, e1, pt in ((o1, p0, p1, q0), (o2, p0, p1, q1), (o3, q0, q1, p0), (o4, q0, q1, p1)):
                    if orient == 0.0 and ((np.minimum(e0, e1) <= pt) & (pt <= np.maximum(e0, e1))).all():
                        return True
        next_idx = np.array((1, 2, 0))
        for pt, tri in ((a_2d[0], b_2d), (b_2d[0], a_2d)):
            edges = tri[next_idx] - tri
            rel = pt - tri
            cross = edges[:, 0] * rel[:, 1] - edges[:, 1] * rel[:, 0]
            if not ((cross < 0.0).any() and (cross > 0.0).any()):
                return True
        return False

    # Non-coplanar triangles: project both plane-cut intervals onto the dominant axis of the intersection line
    k_axis = int(np.argmax(np.abs(line_dir)))
    intervals = np.empty((2, 2))
    for i_side, (proj, dist) in enumerate(((a_rel[:, k_axis], s_a), (b_rel[:, k_axis], s_b))):
        t_lo, t_hi = np.inf, -np.inf
        for i in range(3):
            if dist[i] == 0.0:
                t_lo, t_hi = min(t_lo, proj[i]), max(t_hi, proj[i])
            j = (i + 1) % 3
            if dist[i] * dist[j] < 0.0:
                t = proj[i] + (proj[j] - proj[i]) * (dist[i] / (dist[i] - dist[j]))
                t_lo, t_hi = min(t_lo, t), max(t_hi, t)
        intervals[i_side, 0], intervals[i_side, 1] = t_lo, t_hi
    return intervals[0, 0] <= intervals[1, 1] and intervals[1, 0] <= intervals[0, 1]


@nb.jit(nopython=True, cache=True)
def check_bvh_intersection(bvh_a: TrisBVH, bvh_b: TrisBVH) -> bool:
    """Return whether any triangle in the first bounding volume hierarchy intersects any triangle in the second."""
    tris_a, box_bvh_a = bvh_a
    tris_b, box_bvh_b = bvh_b
    order_a, nodes_lower_a, nodes_upper_a, nodes_start_a, nodes_end_a, nodes_left_a = box_bvh_a
    order_b, nodes_lower_b, nodes_upper_b, nodes_start_b, nodes_end_b, nodes_left_b = box_bvh_b
    if len(nodes_lower_a) == 0 or len(nodes_lower_b) == 0:
        return False
    # Each descent replaces one pair by two pairs one level deeper, so stack depth is bounded by h_a + h_b
    max_depth = bvh_stack_depth(len(order_a)) + bvh_stack_depth(len(order_b))
    nodes_stack_a = np.empty(max_depth, dtype=np.int64)
    nodes_stack_b = np.empty(max_depth, dtype=np.int64)
    nodes_stack_a[0] = 0
    nodes_stack_b[0] = 0
    n_stack = 1

    while n_stack > 0:
        n_stack -= 1
        i_n_a = nodes_stack_a[n_stack]
        i_n_b = nodes_stack_b[n_stack]
        if (nodes_upper_a[i_n_a] < nodes_lower_b[i_n_b]).any() or (nodes_upper_b[i_n_b] < nodes_lower_a[i_n_a]).any():
            continue

        i_l_a = nodes_left_a[i_n_a]
        i_l_b = nodes_left_b[i_n_b]
        is_internal_a = i_l_a >= 0
        is_internal_b = i_l_b >= 0
        if not is_internal_a and not is_internal_b:
            for i_k_a in range(nodes_start_a[i_n_a], nodes_end_a[i_n_a]):
                i_t_a = order_a[i_k_a]
                for i_k_b in range(nodes_start_b[i_n_b], nodes_end_b[i_n_b]):
                    i_t_b = order_b[i_k_b]
                    if _tris_intersect(tris_a[i_t_a], tris_b[i_t_b]):
                        return True
            continue

        is_split_a = is_internal_a
        if is_internal_a and is_internal_b:
            extent_a = (nodes_upper_a[i_n_a] - nodes_lower_a[i_n_a]).sum()
            extent_b = (nodes_upper_b[i_n_b] - nodes_lower_b[i_n_b]).sum()
            is_split_a = extent_a >= extent_b

        if is_split_a:
            nodes_stack_a[n_stack] = i_l_a
            nodes_stack_a[n_stack + 1] = i_l_a + 1
            nodes_stack_b[n_stack] = i_n_b
            nodes_stack_b[n_stack + 1] = i_n_b
        else:
            nodes_stack_a[n_stack] = i_n_a
            nodes_stack_a[n_stack + 1] = i_n_a
            nodes_stack_b[n_stack] = i_l_b
            nodes_stack_b[n_stack + 1] = i_l_b + 1
        n_stack += 2

    return False


def get_convex_width(verts: np.ndarray, faces: np.ndarray) -> float:
    """Return the narrowest extent of a convex mesh along the normal of one of its faces.

    A mesh whose faces all have no area spans no plane, so its width is 0.
    """
    faces_normal = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    faces_normal_norm = np.linalg.norm(faces_normal, axis=-1)
    # A face of no area has no normal. The norm of the cross product is twice the area of the face, so it is compared
    # with the squared diagonal of the bounding box to keep the small faces of a small mesh. The normal of a sliver face
    # is harmless: the extent along any direction bounds the width from above.
    verts_extent = verts.max(axis=0) - verts.min(axis=0)
    is_valid = faces_normal_norm > gs.EPS * (verts_extent @ verts_extent)
    faces_normal = faces_normal[is_valid] / faces_normal_norm[is_valid, None]
    # The normals are projected on in chunks, which bounds the memory for a finely tessellated mesh
    n_normals_chunk = max(1, 2**22 // len(verts))
    return min(
        [
            np.ptp(verts @ faces_normal[i : i + n_normals_chunk].T, axis=0).min()
            for i in range(0, len(faces_normal), n_normals_chunk)
        ],
        default=0.0,
    )


def get_wall_thickness(verts: np.ndarray, faces: np.ndarray, quantile: float, weight_by_area: bool = True) -> float:
    """Estimate the wall thickness of a mesh, as a quantile of its local diameter over its surface.

    'quantile' is the fraction of the surface thinner than the estimate: a low quantile approximates the thinnest wall
    and the median the typical one. 'weight_by_area' measures this fraction by area, which makes the estimate
    independent of the tessellation. Otherwise it is measured by number of faces, which lets a finely tessellated detail
    drive the estimate. The estimate is deterministic and scales with the mesh. The inward rays probing the local
    diameter escape an open surface through its holes and are left out, the estimate being infinite when all escape.
    """
    cache = get_wth_cache(verts, faces, quantile, weight_by_area)
    wall_thickness = cache.load()
    if wall_thickness is not None:
        return wall_thickness

    mesh = trimesh.Trimesh(verts, faces, process=False)
    # A fixed number of rays starts from points spread over the surface in proportion to the weight of each face.
    # Weighting by area measures surface rather than tessellation density: a thin wall made of a few large faces is not
    # outvoted by many small facets. Stratifying the cumulative weight gives each face its share of the points up to
    # one, which spares the variance of drawing the faces at random. A face of no area gets none, having no normal to
    # cast a ray along.
    faces_weight = mesh.area_faces if weight_by_area else mesh.area_faces > 0.0
    weights_cum = np.cumsum(faces_weight)
    rays_weight_cum = (np.arange(WALL_THICKNESS_N_RAYS) + 0.5) * (weights_cum[-1] / WALL_THICKNESS_N_RAYS)
    rays_face_idx = np.searchsorted(weights_cum, rays_weight_cum)
    tris = mesh.triangles
    rays_bary = np.random.default_rng(seed=0).dirichlet(np.ones(3), WALL_THICKNESS_N_RAYS)
    rays_start = np.einsum("ij,ijk->ik", rays_bary, tris[rays_face_idx])
    # The rays start on the surface and skip the face they start from, so no offset biases their length. They go against
    # the normals, into the solid as the signed distance field sees it from the winding of the faces (see
    # 'Mesh.get_sdf_grid'). The rays of a shell wound inward escape it.
    rays_dist = cast_rays(tris, rays_start, -mesh.face_normals[rays_face_idx], rays_face_idx)
    rays_dist = rays_dist[np.isfinite(rays_dist)]
    wall_thickness = np.quantile(rays_dist, quantile, method="inverted_cdf") if len(rays_dist) > 0 else np.inf

    cache.save(wall_thickness)
    return wall_thickness


def get_curved_feature_radius(verts: np.ndarray, faces: np.ndarray, quantile: float = 0.25) -> float:
    """Estimate the local radius of curvature of a curved triangle mesh as an area-weighted quantile over curved edges.

    Meshes dominated by smooth curved edges (dihedral angle between 0.8 deg and 46 deg) return a finite radius, while
    sharp polyhedral meshes return 'np.inf' since closest-triangle refinement handles their creases without a fine
    signed distance field (SDF) grid. For each manifold curved edge of length 'e' shared by faces of areas 'A0' and
    'A1' with dihedral angle 'theta', '((A0 + A1) / e) / theta' estimates the principal radius of curvature across the
    edge, invariant to tessellation density and scaling linearly with the mesh.
    """
    n_verts = len(verts)
    if n_verts == 0 or len(faces) == 0:
        return np.inf

    tri = verts[faces]
    edges = np.roll(tri, -1, axis=1) - tri
    cross = np.cross(edges[:, 0], -edges[:, 2])
    area2 = np.linalg.norm(cross, axis=-1)
    face_normals = np.divide(cross, area2[:, None], out=np.zeros_like(cross), where=area2[:, None] > 0.0)

    faces_next = np.roll(faces, -1, axis=1)
    edge_lo = np.minimum(faces, faces_next).reshape(-1)
    edge_hi = np.maximum(faces, faces_next).reshape(-1)
    edge_keys = edge_lo * np.int64(n_verts) + edge_hi
    order = np.argsort(edge_keys)
    keys_sorted = edge_keys[order]

    # Isolate interior manifold edges (multiplicity == 2) without allocating a hash table
    same_next = np.empty(len(keys_sorted), dtype=bool)
    same_next[:-1] = keys_sorted[:-1] == keys_sorted[1:]
    same_next[-1] = False
    same_prev = np.empty(len(keys_sorted), dtype=bool)
    same_prev[0] = False
    same_prev[1:] = same_next[:-1]
    next_same = np.empty(len(keys_sorted), dtype=bool)
    next_same[:-1] = same_next[1:]
    next_same[-1] = False
    pair_starts = np.flatnonzero(same_next & ~same_prev & ~next_same)
    if len(pair_starts) == 0:
        return np.inf

    i0 = order[pair_starts]
    i1 = order[pair_starts + 1]
    f0, f1 = i0 // 3, i1 // 3
    ep_norm = np.linalg.norm(face_normals[f0] + face_normals[f1], axis=-1)
    is_curved = (ep_norm > CURVED_EDGE_NORM_LO) & (ep_norm < CURVED_EDGE_NORM_HI)
    is_sharp = ep_norm <= CURVED_EDGE_NORM_LO
    if is_sharp.sum() > is_curved.sum() or not is_curved.any():
        return np.inf

    edge_len = np.linalg.norm(edges.reshape(-1, 3)[i0[is_curved]], axis=-1)
    area_sum = 0.5 * (area2[f0[is_curved]] + area2[f1[is_curved]])
    theta = 2.0 * np.arccos(np.clip(0.5 * ep_norm[is_curved], 0.0, 1.0))
    is_valid = (edge_len > 0.0) & (area_sum > 0.0) & (theta > 0.0)
    if not is_valid.any():
        return np.inf

    radii = (area_sum[is_valid] / edge_len[is_valid]) / theta[is_valid]
    weights = area_sum[is_valid]
    r_order = np.argsort(radii)
    cdf = np.cumsum(weights[r_order]) / weights.sum()
    return float(radii[r_order[min(int(np.searchsorted(cdf, quantile)), len(r_order) - 1)]])


class AssetTextures(NamedTuple):
    """The textures an asset gives the maps of a mesh that a dynamic texture may fill, None where it gives none.

    The variants of a dynamic texture left to None resolve to them (see ``gs.textures.DynamicTexture``).
    """

    color: "gs.textures.ColorTexture | gs.textures.ImageTexture | None"
    """The texture of the map the surface draws its color with, diffuse or emissive depending on the surface."""
    emission: "gs.textures.ColorTexture | gs.textures.ImageTexture | None"
    """The texture of the emissive map."""
    opacity: "gs.textures.ColorTexture | gs.textures.ImageTexture | None"
    """The opacity the asset gives its color, split off the alpha of the texture of 'color'."""


class MeshInfo:
    def __init__(self):
        self.surface = None
        self.asset_textures = None
        self.metadata = {}
        self.verts = []
        self.faces = []
        self.normals = []
        self.uvs = []
        self.n_points = 0

    def set_property(self, surface=None, metadata=None, asset_textures: AssetTextures | None = None):
        self.surface = surface
        self.metadata = metadata
        self.asset_textures = asset_textures

    def append(self, verts, faces, normals, uvs):
        faces += self.n_points
        self.verts.append(verts)
        self.faces.append(faces)
        self.normals.append(normals)
        self.uvs.append(uvs)
        self.n_points += len(verts)

    def export_mesh(self, scale: float, is_mesh_zup: bool) -> "gs.Mesh":
        uvs = None
        if self.uvs:
            for i, (uvs, verts) in enumerate(zip(self.uvs, self.verts)):
                if uvs is None:
                    self.uvs[i] = np.zeros((len(verts), 2), dtype=gs.np_float)
            uvs = np.concatenate(self.uvs, axis=0)

        verts = np.concatenate(self.verts, axis=0)
        faces = np.concatenate(self.faces, axis=0)
        normals = np.concatenate(self.normals, axis=0)

        return gs.Mesh.from_attrs(
            verts=verts,
            faces=faces,
            normals=normals,
            surface=self.surface,
            uvs=uvs,
            scale=scale,
            metadata=self.metadata,
            is_mesh_zup=is_mesh_zup,
            asset_textures=self.asset_textures,
        )


class MeshInfoGroup:
    def __init__(self):
        self.infos: dict[str, MeshInfo] = {}

    def get(self, name: str):
        first_created = False
        mesh_info = self.infos.get(name)
        if mesh_info is None:
            mesh_info = self.infos.setdefault(name, MeshInfo())
            first_created = True
        return mesh_info, first_created

    def export_meshes(self, scale, is_mesh_zup) -> "list[gs.Mesh]":
        return [mesh_info.export_mesh(scale, is_mesh_zup) for mesh_info in self.infos.values()]


@wraps(trimesh.load, assigned=())
def load_trimesh(*args, skip_materials_on_failure=False, **kwargs):
    """Load a mesh file through 'trimesh.load', resolving referenced files anywhere on disk and converting units.

    trimesh refuses a referenced file (glTF buffer, OBJ material library, texture) whose resolved path leaves the folder
    of the mesh file. The Hugging Face cache stores every file as a symlink to a blob elsewhere, and assets commonly
    reference '../textures/...', so the default resolver of a file path accepts any path, at the cost of letting an
    asset read any file on disk. A resolver given by the caller is used as is.

    When a file declares a length unit other than meters (such as a COLLADA asset), vertex positions and scene-graph
    translations are scaled to meters while preserving authored vertex normals.

    Parameters
    ----------
    *args, **kwargs
        Arguments of 'trimesh.load', forwarded to it and to the loader of the format.
    skip_materials_on_failure : bool
        Whether to load the file again without its materials and textures, with a warning, when loading it with them
        fails. A format whose trimesh loader cannot skip materials (e.g. COLLADA) fails again with the same error.

    Returns
    -------
    trimesh.Trimesh | trimesh.Scene
        The loaded geometry, a mesh or a scene depending on the file and on 'force'.
    """
    # Name the arguments, since the file and the resolver may each be passed either positionally or by keyword
    load_args = inspect.signature(trimesh.load).bind(*args, **kwargs)

    file_obj = load_args.arguments["file_obj"]
    if load_args.arguments.get("resolver") is None and isinstance(file_obj, (str, Path)):
        load_args.arguments["resolver"] = trimesh.resolvers.FilePathResolver(file_obj, allow_anywhere=True)

    # trimesh.load(..., force="mesh") concatenates the scene before returning, which drops metadata (including units)
    # on multi-mesh scenes. Load as a scene first so declared units are converted before flattening.
    is_mesh_forced = load_args.arguments.get("force") == "mesh"
    if is_mesh_forced:
        load_args.arguments["force"] = "scene"

    try:
        mesh = trimesh.load(*load_args.args, **load_args.kwargs)
    except Exception as e:
        if not skip_materials_on_failure:
            raise
        gs.logger.warning(f"Failed to load mesh '{file_obj}' with its materials, loading it without them: {e}")
        load_args.arguments["kwargs"] = {**load_args.arguments.get("kwargs", {}), "skip_materials": True}
        mesh = trimesh.load(*load_args.args, **load_args.kwargs)

    if mesh.units is not None and mesh.units != "meters":
        try:
            scale = trimesh.units.unit_conversion(mesh.units, "meters")
        except ValueError as e:
            gs.raise_exception_from(f"Unsupported length unit '{mesh.units}' in '{file_obj}'.", e)
        if not (math.isfinite(scale) and scale > 0.0):
            gs.raise_exception(f"Non-positive or non-finite length unit '{mesh.units}' in '{file_obj}'.")
        if not math.isclose(scale, 1.0, rel_tol=1e-9, abs_tol=0.0):
            if isinstance(mesh, trimesh.Scene):
                # Scene.convert_units drops cached vertex normals and flattens the scene graph. Scene.apply_scale
                # transforms only root graph edges, leaving scene.geometry unscaled.
                for geom in mesh.geometry.values():
                    geom.apply_scale(scale)
                for frame_from, frame_to, edge_attr in mesh.graph.to_edgelist():
                    matrix = edge_attr.get("matrix")
                    if matrix is not None:
                        for row in matrix[:3]:
                            row[3] *= scale
                        mesh.graph.update(frame_to=frame_to, frame_from=frame_from, **edge_attr)
            else:
                mesh.apply_scale(scale)
        mesh.units = "meters"

    return mesh.to_mesh() if is_mesh_forced else mesh


def load_mesh(file):
    if isinstance(file, (str, Path)):
        return load_trimesh(file, force="mesh", skip_materials_on_failure=True)
    return file


def compute_sdf_data(mesh, res):
    """
    Convert mesh to sdf voxels and a transformation matrix from mesh frame to voxel frame.
    """
    voxels_radius = 0.6
    x = np.linspace(-voxels_radius, voxels_radius, res)
    y = np.linspace(-voxels_radius, voxels_radius, res)
    z = np.linspace(-voxels_radius, voxels_radius, res)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    query_points = np.stack([X, Y, Z], axis=-1).reshape((-1, 3))

    # The fast winding number sign makes the distances bitwise identical for identical inputs, which the default sign
    # computation of libigl breaks in the last bits from one call to the next.
    voxels, *_ = igl.signed_distance(
        query_points, mesh.vertices, mesh.faces, sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER
    )
    voxels = voxels.reshape((res, res, res)).astype(gs.np_float, copy=False)

    T_mesh_to_sdf = np.eye(4, dtype=gs.np_float)
    T_mesh_to_sdf[:3, :3] *= (res - 1) / (voxels_radius * 2)
    T_mesh_to_sdf[:3, 3] = (res - 1) / 2

    sdf_data = {
        "voxels": voxels,
        "T_mesh_to_sdf": T_mesh_to_sdf,
    }
    return sdf_data


# Trimesh materials drawing the image textures, keyed by texture, then by the factors and the index of refraction of the
# surface, the content of its emission, its normal map and its occlusion map. The rasterizer draws every mesh sharing a
# trimesh material with a single material, made with the factors of the first surface it meets (see
# 'RasterizerContext._sync_shape_nodes'), so these are part of the key of every material. A weak reference keys a
# texture, which never matches a later texture reusing the id of a collected one, even while the release of the owned
# entries is disabled.
_TEXTURE_MATERIALS_CACHE = OwnedCache()


def texture_to_rgba(
    texture: "gs.textures.ColorTexture | gs.textures.ImageTexture",
    resolution: tuple[int, int],
    texture_map_type: TEXTURE_MAP_TYPE,
    *,
    as_base_color: bool,
    opacity: "gs.textures.ColorTexture | gs.textures.ImageTexture | None" = None,
) -> np.ndarray:
    """Return a texture as an RGBA image, in the format of a dynamic texture in a map.

    The diffuse map holds sRGB uint8 values and the emissive map linear float16 values (see
    ``gs.textures.DynamicTexture``). An image is resized to 'resolution', given as (width, height), and converted from
    its own encoding. A color is sRGB where the surface draws the texture as its base color ('as_base_color') and linear
    where it draws it as its emission, as for a static texture, and spans the channels as 'color_to_rgba' does. An
    'opacity' texture multiplies the alpha of the texture.
    """
    width, height = resolution
    is_image = isinstance(texture, gs.textures.ImageTexture)
    factor = color_to_rgba(texture.image_color if is_image else texture.color)
    if is_image:
        if texture.image_array is None:
            gs.raise_exception(f"A dynamic texture takes no HDR image, got '{texture.image_path}'.")
        image = texture.image_array
        if image.ndim == 3 and image.shape[-1] == 1:
            image = image[..., 0]
        rgba = np.asarray(Image.fromarray(image).convert("RGBA").resize(resolution, Image.Resampling.BILINEAR))
        rgba, is_srgb = color_u8_to_f32(rgba), texture.encoding == "srgb"
    else:
        # The color goes through the transfer function below as the pixels of an image do
        rgba, factor, is_srgb = np.broadcast_to(factor, (height, width, 4)).copy(), 1.0, as_base_color
    # sRGB transfer function of IEC 61966-2-1, between the encoded values and the linear ones
    if texture_map_type == TEXTURE_MAP_TYPE.EMISSIVE and is_srgb:
        rgb = rgba[..., :3]
        rgba[..., :3] = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    elif texture_map_type == TEXTURE_MAP_TYPE.DIFFUSE and not is_srgb:
        rgb = rgba[..., :3]
        rgba[..., :3] = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1.0 / 2.4) - 0.055)
    rgba = rgba * factor
    if opacity is not None:
        rgba[..., 3] = (
            rgba[..., 3] * texture_to_rgba(opacity, resolution, TEXTURE_MAP_TYPE.EMISSIVE, as_base_color=False)[..., 0]
        )
    if texture_map_type == TEXTURE_MAP_TYPE.EMISSIVE:
        return rgba.astype(np.float16)
    # 8-bit values wrap around out of range, where a color beyond [0, 1] clamps as the pixels written do
    return color_f32_to_u8(np.clip(rgba, 0.0, 1.0))


def surface_uvs_to_trimesh_visual(surface, uvs=None, n_verts=None):
    texture = surface.get_rgba()

    # 'trimesh' uses uvs starting from the top-left corner, so flip them to Genesis' convention. The flip runs at the
    # precision of the uvs of the mesh, so a mesh drawn from uvs read back from a file matches the mesh it came from.
    flipped_uvs = None
    if uvs is not None:
        flipped_uvs = uvs.astype(gs.np_float)
        flipped_uvs[:, 1] = 1.0 - flipped_uvs[:, 1]

    # Composite emissive additively on top of the base color, but only when the base color is the packed albedo
    # (present, nonblack, and distinct from the emissive). Otherwise get_rgba already returned the emissive as the
    # albedo and re-adding it would double it. Baking it into the material makes every renderer path pick it up through
    # from_trimesh (rigid and deformable alike), and forces a PBRMaterial since SimpleMaterial has no emissive channel.
    # An image emissive samples UVs, so it is composited only when the mesh has them (else the shader references an
    # undeclared uv_0); a flat emissive color needs none.
    base = surface.texture
    emission = surface.emission
    # The rasterizer binds the images of a dynamic texture in place of the image its visual is seeded with, the first
    # variant declared or white, which samples uvs as an image texture does.
    seeds = []
    for map_texture in (texture, emission):
        seed = None
        if isinstance(map_texture, gs.textures.DynamicTexture):
            variants = map_texture.variants.values() if isinstance(map_texture.variants, dict) else map_texture.variants
            first_variant = next((variant for variant in variants if variant is not None), gs.textures.ColorTexture())
            is_diffuse_base = map_texture is texture and isinstance(surface, gs.surfaces.DiffuseSurface)
            is_opaque = map_texture is texture and surface.opacity_mode == gs.OPACITY_MODE.OPAQUE
            opacity_scale = None if (not is_diffuse_base or is_opaque) else surface.opacity_texture
            seed = texture_to_rgba(
                first_variant,
                map_texture.resolution,
                TEXTURE_MAP_TYPE.DIFFUSE,
                as_base_color=True,
                opacity=opacity_scale,
            )
            if is_opaque:
                seed = seed[..., :3]
        seeds.append(seed)
    texture_seed, emission_seed = seeds
    emissive_kwargs = {}
    if (
        emission is not None
        and base is not None
        and base is not emission
        and not (isinstance(base, gs.textures.StaticTexture) and base.is_black)
    ):
        if emission_seed is not None and flipped_uvs is not None:
            emissive_kwargs = dict(
                emissiveTexture=Image.fromarray(emission_seed[..., :3]), emissiveFactor=(1.0, 1.0, 1.0)
            )
        elif (
            isinstance(emission, gs.textures.ImageTexture)
            and emission.image_array is not None
            and flipped_uvs is not None
        ):
            emissive_kwargs = dict(
                emissiveTexture=Image.fromarray(emission.image_array), emissiveFactor=emission.image_color
            )
        elif isinstance(emission, gs.textures.ColorTexture):
            emissive_kwargs = dict(emissiveFactor=emission.color)
    # A normal map and an occlusion map sample uvs, so they are drawn only when the mesh has them, and only with a PBR
    # material, since SimpleMaterial has neither channel
    maps_kwargs = {}
    # The texture of each map drawn, which keys the material along with the map it fills
    maps_texture = {}
    if not isinstance(surface, gs.surfaces.Emission) and flipped_uvs is not None:
        for map_name, map_texture in (
            ("normalTexture", surface.normal_texture),
            ("occlusionTexture", surface.occlusion_texture),
        ):
            if isinstance(map_texture, gs.textures.ImageTexture) and map_texture.image_array is not None:
                assert map_texture.image_array.dtype == np.uint8
                maps_kwargs[map_name] = Image.fromarray(map_texture.image_array)
                maps_texture[map_name] = map_texture
    # The rasterizer reads a factor left unset as 1.0, as glTF specifies, which renders a fully metallic material
    pbr_material_factory = partial(
        trimesh.visual.material.PBRMaterial,
        metallicFactor=surface.metallic_factor,
        roughnessFactor=surface.roughness_factor,
        **emissive_kwargs,
        **maps_kwargs,
    )

    if texture_seed is not None:
        if flipped_uvs is not None:
            # The images of a dynamic texture may turn transparent, which the blending of a PBR material follows
            material = pbr_material_factory(
                baseColorTexture=Image.fromarray(texture_seed), baseColorFactor=(255, 255, 255, 255)
            )
            visual = trimesh.visual.TextureVisuals(uv=flipped_uvs, material=material)
        else:
            # A mesh without uvs drawn with the surface, such as the debug representation of a deformable entity, takes
            # the mean color of the image, as for an image texture.
            visual = trimesh.visual.ColorVisuals(
                vertex_colors=np.tile(texture_seed.mean(axis=(0, 1)) / 255.0, [n_verts, 1])
            )
    elif isinstance(texture, gs.textures.ImageTexture):
        # The color of an image scales its texels
        image_rgba = color_to_rgba(texture.image_color)
        if flipped_uvs is not None:
            assert texture.image_array.dtype == np.uint8
            material = _TEXTURE_MATERIALS_CACHE.get(
                texture,
                (
                    weakref.ref(texture),
                    surface.metallic_factor,
                    surface.roughness_factor,
                    surface.base_color_factor,
                    surface.transmission_factor,
                    surface.ior,
                    surface.opacity_mode,
                    get_hashkey(emission) if emissive_kwargs else None,
                    tuple((map_name, weakref.ref(map_texture)) for map_name, map_texture in maps_texture.items()),
                ),
                lambda: (
                    pbr_material_factory(
                        baseColorTexture=Image.fromarray(texture.image_array),
                        baseColorFactor=color_f32_to_u8(image_rgba),
                    )
                    if emissive_kwargs or maps_kwargs
                    else trimesh.visual.material.SimpleMaterial(
                        image=Image.fromarray(texture.image_array), diffuse=image_rgba
                    )
                ),
            )
            visual = trimesh.visual.TextureVisuals(uv=flipped_uvs, material=material)
        else:
            # A mesh without uvs takes the mean color of the image
            visual = trimesh.visual.ColorVisuals(
                vertex_colors=np.tile(color_to_rgba(texture.mean_color) * image_rgba, [n_verts, 1])
            )
    elif isinstance(texture, gs.textures.ColorTexture):
        if n_verts is None:
            gs.raise_exception("n_verts is required for color texture.")
        if emissive_kwargs or maps_kwargs:
            # The flat base color applies through a factor, but an image emissive, a normal map or an occlusion map
            # still samples the uvs, so pass them.
            material = pbr_material_factory(baseColorFactor=color_f32_to_u8(texture.color))
            visual = trimesh.visual.TextureVisuals(uv=flipped_uvs, material=material)
        else:
            visual = trimesh.visual.ColorVisuals(vertex_colors=np.tile(np.array(texture.color), [n_verts, 1]))
            assert visual.defined
    else:
        gs.raise_exception("Cannot get texture when generating trimesh visual.")

    return visual


def convex_decompose(mesh, coacd_options):
    # The decomposition of a scaled mesh is the decomposition of the mesh scaled, so the cache is keyed on vertices
    # normalized by the mesh scale and the hulls are rescaled on the way out: every scaled copy of an asset shares a
    # single entry.
    mesh_scale = float(np.linalg.norm(mesh.extents))
    assert not (np.isinf(mesh_scale) or np.isnan(mesh_scale) or mesh_scale <= 0.0)
    cache = get_cvx_cache(mesh.vertices / mesh_scale, mesh.faces, coacd_options)

    # loading pre-computed cache if available
    is_cached_loaded = False
    loaded_cache = cache.load()
    if loaded_cache is not None:
        gs.logger.debug("Convex decomposition file (.cvx) found in cache.")
        mesh_parts = loaded_cache["mesh_parts"]
        cached_mesh_scale = loaded_cache["mesh_scale"]

        # rescale loaded mesh parts
        if not (np.isinf(cached_mesh_scale) or np.isnan(cached_mesh_scale) or cached_mesh_scale <= 0.0):
            rescale_factor = mesh_scale / cached_mesh_scale
            for mesh_part in mesh_parts:
                mesh_part.vertices *= rescale_factor
            is_cached_loaded = True

    if not is_cached_loaded:
        gs.logger.info("Running convex decomposition.")
        mesh = coacd.Mesh(mesh.vertices, mesh.faces)
        args = coacd_options
        result = coacd.run_coacd(
            mesh,
            threshold=args.threshold,
            max_convex_hull=args.max_convex_hull,
            preprocess_mode=args.preprocess_mode,
            preprocess_resolution=args.preprocess_resolution,
            resolution=args.resolution,
            mcts_nodes=args.mcts_nodes,
            mcts_iterations=args.mcts_iterations,
            mcts_max_depth=args.mcts_max_depth,
            pca=args.pca,
            merge=args.merge,
            decimate=args.decimate,
            max_ch_vertex=args.max_ch_vertex,
            extrude=args.extrude,
            extrude_margin=args.extrude_margin,
            apx_mode=args.apx_mode,
            seed=args.seed,
        )
        mesh_parts = []
        for vs, fs in result:
            mesh_parts.append(trimesh.Trimesh(vs, fs))
        cache.save({"mesh_parts": mesh_parts, "mesh_scale": mesh_scale})

    return mesh_parts


# 512 MiB of processed collision geometry. Sized by the geometry footprint actually retained (vertices and faces of
# the cached meshes), so a few large assets or many small ones are both bounded without an arbitrary entry count.
_COLLISION_GEOMS_CACHE = SizeCappedCache(max_bytes=512 * 1024**2)


def postprocess_collision_geoms(
    g_infos,
    decimate,
    decimate_face_num,
    decimate_aggressiveness,
    convexify,
    decompose_error_threshold,
    coacd_options,
    watertighten,
):
    # Convexification / decomposition of a collision mesh (convex hull and coacd decomposition) is the dominant cost of
    # adding a file-based entity, and a scene built from many copies of the same asset would otherwise redo it for every
    # entity. The result is memoized on the geometry of the input collision meshes and on every option / per-geom field
    # that can change the outcome. The processed meshes are immutable (their vertices are only read downstream,
    # alignment is folded into the link frame), so the cached ones are shared across entities, which also collapses
    # their memory footprint. Only fresh g_info dicts are handed back so the caller can re-express the per-geom pose in
    # place without corrupting the template.
    if not g_infos:
        return []

    # Keyed on the vertices themselves rather than matched within a tolerance the way the on-disk caches are: one
    # entry per distinct input keeps every variant of a same topology evictable on its own, which is what bounds the
    # footprint of this cache. Re-exports of one asset are what tolerant matching buys, and they cost nothing here
    # since the expensive steps this memoizes hit their own tolerant on-disk cache anyway.
    key_parts = [
        bool(decimate),
        int(decimate_face_num),
        int(decimate_aggressiveness),
        bool(convexify),
        float(decompose_error_threshold),
        -1 if watertighten is None else int(watertighten),
        coacd_options.model_dump(),
    ]
    for g_info in g_infos:
        mesh = g_info["mesh"]
        geom_type = g_info.get("type")
        sol_params = g_info.get("sol_params")
        key_parts += [
            np.ascontiguousarray(mesh.verts),
            np.ascontiguousarray(mesh.faces),
            -1 if geom_type is None else int(geom_type),
            int(g_info.get("contype", 0)),
            int(g_info.get("conaffinity", 0)),
            *(
                float("nan") if g_info.get(name) is None else float(g_info[name])
                for name in (*gs.options.Geom.model_fields, "density")
            ),
            np.zeros(0) if sol_params is None else np.ascontiguousarray(sol_params, dtype=np.float64),
            np.ascontiguousarray(g_info.get("pos", gu.zero_pos()), dtype=np.float64),
            np.ascontiguousarray(g_info.get("quat", gu.identity_quat()), dtype=np.float64),
        ]
    key = get_hashkey(*key_parts)

    cached = _COLLISION_GEOMS_CACHE.get(key)
    if cached is None:
        # Each geom it returns records in 'sources_idx' the positions of the given geoms it comes from, which hold for
        # any input sharing the key, unlike the other fields of the given geoms that the cached ones carry
        cached = _postprocess_collision_geoms_impl(
            [{**g_info, "sources_idx": (i_g,)} for i_g, g_info in enumerate(g_infos)],
            decimate,
            decimate_face_num,
            decimate_aggressiveness,
            convexify,
            decompose_error_threshold,
            coacd_options,
            watertighten,
        )
        # The normals the geoms built from the cache share are computed on it, the vertex normals from the face
        # normals, so both count in what it holds
        n_bytes = sum(
            g_info["mesh"].verts.nbytes
            + g_info["mesh"].faces.nbytes
            + g_info["mesh"].trimesh.face_normals.nbytes
            + g_info["mesh"].trimesh.vertex_normals.nbytes
            for g_info in cached
        )
        _COLLISION_GEOMS_CACHE.put(key, cached, n_bytes)

    # Hand back per-entity geoms that share the arrays of the cached geometry, and the data derived from it since they
    # have its hash (see 'Mesh.tmesh_hash'), but own their trimesh and surface. This keeps appearance per-entity (each
    # entity gets an independent, e.g. randomized, collision color) while the heavy geometry is computed once.
    result = []
    for g_info in cached:
        template = g_info["mesh"]
        template_tmesh = template.trimesh
        mesh = gs.Mesh(
            mesh=trimesh.Trimesh(
                vertices=template_tmesh.vertices,
                faces=template_tmesh.faces,
                vertex_normals=template_tmesh.vertex_normals,
                process=False,
            ),
            surface=gs.surfaces.Collision(),
            uvs=template.uvs,
            metadata=template.metadata.copy(),
        )
        result.append({**g_info, "mesh": mesh})
    return result


def _close_collision_mesh(mesh: "gs.Mesh", watertighten: int | None) -> "gs.Mesh":
    """Turn a non-convex collision mesh into the surface of solids, as the collision detection of such geoms needs.

    The mesh is split into its sheets of connected faces. The open sheets are closed together by a watertight wrap of
    aggressiveness 'watertighten', which may lose thin features, and are kept as they are if it is 0 or None. A closed
    sheet wound inward lying inside another one bounds a cavity of it, and any other one wound inward is turned outward.
    The solids are then fused into the surface of their union, bridging the cracks between parts meant to touch, within
    a micrometer of their surfaces (see 'mesh_fusion.fuse_meshes'). If the union fails, the whole mesh is wrapped
    instead, unless 'watertighten' is 0 or None.
    """
    from .mesh_fusion import fuse_meshes
    from .watertighten import watertighten_mesh

    tmesh = mesh.trimesh
    name, path = mesh.metadata.get("name"), mesh.metadata.get("mesh_path")
    mesh_descr = (f" '{name}'" if name else "") + (f" ({path})" if path else "")
    cache = MeshCache(
        get_wt_cache_dir(),
        "fuse",
        tmesh.vertices,
        tmesh.faces,
        watertighten,
        FUSE_MAX_GAP_RTOL,
        FUSE_MAX_GAP_ATOL,
        FUSE_CACHE_VERSION,
    )
    payload = cache.load()
    if payload is None:
        # Parts touching along an edge or at a vertex share it once the vertices are welded, so their sheets are split
        # apart there before telling the sheets apart. A face repeating a vertex has no surface, and libigl crashes on
        # it, so such faces are dropped first.
        faces = np.asarray(tmesh.faces, dtype=np.int64)
        faces = faces[(faces != np.roll(faces, 1, axis=1)).all(axis=1)]
        verts, faces, _ = igl.split_nonmanifold(np.asarray(tmesh.vertices), faces)
        _, faces_sheet = igl.facet_components(faces)
        sheets = []
        for i_s in range(faces_sheet.max(initial=-1) + 1):
            verts_idx, sheet_faces = np.unique(faces[faces_sheet == i_s], return_inverse=True)
            sheets.append(trimesh.Trimesh(verts[verts_idx], sheet_faces.reshape((-1, 3)), process=False))
        sheets_is_open = [not (sheet.is_watertight and sheet.is_winding_consistent) for sheet in sheets]
        n_open = sum(sheets_is_open)
        if n_open and not watertighten:
            payload = (verts, faces, 0, False, False)
        else:
            # The open sheets are wrapped together, as an asset broken into many open patches would otherwise take a
            # wrap per patch
            sheets_open = [sheet for sheet, is_open in zip(sheets, sheets_is_open) if is_open]
            sheets = [sheet for sheet, is_open in zip(sheets, sheets_is_open) if not is_open]
            if sheets_open:
                soup = trimesh.util.concatenate(sheets_open)
                sheets.append(
                    trimesh.Trimesh(*watertighten_mesh(soup.vertices, soup.faces, watertighten), process=False)
                )
            solids = [sheet for sheet in sheets if sheet.volume > 0.0]
            for sheet in sheets:
                if sheet.volume > 0.0:
                    continue
                # The cavity belongs to the smallest solid holding a point of it
                holders_idx = [
                    i
                    for i, solid in enumerate(solids)
                    if igl.winding_number(solid.vertices, solid.faces, sheet.vertices[:1])[0] > 0.5
                ]
                if holders_idx:
                    i_h = min(holders_idx, key=lambda i: solids[i].volume)
                    solids[i_h] = trimesh.util.concatenate([solids[i_h], sheet])
                else:
                    sheet.invert()
                    solids.append(sheet)
            size = np.linalg.norm(np.ptp(verts, axis=0))
            max_gap = min(FUSE_MAX_GAP_RTOL * size, FUSE_MAX_GAP_ATOL)
            surface = fuse_meshes([(solid.vertices, solid.faces) for solid in solids], max_gap)
            is_united = surface is not None
            is_wrapped = not is_united and bool(watertighten)
            if is_wrapped:
                surface = watertighten_mesh(verts, faces, watertighten)
            payload = (*(surface or (verts, faces)), n_open, is_wrapped, is_united)
        cache.save(payload)
    verts, faces, n_open, is_wrapped, is_united = payload
    if is_wrapped:
        gs.logger.warning(
            f"The collision mesh{mesh_descr} may lose thin features. Make each of its parts a closed solid whose faces "
            "do not cross each other to keep it exact."
        )
    elif n_open:
        gs.logger.warning(
            f"{n_open} part(s) of the collision mesh{mesh_descr} may lose thin features. Close them to keep them exact."
        )
    if is_united:
        gs.logger.debug(f"Parts of the collision mesh{mesh_descr} fused into one solid.")
    metadata = mesh.metadata | {"united": is_united, "watertightened": bool(n_open) or is_wrapped}
    return gs.Mesh.from_trimesh(
        trimesh.Trimesh(verts, faces, process=False), surface=gs.surfaces.Collision(), metadata=metadata
    )


@nb.jit(nopython=True, cache=True)
def _aabb_connected_components(aabb_mins: np.ndarray, aabb_maxs: np.ndarray, eps: float) -> np.ndarray:
    """Return connected-component roots for axis-aligned bounding boxes overlapping within eps."""
    n = aabb_mins.shape[0]
    parent = np.arange(n, dtype=np.int32)
    # Sweep along the axis with the largest spread so disjoint chains prune in O(n log n).
    axis = 0
    best_span = -1.0
    for k in range(3):
        span = np.max(aabb_maxs[:, k]) - np.min(aabb_mins[:, k])
        if span > best_span:
            best_span = span
            axis = k
    order = np.argsort(aabb_mins[:, axis])
    for ii in range(n):
        u = order[ii]
        u_max_a = aabb_maxs[u, axis] + eps
        for jj in range(ii + 1, n):
            v = order[jj]
            if aabb_mins[v, axis] > u_max_a:
                break
            overlaps = True
            for k in range(3):
                if aabb_mins[u, k] > aabb_maxs[v, k] + eps or aabb_mins[v, k] > aabb_maxs[u, k] + eps:
                    overlaps = False
                    break
            if overlaps:
                ru = u
                while parent[ru] != ru:
                    parent[ru] = parent[parent[ru]]
                    ru = parent[ru]
                rv = v
                while parent[rv] != rv:
                    parent[rv] = parent[parent[rv]]
                    rv = parent[rv]
                if ru != rv:
                    if ru < rv:
                        parent[rv] = ru
                    else:
                        parent[ru] = rv
    for i in range(n):
        r = i
        while parent[r] != r:
            r = parent[r]
        parent[i] = r
    return parent


def _postprocess_collision_geoms_impl(
    g_infos,
    decimate,
    decimate_face_num,
    decimate_aggressiveness,
    convexify,
    decompose_error_threshold,
    coacd_options,
    watertighten,
    _allow_fusion=True,
):
    # Early return if there is no geometry to process
    if not g_infos:
        return []

    # Check whether the geometries are authored, ie they are all watertight and convex, as a cheap proxy
    is_authored = all(
        (tmesh := g_info["mesh"].trimesh).is_winding_consistent and tmesh.is_watertight and tmesh.is_convex
        for g_info in g_infos
    )

    # Weld coincident vertices of non-convex collision meshes onto a separate copy. Formats that store unshared
    # per-face vertices (notably STL) yield a vertex soup whose duplicates differ only by float rounding; the
    # downstream exact dedup at geom build only partially fuses them, leaving a degraded (sliver) mesh that corrupts
    # the SDF. The convex path skips this (the hull / decomposition replaces the surface anyway). The collision mesh
    # may be the very same trimesh as the visual geom, so the weld must not be done in place: only the collision geom
    # is swapped for the welded copy, leaving the visual vertices untouched. Already-shared meshes (OBJ, glTF) weld to
    # no fewer vertices and keep their original geom.
    if not is_authored and not convexify:
        for g_info in g_infos:
            if g_info["type"] != gs.GEOM_TYPE.MESH:
                continue
            tmesh = g_info["mesh"].trimesh
            if tmesh.is_watertight:
                continue
            welded = tmesh.copy()
            welded.merge_vertices()
            if len(welded.vertices) < len(tmesh.vertices):
                g_info["mesh"] = gs.Mesh.from_trimesh(
                    mesh=welded,
                    surface=gs.surfaces.Collision(),
                    metadata=g_info["mesh"].metadata.copy(),
                )

    # Try the repair meshes that seems to be "broken" but not beyond repair.
    # Note that this procedure is only applied if the estimated volume is significantly different before and after
    # repair, to avoid altering the original mesh without actual benefit. Moreover, only duplicate faces are removed,
    # which is less aggressive than `Trimesh.process(validate=True)`.
    if not is_authored:
        for g_info in g_infos:
            mesh = g_info["mesh"]
            tmesh = mesh.trimesh
            if g_info["type"] != gs.GEOM_TYPE.MESH:
                continue
            if tmesh.is_winding_consistent and not tmesh.is_watertight:
                volume_repaired = get_signed_volume(tmesh.vertices, tmesh.faces[tmesh.unique_faces()])
                if abs(volume_repaired) < gs.EPS:
                    continue
                volume = get_signed_volume(tmesh.vertices, tmesh.faces)
                if abs(abs(volume / volume_repaired) - 1.0) > MESH_REPAIR_ERROR_THRESHOLD:
                    gs.logger.info(
                        "Collision mesh is not watertight and has ill-defined volume. It will be repaired by removing "
                        "duplicate faces."
                    )
                    tmesh.update_faces(tmesh.unique_faces())
                    tmesh._cache.clear()
                    tmesh.visual._cache.clear()

    # Check which geometries can be convexified without decomposition
    geoms_must_decompose = [False] * len(g_infos)
    volume_err_max = 0.0
    if not is_authored and convexify:
        for i_g, g_info in enumerate(g_infos):
            mesh = g_info["mesh"]
            tmesh = mesh.trimesh

            # Skip geometries that do not corresponds to mesh or have no enclosed volume
            if g_info["type"] != gs.GEOM_TYPE.MESH:
                continue
            cmesh = convex_hull(tmesh)
            cmesh_volume = get_signed_volume(cmesh.vertices, cmesh.faces)
            if abs(cmesh_volume) < gs.EPS:
                continue

            # Fix mesh temporarily to make volume computation more reliable
            if not tmesh.is_winding_consistent:
                tmesh = tmesh.copy()
                tmesh.process(validate=True)

            # Compute volume approximation error between true geometry and its convex hull conservatively. The volume
            # of a mesh wound inward is negative.
            if not tmesh.is_winding_consistent:
                if not math.isinf(decompose_error_threshold):
                    geoms_must_decompose[i_g] = True
                    volume_err_max = float("inf")
            elif abs(volume := get_signed_volume(tmesh.vertices, tmesh.faces)) > gs.EPS:
                volume_err = abs(cmesh_volume / abs(volume) - 1.0)
                if volume_err > decompose_error_threshold:
                    geoms_must_decompose[i_g] = True
                    volume_err_max = max(volume_err_max, volume_err)
    must_decompose = any(geoms_must_decompose)

    # Fuse collision geoms that share a collision group and contact parameters into one closed surface per consistent
    # sub-group, transforming each sub-mesh into its group's first geom frame so the fused geom keeps that pose. One
    # surface per group exposes the whole-object topology needed to detect enclosure correctly and to estimate wall
    # thickness (which sets the grid SDF cell size, hence collision accuracy), and it is cheaper - fewer vertices to
    # scan and roughly one contact set per link instead of per geom. All geom types can be merged except planes and
    # terrains. On the nonconvex path, sub-groups are systematically fused unless watertightening is disabled; on the
    # convex path, only when one of their members requires decomposition.
    geoms_is_fused = [False] * len(g_infos)
    if (
        _allow_fusion
        and len(g_infos) > 1
        and ((not convexify and watertighten is not None) or (not is_authored and must_decompose))
    ):
        fusion_groups: list[list[int]] = []
        for i, g_info in enumerate(g_infos):
            # Join the first existing sub-group with a matching collision group and contact params, else open a new one.
            if g_info["type"] not in (gs.GEOM_TYPE.PLANE, gs.GEOM_TYPE.TERRAIN):
                for fusion_group in fusion_groups:
                    first_g_info = g_infos[fusion_group[0]]
                    if (
                        first_g_info["type"] not in (gs.GEOM_TYPE.PLANE, gs.GEOM_TYPE.TERRAIN)
                        and all(first_g_info.get(name) == g_info.get(name) for name in ("contype", "conaffinity"))
                        and all(
                            np.allclose(
                                *(np.nan if info.get(name) is None else info[name] for info in (first_g_info, g_info)),
                                equal_nan=True,
                            )
                            # A fused mesh carries one value of each quantity a geom takes from its asset or a
                            # patch (see 'gs.options.Geom'), so geoms differing in any stay separate. A
                            # quantity left unset, or given as None, compares as missing.
                            for name in (*gs.options.Geom.model_fields, "density", "sol_params")
                        )
                    ):
                        fusion_group.append(i)
                        break
                else:
                    fusion_groups.append([i])
            else:
                fusion_groups.append([i])

        # On the convex path, split each contact-parameter sub-group into connected components of overlapping
        # link-space bounding boxes before fusion. Fusing spatially disjoint geoms (such as separate static obstacles
        # on worldbody) inflates the union bounding box that CoACD normalizes its concavity threshold against and
        # starves its convex-hull budget, flattening concave features into convex hulls.
        if convexify:
            split_groups: list[list[int]] = []
            for fusion_group in fusion_groups:
                if len(fusion_group) == 1 or not any(geoms_must_decompose[i] for i in fusion_group):
                    split_groups.append(fusion_group)
                    continue
                n_group = len(fusion_group)
                aabb_mins = np.empty((n_group, 3))
                aabb_maxs = np.empty((n_group, 3))
                for k, i in enumerate(fusion_group):
                    g_info = g_infos[i]
                    verts_link = gu.transform_by_trans_quat(
                        g_info["mesh"].verts,
                        g_info.get("pos", gu.zero_pos()),
                        g_info.get("quat", gu.identity_quat()),
                    )
                    aabb_mins[k] = verts_link.min(axis=0)
                    aabb_maxs[k] = verts_link.max(axis=0)
                roots = _aabb_connected_components(aabb_mins, aabb_maxs, gs.EPS)
                components: dict[int, list[int]] = {}
                for k, root in enumerate(roots.tolist()):
                    components.setdefault(root, []).append(fusion_group[k])
                split_groups.extend(components.values())
            fusion_groups = split_groups

        fused_infos = []
        geoms_is_fused = []
        for fusion_group in fusion_groups:
            if len(fusion_group) == 1 or (convexify and not any(geoms_must_decompose[i] for i in fusion_group)):
                fused_infos.extend(g_infos[i] for i in fusion_group)
                geoms_is_fused.extend([False] * len(fusion_group))
                continue
            first_g_info = g_infos[fusion_group[0]]
            T_first_inv = np.linalg.inv(
                gu.trans_quat_to_T(first_g_info.get("pos", gu.zero_pos()), first_g_info.get("quat", gu.identity_quat()))
            )
            tmeshes = []
            metadata = set(first_g_info["mesh"].metadata.items())
            for i in fusion_group:
                g_info = g_infos[i]
                mesh = g_info["mesh"]
                tmesh = mesh.trimesh
                T_rel = T_first_inv @ gu.trans_quat_to_T(
                    g_info.get("pos", gu.zero_pos()), g_info.get("quat", gu.identity_quat())
                )
                if not np.allclose(T_rel, np.eye(4)):
                    tmesh = tmesh.copy()
                    tmesh.apply_transform(T_rel)
                metadata &= set(mesh.metadata.items())
                tmeshes.append(tmesh)

            tmesh = trimesh.util.concatenate(tmeshes)
            mesh = gs.Mesh.from_trimesh(
                mesh=tmesh, surface=gs.surfaces.Collision(), metadata=dict(metadata) | {"merged": True}
            )
            sources_idx = tuple(i_s for i in fusion_group for i_s in g_infos[i]["sources_idx"])
            fused_infos.append(
                {**first_g_info, **dict(type=gs.GEOM_TYPE.MESH, data=None, mesh=mesh, sources_idx=sources_idx)}
            )
            geoms_is_fused.append(True)
        g_infos = fused_infos

        # A genuinely fused mesh re-enters the pipeline so its convex hull / decomposition is recomputed on the union,
        # without re-running fusion across components whose union AABBs might now enclose a separate geom.
        if convexify and any(geoms_is_fused):
            return _postprocess_collision_geoms_impl(
                g_infos,
                decimate,
                decimate_face_num,
                decimate_aggressiveness,
                convexify,
                decompose_error_threshold,
                coacd_options,
                watertighten,
                _allow_fusion=False,
            )

    # Nonconvex: every mesh geom made of several parts, or not closed, becomes the surface of a solid, which the
    # collision detection of non-convex geoms requires. The convex path skips this, as its hulls replace the surface.
    if not convexify:
        for g_info in g_infos:
            tmesh = g_info["mesh"].trimesh
            if g_info["type"] != gs.GEOM_TYPE.MESH or tmesh.is_convex:
                continue
            # A single solid passes through as it is, while several parts may need to be fused even when each of them
            # is a solid
            faces = np.asarray(tmesh.faces, dtype=np.int64)
            if (
                igl.facet_components(faces)[0] == 1
                and get_solid_surface_defect(tmesh.vertices.view(np.ndarray), faces) is None
            ):
                continue
            g_info["mesh"] = _close_collision_mesh(g_info["mesh"], watertighten)

    if not is_authored and must_decompose:
        if math.isinf(volume_err_max):
            gs.logger.info(
                "Collision mesh has inconsistent winding and 'decompose_error_threshold' != float('inf'). "
                "Falling back to more expensive convex decomposition (see FileMorph options)."
            )
        else:
            gs.logger.info(
                f"Convex hull is not accurate enough for collision detection ({volume_err_max:.3f}). Falling back to "
                "more expensive convex decomposition (see FileMorph options)."
            )
        _g_infos = []
        for g_info in g_infos:
            mesh = g_info["mesh"]
            tmesh = mesh.trimesh
            if g_info["type"] != gs.GEOM_TYPE.MESH:
                volume_err = 0.0
            elif not tmesh.is_winding_consistent:
                volume_err = float("inf")
            elif abs(volume := get_signed_volume(tmesh.vertices, tmesh.faces)) < gs.EPS:
                volume_err = 0.0
            else:
                cmesh = convex_hull(tmesh)
                volume_err = abs(get_signed_volume(cmesh.vertices, cmesh.faces) / abs(volume) - 1.0)
            if volume_err > decompose_error_threshold:  # Note that 'inf' is not larger than 'inf'
                tmeshes = convex_decompose(tmesh, coacd_options)
                meshes = [
                    gs.Mesh.from_trimesh(
                        tmesh, surface=gs.surfaces.Collision(), metadata={**mesh.metadata, "decomposed": True}
                    )
                    for tmesh in tmeshes
                ]
                _g_infos += [{**g_info, **dict(mesh=mesh)} for mesh in meshes]
            else:
                _g_infos.append(g_info)
        g_infos = _g_infos

    # Process of meshes sequentially
    _g_infos = []
    for g_info in g_infos:
        mesh = g_info["mesh"]
        tmesh = mesh.trimesh

        num_faces = len(tmesh.faces)
        if not decimate and num_faces > 5000:
            gs.logger.warning(
                f"At least one of the meshes contain many faces ({num_faces}). Consider setting "
                "'morph.decimate=True' to speed up collision detection and improve numerical stability."
            )
        if decimate and decimate_face_num < 100:
            gs.logger.warning(
                "`decimate_face_num` should be greater than 100 to ensure sufficient geometry details are preserved."
            )

        # Decimation is an independent step applied after watertightening (which runs its own internal QEM): when
        # 'decimate' is requested it simplifies the collision mesh - including a watertighten wrap - down to
        # 'decimate_face_num'. It is gated on the mesh being either above that target or watertight, since decimating
        # a low-poly non-watertight mesh would be unreliable. A closed non-convex mesh uses manifold-preserving QEM so
        # decimation never introduces non-manifold pinches or self-crossings that break the solid surface.
        must_decimate = num_faces > decimate_face_num or tmesh.is_watertight
        if not must_decimate:
            gs.logger.debug(
                "Collision mesh is not watertight. Decimate would be unreliable. Skipping as mesh is already low-poly."
            )

        metadata = mesh.metadata.copy()
        if not convexify and decimate and tmesh.is_watertight and num_faces > decimate_face_num:
            from .watertighten import decimate_mesh

            verts_dec, faces_dec = decimate_mesh(
                tmesh.vertices.view(np.ndarray),
                tmesh.faces.view(np.ndarray),
                target_face_num=decimate_face_num,
                aggressiveness=decimate_aggressiveness,
            )
            if len(faces_dec) < num_faces:
                tmesh = trimesh.Trimesh(verts_dec, faces_dec, process=False)
                metadata["decimated"] = True
            must_decimate = False

        mesh = gs.Mesh.from_trimesh(
            mesh=tmesh,
            convexify=convexify,
            decimate=decimate and must_decimate,
            decimate_face_num=decimate_face_num,
            decimate_aggressiveness=decimate_aggressiveness,
            surface=gs.surfaces.Collision(),
            metadata=metadata,
        )
        _g_infos.append({**g_info, **dict(mesh=mesh)})

    return _g_infos


@lru_cache(maxsize=32)
def _load_trimesh_scene_cached(path, group_by_material, mtime) -> "trimesh.Scene":
    # Parsing a mesh file from disk (read + decode) is by far the dominant cost of adding a file-based entity, and a
    # scene built from many copies of the same asset (e.g. a grid of identical objects) would otherwise re-parse the
    # exact same bytes for every entity. The result is keyed by file modification time so an edited asset is reloaded.
    # The returned scene is treated as an immutable template - callers copy each geometry out before applying scale or
    # surface - so it is never mutated and is safe to share across entities.
    return load_trimesh(path, force="scene", group_material=group_by_material, process=False)


register_cache_clear(_load_trimesh_scene_cached.cache_clear)


class _Asset(serialization.SerializationMixin):
    # The records travel in the metadata of the meshes, which a file holds as values of any class, so each says how
    def export(self, exporting: serialization.Exporting) -> dict:
        return {field.name: exporting.value(getattr(self, field.name), field.type) for field in fields(self)}

    @classmethod
    def load(cls, raw: dict, loading: serialization.Loading) -> "_Asset":
        return cls(**{field.name: loading.value(raw[field.name], field.type) for field in fields(cls)})


@dataclass(frozen=True)
class PrimitiveAsset(_Asset):
    """A geom shaped as a primitive, which a renderer may draw analytically."""

    type: gs.GEOM_TYPE
    """The primitive shape of the geom."""
    data: tuple[float, ...]
    """The parameters of the shape, as the geom states them (see ``RigidGeom.data``): the radius of a sphere, the radius
    and the height of a cylinder or a capsule, the extents of a box, the normal of a plane."""


@dataclass(frozen=True)
class MeshFileAsset(_Asset):
    """A geom loaded from a mesh file read as a whole scene of meshes, such as OBJ, STL, PLY or DAE."""

    file: str
    """The file."""
    geometry: str | None
    """The mesh of the file holding the geom, None for the whole file."""
    scale: tuple[float, float, float]
    """The scale applied to the vertices of the file."""
    is_zup: bool
    """Whether the file states its vertices with the z axis up, those of a y-up file being turned z-up."""


@dataclass(frozen=True)
class GltfAsset(_Asset):
    """A geom loaded from a glTF file, whose vertices are those of its nodes, placed as the file places them."""

    file: str
    """The file."""
    node: int | None
    """The node of the file holding the geom, None for every node."""
    material: int | None
    """The material of the primitives of the geom, None for every material of the node."""
    scale: tuple[float, float, float]
    """The scale applied to the vertices of the file."""
    is_zup: bool
    """Whether the file states its vertices with the z axis up, those of a y-up file being turned z-up."""


@dataclass(frozen=True)
class UsdAsset(_Asset):
    """A geom loaded from a mesh prim of a USD stage."""

    file: str
    """The stage."""
    prim: str
    """The path of the prim, followed by the name of its geometry subset where the geom is one."""
    stretch: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    """The part of the transform of the prim applied to its vertices, the rest placing the geom."""


@dataclass(frozen=True)
class MjcfAsset(_Asset):
    """A geom loaded from a mesh asset of an MJCF file, whose vertices MuJoCo moves into a frame of its own."""

    file: str
    """The mesh file, or the MJCF file for a mesh stated in it."""
    mesh: str
    """The name of the mesh asset."""
    scale: tuple[float, float, float]
    """The scale applied to the vertices of the file, before 'pos' and 'quat' move them."""
    pos: tuple[float, float, float]
    """The position of the frame of the geom among the scaled vertices of the file."""
    quat: tuple[float, float, float, float]
    """The orientation of the frame of the geom among the scaled vertices of the file, the vertices of the geom being
    those of the file expressed in it."""


# What a renderer may load a geom from, the geom of Genesis being the only source of truth for one computed in memory
GeomAsset = PrimitiveAsset | MeshFileAsset | GltfAsset | UsdAsset | MjcfAsset


# Meshes of a file brought to the z-up frame and scaled, kept as long as any mesh built from them lives
_FILE_TMESHES_CACHE = OwnedCache()


def _load_trimesh_geometries(
    path, group_by_material, scale, is_mesh_zup, mtime
) -> "tuple[tuple[str | None, trimesh.Trimesh], ...]":
    """Load the meshes of a file, brought to the z-up frame and scaled, with their names, None for a file of one mesh.

    Their arrays are read-only, the meshes built from them sharing them (see 'Mesh.from_trimesh'), so that writing
    into them raises rather than changing every one of those meshes.
    """
    scene = _load_trimesh_scene_cached(path, group_by_material, mtime)
    geometries = []
    for name, tmesh in scene.geometry.items():
        if not isinstance(tmesh, trimesh.Trimesh):
            gs.raise_exception(f"Mesh type not supported: {path}")
        tmesh = tmesh.copy(include_cache=True)
        if not is_mesh_zup:
            tmesh.apply_transform(Y_UP_TRANSFORM.T)
        tmesh.apply_scale(np.atleast_1d(scale))
        # The transforms leave the normals stored in the file strided, which every trimesh wrapping them would copy back
        # to contiguous (see 'Mesh.from_trimesh' for the cache read)
        face_normals, vertex_normals = tmesh._cache["face_normals"], tmesh._cache["vertex_normals"]
        if face_normals is not None:
            tmesh.face_normals = np.ascontiguousarray(face_normals)
        if vertex_normals is not None:
            tmesh.vertex_normals = np.ascontiguousarray(vertex_normals)
        for array in (tmesh.vertices, tmesh.faces, tmesh._cache["face_normals"], tmesh._cache["vertex_normals"]):
            if array is not None:
                array.flags.writeable = False
        geometries.append((None if len(scene.geometry) == 1 else name, tmesh))
    return tuple(geometries)


def parse_mesh_trimesh(path, group_by_material, scale, is_mesh_zup, surface) -> "list[gs.Mesh]":
    # The meshes of a file are processed once for all the entities instantiating it at one scale, which share them
    key = (path, group_by_material, scale, is_mesh_zup, os.path.getmtime(path))
    geometries = _FILE_TMESHES_CACHE.find(key)
    if geometries is None:
        geometries = _load_trimesh_geometries(*key)
    scale = tuple(np.broadcast_to(scale, 3).tolist())
    meshes = [
        gs.Mesh.from_trimesh(
            mesh=tmesh,
            surface=surface,
            metadata={
                "mesh_path": path,
                "imported_as_zup": is_mesh_zup,
                "asset": MeshFileAsset(path, geometry=name, scale=scale, is_zup=is_mesh_zup),
            },
            share_arrays=True,
        )
        for name, tmesh in geometries
    ]
    for mesh in meshes:
        _FILE_TMESHES_CACHE.own(mesh, key, geometries)
    return meshes


def trimesh_to_mesh(mesh, scale, surface) -> "gs.Mesh":
    return gs.Mesh.from_trimesh(mesh=mesh, scale=scale, surface=surface)


def adjust_alpha_cutoff(alpha_cutoff, alpha_mode):
    if alpha_mode == 0:  # OPAQUE
        return 0.0
    if alpha_mode == 1:  # MASK
        return alpha_cutoff
    return None  # BLEND


def PIL_to_array(image):
    # A paletted image stores indices into its palette, so its texels are the colors those indices stand for
    if isinstance(image, Image.Image) and image.mode == "P":
        image = image.convert("RGBA" if "transparency" in image.info else "RGB")
    return np.array(image)


def tonemapped(image):
    exposure = 0.5
    return (np.clip(np.power(image / 255 * np.power(2, exposure), 1 / 2.2), 0, 1) * 255).astype(np.uint8)


def create_texture(image, factor, encoding):
    if image is not None:
        return gs.textures.ImageTexture(image_array=image, image_color=factor, encoding=encoding)
    if factor is not None:
        return gs.textures.ColorTexture(color=factor)
    return None


def apply_transform(transform, positions, normals=None):
    # Note that here transform's translation is on the bottom row, different from that in Genesis and trimesh.
    transformed_positions = (np.column_stack([positions, np.ones(len(positions))]) @ transform)[:, :3]

    transformed_normals = normals
    if normals is not None:
        lin_mat = transform[:3, :3]
        if not np.allclose(lin_mat, np.identity(3), atol=gs.EPS):  # has rotation or scaling
            # A normal is a covector, so it maps through the cofactor matrix of the linear part, whose rows are the
            # cross products of the other two rows. That matrix sends the cross product of two edges to the cross
            # product of the transformed edges, keeping a normal perpendicular to its own triangle under any scaling.
            cofactor_mat = np.cross(np.roll(lin_mat, -1, axis=0), np.roll(lin_mat, -2, axis=0))
            transformed_normals = normals @ cofactor_mat
            transformed_normals /= np.linalg.norm(transformed_normals, axis=1, keepdims=True)

    return transformed_positions, transformed_normals


def create_frame(
    origin_radius: float = 0.012,
    axis_radius: float = 0.005,
    axis_length: float = 1.0,
    head_radius: float = 0.01,
    head_length: float = 0.03,
    sections: int = 12,
) -> trimesh.Trimesh:
    origin = create_ellipsoid(radii=origin_radius, subdivisions=2)

    # The arrows point along z, then rotate onto x and y
    axes = []
    for body_color, euler in (
        ((0.7, 0.0, 0.0, 1.0), (0.0, 90.0, 0.0)),
        ((0.0, 0.7, 0.0, 1.0), (-90.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.7, 1.0), (0.0, 0.0, 0.0)),
    ):
        axis = create_arrow(
            length=axis_length,
            radius=axis_radius,
            l_ratio=head_length / axis_length,
            r_ratio=head_radius / axis_radius,
            body_color=body_color,
            head_color=(0.7, 0.7, 0.7, 1.0),
            sections=sections,
        )
        axis.vertices = gu.transform_by_R(axis.vertices, gu.euler_to_R(euler))
        axes.append(axis)

    return trimesh.util.concatenate([origin, *axes])


def create_camera_frustum(camera: "Camera", color: np.ndarray | Sequence[float]) -> trimesh.Trimesh:
    # camera
    camera_mesh = load_trimesh(os.path.join(get_assets_dir(), "meshes", "camera", "camera.glb"), force="mesh")
    camera_mesh.visual = camera_mesh.visual.to_color()
    camera_mesh.apply_translation([0.0, 0.0, 1.0])
    camera_mesh.apply_scale(0.05)

    # The frustum, through the boundary of the image between the clipping distances: rays from the pixels along the
    # edges of the image, from its bottom-left corner around it, in pixels from its top-left corner with the rows going
    # down. The rays of a pinhole camera span planes between the corners, those of a fisheye camera bend along each
    # edge, at distances from the camera along each ray.
    width, height = camera.res
    (fx, _, cx), (_, fy, cy), _ = camera.intrinsics
    n_side = 16 if camera.model == "fisheye" else 1
    sides_pos = np.linspace(0.0, 1.0, n_side, endpoint=False)
    sides_end = np.ones_like(sides_pos)
    image_boundary = np.concatenate(
        (
            np.stack((width * sides_pos, height * sides_end), axis=-1),
            np.stack((width * sides_end, height * (1.0 - sides_pos)), axis=-1),
            np.stack((width * (1.0 - sides_pos), 0.0 * sides_end), axis=-1),
            np.stack((0.0 * sides_end, height * sides_pos), axis=-1),
        )
    )
    if camera.model == "fisheye":
        rays, _ = gu.fisheye_pixels_to_rays(image_boundary, (fx, fy, cx, cy), camera.distortion)
    else:
        rays = np.concatenate(((image_boundary - (cx, cy)) / (fx, fy), np.ones((len(image_boundary), 1))), axis=-1)
    # From the frame of the camera of OpenCV to that of the camera, which looks along -z with y up
    rays[:, 1:] *= -1.0
    vertices = np.concatenate((np.zeros((1, 3)), camera.near * rays, camera.far * rays))

    # The side faces of the frustum, between consecutive rays, leaving it open at its near and far ends
    n_boundary = len(image_boundary)
    i_v = 1 + np.arange(n_boundary)
    i_v_next = 1 + (np.arange(n_boundary) + 1) % n_boundary
    faces = np.stack((i_v_next, i_v, i_v + n_boundary, i_v_next + n_boundary), axis=-1)

    # Create the frustum mesh
    frustum_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    frustum_mesh.visual.vertex_colors = np.asarray(color, dtype=np.float32)
    return trimesh.util.concatenate([camera_mesh, frustum_mesh])


def create_tets_mesh(n_tets=1, halfsize=1.0, quats=None, randomize_halfsize=True):
    """
    Create artistic tet-based mesh for rendering particles as tets.
    """
    # create tet-based particles given positions
    vert_per_tet = 12
    face_per_tet = 20
    if quats is None:
        quats = np.tile(gu.random_quaternion(n_tets), [1, vert_per_tet]).reshape(-1, 4)

    if randomize_halfsize:
        halfsize = (
            np.tile(np.random.uniform(0.3, 1.9, size=(n_tets, 1)), [1, vert_per_tet * 3]).reshape(-1, 3) * halfsize
        )
        halfsize = (
            np.tile(np.random.uniform(0.3, 1.9, size=(n_tets * 4, 1)), [1, vert_per_tet // 4 * 3]).reshape(-1, 3)
            * halfsize
        )

    vertices = (
        np.tile(
            np.array(
                [
                    [0.91835, 0.836701, 0.91835],
                    [0.91835, 0.91835, 0.836701],
                    [0.836701, 0.91835, 0.91835],
                    [-0.836701, 0.91835, -0.91835],
                    [-0.91835, 0.836701, -0.91835],
                    [-0.91835, 0.91835, -0.836701],
                    [-0.836701, -0.91835, 0.91835],
                    [-0.91835, -0.836701, 0.91835],
                    [-0.91835, -0.91835, 0.836701],
                    [0.91835, -0.836701, -0.91835],
                    [0.91835, -0.91835, -0.836701],
                    [0.836701, -0.91835, -0.91835],
                ]
            ),
            [n_tets, 1],
        )
        * halfsize
    )
    vertices = gu.transform_by_quat(vertices, quats)

    faces = np.tile(
        np.array(
            [
                [0, 6, 10],
                [11, 8, 4],
                [2, 5, 7],
                [0, 1, 2],
                [3, 4, 5],
                [6, 7, 8],
                [9, 10, 11],
                [0, 10, 9],
                [9, 1, 0],
                [1, 3, 5],
                [5, 2, 1],
                [2, 7, 6],
                [6, 0, 2],
                [4, 8, 7],
                [7, 5, 4],
                [8, 11, 10],
                [10, 6, 8],
                [3, 9, 11],
                [11, 4, 3],
                [1, 9, 3],
            ]
        ),
        [n_tets, 1],
    )
    faces_offset = np.tile(np.arange(0, n_tets).reshape(-1, 1) * vert_per_tet, [1, face_per_tet * 3]).reshape(
        n_tets * face_per_tet, 3
    )
    faces += faces_offset

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    return mesh


def transform_tets_mesh_verts(vertices, positions, zs=None):
    vert_per_tet = 12
    assert len(vertices) == len(positions) * vert_per_tet
    vertices = vertices.reshape(-1, vert_per_tet, 3)
    if zs is not None:
        assert len(zs) == len(positions)
        vertices = gu.transform_by_R(vertices, gu.z_up_to_R(zs))
    return (vertices + positions[:, np.newaxis]).reshape((-1, 3))


@lru_cache(maxsize=32)
def _create_unit_sphere_impl(subdivisions):
    mesh = trimesh.creation.icosphere(radius=1.0, subdivisions=subdivisions)
    vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
    attrs = {"vertex_normals": mesh.vertex_normals.copy(), "face_normals": mesh.face_normals.copy()}
    for data in (vertices, faces, *attrs.values()):
        data.flags.writeable = False
    return vertices, faces, attrs


def create_ellipsoid(
    radii: PositiveVec3FType | float, subdivisions: int = 3, color: UnitIntervalVec4Type | None = (1.0, 1.0, 1.0, 1.0)
) -> trimesh.Trimesh:
    vertices, faces, attrs = _create_unit_sphere_impl(subdivisions=subdivisions)
    vertices = vertices * radii
    # The normal of a surface scaled by 'radii' is scaled by its inverse
    attrs = {name: normals / radii for name, normals in attrs.items()}
    for normals in attrs.values():
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    visual = trimesh.visual.ColorVisuals()
    if color is not None:
        visual._data["vertex_colors"] = np.tile(color_f32_to_u8(color), (len(vertices), 1))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False)
    mesh._cache.id_set()
    mesh._cache.cache.update(attrs)
    return mesh


@lru_cache(maxsize=32)
def _create_unit_cylinder_impl(sections):
    mesh = trimesh.creation.cylinder(radius=1.0, height=1.0, sections=sections)
    vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
    attrs = {"vertex_normals": mesh.vertex_normals.copy(), "face_normals": mesh.face_normals.copy()}
    for data in (vertices, faces, *attrs.values()):
        data.flags.writeable = False
    return vertices, faces, attrs


def create_cylinder(radius, height, sections=None, color=(1.0, 1.0, 1.0, 1.0)):
    vertices, faces, attrs = _create_unit_cylinder_impl(sections=sections)
    vertices = vertices * (radius, radius, height)
    visual = trimesh.visual.ColorVisuals()
    visual._data["vertex_colors"] = np.tile(color_f32_to_u8(color), (len(vertices), 1))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False)
    mesh._cache.id_set()
    mesh._cache.cache.update(attrs)
    return mesh


@lru_cache(maxsize=32)
def _create_unit_capsule_impl(count: tuple[int, int] | None):
    mesh = trimesh.creation.capsule(radius=1.0, height=1.0, count=count)
    vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
    attrs = {"vertex_normals": mesh.vertex_normals.copy(), "face_normals": mesh.face_normals.copy()}
    for data in (vertices, faces, *attrs.values()):
        data.flags.writeable = False
    return vertices, faces, attrs


def create_capsule(
    radius: float,
    height: float,
    count: tuple[int, int] | None = None,
    color: UnitIntervalVec4Type | None = (1.0, 1.0, 1.0, 1.0),
) -> trimesh.Trimesh:
    vertices, faces, attrs = _create_unit_capsule_impl(count=None if count is None else tuple(count))
    # Build from the unit capsule (radius=1, height=1) so trimesh's absolute area filter never drops barrel or polar
    # faces on small capsules. Each vertex lies on the upper (z >= 0.5) or lower (z <= -0.5) hemisphere. Scaling by
    # 'radius' and shifting each hemisphere center to +/-height/2 preserves every face and vertex normal.
    vertices = vertices * radius
    vertices[:, 2] += np.where(vertices[:, 2] >= 0.0, 0.5, -0.5) * (height - radius)
    visual = trimesh.visual.ColorVisuals()
    if color is not None:
        visual._data["vertex_colors"] = np.tile(color_f32_to_u8(color), (len(vertices), 1))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False)
    mesh._cache.id_set()
    mesh._cache.cache.update(attrs)
    return mesh


@lru_cache(maxsize=32)
def _create_unit_cone_impl(sections):
    mesh = trimesh.creation.cone(radius=1.0, height=1.0, sections=sections)
    vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
    attrs = {"vertex_normals": mesh.vertex_normals.copy(), "face_normals": mesh.face_normals.copy()}
    for data in (vertices, faces, *attrs.values()):
        data.flags.writeable = False
    return vertices, faces, attrs


def create_cone(radius, height, sections=None, color=(1.0, 1.0, 1.0, 1.0)):
    vertices, faces, attrs = _create_unit_cone_impl(sections=sections)
    vertices = vertices * (radius, radius, height)
    for name, normals in attrs.items():
        normals = normals / (radius, radius, height)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        attrs[name] = normals
    visual = trimesh.visual.ColorVisuals()
    visual._data["vertex_colors"] = np.tile(color_f32_to_u8(color), (len(vertices), 1))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False)
    mesh._cache.id_set()
    mesh._cache.cache.update(attrs)
    return mesh


def create_arrow(
    length=1.0,
    radius=0.02,
    l_ratio=0.25,
    r_ratio=1.5,
    body_color=(1.0, 1.0, 1.0, 1.0),
    head_color=(1.0, 1.0, 1.0, 1.0),
    sections=12,
):
    r_head = radius * r_ratio
    r_body = radius
    l_head = length * l_ratio
    l_body = length - l_head

    head = create_cone(r_head, l_head, sections=sections, color=head_color)
    body = create_cylinder(r_body, l_body, sections=sections, color=body_color)
    face_normals = np.vstack((body._cache["face_normals"], head._cache["face_normals"]))
    face_normals.flags.writeable = False
    head._data["vertices"] += np.array([0.0, 0.0, l_body])
    body._data["vertices"] += np.array([0.0, 0.0, l_body / 2])

    vertices = np.vstack((body.vertices, head.vertices))
    faces = np.vstack((body.faces, head.faces + len(body.vertices)))
    visual = trimesh.visual.ColorVisuals()
    visual._data["vertex_colors"] = np.vstack((body.visual.vertex_colors, head.visual.vertex_colors))

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False)
    mesh._cache.id_set()
    mesh._cache.cache["face_normals"] = face_normals
    return mesh


ARROW_HEAD_RADIUS_RATIO = 2.0
ARROW_HEAD_LENGTH_RATIO = 6.0


@lru_cache(maxsize=32)
def _create_circular_arrow_template(
    arc_angle=1.55 * np.pi,
    head_r_ratio=ARROW_HEAD_RADIUS_RATIO,
    head_l_ratio=ARROW_HEAD_LENGTH_RATIO,
    arc_sections=32,
    tube_sections=12,
):
    """Build unit-ring / unit-tube-radius vertex components and faces for a CCW circular arrow around +Z.

    The open gap between the arrowhead tip and the tube tail is centered on local +X so two orthogonal rings whose
    reference directions are swapped never intersect.
    """
    theta_start = 0.16 * np.pi
    theta_end = theta_start + arc_angle
    thetas = np.linspace(theta_start, theta_end, arc_sections + 1)
    phis = np.linspace(0.0, 2.0 * np.pi, tube_sections, endpoint=False)
    cos_t, sin_t = np.cos(thetas)[:, None], np.sin(thetas)[:, None]
    cos_p, sin_p = np.cos(phis)[None, :], np.sin(phis)[None, :]

    ring_centers_tube = np.broadcast_to(
        np.stack((cos_t, sin_t, np.zeros_like(cos_t)), axis=-1), (len(thetas), tube_sections, 3)
    ).reshape((-1, 3))
    tube_offsets_tube = np.stack(
        (cos_p * cos_t, cos_p * sin_t, np.broadcast_to(sin_p, (len(thetas), tube_sections))), axis=-1
    ).reshape((-1, 3))

    i_ring = np.arange(arc_sections)[:, None]
    i_seg = np.arange(tube_sections)[None, :]
    i_seg_next = (i_seg + 1) % tube_sections
    v00 = i_ring * tube_sections + i_seg
    v10 = (i_ring + 1) * tube_sections + i_seg
    v11 = (i_ring + 1) * tube_sections + i_seg_next
    v01 = i_ring * tube_sections + i_seg_next
    tube_faces = np.concatenate(
        (np.stack((v00, v10, v11), axis=-1).reshape((-1, 3)), np.stack((v00, v11, v01), axis=-1).reshape((-1, 3))),
        axis=0,
    )

    # Cap the start of the tube at theta_start; the end meets the base of the arrowhead cone
    cap_center_idx = len(ring_centers_tube)
    cap_faces = np.stack(
        (
            np.full(tube_sections, cap_center_idx),
            np.arange(tube_sections),
            (np.arange(tube_sections) + 1) % tube_sections,
        ),
        axis=-1,
    )
    body_centers = np.vstack((ring_centers_tube, ((np.cos(theta_start), np.sin(theta_start), 0.0),)))
    body_offsets = np.vstack((tube_offsets_tube, ((0.0, 0.0, 0.0),)))
    body_faces = np.vstack((tube_faces, cap_faces))

    # Place the arrowhead cone at theta_end pointing along the counterclockwise tangent
    cone_verts, cone_faces, _ = _create_unit_cone_impl(sections=tube_sections)
    cone_verts = cone_verts * (head_r_ratio, head_r_ratio, head_l_ratio)
    cos_end, sin_end = np.cos(theta_end), np.sin(theta_end)
    R_head = np.array(
        (
            (0.0, cos_end, -sin_end),
            (0.0, sin_end, cos_end),
            (1.0, 0.0, 0.0),
        )
    )
    head_centers = np.broadcast_to(np.array((cos_end, sin_end, 0.0)), (len(cone_verts), 3))
    head_offsets = cone_verts @ R_head.T

    ring_centers = np.vstack((body_centers, head_centers))
    tube_offsets = np.vstack((body_offsets, head_offsets))
    faces = np.vstack((body_faces, cone_faces + len(body_centers)))
    for data in (ring_centers, tube_offsets, faces):
        data.flags.writeable = False
    return ring_centers, tube_offsets, faces


def create_circular_arrow(
    radius=1.0,
    tube_radius=0.02,
    arc_angle=1.55 * np.pi,
    head_r_ratio=ARROW_HEAD_RADIUS_RATIO,
    head_l_ratio=ARROW_HEAD_LENGTH_RATIO,
    color=(1.0, 1.0, 1.0, 1.0),
    arc_sections=32,
    tube_sections=12,
):
    """Create a circular arrow revolving counterclockwise around +Z in the XY plane (right-hand rule)."""
    ring_centers, tube_offsets, faces = _create_circular_arrow_template(
        arc_angle=arc_angle,
        head_r_ratio=head_r_ratio,
        head_l_ratio=head_l_ratio,
        arc_sections=arc_sections,
        tube_sections=tube_sections,
    )
    vertices = radius * ring_centers + tube_radius * tube_offsets
    visual = trimesh.visual.ColorVisuals(vertex_colors=np.tile(color_f32_to_u8(color), (len(vertices), 1)))
    return trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False)


def transform_arrows_verts(starts, vecs, radii, is_active=None):
    """Build batched world vertices and faces for straight arrows with length-independent arrowheads.

    Parameters
    ----------
    starts : np.ndarray, shape (n_envs, n_arrows, 3)
        Start positions of the arrows.
    vecs : np.ndarray, shape (n_envs, n_arrows, 3)
        Vectors from the start to the tip of each arrow.
    radii : np.ndarray, shape (n_envs, n_arrows)
        Shaft cross-section radii in meters.
    is_active : np.ndarray | None, shape (n_envs, n_arrows)
        Optional boolean activity mask. Inactive or zero-length arrows are placed out of sight.
    """
    cyl_verts_unit, cyl_faces_unit, _ = _create_unit_cylinder_impl(sections=12)
    cone_verts_unit, cone_faces_unit, _ = _create_unit_cone_impl(sections=12)
    cyl_verts_unit = cyl_verts_unit + (0.0, 0.0, 0.5)

    n_envs, n_arrows = starts.shape[:2]
    l_head = ARROW_HEAD_LENGTH_RATIO * radii
    r_head = ARROW_HEAD_RADIUS_RATIO * radii
    lengths = np.linalg.norm(vecs, axis=-1)
    # Hide arrows whose shaft is shorter than their diameter, head included
    active = lengths > np.maximum(2.0 * radii, gs.EPS)
    if is_active is not None:
        active = active & is_active

    # Collapse inactive arrows to zero size at an active arrow's start so bounds and centroids stay invariant to
    # buffer padding; move to nowhere only when the whole environment has no active arrows.
    l_body_g = np.where(active, lengths, 0.0)
    l_head_g = np.where(active, l_head, 0.0)
    r_body_g = np.where(active, radii, 0.0)
    r_head_g = np.where(active, r_head, 0.0)
    fallback_pos = np.where(
        active.any(axis=1)[:, None],
        starts[np.arange(n_envs), np.argmax(active, axis=1)],
        gu.nowhere(),
    )
    starts_g = np.where(active[..., None], starts, fallback_pos[:, None, :])
    R = gu.z_up_to_R(vecs)
    RT = R.swapaxes(-1, -2)

    body_scale = np.stack((r_body_g, r_body_g, l_body_g), axis=-1)
    body_local = body_scale[..., None, :] * cyl_verts_unit

    head_scale_xyz = np.stack((r_head_g, r_head_g, l_head_g), axis=-1)
    head_local = head_scale_xyz[..., None, :] * cone_verts_unit
    head_local[..., 2] += l_body_g[..., None]

    arrow_local = np.concatenate((body_local, head_local), axis=-2)
    verts = (arrow_local @ RT + starts_g[..., None, :]).reshape((n_envs, -1, 3))

    n_cyl = len(cyl_verts_unit)
    n_verts_arrow = n_cyl + len(cone_verts_unit)
    arrow_faces_unit = np.vstack((cyl_faces_unit, cone_faces_unit + n_cyl))
    offsets = (np.arange(n_arrows) * n_verts_arrow)[:, None, None]
    faces = (arrow_faces_unit[None] + offsets).reshape((-1, 3))
    return verts, faces


def transform_circular_arrows_verts(centers, vecs, radii, is_active=None, up=None):
    """Build batched world vertices and faces for circular arrows and their axis cylinders.

    Parameters
    ----------
    centers : np.ndarray, shape (n_envs, n_arrows, 3)
        Center positions of the circular arrows.
    vecs : np.ndarray, shape (n_envs, n_arrows, 3)
        Axis vectors whose norm gives each ring radius.
    radii : np.ndarray, shape (n_envs, n_arrows)
        Tube cross-section radii in meters (clamped at 0.15 * ring_radius for very small rings).
    is_active : np.ndarray | None, shape (n_envs, n_arrows)
        Optional boolean activity mask. Inactive or zero-length arrows are placed out of sight.
    up : np.ndarray | None, shape (n_envs, n_arrows, 3)
        Optional reference direction placing the open gap along ``up x vec`` (falls back to default basis when zero or
        collinear with ``vec``).
    """
    ring_centers, tube_offsets, ring_faces_unit = _create_circular_arrow_template()
    axis_verts_unit, axis_faces_unit, _ = _create_unit_cylinder_impl(sections=12)

    n_envs, n_arrows = centers.shape[:2]
    norms = np.linalg.norm(vecs, axis=-1)
    # Hide rings whose radius is smaller than their tube diameter, head and axis included
    active = norms > np.maximum(2.0 * radii, gs.EPS)
    if is_active is not None:
        active = active & is_active

    r_eff = np.minimum(radii, 0.15 * norms)
    # Collapse inactive arrows to zero size at an active arrow's center so bounds and centroids stay invariant to
    # buffer padding; move to nowhere only when the whole environment has no active arrows.
    norms_g = np.where(active, norms, 0.0)
    r_g = np.where(active, r_eff, 0.0)
    fallback_pos = np.where(
        active.any(axis=1)[:, None],
        centers[np.arange(n_envs), np.argmax(active, axis=1)],
        gu.nowhere(),
    )
    centers_g = np.where(active[..., None], centers, fallback_pos[:, None, :])
    R = gu.z_up_to_R(vecs)
    if up is not None:
        vecs_unit = vecs / np.maximum(norms[..., None], gs.EPS)
        has_up = np.linalg.norm(np.cross(up, vecs_unit), axis=-1) > gs.EPS
        if has_up.any():
            R_up = gu.z_up_to_R(vecs, up=up)
            R = np.where(has_up[..., None, None], R_up, R)
    RT = R.swapaxes(-1, -2)

    ring_local = norms_g[..., None, None] * ring_centers + r_g[..., None, None] * tube_offsets
    ring_verts = (ring_local @ RT + centers_g[..., None, :]).reshape((n_envs, -1, 3))

    axis_scale = np.stack((0.6 * r_g, 0.6 * r_g, 2.0 * norms_g), axis=-1)
    axis_local = axis_scale[..., None, :] * axis_verts_unit
    axis_verts = (axis_local @ RT + centers_g[..., None, :]).reshape((n_envs, -1, 3))

    arrow_idx = np.arange(n_arrows)[:, None, None]
    ring_faces = (ring_faces_unit[None] + arrow_idx * len(ring_centers)).reshape((-1, 3))
    axis_faces = (axis_faces_unit[None] + arrow_idx * len(axis_verts_unit)).reshape((-1, 3))
    return ring_verts, axis_verts, ring_faces, axis_faces


def create_line(start, end, radius=0.002, color=(1.0, 1.0, 1.0, 1.0), sections=12):
    vec = end - start
    length = np.linalg.norm(vec)
    mesh = create_cylinder(radius, length, sections, color)  # along z-axis
    mesh._data["vertices"][:, -1] += length / 2.0
    mesh.vertices = gu.transform_by_trans_R(mesh._data["vertices"], start, gu.z_up_to_R(vec))
    return mesh


@lru_cache(maxsize=1)
def _create_unit_box_impl():
    mesh = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
    attrs = {"vertex_normals": mesh.vertex_normals.copy(), "face_normals": mesh.face_normals.copy()}
    for data in (vertices, faces, *attrs.values()):
        data.flags.writeable = False
    return vertices, faces, attrs


def create_box(extents=None, color=(1.0, 1.0, 1.0, 1.0), bounds=None, wireframe=False, wireframe_radius=0.002):
    if bounds is not None:
        bounds = np.asarray(bounds)
        extents = bounds[1] - bounds[0]
        pos = bounds.mean(axis=0)
    elif extents is not None:
        extents = np.asarray(extents)
        pos = np.zeros(3)
    else:
        gs.raise_exception("Neither `extents` nor `bounds` is provided.")

    if wireframe:
        box_vertices = np.asarray(
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ]
        )
        box_vertices = box_vertices * extents + pos
        box_edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]

        n_verts = 0
        vertices, faces, attrs = [], [], {}
        for v_start, v_end in box_edges:
            p_start, p_end = box_vertices[v_start], box_vertices[v_end]
            vec = p_end - p_start
            length = np.linalg.norm(vec)

            line_vertices, line_faces, line_attrs = _create_unit_cylinder_impl(sections=12)
            line_vertices = line_vertices * (wireframe_radius, wireframe_radius, length)
            line_vertices[:, -1] += length / 2.0
            line_vertices = gu.transform_by_trans_R(line_vertices, p_start, gu.z_up_to_R(vec))

            vertices.append(line_vertices)
            faces.append(line_faces + n_verts)
            for name, value in line_attrs.items():
                attrs.setdefault(name, []).append(value)
            n_verts += len(line_vertices)

        for vertex in box_vertices:
            sphere_vertices, sphere_faces, sphere_attrs = _create_unit_sphere_impl(subdivisions=3)

            vertices.append(sphere_vertices * wireframe_radius + vertex)
            faces.append(sphere_faces + n_verts)
            for name, value in sphere_attrs.items():
                attrs.setdefault(name, []).append(value)
            n_verts += len(sphere_vertices)

        vertices = np.concatenate(vertices)
        faces = np.concatenate(faces)
        for name, values in attrs.items():
            attrs[name] = np.concatenate(values)
    else:
        vertices, faces, attrs = _create_unit_box_impl()
        vertices = vertices * extents + pos

    visual = trimesh.visual.ColorVisuals()
    visual._data["vertex_colors"] = np.tile(color_f32_to_u8(color), (len(vertices), 1))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False)
    mesh._cache.id_set()
    mesh._cache.cache.update(attrs)

    return mesh


def create_plane(
    normal=(0.0, 0.0, 1.0),
    plane_size=(1e3, 1e3),
    tile_size=(1, 1),
    color_or_texture=DEFAULT_PLANE_TEXTURE_PATH,
    double_sided=False,
):
    if isinstance(color_or_texture, str):
        color, texture_path = None, color_or_texture
    else:
        color, texture_path = color_or_texture, None

    thickness = 1e-2  # for safety
    mesh = trimesh.creation.box(extents=[plane_size[0], plane_size[1], thickness])
    mesh.vertices[:, 2] -= thickness / 2
    mesh.vertices = gu.transform_by_R(mesh.vertices, gu.z_up_to_R(np.asarray(normal, dtype=np.float32)))

    # Grid of vertices spanning the plane, split in cells no larger than PLANE_MAX_CELL_SIZE (see its definition)
    n_cells_x, n_cells_y = (math.ceil(size / PLANE_MAX_CELL_SIZE) for size in plane_size)
    verts_x = np.linspace(-0.5 * plane_size[0], 0.5 * plane_size[0], n_cells_x + 1)
    verts_y = np.linspace(-0.5 * plane_size[1], 0.5 * plane_size[1], n_cells_y + 1)
    verts = np.zeros((n_cells_x + 1, n_cells_y + 1, 3), dtype=np.float32)
    verts[..., 0], verts[..., 1] = np.meshgrid(verts_x, verts_y, indexing="ij")
    verts = verts.reshape((-1, 3))
    verts_idx = np.arange(len(verts), dtype=np.int32).reshape((n_cells_x + 1, n_cells_y + 1))
    v00, v10, v11, v01 = verts_idx[:-1, :-1], verts_idx[1:, :-1], verts_idx[1:, 1:], verts_idx[:-1, 1:]
    faces = np.stack((np.stack((v00, v10, v11), axis=-1), np.stack((v00, v11, v01), axis=-1)), axis=-2).reshape((-1, 3))

    if double_sided:
        # Add reversed faces for back-facing visibility
        faces = np.vstack([faces, faces[:, ::-1]])

    vmesh = trimesh.Trimesh(verts, faces, process=False)
    # Align visual surface with the collision top face, both at z=0 in link-local frame, so morph.pos specifies
    # the actual rendered surface position.
    vmesh.vertices = gu.transform_by_R(vmesh.vertices, gu.z_up_to_R(np.asarray(normal, dtype=np.float32)))

    if texture_path is not None:
        # One texture tile per 'tile_size', counted from the corner of the plane. The back faces share the vertices.
        uv_coords = (verts[:, :2] - verts[0, :2]) / tile_size
        vmesh.visual = trimesh.visual.TextureVisuals(
            uv=uv_coords,
            material=trimesh.visual.material.SimpleMaterial(
                image=Image.open(get_asset_path(texture_path)),
            ),
        )
    else:
        vmesh.visual = trimesh.visual.ColorVisuals(
            vertex_colors=np.tile(np.asarray(color, dtype=np.float32), (len(vmesh.vertices), 1))
        )

    return vmesh, mesh


def generate_tetgen_config_from_morph(morph):
    if not isinstance(morph, gs.options.morphs.TetGenMixin):
        raise TypeError(
            "Expected an instance of a class that inherits from TetGenMixin, but got an instance of "
            f"{type(morph).name}."
        )
    return dict(
        order=morph.order,
        mindihedral=morph.mindihedral,
        minratio=morph.minratio,
        nobisect=morph.nobisect,
        quality=morph.quality,
        maxvolume=morph.maxvolume,
        verbose=morph.verbose,
    )


def make_tetgen_switches(cfg):
    """Build a TetGen switches string from a config dict."""
    flags = ["p"]

    if cfg.get("quality", True):
        r = cfg.get("minratio", 1.1)
        di = cfg.get("mindihedral", 10)
        flags.append(f"q{r}/{di}")

    a = cfg.get("maxvolume", -1.0)
    if a > 0:
        flags.append(f"a{a}")

    o = cfg.get("order", 1)
    if o != 1:
        flags.append(f"o{o}")

    if cfg.get("nobisect", False):
        flags.append("Y")

    v = cfg.get("verbose", 0)
    if v > 0:
        flags.append("V" * v)

    return "".join(flags)


def merge_submeshes(verts_list, faces_list):
    """Concatenate sub-meshes into a single mesh, welding vertices that share a position.

    Welding covers both duplicated vertices within a sub-mesh (e.g. texture-seam splits) and vertices shared across
    sub-meshes, so that downstream consumers (e.g. tetrahedralization) see one connected surface.

    Parameters
    ----------
    verts_list : list of np.ndarray
        Per-sub-mesh vertex arrays with shape (n_verts, 3).
    faces_list : list of np.ndarray
        Per-sub-mesh face arrays with shape (n_faces, 3), indexing into the matching vertex array.

    Returns
    -------
    verts : np.ndarray
        Welded vertices, ordered by first occurrence in the concatenated input.
    faces : np.ndarray
        Concatenated faces, re-indexed against the welded vertices.
    verts_maps : list of np.ndarray
        For each sub-mesh, the map from its local vertex indices to indices into the welded vertices.
    """
    submeshes_offset = (0, *np.cumsum([len(verts) for verts in verts_list]))
    stacked_verts = np.concatenate(verts_list, axis=0)
    stacked_faces = np.concatenate([faces + offset for faces, offset in zip(faces_list, submeshes_offset)], axis=0)

    # Weld by quantized position (see VERT_WELD_QUANTIZE_FACTOR). int64 is required: quantized metre-scale
    # coordinates overflow int32.
    quantized = np.round(stacked_verts / VERT_WELD_QUANTIZE_FACTOR).astype(np.int64)
    _, unique_idx, remap, _ = unique_rows(quantized)
    # The groups come ordered by quantized position; rank the first-occurrence indices to restore input order instead.
    rank = np.empty(len(unique_idx), dtype=gs.np_int)
    rank[np.argsort(unique_idx)] = np.arange(len(unique_idx))
    remap = rank[remap]

    verts = stacked_verts[np.sort(unique_idx)]
    faces = remap[stacked_faces]
    verts_maps = [remap[start:end] for start, end in zip(submeshes_offset, submeshes_offset[1:])]
    return verts, faces, verts_maps


def tetrahedralize_mesh(mesh, tet_cfg):
    tet = tetgen.TetGen(mesh.vertices.astype(np.float64, copy=False), mesh.faces.astype(np.int32, copy=False))

    # Build and apply the switches string directly, since
    # the Python wrapper sometimes ignores certain kwargs
    # (e.g. maxvolume). See: https://github.com/pyvista/tetgen/issues/24
    verts, elems, *_ = tet.tetrahedralize(switches=make_tetgen_switches(tet_cfg))

    return verts, elems


def check_exr_compression(exr_path):
    exr_file = OpenEXR.InputFile(exr_path)
    exr_header = exr_file.header()
    if exr_header["compression"].v > Imath.Compression.PIZ_COMPRESSION:
        new_exr_path = get_exr_path(exr_path)
        if os.path.exists(new_exr_path):
            gs.logger.info(f"Assets of fixed compression detected and used: {new_exr_path}.")
        else:
            gs.logger.warning(
                f"EXR image {exr_path}'s compression type {exr_header['compression']} is not supported. "
                f"Converting to compression type ZIP_COMPRESSION and saving to {new_exr_path}."
            )

            channel_data = {channel: exr_file.channel(channel) for channel in exr_header["channels"]}
            exr_header["compression"] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)

            os.makedirs(os.path.dirname(new_exr_path), exist_ok=True)
            new_exr_file = OpenEXR.OutputFile(new_exr_path, exr_header)
            new_exr_file.writePixels(channel_data)
            new_exr_file.close()

        exr_path = new_exr_path

    exr_file.close()
    return exr_path


# Sparse narrow-band SDF tile layout (6^3 interior centers per 8^3 padded tile) and coarse grid downsampling stride
SDF_TILE_INNER = 6
SDF_TILE_SIZE = SDF_TILE_INNER + 2
SDF_TILE_VOL = SDF_TILE_SIZE**3
SDF_COARSE_STRIDE = 4
# Half-width of the full-resolution narrow band in units of the maximum voxel spacing
SDF_NARROW_BAND_CELLS = 4.0


@nb.jit(nopython=True, cache=True)
def pack_sparse_bspline_grid(
    values: np.ndarray, cell_size: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prefilter an SDF grid and pack active narrow-band 8^3 tiles and a coarse far-field fallback grid.

    Computes 3D interpolating quadratic B-spline coefficients via three separable tridiagonal solves, where every
    interior node satisfies ``(1/8) c[i-1] + (6/8) c[i] + (1/8) c[i+1] = values[i]`` with ``c[0] = values[0]`` and
    ``c[N-1] = values[N-1]``. Linear fields are reproduced identically and smooth fields achieve O(h^3) value accuracy
    with a conservative C1 gradient.

    Returns
    -------
    tile_idx : np.ndarray
        Flat per-tile offset into ``tiles_coeff`` (in elements, multiple of ``SDF_TILE_VOL``), -1 outside the narrow
        band with positive SDF, or -2 outside the narrow band deep inside the solid (negative SDF).
    tiles_coeff : np.ndarray
        Flattened quadratic B-spline coefficients of all active narrow-band 8^3 tiles.
    tiles_min_coeff : np.ndarray
        Minimum B-spline coefficient of each active tile, giving an exact lower bound on every B-spline evaluation in it.
    coarse_val : np.ndarray
        Flattened trilinearly sampled far-field grid at stride ``SDF_COARSE_STRIDE``.
    """
    res = np.array(values.shape)
    tile_res = (res + SDF_TILE_INNER - 1) // SDF_TILE_INNER
    coarse_res = np.maximum(2, (res - 1) // SDF_COARSE_STRIDE + 1)

    # Trilinearly sample the grid onto a coarser far-field fallback spanning the exact same index range [0, R - 1]
    c_max = int(np.max(coarse_res))
    c_base = np.empty((3, c_max), dtype=np.int64)
    c_frac = np.empty((3, c_max), dtype=np.float64)
    for axis in range(3):
        n_src, n_dst = res[axis], coarse_res[axis]
        coords = np.linspace(0.0, n_src - 1, n_dst)
        b = np.minimum(np.floor(coords).astype(np.int64), max(n_src - 2, 0))
        c_base[axis, :n_dst] = b
        c_frac[axis, :n_dst] = coords - b

    coarse_val = np.empty(int(np.prod(coarse_res)), dtype=values.dtype)
    i_out = 0
    for ix in range(coarse_res[0]):
        x0 = c_base[0, ix]
        x1 = min(x0 + 1, res[0] - 1)
        wx1 = c_frac[0, ix]
        wx0 = 1.0 - wx1
        for iy in range(coarse_res[1]):
            y0 = c_base[1, iy]
            y1 = min(y0 + 1, res[1] - 1)
            wy1 = c_frac[1, iy]
            wy0 = 1.0 - wy1
            w00, w01, w10, w11 = wx0 * wy0, wx0 * wy1, wx1 * wy0, wx1 * wy1
            for iz in range(coarse_res[2]):
                z0 = c_base[2, iz]
                z1 = min(z0 + 1, res[2] - 1)
                wz1 = c_frac[2, iz]
                v0 = (
                    w00 * values[x0, y0, z0]
                    + w01 * values[x0, y1, z0]
                    + w10 * values[x1, y0, z0]
                    + w11 * values[x1, y1, z0]
                )
                v1 = (
                    w00 * values[x0, y0, z1]
                    + w01 * values[x0, y1, z1]
                    + w10 * values[x1, y0, z1]
                    + w11 * values[x1, y1, z1]
                )
                coarse_val[i_out] = (1.0 - wz1) * v0 + wz1 * v1
                i_out += 1

    tile_idx = np.full(int(np.prod(tile_res)), -1, dtype=np.int32)
    if np.any(res < 3):
        return tile_idx, np.empty(0, dtype=values.dtype), np.empty(0, dtype=values.dtype), coarse_val

    # Separable Toeplitz tridiagonal prefilter (1/8, 6/8, 1/8); one O(max_n) factorization serves all three axes
    n_max = int(np.max(res))
    c_prime = np.zeros(n_max, dtype=np.float64)
    inv_denom = np.ones(n_max, dtype=np.float64)
    for i in range(1, n_max - 1):
        inv_d = 1.0 / (0.75 - 0.125 * c_prime[i - 1])
        inv_denom[i] = inv_d
        c_prime[i] = 0.125 * inv_d

    coeff = values.astype(np.float64)
    for ix in range(1, res[0] - 1):
        inv_d = inv_denom[ix]
        for iy in range(res[1]):
            for iz in range(res[2]):
                coeff[ix, iy, iz] = (coeff[ix, iy, iz] - 0.125 * coeff[ix - 1, iy, iz]) * inv_d
    for ix in range(res[0] - 2, 0, -1):
        cp = c_prime[ix]
        for iy in range(res[1]):
            for iz in range(res[2]):
                coeff[ix, iy, iz] -= cp * coeff[ix + 1, iy, iz]

    for ix in range(res[0]):
        for iy in range(1, res[1] - 1):
            inv_d = inv_denom[iy]
            for iz in range(res[2]):
                coeff[ix, iy, iz] = (coeff[ix, iy, iz] - 0.125 * coeff[ix, iy - 1, iz]) * inv_d
        for iy in range(res[1] - 2, 0, -1):
            cp = c_prime[iy]
            for iz in range(res[2]):
                coeff[ix, iy, iz] -= cp * coeff[ix, iy + 1, iz]

    for ix in range(res[0]):
        for iy in range(res[1]):
            for iz in range(1, res[2] - 1):
                coeff[ix, iy, iz] = (coeff[ix, iy, iz] - 0.125 * coeff[ix, iy, iz - 1]) * inv_denom[iz]
            for iz in range(res[2] - 2, 0, -1):
                coeff[ix, iy, iz] -= c_prime[iz] * coeff[ix, iy, iz + 1]

    # Identify active narrow-band 8^3 tiles (6^3 interior + 1-voxel halo on each side, edge-clamped at grid bounds)
    band = SDF_NARROW_BAND_CELLS * np.max(cell_size)
    n_active = 0
    for tx in range(tile_res[0]):
        x_lo, x_hi = max(tx * SDF_TILE_INNER - 1, 0), min(tx * SDF_TILE_INNER + SDF_TILE_SIZE - 1, res[0])
        for ty in range(tile_res[1]):
            y_lo, y_hi = max(ty * SDF_TILE_INNER - 1, 0), min(ty * SDF_TILE_INNER + SDF_TILE_SIZE - 1, res[1])
            for tz in range(tile_res[2]):
                z_lo, z_hi = max(tz * SDF_TILE_INNER - 1, 0), min(tz * SDF_TILE_INNER + SDF_TILE_SIZE - 1, res[2])
                is_active = False
                has_neg = False
                for gx in range(x_lo, x_hi):
                    for gy in range(y_lo, y_hi):
                        for gz in range(z_lo, z_hi):
                            val_g = values[gx, gy, gz]
                            if abs(val_g) <= band:
                                is_active = True
                                break
                            if val_g < 0.0:
                                has_neg = True
                        if is_active:
                            break
                    if is_active:
                        break
                if is_active:
                    tile_idx[(tx * tile_res[1] + ty) * tile_res[2] + tz] = n_active * SDF_TILE_VOL
                    n_active += 1
                elif has_neg:
                    tile_idx[(tx * tile_res[1] + ty) * tile_res[2] + tz] = -2

    # When the dense B-spline coefficient grid is no larger than the active 8^3 tiles (typical for <= 48^3 grids,
    # where tile halos and 6-voxel padding bloat storage ~3x), store it directly so queries skip tile indirection and
    # stay L1-resident. An empty tile_idx array signals dense layout to SDF.__init__.
    if int(np.prod(res)) <= n_active * SDF_TILE_VOL:
        return (
            np.empty(0, dtype=np.int32),
            coeff.astype(values.dtype).ravel(),
            np.empty(0, dtype=values.dtype),
            coarse_val,
        )

    tiles_coeff = np.empty(n_active * SDF_TILE_VOL, dtype=values.dtype)
    tiles_min_coeff = np.empty(n_active, dtype=values.dtype)
    for tx in range(tile_res[0]):
        x_base = tx * SDF_TILE_INNER - 1
        for ty in range(tile_res[1]):
            y_base = ty * SDF_TILE_INNER - 1
            for tz in range(tile_res[2]):
                tile_base = tile_idx[(tx * tile_res[1] + ty) * tile_res[2] + tz]
                if tile_base < 0:
                    continue
                z_base = tz * SDF_TILE_INNER - 1
                tile_min = np.inf
                i_local = tile_base
                for lx in range(SDF_TILE_SIZE):
                    gx = min(max(x_base + lx, 0), res[0] - 1)
                    for ly in range(SDF_TILE_SIZE):
                        gy = min(max(y_base + ly, 0), res[1] - 1)
                        for lz in range(SDF_TILE_SIZE):
                            gz = min(max(z_base + lz, 0), res[2] - 1)
                            tiles_coeff[i_local] = coeff[gx, gy, gz]
                            val = tiles_coeff[i_local]
                            if val < tile_min:
                                tile_min = val
                            i_local += 1
                tiles_min_coeff[tile_base // SDF_TILE_VOL] = tile_min

    return tile_idx, tiles_coeff, tiles_min_coeff, coarse_val


def sdf_grid_to_trimesh(sdf_val: np.ndarray, T_mesh_to_sdf: np.ndarray) -> trimesh.Trimesh:
    """Return the zero level set of a signed distance field (SDF) grid, in the frame of its mesh.

    A grid positive everywhere holds no surface, which gives an empty mesh.

    Parameters
    ----------
    sdf_val : np.ndarray
        The value of the field at each node of the grid.
    T_mesh_to_sdf : np.ndarray
        The transform mapping the frame of the mesh to the indices of the nodes.
    """
    if sdf_val.min() >= 0:
        gs.logger.warning("SDF is positive everywhere. Returning empty mesh.")
        return trimesh.Trimesh(vertices=[], faces=[])
    vertices, faces, _, _ = skimage.measure.marching_cubes(sdf_val, level=0)
    vertices = gu.transform_by_T(vertices, np.linalg.inv(T_mesh_to_sdf))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual = trimesh.visual.ColorVisuals(
        vertex_colors=np.tile(np.array([[1.0, 1.0, 0.6, 1.0]]), [len(vertices), 1])
    )
    return mesh


def get_cvx_cache(verts, faces, coacd_options):
    # Keyed on the coacd version, since a coacd release may change the decomposition of a fixed mesh.
    coacd_version = importlib.metadata.version("coacd")
    return MeshCache(get_cvx_cache_dir(), "cvx", verts, faces, coacd_options.__dict__, coacd_version)


def get_ptc_cache(verts, faces, p_size, sampler, random_state, *, bounds=None):
    return MeshCache(get_ptc_cache_dir(), "ptc", verts, faces, p_size, sampler, random_state, PTC_CACHE_VERSION, bounds)


def get_tet_cache(verts, faces, tet_cfg):
    return MeshCache(get_tet_cache_dir(), "tet", verts, faces, tet_cfg)


def get_remesh_cache(verts, faces, edge_len_abs, edge_len_ratio, fix):
    return MeshCache(get_remesh_cache_dir(), "rm", verts, faces, edge_len_abs, edge_len_ratio, fix)


def get_wt_cache(verts, faces, aggressiveness):
    return MeshCache(get_wt_cache_dir(), "wt", verts, faces, aggressiveness, WT_CACHE_VERSION)


def get_wth_cache(verts, faces, quantile, weight_by_area):
    return MeshCache(get_wth_cache_dir(), "wth", verts, faces, quantile, weight_by_area, WTH_CACHE_VERSION)


class MeshCache:
    """On-disk cache of data derived from a mesh, keyed on its geometry up to the noise of a re-export.

    Exporting the same model twice from an authoring tool perturbs its coordinates in the last significant digits,
    which changes any exact hash of them and forces every derived artifact to be recomputed from scratch. Rounding
    the coordinates onto a grid before hashing does not fix this: a coordinate lying near a grid boundary changes
    bucket under an arbitrarily small perturbation, and a single such coordinate out of the tens of thousands of a
    mesh already changes the key. Entries are therefore grouped into buckets keyed on what is exactly reproducible -
    the vertex count, the face connectivity and the generation parameters - and a lookup that misses the exact vertex
    key scans its bucket, accepting the first candidate matching within 'MESH_CACHE_MATCH_RTOL'. Both arms compare
    the vertices, so a hit is always verified rather than inferred from a key.

    An entry holds two records (see 'serialization.export_record'), the reference vertices then the payload, so the
    scan reads only the vertices of the candidates it rejects. Nothing is pickled, so an entry loads in any environment
    sharing the cache, whatever its Python, NumPy or optional packages. The payload is any value a record holds.

    Parameters
    ----------
    cache_dir : str
        Directory holding the buckets of this kind of derived data.
    ext : str
        Extension of the cache files, identifying the kind of derived data they hold.
    verts : np.ndarray
        Vertices identifying the mesh, in the frame the derived data is expressed in. Pass them normalized whenever
        the derived data is invariant to a transform, so that meshes related by one share a single entry.
    faces : np.ndarray
        Face connectivity identifying the mesh.
    *params
        Every generation parameter the derived data depends on. Must be exactly reproducible across runs.
    """

    def __init__(self, cache_dir: str, ext: str, verts: np.ndarray, faces: np.ndarray, *params):
        self._verts = np.ascontiguousarray(verts)
        bucket_key = get_hashkey(len(self._verts), np.ascontiguousarray(faces), *params, CACHE_FORMAT_VERSION)
        self._bucket_dir = os.path.join(cache_dir, bucket_key)
        self._filename = f"{get_hashkey(self._verts)}.{ext}"

    def load(self):
        """Return the payload of the matching entry, or None if this bucket holds none."""
        if not os.path.isdir(self._bucket_dir):
            return None
        atol = None
        # Trying the exact key first keeps an unchanged asset from ever paying for the scan.
        for filename in sorted(os.listdir(self._bucket_dir), key=lambda name: name != self._filename):
            try:
                with open(os.path.join(self._bucket_dir, filename), "rb") as file:
                    verts_ref = serialization.load_record(file, np.ndarray)
                    # Vertices equal bit for bit, as those of an unchanged asset are, spare the reductions of the
                    # tolerance check, which cost far more than the rest of a load.
                    if not np.array_equal(self._verts, verts_ref):
                        if atol is None:
                            verts_extent = self._verts.max(axis=0) - self._verts.min(axis=0)
                            atol = MESH_CACHE_MATCH_RTOL * np.linalg.norm(verts_extent)
                        if verts_ref.shape != self._verts.shape or (np.abs(self._verts - verts_ref) > atol).any():
                            continue
                    return serialization.load_record(file)
            except (ValueError, MemoryError):
                gs.logger.info("Ignoring corrupted cache.")
        return None

    def save(self, payload) -> None:
        """Store the payload as the entry of this mesh. It must not be None, which 'load' reserves for a miss."""
        assert payload is not None
        os.makedirs(self._bucket_dir, exist_ok=True)
        with open(os.path.join(self._bucket_dir, self._filename), "wb") as file:
            serialization.export_record(file, self._verts, np.ndarray)
            serialization.export_record(file, payload)
