"""Fusion of closed triangle meshes into the surface of their union, bridging the narrow gaps between them."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import igl
import manifold3d as m3d
import numba as nb
import numpy as np

from .mesh import (
    _tris_intersect,
    build_bvh,
    get_convex_hull_faces,
    get_faces_crossing,
    get_faces_inner,
    get_shell_volumes,
    get_tris_height,
    query_bvh_box_pairs,
)
from .watertighten import _decimate_quadric_error

# Largest number of pairs of faces whose boxes overlap within the widest gap between two meshes. Beyond it the meshes
# are too densely triangulated to fuse in reasonable time and memory, and the fusion gives up.
MAX_OVERLAPPING_BOX_PAIRS = 1_000_000
# Cosine of the half-angle of the cone around the outward normal of a face within which another mesh faces it across a
# gap: a gap is bridged only where the two surfaces face each other.
COS_GAP_CONE = 0.5
# Overlap given to a vertex pushed into the mesh it touches, relative to the resolution, so that the boolean union welds
# the contact rather than leaving a slit of rounding-level width.
PUSH_OVERLAP_RES = 0.1
# Largest number of rounds of the cleanup of the faces with solid or empty space on both sides, each round starting from
# the faces the previous one left.
MAX_CLEANUP_PASSES = 4
# Largest number of decimations, each one freezing the regions where the previous one left invalid faces.
MAX_DECIMATION_TRIES = 4
# Largest number of rounds of edits of the local cleaner, each round editing around the faces the previous one left.
MAX_CLEANER_ROUNDS = 12
# Cosine of the angle between the normals of two adjacent faces beyond which they fold back onto each other.
COS_FOLD = -0.9
# Largest number of bisector clips of a footprint against the other features of a non-convex mesh.
MAX_VORONOI_CLIPS = 6
# Smallest side of a footprint polygon, relative to the resolution, below which it bridges nothing.
FOOTPRINT_MIN_SIZE_RES = 0.05
# Largest distance between a curved bound of a footprint and the polygon circumscribing it, relative to the resolution.
FOOTPRINT_ARC_TOL_RES = 0.15
# Largest distance between the disc around a vertex and the polygon circumscribing it, relative to the resolution.
FOOTPRINT_DISC_TOL_RES = 0.2
# Bounds of the number of sides of the polygons circumscribing the curved bounds of a footprint.
FOOTPRINT_ARC_MAX_SEGMENTS = 24
FOOTPRINT_DISC_MIN_SIDES, FOOTPRINT_DISC_MAX_SIDES = 10, 36
# Largest number of subdivisions of the box of a cavity searched for a ball it can hold, and largest number of boxes
# searched at once, beyond which the cavity is assumed to hold one.
MAX_CAVITY_BALL_DEPTH = 40
MAX_CAVITY_BALL_BOXES = 500_000


@nb.jit(nopython=True, cache=True)
def _any_tris_cross(tris_a: np.ndarray, ids_a: np.ndarray, tris_b: np.ndarray, ids_b: np.ndarray) -> bool:
    """Return whether any triangle of a set crosses a triangle of another set that shares no vertex with it."""
    for i in range(len(tris_a)):
        for j in range(len(tris_b)):
            is_adjacent = False
            for k in range(3):
                for l in range(3):
                    is_adjacent |= ids_a[i, k] == ids_b[j, l]
            if not is_adjacent and _tris_intersect(tris_a[i], tris_b[j]):
                return True
    return False


def _is_orientation_kept(tris_old: np.ndarray, tris: np.ndarray) -> bool:
    no = np.cross(tris_old[:, 1] - tris_old[:, 0], tris_old[:, 2] - tris_old[:, 0])
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    no2 = (no * no).sum(axis=1)
    n2 = (n * n).sum(axis=1)
    # A face of zero area has no orientation to keep
    nondeg = no2 > 1e-24
    if nondeg.any():
        if ((no[nondeg] * n[nondeg]).sum(axis=1) <= 0.0).any():
            return False
        if (n2[nondeg] < 1e-12 * no2[nondeg]).any():
            return False
    return True


class _LocalSurfaceCleaner:
    """Editor of a closed manifold mesh around flagged faces, keeping it manifold and within a tolerance of its input.

    Faces with solid or empty space on both sides, left by the union where two surfaces nearly coincide, are removed by
    collapsing edges, snapping corners onto opposite edges and flipping edges, each edit kept only if it neither flips
    nor collapses a face, stays within the tolerance of the input surface, and makes no two faces cross each other.
    """

    def __init__(self, verts: np.ndarray, faces: np.ndarray, tol: float):
        self.verts = verts.copy()
        self.faces = faces.tolist()
        self.faces_is_alive = [True] * len(faces)
        self.verts_faces = [set() for _ in range(len(verts))]
        for i_f, face in enumerate(self.faces):
            for i_v in face:
                self.verts_faces[i_v].add(i_f)
        self.tol = tol
        self.res = 2.0 * tol
        self.verts_ref = verts
        self.faces_ref = faces
        self.tree = igl.AABB()
        self.tree.init(verts, faces)

    def _get_ring(self, i_v: int) -> set[int]:
        return {j_v for i_f in self.verts_faces[i_v] for j_v in self.faces[i_f]} - {i_v}

    def _is_close(self, points: np.ndarray) -> bool:
        d2, _, _ = self.tree.squared_distance(self.verts_ref, self.faces_ref, points)
        return float(d2.max()) <= self.tol**2

    def _accepts(self, faces_idx, verts_pos: dict[int, np.ndarray], faces_new=None) -> bool:
        faces_idx = list(faces_idx)
        if not faces_idx:
            return True
        faces_new = faces_new or {}
        tris_old = self.verts[np.array([self.faces[i_f] for i_f in faces_idx])]
        tris_vi = np.array([faces_new.get(i_f, self.faces[i_f]) for i_f in faces_idx])
        tris = self.verts[tris_vi]
        for i_v, pos in verts_pos.items():
            tris[tris_vi == i_v] = pos
        if not _is_orientation_kept(tris_old, tris):
            return False
        if not self._is_close(np.concatenate([tris.mean(axis=1), np.array(list(verts_pos.values()))])):
            return False
        return not self._crosses(tris, tris_vi)

    def _crosses(self, tris: np.ndarray, tris_verts_idx: np.ndarray) -> bool:
        # Only a crossing between two faces taller than the resolution counts: a thinner face crosses another one by
        # less than the resolution. The faces no vertex touched this round still sit in the boxes captured at its start.
        is_tall = get_tris_height(tris) > self.res
        if not is_tall.any():
            return False
        tris, tris_verts_idx = tris[is_tall], tris_verts_idx[is_tall]
        lo, hi = tris.min(axis=(0, 1)), tris.max(axis=(0, 1))
        is_cand = ((self._faces_lo <= hi) & (self._faces_hi >= lo)).all(axis=1)
        faces_moved = {i_f for i_v in self._touched for i_f in self.verts_faces[i_v]}
        cands = np.union1d(self._faces_idx[is_cand], np.fromiter(faces_moved, dtype=np.int64, count=len(faces_moved)))
        cands = cands[np.asarray(self.faces_is_alive)[cands]]
        cands_verts_idx = np.asarray(self.faces)[cands]
        cands_tris = self.verts[cands_verts_idx]
        is_cand_tall = get_tris_height(cands_tris) > self.res
        return _any_tris_cross(tris, tris_verts_idx, cands_tris[is_cand_tall], cands_verts_idx[is_cand_tall])

    def _start_round(self, touched: set[int]) -> None:
        self._touched = touched
        self._faces_idx, faces = self._alive_faces_array()
        tris = self.verts[faces]
        self._faces_lo, self._faces_hi = tris.min(axis=1), tris.max(axis=1)

    def _has_closed_fans(self, i_v: int) -> bool:
        verts_next = {}
        for i_f in self.verts_faces[i_v]:
            face = self.faces[i_f]
            k = face.index(i_v)
            verts_next[face[(k + 1) % 3]] = face[(k + 2) % 3]
        return len(verts_next) == len(self.verts_faces[i_v]) and set(verts_next.values()) == set(verts_next)

    def _merge(self, i_v: int, j_v: int, pos: np.ndarray, touched_verts: set[int]) -> bool:
        faces_idx = self.verts_faces[i_v] | self.verts_faces[j_v]
        faces_new = {i_f: [i_v if k_v == j_v else k_v for k_v in self.faces[i_f]] for i_f in faces_idx}
        faces_removed = {i_f for i_f, face in faces_new.items() if len(set(face)) < 3}
        by_verts: dict[frozenset[int], list[int]] = {}
        for i_f, face in faces_new.items():
            if i_f not in faces_removed:
                by_verts.setdefault(frozenset(face), []).append(i_f)
        for same in by_verts.values():
            if len(same) > 2:
                return False
            if len(same) == 2:
                faces_removed.update(same)
        faces_kept = faces_idx - faces_removed
        if not self._accepts(faces_kept, {i_v: pos, j_v: pos}, faces_new):
            return False
        faces_old = {i_f: self.faces[i_f] for i_f in faces_idx}
        verts_touched = {k_v for face in faces_old.values() for k_v in face}
        vf_old = {k_v: set(self.verts_faces[k_v]) for k_v in verts_touched}
        for i_f, face in faces_old.items():
            for k_v in face:
                self.verts_faces[k_v].discard(i_f)
        for i_f in faces_kept:
            self.faces[i_f] = faces_new[i_f]
            for k_v in faces_new[i_f]:
                self.verts_faces[k_v].add(i_f)
        for i_f in faces_removed:
            self.faces_is_alive[i_f] = False
        if all(self._has_closed_fans(k_v) for k_v in verts_touched - {j_v}):
            self.verts[i_v] = pos
            touched_verts.update(verts_touched - {j_v})
            return True
        for i_f, face in faces_old.items():
            self.faces[i_f] = face
            self.faces_is_alive[i_f] = True
        for k_v, vf in vf_old.items():
            self.verts_faces[k_v] = vf
        return False

    def _get_across(self, i_f: int, i_v: int, j_v: int) -> tuple[int, int] | None:
        across = (self.verts_faces[i_v] & self.verts_faces[j_v]) - {i_f}
        if len(across) != 1:
            return None
        (j_f,) = across
        (k_v,) = set(self.faces[j_f]) - {i_v, j_v}
        return j_f, k_v

    def _snap(self, i_f: int, k: int, touched_verts: set[int]) -> bool:
        face = self.faces[i_f]
        i_v, i_v0, i_v1 = face[k], face[(k + 1) % 3], face[(k + 2) % 3]
        edge = self.verts[i_v1] - self.verts[i_v0]
        edge_len2 = float(edge @ edge)
        across = self._get_across(i_f, i_v0, i_v1)
        if edge_len2 <= 0.0 or across is None:
            return False
        ratio = float((self.verts[i_v] - self.verts[i_v0]) @ edge) / edge_len2
        if not 0.0 < ratio < 1.0 or across[1] == i_v or across[1] in self._get_ring(i_v):
            return False
        j_f, j_v = across
        pos = self.verts[i_v0] + ratio * edge
        # A snap flipping or collapsing either face replacing the face across would let snaps cycle forever
        tri_j = self.verts[self.faces[j_f]]
        nj = _cross3(tri_j[1] - tri_j[0], tri_j[2] - tri_j[0])
        nj2 = float(nj[0] * nj[0] + nj[1] * nj[1] + nj[2] * nj[2])
        pv0, pv1, pjv = self.verts[i_v0], self.verts[i_v1], self.verts[j_v]
        na1 = _cross3(pos - pv1, pjv - pv1)
        na2 = _cross3(pv0 - pos, pjv - pos)
        na1_2 = float(na1[0] * na1[0] + na1[1] * na1[1] + na1[2] * na1[2])
        na2_2 = float(na2[0] * na2[0] + na2[1] * na2[1] + na2[2] * na2[2])
        if nj2 <= 1e-24 or na1_2 < 1e-12 * nj2 or na2_2 < 1e-12 * nj2:
            return False
        if float(na1 @ nj) <= 0.0 or float(na2 @ nj) <= 0.0:
            return False
        if not self._accepts(self.verts_faces[i_v] - {i_f}, {i_v: pos}):
            return False
        tris_split = np.stack([np.stack([pv1, pos, pjv]), np.stack([pos, pv0, pjv])])
        if self._crosses(tris_split, np.array([[i_v1, i_v, j_v], [i_v, i_v0, j_v]])):
            return False
        self.faces_is_alive[i_f] = False
        for k_v in face:
            self.verts_faces[k_v].discard(i_f)
        self.faces[j_f] = [i_v1, i_v, j_v]
        self.verts_faces[i_v0].discard(j_f)
        self.verts_faces[i_v].add(j_f)
        new_f = len(self.faces)
        self.faces.append([i_v, i_v0, j_v])
        self.faces_is_alive.append(True)
        for k_v in (i_v, i_v0, j_v):
            self.verts_faces[k_v].add(new_f)
        self.verts[i_v] = pos
        touched_verts.update((i_v, i_v0, i_v1, j_v))
        return True

    def _flip(self, i_f: int, k: int, touched_verts: set[int]) -> bool:
        face = self.faces[i_f]
        i_v, i_v0, i_v1 = face[k], face[(k + 1) % 3], face[(k + 2) % 3]
        across = self._get_across(i_f, i_v0, i_v1)
        if across is None or across[1] == i_v or across[1] in self._get_ring(i_v):
            return False
        j_f, j_v = across
        faces_new = [[i_v, i_v0, j_v], [i_v, j_v, i_v1]]
        tris = self.verts[faces_new]
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        tri_across = self.verts[self.faces[j_f]]
        normal_across = np.cross(tri_across[1] - tri_across[0], tri_across[2] - tri_across[0])
        if (normals @ normal_across <= 0.0).any():
            return False
        if (np.linalg.norm(normals, axis=1) < 1e-6 * np.linalg.norm(normal_across)).any():
            return False
        if not self._is_close(tris.mean(axis=1)):
            return False
        if self._crosses(tris, np.array(faces_new)):
            return False
        self.verts_faces[i_v1].discard(i_f)
        self.verts_faces[i_v0].discard(j_f)
        self.verts_faces[j_v].add(i_f)
        self.verts_faces[i_v].add(j_f)
        self.faces[i_f] = faces_new[0]
        self.faces[j_f] = faces_new[1]
        touched_verts.update((i_v, i_v0, i_v1, j_v))
        return True

    def _alive_faces_array(self) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.faces)
        alive_idx = np.flatnonzero(self.faces_is_alive)
        if not len(alive_idx):
            return alive_idx, np.empty((0, 3), dtype=np.int64)
        return alive_idx, np.asarray(self.faces, dtype=np.int64)[alive_idx]

    def clean_bad_regions(self, initial_bad_mask: np.ndarray) -> None:
        """Edit the neighborhoods of flagged faces, round after round, until no face around the edits is flagged."""
        bad_alive_ids = {int(i_f) for i_f in np.flatnonzero(initial_bad_mask) if self.faces_is_alive[i_f]}
        flipped_edges: set[tuple[int, int]] = set()
        for _ in range(MAX_CLEANER_ROUNDS):
            if not bad_alive_ids:
                break
            region_verts: set[int] = set()
            for i_f in bad_alive_ids:
                if self.faces_is_alive[i_f]:
                    region_verts.update(self.faces[i_f])
            region_faces: set[int] = set()
            for i_v in region_verts:
                region_faces.update(self.verts_faces[i_v])

            touched: set[int] = set()
            self._start_round(touched)

            # The edges of the flagged faces shorter than the tolerance are collapsed first, shortest first. Collapsing
            # the edges of their neighbors as well would cascade into vertices of ever higher valence.
            short_edges: list[tuple[float, int, int]] = []
            seen_e: set[tuple[int, int]] = set()
            for i_f in bad_alive_ids:
                if not self.faces_is_alive[i_f]:
                    continue
                f = self.faces[i_f]
                for k in range(3):
                    u, v = f[k], f[(k + 1) % 3]
                    key = (u, v) if u < v else (v, u)
                    if key in seen_e:
                        continue
                    seen_e.add(key)
                    d = float(np.linalg.norm(self.verts[u] - self.verts[v]))
                    if d < self.tol:
                        short_edges.append((d, u, v))
            short_edges.sort()
            for _, u, v in short_edges:
                if (
                    (self.verts_faces[u] & self.verts_faces[v])
                    and float(np.linalg.norm(self.verts[u] - self.verts[v])) < self.tol
                    and not self._merge(u, v, 0.5 * (self.verts[u] + self.verts[v]), touched)
                    and not self._merge(u, v, self.verts[u].copy(), touched)
                ):
                    self._merge(v, u, self.verts[v].copy(), touched)

            # Two adjacent faces folded back onto each other, the apex of one within the tolerance of the plane of the
            # other, are flattened by merging their apexes
            fold_faces: set[int] = set()
            alive_reg = [i_f for i_f in region_faces if self.faces_is_alive[i_f]]
            if alive_reg:
                reg_normals: dict[int, np.ndarray] = {}
                for i_f in alive_reg:
                    tri = self.verts[self.faces[i_f]]
                    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                    nl = float(np.linalg.norm(n))
                    reg_normals[i_f] = n / nl if nl > 0.0 else np.zeros(3)
                seen_pair: set[tuple[int, int]] = set()
                fold_merges: list[tuple[int, int]] = []
                for i_f in alive_reg:
                    if not self.faces_is_alive[i_f]:
                        continue
                    face = self.faces[i_f]
                    for k in range(3):
                        u, v = face[k], face[(k + 1) % 3]
                        across = self._get_across(i_f, u, v)
                        if across is None:
                            continue
                        j_f, l_v = across
                        if j_f not in reg_normals:
                            continue
                        pkey = (i_f, j_f) if i_f < j_f else (j_f, i_f)
                        if pkey in seen_pair:
                            continue
                        seen_pair.add(pkey)
                        if float(reg_normals[i_f] @ reg_normals[j_f]) < COS_FOLD:
                            k_v = face[(k + 2) % 3]
                            for m_f, n_f, m_v in ((i_f, j_f, k_v), (j_f, i_f, l_v)):
                                if abs(float(reg_normals[n_f] @ (self.verts[m_v] - self.verts[u]))) < self.tol:
                                    fold_faces.add(m_f)
                                    fold_merges.append((k_v, l_v))
                for k_v, l_v in fold_merges:
                    if (
                        k_v != l_v
                        and self.verts_faces[k_v]
                        and self.verts_faces[l_v]
                        and float(np.linalg.norm(self.verts[k_v] - self.verts[l_v])) < self.tol
                    ):
                        self._merge(k_v, l_v, 0.5 * (self.verts[k_v] + self.verts[l_v]), touched)

            # The remaining flagged and folded faces are removed by snapping a corner onto the opposite edge, else by
            # merging it with its nearest neighbor, and only then flattened by an edge flip, since flips can cycle
            ordered_targets = [i_f for i_f in bad_alive_ids if self.faces_is_alive[i_f]]
            ordered_targets += [i_f for i_f in fold_faces if self.faces_is_alive[i_f] and i_f not in bad_alive_ids]
            for i_f in ordered_targets:
                if not self.faces_is_alive[i_f]:
                    continue
                face = self.faces[i_f]
                tri = self.verts[face]
                tri_next, tri_prev = np.roll(tri, -1, axis=0), np.roll(tri, -2, axis=0)
                c_h = np.linalg.norm(np.cross(tri_prev - tri_next, tri - tri_next), axis=1)
                c_b = np.linalg.norm(tri_prev - tri_next, axis=1)
                c_h = np.divide(c_h, c_b, out=np.zeros(3), where=c_b > 0.0)
                order_k = [int(k) for k in np.argsort(c_h)]
                done_f = False
                for k in order_k:
                    if self._snap(i_f, k, touched):
                        done_f = True
                        break
                if not done_f:
                    for k in order_k:
                        i_v, i_v0, i_v1 = face[k], face[(k + 1) % 3], face[(k + 2) % 3]
                        d0 = float(np.linalg.norm(self.verts[i_v0] - self.verts[i_v]))
                        d1 = float(np.linalg.norm(self.verts[i_v1] - self.verts[i_v]))
                        i_end = i_v0 if d0 < d1 else i_v1
                        if self._merge(i_end, i_v, self.verts[i_end].copy(), touched):
                            done_f = True
                            break
                if not done_f:
                    for k in order_k:
                        u_e, v_e = face[(k + 1) % 3], face[(k + 2) % 3]
                        ekey = (u_e, v_e) if u_e < v_e else (v_e, u_e)
                        if ekey in flipped_edges:
                            continue
                        if self._flip(i_f, k, touched):
                            flipped_edges.add(ekey)
                            break

            if not touched:
                break

            check_faces: set[int] = {i_f for i_f in bad_alive_ids if self.faces_is_alive[i_f]}
            for i_v in touched:
                check_faces.update(self.verts_faces[i_v])

            alive_idx, faces_arr = self._alive_faces_array()
            pos_map = np.full(len(self.faces), -1, dtype=np.int64)
            pos_map[alive_idx] = np.arange(len(alive_idx), dtype=np.int64)
            sub_idx = pos_map[np.fromiter(check_faces, dtype=np.int64, count=len(check_faces))]
            sub_idx = sub_idx[sub_idx >= 0]
            bad_sub = get_faces_inner(self.verts, faces_arr, self.res, sub_idx)
            bad_alive_ids = {int(alive_idx[idx]) for idx in np.flatnonzero(bad_sub)}

    def get_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the edited mesh, a vertex being duplicated for each fan of faces around it.

        The edits may leave several fans meeting at a vertex where they closed a slit, the solid touching itself there.
        """
        _, faces = self._alive_faces_array()
        assert igl.is_edge_manifold(faces)[0]
        verts, faces, _ = igl.split_nonmanifold(self.verts, faces)
        return verts, faces


@dataclass
class _MeshInfo:
    """Geometry of a closed mesh, its distance tree, and the convex edges and vertices a gap may end on."""

    verts: np.ndarray
    faces: np.ndarray
    tris: np.ndarray
    tris_lo: np.ndarray
    tris_hi: np.ndarray
    face_normals: np.ndarray
    vert_normals: np.ndarray
    edge_keys: np.ndarray
    edge_normals: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    tree: igl.AABB
    n_v: int
    is_convex: bool = False
    cvx_e_u: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    cvx_e_v: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    cvx_e0: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    cvx_e1: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    cvx_e_dir: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    cvx_e_len: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    cvx_e_w1: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    cvx_e_w2: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    cvx_e_n: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    cvx_e_lo: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    cvx_e_hi: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    cvx_v_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    vert_nbr_dirs: list[np.ndarray] = field(default_factory=list)
    face_can_start: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    face_can_end: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    cvx_e_can_end: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))


def _compute_mesh_info(verts: np.ndarray, faces: np.ndarray, build_features: bool = True) -> _MeshInfo:
    verts = np.ascontiguousarray(verts, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    tris = verts[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas2 = np.linalg.norm(cross, axis=1)
    face_normals = np.divide(cross, areas2[:, None], out=np.zeros_like(cross), where=areas2[:, None] > 0.0)
    vert_normals = igl.per_vertex_normals(verts, faces, igl.PER_VERTEX_NORMALS_WEIGHTING_TYPE_ANGLE)
    vn_norm = np.linalg.norm(vert_normals, axis=1, keepdims=True)
    vert_normals = np.divide(vert_normals, vn_norm, out=np.zeros_like(vert_normals), where=vn_norm > 0.0)

    n_v = len(verts)
    he_u = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    he_v = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    he_f = np.tile(np.arange(len(faces), dtype=np.int64), 3)
    e_lo = np.minimum(he_u, he_v)
    e_hi = np.maximum(he_u, he_v)
    e_key = e_lo * n_v + e_hi
    order = np.argsort(e_key)
    e_key_s = e_key[order]
    he_u_s, he_v_s, he_f_s = he_u[order], he_v[order], he_f[order]
    edge_keys = e_key_s[0::2]
    f0_e, f1_e = he_f_s[0::2], he_f_s[1::2]
    edge_normals = face_normals[f0_e] + face_normals[f1_e]
    en_norm = np.linalg.norm(edge_normals, axis=1, keepdims=True)
    edge_normals = np.divide(edge_normals, en_norm, out=face_normals[f0_e].copy(), where=en_norm > 1e-12)

    tree = igl.AABB()
    tree.init(verts, faces)
    info = _MeshInfo(
        verts=verts,
        faces=faces,
        tris=tris,
        tris_lo=tris.min(axis=1),
        tris_hi=tris.max(axis=1),
        face_normals=face_normals,
        vert_normals=vert_normals,
        edge_keys=edge_keys,
        edge_normals=edge_normals,
        lo=verts.min(axis=0),
        hi=verts.max(axis=0),
        tree=tree,
        n_v=n_v,
    )
    if not build_features:
        return info

    u0_e, v0_e = he_u_s[0::2], he_v_s[0::2]
    e_vec = verts[v0_e] - verts[u0_e]
    e_len = np.linalg.norm(e_vec, axis=1)
    e_dir = np.divide(e_vec, e_len[:, None], out=np.zeros_like(e_vec), where=e_len[:, None] > 1e-15)
    n1_e = face_normals[f0_e]
    n2_e = face_normals[f1_e]
    w1_e = np.cross(e_dir, n1_e)
    w2_e = np.cross(n2_e, e_dir)
    dihedral_sin = np.einsum("ij,ij->i", n2_e, w1_e)
    info.is_convex = bool((dihedral_sin >= -1e-7).all())

    is_convex_e = (dihedral_sin > 1e-7) & (e_len > 1e-12)
    cvx_idx = np.flatnonzero(is_convex_e)
    info.cvx_e_u = u0_e[cvx_idx]
    info.cvx_e_v = v0_e[cvx_idx]
    info.cvx_e0 = verts[u0_e[cvx_idx]]
    info.cvx_e1 = verts[v0_e[cvx_idx]]
    info.cvx_e_dir = e_dir[cvx_idx]
    info.cvx_e_len = e_len[cvx_idx]
    info.cvx_e_w1 = w1_e[cvx_idx]
    info.cvx_e_w2 = w2_e[cvx_idx]
    info.cvx_e_n = edge_normals[cvx_idx]
    info.cvx_e_lo = np.minimum(info.cvx_e0, info.cvx_e1)
    info.cvx_e_hi = np.maximum(info.cvx_e0, info.cvx_e1)

    vert_nbrs: list[list[int]] = [[] for _ in range(n_v)]
    for u, v in zip(u0_e.tolist(), v0_e.tolist()):
        vert_nbrs[u].append(v)
        vert_nbrs[v].append(u)
    has_cvx_edge = np.zeros(n_v, dtype=bool)
    has_cvx_edge[info.cvx_e_u] = True
    has_cvx_edge[info.cvx_e_v] = True
    info.cvx_v_idx = np.flatnonzero(has_cvx_edge)
    info.vert_nbr_dirs = [
        verts[np.array(nbrs, dtype=np.int64)] - verts[i_v] if nbrs else np.empty((0, 3))
        for i_v, nbrs in enumerate(vert_nbrs)
    ]
    return info


def _set_gap_ends(info: _MeshInfo, info_union: _MeshInfo, max_gap: float, res: float) -> None:
    """Flag the faces and convex edges of a mesh that may start or end a gap left open by the union of the meshes.

    A face is ruled out only when the ball around it, widened by twice the resolution, lies inside the union, and deeper
    than 'max_gap' for ending a gap, which keeps every face that may bound an open gap.
    """
    tris = info.tris
    centers = tris.mean(axis=1)
    radii = np.linalg.norm(tris - centers[:, None, :], axis=2).max(axis=1)
    d2, f_union, cp = info_union.tree.squared_distance(info_union.verts, info_union.faces, centers)
    n_union = _pseudonormal_on_mesh(info_union, cp, f_union)
    is_in = np.einsum("ij,ij->i", centers - cp, n_union) < 0.0
    info.face_can_start = ~(is_in & (d2 > (radii + 2.0 * res) ** 2))
    info.face_can_end = ~(is_in & (d2 > (radii + max_gap + 2.0 * res) ** 2))

    if len(info.cvx_e0):
        e_mid = 0.5 * (info.cvx_e0 + info.cvx_e1)
        e_rad = 0.5 * info.cvx_e_len
        d2_e, f_e, cp_e = info_union.tree.squared_distance(info_union.verts, info_union.faces, e_mid)
        n_e = _pseudonormal_on_mesh(info_union, cp_e, f_e)
        in_e = np.einsum("ij,ij->i", e_mid - cp_e, n_e) < 0.0
        info.cvx_e_can_end = ~(in_e & (d2_e > (e_rad + max_gap + 2.0 * res) ** 2))
    else:
        info.cvx_e_can_end = np.empty(0, dtype=bool)


def _pseudonormal_on_mesh(info: _MeshInfo, points: np.ndarray, face_idx: np.ndarray) -> np.ndarray:
    verts = info.verts
    faces = info.faces
    f = faces[face_idx]
    v0, v1, v2 = verts[f[:, 0]], verts[f[:, 1]], verts[f[:, 2]]
    e0, e1, vp = v1 - v0, v2 - v0, points - v0
    d00 = np.einsum("ij,ij->i", e0, e0)
    d01 = np.einsum("ij,ij->i", e0, e1)
    d11 = np.einsum("ij,ij->i", e1, e1)
    d20 = np.einsum("ij,ij->i", vp, e0)
    d21 = np.einsum("ij,ij->i", vp, e1)
    denom = d00 * d11 - d01 * d01
    inv = np.where(np.abs(denom) > 1e-30, 1.0 / np.where(np.abs(denom) > 1e-30, denom, 1.0), 0.0)
    b1 = (d11 * d20 - d01 * d21) * inv
    b2 = (d00 * d21 - d01 * d20) * inv
    b0 = 1.0 - b1 - b2
    eps_b = 1e-4
    n_out = info.face_normals[face_idx].copy()
    z0, z1, z2 = b0 < eps_b, b1 < eps_b, b2 < eps_b
    n_zero = z0.astype(np.int8) + z1.astype(np.int8) + z2.astype(np.int8)
    is_edge = n_zero == 1
    if is_edge.any():
        idx_e = np.flatnonzero(is_edge)
        u = np.where(z0[idx_e], f[idx_e, 1], np.where(z1[idx_e], f[idx_e, 2], f[idx_e, 0]))
        v = np.where(z0[idx_e], f[idx_e, 2], np.where(z1[idx_e], f[idx_e, 0], f[idx_e, 1]))
        key = np.minimum(u, v) * info.n_v + np.maximum(u, v)
        pos = np.searchsorted(info.edge_keys, key)
        valid = (pos < len(info.edge_keys)) & (info.edge_keys[np.minimum(pos, len(info.edge_keys) - 1)] == key)
        n_out[idx_e[valid]] = info.edge_normals[pos[valid]]
    is_vert = n_zero >= 2
    if is_vert.any():
        idx_v = np.flatnonzero(is_vert)
        v_id = np.where(~z0[idx_v], f[idx_v, 0], np.where(~z1[idx_v], f[idx_v, 1], f[idx_v, 2]))
        n_out[idx_v] = info.vert_normals[v_id]
    return n_out


def _points_inside_mesh(points: np.ndarray, info: _MeshInfo) -> np.ndarray:
    is_in = np.zeros(len(points), dtype=bool)
    if not len(points):
        return is_in
    cand = np.flatnonzero(((points >= info.lo) & (points <= info.hi)).all(axis=1))
    if not len(cand):
        return is_in
    _, f_k, cp = info.tree.squared_distance(info.verts, info.faces, points[cand])
    n_k = _pseudonormal_on_mesh(info, cp, f_k)
    is_in[cand] = np.einsum("ij,ij->i", points[cand] - cp, n_k) < 0.0
    return is_in


def _clip_poly_halfplane(poly: list[tuple[float, float]], a: float, b: float, c: float) -> list[tuple[float, float]]:
    n = len(poly)
    if n < 3:
        return []
    vals = [x * a + y * b - c for x, y in poly]
    all_in = True
    all_out = True
    for v in vals:
        if v > 1e-15:
            all_in = False
        else:
            all_out = False
    if all_in:
        return poly
    if all_out:
        return []
    out: list[tuple[float, float]] = []
    px, py = poly[-1]
    vi = vals[-1]
    in_i = vi <= 1e-15
    for i in range(n):
        qx, qy = poly[i]
        vj = vals[i]
        in_j = vj <= 1e-15
        if in_i != in_j:
            t = vi / (vi - vj)
            out.append((px + t * (qx - px), py + t * (qy - py)))
        if in_j:
            out.append((qx, qy))
        px, py, vi, in_i = qx, qy, vj, in_j
    return out if len(out) >= 3 else []


def _clip_poly_triangle(
    poly: list[tuple[float, float]], tri_2d: tuple[tuple[float, float], ...]
) -> list[tuple[float, float]]:
    p0x, p0y = tri_2d[0]
    p1x, p1y = tri_2d[1]
    p2x, p2y = tri_2d[2]
    for ax, ay, bx, by in ((p0x, p0y, p1x, p1y), (p1x, p1y, p2x, p2y), (p2x, p2y, p0x, p0y)):
        dx, dy = bx - ax, by - ay
        poly = _clip_poly_halfplane(poly, dy, -dx, dy * ax - dx * ay)
        if len(poly) < 3:
            return []
    return poly


def _poly_area2(poly: list[tuple[float, float]]) -> float:
    area2 = 0.0
    px, py = poly[-1]
    for qx, qy in poly:
        area2 += px * qy - py * qx
        px, py = qx, qy
    return abs(area2)


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the cross product of two 3-vectors, far cheaper than np.cross on a single pair."""
    return np.array(
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
        dtype=np.float64,
    )


def _frame_for_face(tri: np.ndarray, n_a: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[tuple[float, float], ...]]:
    r1 = tri[1] - tri[0]
    u_len = math.sqrt(float(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]))
    if u_len > 1e-15:
        u_a = r1 / u_len
    else:
        u_a = np.array([1.0, 0.0, 0.0]) if abs(n_a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u_a = u_a - float(u_a @ n_a) * n_a
        u_a /= math.sqrt(float(u_a[0] * u_a[0] + u_a[1] * u_a[1] + u_a[2] * u_a[2]))
    v_a = _cross3(n_a, u_a)
    r2 = tri[2] - tri[0]
    return (
        u_a,
        v_a,
        (
            (0.0, 0.0),
            (u_len if u_len > 1e-15 else float(r1 @ u_a), 0.0 if u_len > 1e-15 else float(r1 @ v_a)),
            (
                float(r2[0] * u_a[0] + r2[1] * u_a[1] + r2[2] * u_a[2]),
                float(r2[0] * v_a[0] + r2[1] * v_a[1] + r2[2] * v_a[2]),
            ),
        ),
    )


class _Feature(NamedTuple):
    """Feature of a mesh a gap ends on: the plane of a face, an edge, or a vertex."""

    origin: np.ndarray
    """Point of the plane, first end of the edge, or the vertex."""
    direction: np.ndarray
    """Unit normal of the plane, unit direction of the edge, or zero for the vertex."""
    length: float
    """Length of the edge, 0 for the vertex, and infinite for the plane."""


def _project_on_feature(points: np.ndarray, feature: _Feature) -> np.ndarray:
    origin, direction, length = feature
    if np.isinf(length):
        return points - ((points - origin) @ direction)[:, None] * direction
    return origin + np.clip((points - origin) @ direction, 0.0, length)[:, None] * direction


def _clip_nonconvex_voronoi(
    poly_2d: list[tuple[float, float]],
    a0: np.ndarray,
    n_a: np.ndarray,
    u_a: np.ndarray,
    v_a: np.ndarray,
    feature: _Feature,
    info_b: _MeshInfo,
    res: float,
) -> list[tuple[float, float]]:
    if info_b.is_convex:
        return poly_2d
    vb, fb, tree_b = info_b.verts, info_b.faces, info_b.tree
    for _ in range(MAX_VORONOI_CLIPS):
        if len(poly_2d) < 3:
            return []
        arr = np.array(poly_2d, dtype=np.float64)
        pts_3d = a0 + arr[:, 0:1] * u_a + arr[:, 1:2] * v_a
        q_feat = _project_on_feature(pts_3d, feature)
        d_feat = np.linalg.norm(q_feat - pts_3d, axis=1)
        d2_b, _, q_act = tree_b.squared_distance(vb, fb, pts_3d)
        d_act = np.sqrt(d2_b)
        diff = d_feat - d_act
        # A vertex closer to another feature of the mesh than to its own is clipped away only when that feature lies
        # outside the gap cone, since the straight bisector would otherwise clip points that still bound the gap
        away_viol = (diff > 0.5 * res) & (((q_act - pts_3d) @ n_a) <= COS_GAP_CONE * d_act)
        if not away_viol.any():
            return poly_2d
        k_worst = int(np.argmax(np.where(away_viol, diff, -1.0)))
        qf, qa = q_feat[k_worst], q_act[k_worst]
        delta = qa - qf
        if float(delta @ delta) < 1e-24:
            return poly_2d
        mid = 0.5 * (qf + qa)
        poly_2d = _clip_poly_halfplane(poly_2d, float(delta @ u_a), float(delta @ v_a), float(delta @ (mid - a0)))
    return poly_2d


def _build_pair_analytic_bridges(
    info_a: _MeshInfo,
    info_b: _MeshInfo,
    info_union: _MeshInfo,
    max_gap: float,
    res: float,
) -> list[m3d.Manifold] | None:
    """Build the convex hulls bridging the open gaps from the faces of a mesh to the features of another one.

    The features a gap ends on are the faces, the convex edges and the convex vertices of the other mesh. Return None
    when the meshes hold too many pairs of overlapping boxes to fuse.
    """
    lo_b, hi_b = info_b.lo, info_b.hi
    near_a = info_a.face_can_start & ((info_a.tris_hi >= lo_b - max_gap) & (info_a.tris_lo <= hi_b + max_gap)).all(
        axis=1
    )
    if not near_a.any():
        return []
    cand_a = np.flatnonzero(near_a)
    na_all = info_a.face_normals[cand_a]
    p0_all = info_a.tris[cand_a, 0]
    max_q_dot_n = np.where(na_all >= 0.0, hi_b[None, :] * na_all, lo_b[None, :] * na_all).sum(axis=1)
    cand_a = cand_a[(max_q_dot_n - np.einsum("ij,ij->i", p0_all, na_all)) > 0.0]
    if not len(cand_a):
        return []

    lo_a, hi_a = info_a.lo, info_a.hi
    near_fb = np.flatnonzero(
        info_b.face_can_end & ((info_b.tris_hi >= lo_a - max_gap) & (info_b.tris_lo <= hi_a + max_gap)).all(axis=1)
    )
    near_eb = np.flatnonzero(
        info_b.cvx_e_can_end & ((info_b.cvx_e_hi >= lo_a - max_gap) & (info_b.cvx_e_lo <= hi_a + max_gap)).all(axis=1)
    )
    cvx_v = info_b.cvx_v_idx
    vb_pos = info_b.verts[cvx_v]
    near_vb = cvx_v[((vb_pos >= lo_a - max_gap) & (vb_pos <= hi_a + max_gap)).all(axis=1)]

    if not (len(near_fb) or len(near_eb) or len(near_vb)):
        return []

    fb_lo, fb_hi = info_b.tris_lo[near_fb], info_b.tris_hi[near_fb]
    fb_tris, fb_n = info_b.tris[near_fb], info_b.face_normals[near_fb]

    eb_lo, eb_hi = info_b.cvx_e_lo[near_eb], info_b.cvx_e_hi[near_eb]
    eb_e0, eb_dir, eb_len = info_b.cvx_e0[near_eb], info_b.cvx_e_dir[near_eb], info_b.cvx_e_len[near_eb]
    eb_w1, eb_w2, eb_n = info_b.cvx_e_w1[near_eb], info_b.cvx_e_w2[near_eb], info_b.cvx_e_n[near_eb]

    vb_near_pos = info_b.verts[near_vb]
    vb_near_n = info_b.vert_normals[near_vb]

    embed = min(0.05 * max_gap, 3.0 * res)
    min_area2 = (FOOTPRINT_MIN_SIZE_RES * res) ** 2
    arc_dphi_max = 2.0 * math.acos(min(max_gap / (max_gap + FOOTPRINT_ARC_TOL_RES * res), 1.0 - 1e-12))

    # Spatial pair pre-filtering across candidate faces of A and nearby features of B.
    ca_tris = info_a.tris[cand_a]
    ca_lo, ca_hi = info_a.tris_lo[cand_a], info_a.tris_hi[cand_a]
    ca_n = info_a.face_normals[cand_a]
    ca_d = np.einsum("ij,ij->i", ca_tris[:, 0], ca_n)

    # The boxes of the faces, edges and vertices of B near A are queried at once, every feature kind in its index range
    features_lower = np.concatenate([fb_lo, eb_lo, vb_near_pos])
    features_upper = np.concatenate([fb_hi, eb_hi, vb_near_pos])
    pairs_a, pairs_b, is_capped = query_bvh_box_pairs(
        ca_lo,
        ca_hi,
        features_lower,
        features_upper,
        build_bvh(features_lower, features_upper),
        max_gap,
        MAX_OVERLAPPING_BOX_PAIRS,
    )
    if is_capped:
        return None
    n_fb, n_eb = len(near_fb), len(near_eb)
    pairs_kind = np.searchsorted(np.array([n_fb, n_fb + n_eb]), pairs_b, side="right")
    pairs_b -= np.array([0, n_fb, n_fb + n_eb])[pairs_kind]

    f_pairs_a, f_pairs_b = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(near_fb):
        ia_f, ib_f = pairs_a[pairs_kind == 0], pairs_b[pairs_kind == 0]
        if len(ia_f):
            is_opp = np.einsum("ij,ij->i", ca_n[ia_f], fb_n[ib_f]) < -COS_GAP_CONE
            ia_f, ib_f = ia_f[is_opp], ib_f[is_opp]
        if len(ia_f):
            h_b = np.einsum("ijk,ik->ij", fb_tris[ib_f], ca_n[ia_f]) - ca_d[ia_f, None]
            h_a = np.einsum("ijk,ik->ij", ca_tris[ia_f] - fb_tris[ib_f, 0:1, :], fb_n[ib_f])
            is_kept_f = (h_b.max(axis=1) > 0.0) & (h_b.min(axis=1) < max_gap) & (h_a.max(axis=1) > 0.0)
            f_pairs_a, f_pairs_b = ia_f[is_kept_f], ib_f[is_kept_f]

    e_pairs_a, e_pairs_b = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(near_eb):
        eb_e1 = info_b.cvx_e1[near_eb]
        ia_e, ib_e = pairs_a[pairs_kind == 1], pairs_b[pairs_kind == 1]
        if len(ia_e):
            c_e = np.einsum("ij,ij->i", ca_n[ia_e], eb_dir[ib_e])
            s_sq_e = 1.0 - c_e * c_e
            is_cone = s_sq_e >= COS_GAP_CONE**2 - 1e-9
            ia_e, ib_e, s_sq_e = ia_e[is_cone], ib_e[is_cone], s_sq_e[is_cone]
        if len(ia_e):
            h0_e = np.einsum("ij,ij->i", eb_e0[ib_e], ca_n[ia_e]) - ca_d[ia_e]
            h1_e = np.einsum("ij,ij->i", eb_e1[ib_e], ca_n[ia_e]) - ca_d[ia_e]
            s_e = np.sqrt(np.maximum(s_sq_e, 1e-30))
            in_slab = (np.maximum(h0_e, h1_e) > 0.0) & (np.minimum(h0_e, h1_e) < max_gap * s_e)
            ia_e, ib_e = ia_e[in_slab], ib_e[in_slab]
            if len(ia_e):
                rel_a = ca_tris[ia_e] - eb_e0[ib_e, None, :]
                in_w1 = np.einsum("ijk,ik->ij", rel_a, eb_w1[ib_e]).max(axis=1) > -1e-12
                in_w2 = np.einsum("ijk,ik->ij", rel_a, eb_w2[ib_e]).max(axis=1) > -1e-12
                is_kept_e = in_w1 & in_w2
                e_pairs_a, e_pairs_b = ia_e[is_kept_e], ib_e[is_kept_e]

    v_pairs_a, v_pairs_b = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(near_vb):
        ia_v, ib_v = pairs_a[pairs_kind == 2], pairs_b[pairs_kind == 2]
        if len(ia_v):
            h_v = np.einsum("ij,ij->i", vb_near_pos[ib_v], ca_n[ia_v]) - ca_d[ia_v]
            is_kept_v = (h_v > 0.0) & (h_v < max_gap)
            v_pairs_a, v_pairs_b = ia_v[is_kept_v], ib_v[is_kept_v]

    if not (len(f_pairs_a) or len(e_pairs_a) or len(v_pairs_a)):
        return []

    # Frame of each face of A in a surviving pair, in which its footprints are clipped as 2D polygons
    frames = {
        ka: _frame_for_face(ca_tris[ka], ca_n[ka])
        for ka in np.unique(np.concatenate([f_pairs_a, e_pairs_a, v_pairs_a])).tolist()
    }
    footprints = []

    # A face of the other mesh projects its triangle onto the face along its normal, cut to the slab of the gap
    for ka, kf in zip(f_pairs_a.tolist(), f_pairs_b.tolist()):
        a0, n_a, d_a = ca_tris[ka, 0], ca_n[ka], float(ca_d[ka])
        u_a, v_a, tri_2d = frames[ka]
        tb, nb = fb_tris[kf], fb_n[kf]
        h_b = tb @ n_a - d_a
        dot_ab = float(nb @ n_a)
        p_proj = tb + (-h_b / dot_ab)[:, None] * nb[None, :]
        rel = p_proj - a0
        px, py = rel @ u_a, rel @ v_a
        poly = [(float(px[0]), float(py[0])), (float(px[1]), float(py[1])), (float(px[2]), float(py[2]))]
        if (poly[1][0] - poly[0][0]) * (poly[2][1] - poly[0][1]) - (poly[1][1] - poly[0][1]) * (
            poly[2][0] - poly[0][0]
        ) < 0.0:
            poly.reverse()
        poly = _clip_poly_triangle(poly, tri_2d)
        if len(poly) < 3:
            continue
        b0 = tb[0]
        un, vn, base_d = float(u_a @ nb), float(v_a @ nb), float((a0 - b0) @ nb)
        poly = _clip_poly_halfplane(poly, -un, -vn, base_d)
        poly = _clip_poly_halfplane(poly, un, vn, max_gap - base_d)
        if len(poly) < 3:
            continue
        footprints.append((poly, a0, u_a, v_a, int(cand_a[ka]), _Feature(b0, nb, math.inf), int(near_fb[kf])))

    # A convex edge projects onto the face the points within 'max_gap' of it inside the gap cone, an ellipse arc where
    # the cone is the bound, circumscribed by a polygon
    for ka, ke in zip(e_pairs_a.tolist(), e_pairs_b.tolist()):
        a0, n_a = ca_tris[ka, 0], ca_n[ka]
        u_a, v_a, tri_2d = frames[ka]
        ed = eb_dir[ke]
        c_ang = float(ed[0] * n_a[0] + ed[1] * n_a[1] + ed[2] * n_a[2])
        s_ang = math.sqrt(max(1.0 - c_ang * c_ang, 1e-30))
        e0, L = eb_e0[ke], float(eb_len[ke])
        e0_rel = e0 - a0
        h0 = float(e0_rel[0] * n_a[0] + e0_rel[1] * n_a[1] + e0_rel[2] * n_a[2])
        h_max_valid = max_gap * s_ang
        if abs(c_ang) < 1e-12:
            if h0 <= 0.0 or h0 >= h_max_valid:
                continue
            t_lo, t_hi = 0.0, L
        else:
            t_a, t_b = -h0 / c_ang, (h_max_valid - h0) / c_ang
            if t_a > t_b:
                t_a, t_b = t_b, t_a
            t_lo, t_hi = max(0.0, t_a), min(L, t_b)
            if t_hi <= t_lo + 1e-12:
                continue

        s_dir = _cross3(ed, n_a) / s_ang
        m_dir = _cross3(n_a, s_dir)
        w1, w2, nb_e = eb_w1[ke], eb_w2[ke], eb_n[ke]

        sub_intervals = []
        if abs(c_ang) < 1e-12:
            sub_intervals.append((t_lo, t_hi, False))
        else:
            t_kink = (COS_GAP_CONE * max_gap - h0) / c_ang
            if t_lo + 1e-12 < t_kink < t_hi - 1e-12:
                is_arc_first = (h0 + 0.5 * (t_lo + t_kink) * c_ang) / COS_GAP_CONE > max_gap
                sub_intervals.append((t_lo, t_kink, is_arc_first))
                sub_intervals.append((t_kink, t_hi, not is_arc_first))
            else:
                sub_intervals.append((t_lo, t_hi, (h0 + 0.5 * (t_lo + t_hi) * c_ang) / COS_GAP_CONE > max_gap))

        i_fa_g = int(cand_a[ka])
        c_over_s = c_ang / s_ang
        w1_u, w1_v, w1_c = -float(u_a @ w1), -float(v_a @ w1), -float(e0_rel @ w1)
        w2_u, w2_v, w2_c = -float(u_a @ w2), -float(v_a @ w2), -float(e0_rel @ w2)
        e0_u, e0_v = float(e0_rel @ u_a), float(e0_rel @ v_a)
        ed_u, ed_v = float(ed @ u_a), float(ed @ v_a)
        m_u, m_v = float(m_dir @ u_a), float(m_dir @ v_a)
        s_u, s_v = float(s_dir @ u_a), float(s_dir @ v_a)

        for ta, tb_i, is_arc in sub_intervals:
            if not is_arc:
                ha, hb = h0 + ta * c_ang, h0 + tb_i * c_ang
                dma, dmb = ha / s_ang, hb / s_ang
                rca, rcb = min(max_gap, ha / COS_GAP_CONE), min(max_gap, hb / COS_GAP_CONE)
                sra = math.sqrt(max(0.0, rca * rca - dma * dma))
                srb = math.sqrt(max(0.0, rcb * rcb - dmb * dmb))
                p0a_u = e0_u + ta * ed_u + ha * c_over_s * m_u
                p0a_v = e0_v + ta * ed_v + ha * c_over_s * m_v
                p0b_u = e0_u + tb_i * ed_u + hb * c_over_s * m_u
                p0b_v = e0_v + tb_i * ed_v + hb * c_over_s * m_v
                poly = [
                    (p0a_u - sra * s_u, p0a_v - sra * s_v),
                    (p0b_u - srb * s_u, p0b_v - srb * s_v),
                    (p0b_u + srb * s_u, p0b_v + srb * s_v),
                    (p0a_u + sra * s_u, p0a_v + sra * s_v),
                ]
            else:
                ua = (h0 + ta * c_ang) / h_max_valid
                ub = (h0 + tb_i * c_ang) / h_max_valid
                u_lo_i, u_hi_i = (ua, ub) if ua <= ub else (ub, ua)
                phi_lo = math.acos(min(1.0, max(0.0, u_hi_i)))
                phi_hi = math.acos(min(1.0, max(0.0, u_lo_i)))
                dphi = phi_hi - phi_lo
                if dphi < 1e-12:
                    continue
                n_seg = min(max(math.ceil(dphi / arc_dphi_max), 2), FOOTPRINT_ARC_MAX_SEGMENTS)
                step = dphi / n_seg
                r_sec = 1.0 / math.cos(0.5 * step)
                mids = phi_hi - (np.arange(n_seg) + 0.5) * step
                u_pts = np.concatenate([[math.cos(phi_hi)], r_sec * np.cos(mids), [math.cos(phi_lo)]])
                s_pts = np.concatenate([[math.sin(phi_hi)], r_sec * np.sin(mids), [math.sin(phi_lo)]])
                hs = u_pts * h_max_valid
                ts = (hs - h0) / c_ang
                s_rad = max_gap * s_pts
                p0_u = e0_u + ts * ed_u + hs * (c_over_s * m_u)
                p0_v = e0_v + ts * ed_v + hs * (c_over_s * m_v)
                u_lo_l = (p0_u - s_rad * s_u).tolist()
                v_lo_l = (p0_v - s_rad * s_v).tolist()
                u_hi_l = (p0_u + s_rad * s_u).tolist()
                v_hi_l = (p0_v + s_rad * s_v).tolist()
                poly = list(zip(u_lo_l, v_lo_l)) + list(zip(reversed(u_hi_l), reversed(v_hi_l)))
            area_s = 0.0
            px0, py0 = poly[-1]
            for qx0, qy0 in poly:
                area_s += px0 * qy0 - py0 * qx0
                px0, py0 = qx0, qy0
            if abs(area_s) < min_area2:
                continue
            if area_s < 0.0:
                poly.reverse()
            poly = _clip_poly_halfplane(poly, w1_u, w1_v, w1_c)
            if len(poly) < 3:
                continue
            poly = _clip_poly_halfplane(poly, w2_u, w2_v, w2_c)
            if len(poly) < 3:
                continue
            poly = _clip_poly_triangle(poly, tri_2d)
            if len(poly) < 3:
                continue
            footprints.append((poly, a0, u_a, v_a, i_fa_g, _Feature(e0, ed, L), nb_e))

    # A convex vertex projects onto the face the disc of the points within 'max_gap' of it inside the gap cone,
    # circumscribed by a polygon and cut by the bisectors of its edges
    for ka, kv in zip(v_pairs_a.tolist(), v_pairs_b.tolist()):
        a0, n_a = ca_tris[ka, 0], ca_n[ka]
        u_a, v_a, tri_2d = frames[ka]
        v_pos = vb_near_pos[kv]
        h = float((v_pos - a0) @ n_a)
        r_cap = min(max_gap, h / COS_GAP_CONE)
        rad_sq = r_cap * r_cap - h * h
        if rad_sq <= (0.1 * res) ** 2:
            continue
        rad = math.sqrt(rad_sq)
        rel_c = (v_pos - h * n_a) - a0
        cx, cy = float(rel_c @ u_a), float(rel_c @ v_a)
        tx0, ty0 = tri_2d[0]
        tx1, ty1 = tri_2d[1]
        tx2, ty2 = tri_2d[2]
        if (
            cx + rad * 1.06 < min(tx0, tx1, tx2)
            or cx - rad * 1.06 > max(tx0, tx1, tx2)
            or cy + rad * 1.06 < min(ty0, ty1, ty2)
            or cy - rad * 1.06 > max(ty0, ty1, ty2)
        ):
            continue
        cos_half = rad / (rad + FOOTPRINT_DISC_TOL_RES * res)
        k_gon = math.ceil(math.pi / math.acos(min(cos_half, 1.0 - 1e-12)))
        k_gon = min(max(k_gon, FOOTPRINT_DISC_MIN_SIDES), FOOTPRINT_DISC_MAX_SIDES)
        r_out = rad / math.cos(math.pi / k_gon)
        angles = np.linspace(0.0, 2.0 * math.pi, k_gon, endpoint=False)
        uc_cos, uc_sin = np.cos(angles), np.sin(angles)
        poly = list(zip((cx + r_out * uc_cos).tolist(), (cy + r_out * uc_sin).tolist()))
        poly = _clip_poly_triangle(poly, tri_2d)
        if len(poly) < 3:
            continue
        v_minus_a = v_pos - a0
        for d_nb in info_b.vert_nbr_dirs[int(near_vb[kv])]:
            poly = _clip_poly_halfplane(poly, float(d_nb @ u_a), float(d_nb @ v_a), float(d_nb @ v_minus_a))
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue
        footprints.append((poly, a0, u_a, v_a, int(cand_a[ka]), _Feature(v_pos, np.zeros(3), 0.0), vb_near_n[kv]))

    raw_items = []
    mid_chunks = []
    for poly_2d, a0, u_a, v_a, i_fa, feature, nb_spec in footprints:
        if len(poly_2d) < 3 or _poly_area2(poly_2d) < min_area2:
            continue
        arr = np.array(poly_2d, dtype=np.float64)
        pts_p = a0 + arr[:, 0:1] * u_a + arr[:, 1:2] * v_a
        pts_q = _project_on_feature(pts_p, feature)
        c_p = pts_p.mean(axis=0, keepdims=True)
        mid_chunks.append(0.5 * np.concatenate([pts_p + pts_q, c_p + _project_on_feature(c_p, feature)], axis=0))
        raw_items.append((poly_2d, pts_p, pts_q, a0, u_a, v_a, i_fa, feature, nb_spec))
    if not raw_items:
        return []

    # A footprint whose midpoints between both sides of the gap all lie inside the union bridges nothing
    all_mids = np.concatenate(mid_chunks, axis=0)
    all_in_union = _points_inside_mesh(all_mids, info_union)
    kept_p: list[np.ndarray] = []
    kept_q: list[np.ndarray] = []
    kept_fa: list[np.ndarray] = []
    kept_nb_spec: list[int | np.ndarray] = []
    face_b_q: list[np.ndarray] = []
    face_b_idx: list[np.ndarray] = []
    cursor = 0
    is_b_convex = info_b.is_convex
    for (poly_2d, pts_p, pts_q, a0, u_a, v_a, i_fa, feature, nb_spec), chunk in zip(raw_items, mid_chunks):
        n_c_m = len(chunk)
        is_buried = all_in_union[cursor : cursor + n_c_m].all()
        cursor += n_c_m
        if is_buried:
            continue
        if not is_b_convex:
            poly = _clip_nonconvex_voronoi(poly_2d, a0, info_a.face_normals[i_fa], u_a, v_a, feature, info_b, res)
            if len(poly) < 3 or _poly_area2(poly) < min_area2:
                continue
            if poly is not poly_2d:
                arr = np.array(poly, dtype=np.float64)
                pts_p = a0 + arr[:, 0:1] * u_a + arr[:, 1:2] * v_a
                pts_q = _project_on_feature(pts_p, feature)
        kept_p.append(pts_p)
        kept_q.append(pts_q)
        kept_fa.append(np.full(len(pts_p), i_fa, dtype=np.int64))
        kept_nb_spec.append(nb_spec)
        if isinstance(nb_spec, int):
            face_b_q.append(pts_q)
            face_b_idx.append(np.full(len(pts_q), nb_spec, dtype=np.int64))

    if not kept_p:
        return []
    all_na_p = _pseudonormal_on_mesh(info_a, np.concatenate(kept_p, axis=0), np.concatenate(kept_fa, axis=0))
    all_nb_face = (
        _pseudonormal_on_mesh(info_b, np.concatenate(face_b_q, axis=0), np.concatenate(face_b_idx, axis=0))
        if face_b_q
        else np.empty((0, 3), dtype=np.float64)
    )
    hulls: list[m3d.Manifold] = []
    p_cur = 0
    fb_cur = 0
    for pts_p, pts_q, nb_spec in zip(kept_p, kept_q, kept_nb_spec):
        n_p = len(pts_p)
        na_p = all_na_p[p_cur : p_cur + n_p]
        p_cur += n_p
        if isinstance(nb_spec, int):
            nb_q = all_nb_face[fb_cur : fb_cur + n_p]
            fb_cur += n_p
        else:
            nb_q = nb_spec[None, :]
        hull_pts = np.concatenate([pts_p, pts_p - embed * na_p, pts_q, pts_q - embed * nb_q], axis=0)
        # FIXME: manifold3d#2295 - 'Manifold.hull_points' returns invalid hulls on thin point sets, so the hull is
        # computed by our own QuickHull instead.
        hull_faces = get_convex_hull_faces(hull_pts)
        if not len(hull_faces):
            continue
        verts_idx, hull_faces = np.unique(hull_faces, return_inverse=True)
        hull = m3d.Manifold(m3d.Mesh64(hull_pts[verts_idx], hull_faces.reshape((-1, 3)).astype(np.uint32)))
        if hull.status() == m3d.Error.NoError and hull.volume() > 0.0:
            hulls.append(hull)
    return hulls


def _canonicalize(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort the vertices and the faces of a mesh, so that its edits do not depend on the order manifold3d emits them."""
    if not len(faces):
        return verts, faces
    v_order = np.lexsort(verts.T[::-1])
    inv_v = np.empty_like(v_order)
    inv_v[v_order] = np.arange(len(v_order))
    verts = np.ascontiguousarray(verts[v_order], dtype=np.float64)
    faces = inv_v[faces]
    shift = np.argmin(faces, axis=1)
    faces = np.take_along_axis(faces, (shift[:, None] + np.arange(3)) % 3, axis=1)
    faces = np.ascontiguousarray(faces[np.lexsort(faces.T[::-1])], dtype=np.int64)
    return verts, faces


def _cavity_holds_ball(verts: np.ndarray, cavity_faces: np.ndarray, diameter: float, abs_vol: float) -> bool:
    """Return whether a cavity can hold a ball of a given diameter.

    The box of the cavity is subdivided into octants around the points that may lie deep enough inside it, and the
    cavity is assumed to hold the ball once too many boxes remain to search, which keeps it.
    """
    if abs_vol < (math.pi / 6.0) * diameter**3:
        return False
    u_v, inv = np.unique(cavity_faces, return_inverse=True)
    cv = np.ascontiguousarray(verts[u_v], dtype=np.float64)
    cf = np.ascontiguousarray(inv.reshape((-1, 3)), dtype=np.int64)
    lo, hi = cv.min(axis=0), cv.max(axis=0)
    if (hi - lo).min() < diameter:
        return False
    tree = igl.AABB()
    tree.init(cv, cf)
    centers = (0.5 * (lo + hi))[None]
    halves = (0.5 * (hi - lo))[None]
    offsets = np.array([(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
    for _ in range(MAX_CAVITY_BALL_DEPTH):
        if not len(centers):
            return False
        dist2, _, _ = tree.squared_distance(cv, cf, centers)
        is_in = igl.fast_winding_number(cv, cf, centers) < -0.5
        depth = np.where(is_in, 1.0, -1.0) * np.sqrt(dist2)
        if (depth >= 0.5 * diameter).any():
            return True
        is_alive = depth + np.linalg.norm(halves, axis=1) >= 0.5 * diameter
        centers = (centers[is_alive, None] + 0.5 * halves[is_alive, None] * offsets).reshape((-1, 3))
        halves = np.repeat(0.5 * halves[is_alive], 8, axis=0)
        if len(centers) > MAX_CAVITY_BALL_BOXES:
            return True
    return False


def _filter_shells(verts: np.ndarray, faces: np.ndarray, max_gap: float, res: float) -> tuple[np.ndarray, np.ndarray]:
    if not len(faces):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    faces_shell, vols = get_shell_volumes(verts, faces)
    n_shells = len(vols)
    if n_shells == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    tris = verts[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = np.bincount(faces_shell, weights=0.5 * np.linalg.norm(cross, axis=1), minlength=n_shells)
    # A shell thinner on average than a thousandth of the resolution is a sliver the union left, thin plates being kept
    is_kept = 2.0 * np.abs(vols) >= 1e-3 * res * areas
    for i_s in np.flatnonzero(is_kept & (vols < 0.0)):
        is_kept[i_s] = _cavity_holds_ball(verts, faces[faces_shell == i_s], max_gap, float(-vols[i_s]))

    # A solid inside another kept one, such as an island whose surrounding cavity was filled, is dropped. The probe
    # steps inward from the largest face of the shell, so that a narrow gap outside it cannot land it in a neighbor.
    kept_ids = np.flatnonzero(is_kept)
    if len(kept_ids) > 1:
        pos_ids = [int(i_s) for i_s in kept_ids if vols[i_s] > 0.0]
        if len(pos_ids) > 1:
            is_changed = True
            while is_changed:
                is_changed = False
                for i_s in list(pos_ids):
                    if not is_kept[i_s]:
                        continue
                    f_s = faces[faces_shell == i_s]
                    t_s = verts[f_s]
                    n_s = np.cross(t_s[:, 1] - t_s[:, 0], t_s[:, 2] - t_s[:, 0])
                    a2_s = np.linalg.norm(n_s, axis=1)
                    k_big = int(np.argmax(a2_s))
                    a2_big = float(a2_s[k_big])
                    if a2_big <= 0.0:
                        continue
                    probe_step = min(1e-3 * math.sqrt(0.5 * a2_big), 0.25 * float(vols[i_s]) / float(areas[i_s]), res)
                    probe = t_s[k_big].mean(axis=0) - (probe_step / a2_big) * n_s[k_big]
                    other_mask = is_kept[faces_shell] & (faces_shell != i_s)
                    if other_mask.any() and float(igl.winding_number(verts, faces[other_mask], probe[None])[0]) > 0.5:
                        is_kept[i_s] = False
                        is_changed = True

    if is_kept.all():
        return verts, faces
    faces = faces[is_kept[faces_shell]]
    if not len(faces):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    used, inv = np.unique(faces, return_inverse=True)
    return verts[used], inv.reshape((-1, 3))


def fuse_meshes(
    meshes: Sequence[tuple[np.ndarray, np.ndarray]], max_gap: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute the surface of the union of closed triangle meshes, bridging the gaps narrower than a given width.

    The meshes may overlap, touch or lie apart. A gap between two meshes is bridged where their surfaces face each
    other within 60 degrees across less than 'max_gap', and the cavities they enclose are filled unless they can hold a
    ball of diameter 'max_gap'. Away from the bridged gaps, the surface stays within the resolution of the input
    surfaces, the smallest of 1e-5 times their size, 1 um and half of 'max_gap', and is simplified within it.

    Parameters
    ----------
    meshes : Sequence[tuple[np.ndarray, np.ndarray]]
        Vertices and faces of each mesh, expressed in the same frame. Each mesh must be closed, edge-manifold and wound
        outward.
    max_gap : float
        Width of the widest gap to bridge between meshes.

    Returns
    -------
    surface : tuple[np.ndarray, np.ndarray] | None
        Vertices and faces of the surface of the union, closed, manifold and wound outward, free of faces with solid or
        empty space on both sides and of faces crossing each other by more than the resolution. None if the union does
        not meet these requirements.
    """
    infos = [_compute_mesh_info(verts, faces) for verts, faces in meshes]
    size = np.linalg.norm(np.ptp(np.concatenate([info.verts for info in infos]), axis=0))
    res = min(1e-5 * size, 1e-6, 0.5 * max_gap)

    # The boolean union leaves a slit between two meshes closer than rounding without touching, so the vertices of a
    # mesh within the resolution of another one are pushed into it along its normal, slightly past its surface
    pushes = []
    for i, info in enumerate(infos):
        push_gap = np.full(len(info.verts), np.inf)
        push = np.zeros((len(info.verts), 3))
        for j, info_j in enumerate(infos):
            if j == i or (info_j.lo > info.hi + res).any() or (info.lo > info_j.hi + res).any():
                continue
            dist2, faces_closest, closest = info_j.tree.squared_distance(info_j.verts, info_j.faces, info.verts)
            normals = _pseudonormal_on_mesh(info_j, closest, faces_closest)
            gap = np.einsum("ij,ij->i", info.verts - closest, normals)
            # A vertex is pushed toward the closest of the meshes it would land in
            is_candidate = (gap > -res) & (dist2 <= res**2) & (gap < push_gap)
            if not is_candidate.any():
                continue
            depth = gap[is_candidate] + PUSH_OVERLAP_RES * res
            targets = info.verts[is_candidate] - depth[:, None] * normals[is_candidate]
            _, faces_target, closest_target = info_j.tree.squared_distance(info_j.verts, info_j.faces, targets)
            normals_target = _pseudonormal_on_mesh(info_j, closest_target, faces_target)
            # A target on the surface of the other mesh counts as landing in it, which welds two coincident sides
            is_in = np.einsum("ij,ij->i", targets - closest_target, normals_target) <= 1e-6 * res
            verts_idx = np.flatnonzero(is_candidate)[is_in]
            push_gap[verts_idx] = gap[verts_idx]
            push[verts_idx] = -depth[is_in, None] * normals[verts_idx]
        pushes.append(push)
    infos = [
        _compute_mesh_info(info.verts + push, info.faces) if push.any() else info for info, push in zip(infos, pushes)
    ]

    manifolds = []
    for info in infos:
        mesh = m3d.Mesh64(info.verts, info.faces.astype(np.uint32))
        # 'merge' merges the mesh in place on manifold3d 3, and returns the merged copy from manifold3d 4 on
        mesh_merged = mesh.merge()
        manifold = m3d.Manifold(mesh_merged if isinstance(mesh_merged, m3d.Mesh64) else mesh)
        if manifold.status() != m3d.Error.NoError:
            return None
        manifolds.append(manifold)
    union = m3d.Manifold.batch_boolean(manifolds, m3d.OpType.Add)
    if union.status() != m3d.Error.NoError:
        return None
    union_mesh = union.to_mesh64()
    info_union = _compute_mesh_info(union_mesh.vert_properties[:, :3], union_mesh.tri_verts.astype(np.int64), False)
    for info in infos:
        _set_gap_ends(info, info_union, max_gap, res)

    bridges = []
    for i, info in enumerate(infos):
        for j, info_j in enumerate(infos):
            if j == i or (info_j.lo > info.hi + max_gap).any() or (info.lo > info_j.hi + max_gap).any():
                continue
            pair_bridges = _build_pair_analytic_bridges(info, info_j, info_union, max_gap, res)
            if pair_bridges is None:
                return None
            bridges += pair_bridges
    union = m3d.Manifold.batch_boolean([union, *bridges], m3d.OpType.Add)
    if union.status() != m3d.Error.NoError or union.is_empty():
        return None
    union_mesh = union.to_mesh64()
    verts, faces = _filter_shells(
        union_mesh.vert_properties[:, :3], union_mesh.tri_verts.astype(np.int64), max_gap, res
    )
    verts, faces = _canonicalize(verts, faces)
    if not len(faces):
        return None

    for _ in range(MAX_CLEANUP_PASSES):
        faces_is_inner = get_faces_inner(verts, faces, res)
        if not faces_is_inner.any():
            break
        cleaner = _LocalSurfaceCleaner(verts, faces, 0.5 * res)
        cleaner.clean_bad_regions(faces_is_inner)
        verts, faces = _canonicalize(*_filter_shells(*cleaner.get_mesh(), max_gap, res))
        if not len(faces):
            return None

    # The decimation checks each collapse locally, which cannot see two sheets brought within the resolution of each
    # other: the regions of the faces found invalid on the result are frozen and the decimation starts over
    verts_is_locked = np.zeros(len(verts), dtype=bool)
    for _ in range(MAX_DECIMATION_TRIES):
        verts_dec, faces_dec = _decimate_quadric_error(
            verts, faces, 1, res**2, tol=res, verts_is_locked=verts_is_locked
        )
        faces_dec = faces_dec.astype(np.int64)
        faces_is_bad = get_faces_inner(verts_dec, faces_dec, res) | get_faces_crossing(verts_dec, faces_dec, res)
        if not faces_is_bad.any():
            return verts_dec, faces_dec
        tris = verts_dec[faces_dec[faces_is_bad]]
        centers = tris.mean(axis=1)
        radii = np.linalg.norm(tris - centers[:, None], axis=2).max(axis=1)
        verts_is_locked |= (np.linalg.norm(verts[:, None] - centers, axis=2) <= radii + 2.0 * res).any(axis=1)
    if get_faces_inner(verts, faces, res).any() or get_faces_crossing(verts, faces, res).any():
        return None
    return verts, faces
