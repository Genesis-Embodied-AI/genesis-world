"""Analytical feature-footprint gap bridging, manifold3d boolean union, and localized thin-feature cleanup."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import igl
import manifold3d as m3d
import numpy as np

from .mesh import build_bvh, get_shell_volumes, query_bvh_box_pairs

__all__ = ["FusedMesh", "fuse_meshes"]


class FusedMesh(NamedTuple):
    """Manifold fused triangle mesh returned by ``fuse_meshes``."""

    verts: np.ndarray
    """Vertex positions, shape (n_verts, 3)."""

    faces: np.ndarray
    """Oriented triangle vertex indices, shape (n_faces, 3)."""


_MAX_OVERLAPPING_BOX_PAIRS = 20_000_000


def _overlapping_box_pairs(
    lo_a: np.ndarray,
    hi_a: np.ndarray,
    lo_b: np.ndarray,
    hi_b: np.ndarray,
    pad: float,
    max_pairs: int = _MAX_OVERLAPPING_BOX_PAIRS,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return index pairs ``(i_a, i_b)`` whose AABBs overlap within ``pad``, or ``None`` if ``max_pairs`` is exceeded."""
    if len(lo_a) == 0 or len(lo_b) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(lo_a) * len(lo_b) <= 65536:
        ov = ((hi_b[None, :, :] >= lo_a[:, None, :] - pad) & (lo_b[None, :, :] <= hi_a[:, None, :] + pad)).all(axis=2)
        if not ov.any():
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        ia, ib = np.nonzero(ov)
        if max_pairs > 0 and len(ia) > max_pairs:
            return None
        return ia, ib
    bvh_b = build_bvh(lo_b, hi_b)
    ia, ib, is_capped = query_bvh_box_pairs(lo_a, hi_a, lo_b, hi_b, bvh_b, pad, max_pairs=max_pairs)
    if is_capped:
        return None
    return ia, ib


# ---------------------------------------------------------------------------
# Fast localized manifold check & thin-feature cleaner (pure numpy, 0s JIT)
# ---------------------------------------------------------------------------


def _get_corners_fan(faces: np.ndarray) -> np.ndarray | None:
    n_verts = int(faces.max(initial=-1)) + 1
    faces_next = np.roll(faces, -1, axis=1)
    edges_key = (faces * n_verts + faces_next).ravel()
    twins_key = (faces_next * n_verts + faces).ravel()
    order = np.argsort(edges_key)
    keys_sorted = edges_key[order]
    if (np.diff(keys_sorted) == 0).any():
        return None
    twins_pos = np.minimum(np.searchsorted(keys_sorted, twins_key), len(edges_key) - 1)
    if (keys_sorted[twins_pos] != twins_key).any():
        return None
    twins = order[twins_pos]
    corners_next = (twins - twins % 3 + (twins % 3 + 1) % 3).tolist()
    n_corners = len(edges_key)
    corners_fan = [-1] * n_corners
    fan_id = 0
    for start in range(n_corners):
        if corners_fan[start] != -1:
            continue
        cur = start
        while corners_fan[cur] == -1:
            corners_fan[cur] = fan_id
            cur = corners_next[cur]
        fan_id += 1
    return np.array(corners_fan, dtype=np.int64).reshape((-1, 3))


def _get_faces_inner(
    verts: np.ndarray, faces: np.ndarray, resolution: float, faces_idx: np.ndarray | None = None
) -> np.ndarray:
    if faces_idx is None:
        faces_idx = np.arange(len(faces))
    faces_is_inner = np.zeros(len(faces), dtype=bool)
    if not len(faces_idx):
        return faces_is_inner
    tris = verts[faces[faces_idx]]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas2 = np.linalg.norm(normals, axis=1)
    diag = float(np.linalg.norm(np.ptp(verts, axis=0)))
    is_judged = areas2 > 2.0 * (1e-9 * diag) ** 2
    faces_idx, tris, normals, areas2 = faces_idx[is_judged], tris[is_judged], normals[is_judged], areas2[is_judged]
    if not len(faces_idx):
        return faces_is_inner
    probes_dist = np.minimum(1e-3 * np.sqrt(0.5 * areas2), resolution)
    probes_offset = (probes_dist / areas2)[:, None] * normals
    centers = tris.mean(axis=1)
    probes = np.concatenate([centers + probes_offset, centers - probes_offset])
    probes_is_out = np.arange(len(probes)) < len(centers)
    if len(probes) <= 2048:
        is_in = igl.winding_number(verts, faces, probes) > 0.5
        wrong = np.flatnonzero(np.where(probes_is_out, is_in, ~is_in))
        faces_is_inner[faces_idx[wrong % len(centers)]] = True
        return faces_is_inner
    w = igl.fast_winding_number(verts, faces, probes)
    n_c = len(centers)
    w_out, w_in = w[:n_c], w[n_c:]
    # Always settle both probes on tiny/needle triangles or severe FWN anomalies (blow-ups / zero jump);
    # settle only the single borderline probe on normal faces to keep exact winding settlement fast.
    e0 = tris[:, 1] - tris[:, 0]
    e1 = tris[:, 2] - tris[:, 1]
    e2 = tris[:, 0] - tris[:, 2]
    max_e2 = np.maximum(np.maximum((e0 * e0).sum(axis=1), (e1 * e1).sum(axis=1)), (e2 * e2).sum(axis=1))
    both_mask = (
        (areas2 < 2.0 * (10.0 * resolution) ** 2)
        | (areas2 * areas2 < (0.1 * resolution) ** 2 * max_e2)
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


def _is_orientation_kept(tris_old: np.ndarray, tris: np.ndarray) -> bool:
    no = _cross3_batch(tris_old[:, 1] - tris_old[:, 0], tris_old[:, 2] - tris_old[:, 0])
    n = _cross3_batch(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    no2 = (no * no).sum(axis=1)
    n2 = (n * n).sum(axis=1)
    # Only enforce orientation preservation on non-degenerate faces (an already-zero-area needle has undefined normal)
    nondeg = no2 > 1e-24
    if nondeg.any():
        if ((no[nondeg] * n[nondeg]).sum(axis=1) <= 0.0).any():
            return False
        if (n2[nondeg] < 1e-12 * no2[nondeg]).any():
            return False
    return True


class _LocalSurfaceCleaner:
    """Manifold-preserving local mesh editor targeting only flagged sliver/needle/fold neighborhoods."""

    def __init__(self, verts: np.ndarray, faces: np.ndarray, tol: float):
        self.verts = verts.copy()
        self.faces = faces.tolist()
        self.faces_is_alive = [True] * len(faces)
        self.verts_faces = [set() for _ in range(len(verts))]
        for i_f, face in enumerate(self.faces):
            for i_v in face:
                self.verts_faces[i_v].add(i_f)
        self.tol = tol
        self.verts_ref = verts
        self.faces_ref = faces
        self.tree = igl.AABB()
        self.tree.init(verts, faces)

    def _append_face(self, face: list[int]) -> int:
        idx = len(self.faces)
        self.faces.append(face)
        self.faces_is_alive.append(True)
        return idx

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
        return self._is_close(np.concatenate([tris.mean(axis=1), np.array(list(verts_pos.values()))]))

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
        # Reject snap if either replacement triangle on j_f would flip or collapse (prevents infinite snap cycles)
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
        self.faces_is_alive[i_f] = False
        for k_v in face:
            self.verts_faces[k_v].discard(i_f)
        self.faces[j_f] = [i_v1, i_v, j_v]
        self.verts_faces[i_v0].discard(j_f)
        self.verts_faces[i_v].add(j_f)
        new_f = self._append_face([i_v, i_v0, j_v])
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

    def clean_bad_regions(self, res: float, initial_bad_mask: np.ndarray, n_rounds: int = 12) -> tuple[bool, set[int]]:
        """Targeted cleanup around flagged faces (1-ring neighborhood). Returns (all_clean, all_touched_verts)."""
        bad_alive_ids = {int(i_f) for i_f in np.flatnonzero(initial_bad_mask) if self.faces_is_alive[i_f]}
        flipped_edges: set[tuple[int, int]] = set()
        all_touched: set[int] = set()
        for _ in range(n_rounds):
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

            # 1. Collapse short edges (< tol) on bad faces (avoids cascading into valence-64 hub neighbors)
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

            # 2. Local fold detection (adjacent faces with n0 . n1 < -0.9) and fold-apex merging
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
                        if float(reg_normals[i_f] @ reg_normals[j_f]) < -0.9:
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

            # 3. Snap / flip / merge bad and fold faces (plus thin faces directly adjacent to bad faces)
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
                # Try face-eliminating operations (snap, then merge) across all corners before edge-flip (avoids flip cycles)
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
            all_touched.update(touched)

            check_faces: set[int] = {i_f for i_f in bad_alive_ids if self.faces_is_alive[i_f]}
            for i_v in touched:
                check_faces.update(self.verts_faces[i_v])

            alive_idx, faces_arr = self._alive_faces_array()
            pos_map = np.full(len(self.faces), -1, dtype=np.int64)
            pos_map[alive_idx] = np.arange(len(alive_idx), dtype=np.int64)
            sub_idx = pos_map[np.fromiter(check_faces, dtype=np.int64, count=len(check_faces))]
            sub_idx = sub_idx[sub_idx >= 0]
            bad_sub = _get_faces_inner(self.verts, faces_arr, res, sub_idx)
            bad_alive_ids = {int(alive_idx[idx]) for idx in np.flatnonzero(bad_sub)}
        return not bad_alive_ids, all_touched

    def get_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        faces = np.array([f for f, alive in zip(self.faces, self.faces_is_alive) if alive], dtype=np.int64).reshape(
            (-1, 3)
        )
        corners_fan = _get_corners_fan(faces)
        assert corners_fan is not None, "Cleanup must preserve closed, oriented edge-manifold connectivity."
        fans_vert = np.zeros(int(corners_fan.max(initial=-1)) + 1, dtype=np.int64)
        fans_vert[corners_fan] = faces
        return self.verts[fans_vert], corners_fan


# ---------------------------------------------------------------------------
# Mesh topology / pseudonormal & 2D polygon clipping helpers
# ---------------------------------------------------------------------------


def _offset_outward(verts: np.ndarray, faces: np.ndarray, face_normals: np.ndarray, eps: float) -> np.ndarray:
    lhs = np.zeros((len(verts), 3, 3), dtype=np.float64)
    rhs = np.zeros((len(verts), 3), dtype=np.float64)
    for k in range(3):
        np.add.at(lhs, faces[:, k], face_normals[:, :, None] * face_normals[:, None, :])
        np.add.at(rhs, faces[:, k], face_normals)
    shift = np.einsum("nij,nj->ni", np.linalg.pinv(lhs, rcond=1e-2, hermitian=True), rhs)
    s_norm = np.linalg.norm(shift, axis=1, keepdims=True)
    shift *= np.minimum(1.0, 1.5 / np.maximum(s_norm, 1e-30))
    return verts + eps * shift


@dataclass
class _MeshInfo:
    """Precomputed geometry, AABB tree, and convex feature data for one closed mesh."""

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


class _RawBridgeItem(NamedTuple):
    """Candidate analytical bridge footprint awaiting batched burial filtering and hull construction."""

    poly: list[tuple[float, float]]
    origin: np.ndarray
    u_a: np.ndarray
    v_a: np.ndarray
    n_a: np.ndarray
    q_pts: np.ndarray
    kind: int
    f_idx: object
    f_extra: object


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


_UNIT_CIRCLES: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_unit_circle(k_gon: int) -> tuple[np.ndarray, np.ndarray]:
    uc = _UNIT_CIRCLES.get(k_gon)
    if uc is None:
        angles = np.linspace(0.0, 2.0 * math.pi, k_gon, endpoint=False)
        uc = (np.cos(angles), np.sin(angles))
        _UNIT_CIRCLES[k_gon] = uc
    return uc


def _precompute_u0_buried(info: _MeshInfo, info_u0: _MeshInfo, max_gap: float, res: float) -> None:
    """100% conservative ball-inside-U0 burial tags (mathematically impossible to miss any exposed pocket)."""
    tris = info.tris
    centers = tris.mean(axis=1)
    radii = np.linalg.norm(tris - centers[:, None, :], axis=2).max(axis=1)
    d2, f_u0, cp = info_u0.tree.squared_distance(info_u0.verts, info_u0.faces, centers)
    n_u0 = _pseudonormal_on_mesh(info_u0, cp, f_u0)
    is_in = np.einsum("ij,ij->i", centers - cp, n_u0) < 0.0
    # Strictly inside U0 everywhere on triangle T (including 2*res margin): can NEVER start an exterior gap segment
    info.face_can_start = ~(is_in & (d2 > (radii + 2.0 * res) ** 2))
    # Strictly deeper than max_gap inside U0 everywhere on T: can NEVER end a gap segment starting outside U0
    info.face_can_end = ~(is_in & (d2 > (radii + max_gap + 2.0 * res) ** 2))

    if len(info.cvx_e0):
        e_mid = 0.5 * (info.cvx_e0 + info.cvx_e1)
        e_rad = 0.5 * info.cvx_e_len
        d2_e, f_e, cp_e = info_u0.tree.squared_distance(info_u0.verts, info_u0.faces, e_mid)
        n_e = _pseudonormal_on_mesh(info_u0, cp_e, f_e)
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
    """Fast 1D 3-vector cross product avoiding numpy 2.x np.cross moveaxis/dispatch overhead."""
    return np.array(
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
        dtype=np.float64,
    )


def _cross3_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast (N, 3) cross product avoiding numpy 2.x np.cross moveaxis overhead."""
    out = np.empty_like(a)
    out[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    out[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    out[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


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


def _clip_nonconvex_voronoi(
    poly_2d: list[tuple[float, float]],
    a0: np.ndarray,
    n_a: np.ndarray,
    u_a: np.ndarray,
    v_a: np.ndarray,
    q_fn,
    info_b: _MeshInfo,
    res: float,
) -> list[tuple[float, float]]:
    if info_b.is_convex:
        return poly_2d
    vb, fb, tree_b = info_b.verts, info_b.faces, info_b.tree
    for _ in range(6):
        if len(poly_2d) < 3:
            return []
        arr = np.array(poly_2d, dtype=np.float64)
        pts_3d = a0 + arr[:, 0:1] * u_a + arr[:, 1:2] * v_a
        q_feat = q_fn(pts_3d)
        d_feat = np.linalg.norm(q_feat - pts_3d, axis=1)
        d2_b, _, q_act = tree_b.squared_distance(vb, fb, pts_3d)
        d_act = np.sqrt(d2_b)
        diff = d_feat - d_act
        # Only clip vertices whose closer feature on non-convex B has cos <= 0.5 (genuinely outside the gap cone);
        # if cos > 0.5, the vertex is still a valid gap point and clipping with a linear bisector can over-clip.
        away_viol = (diff > 0.5 * res) & (((q_act - pts_3d) @ n_a) <= 0.5 * d_act)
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


def _safe_positive_hull(pts: np.ndarray) -> m3d.Manifold | None:
    """Deterministic, scipy-free 3D QuickHull (conflict-list incremental hull) -> strictly positive-volume Manifold."""
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    n = len(pts)
    if n < 4:
        return None
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    span = hi - lo
    if float(span.min()) <= 1e-12 or float(span[0] * span[1] * span[2]) <= 1e-26:
        return None
    c = 0.5 * (lo + hi)
    rel = pts - c
    scale = math.sqrt(float((rel * rel).sum(axis=1).max()))
    if scale <= 1e-15:
        return None
    P_list = (rel * (1.0 / scale)).tolist()

    keep: list[int] = []
    P_k: list[list[float]] = []
    for i, pi in enumerate(P_list):
        px, py, pz = pi
        dup = False
        for qx, qy, qz in P_k:
            dx, dy, dz = px - qx, py - qy, pz - qz
            if dx * dx + dy * dy + dz * dz < 1e-16:
                dup = True
                break
        if not dup:
            keep.append(i)
            P_k.append(pi)
    m = len(P_k)
    if m < 4:
        return None

    # Initial maximal-ish tetrahedron
    i0 = min(range(m), key=lambda i: P_k[i][0])
    p0x, p0y, p0z = P_k[i0]
    i1, best_d = -1, -1.0
    for i, (px, py, pz) in enumerate(P_k):
        dx, dy, dz = px - p0x, py - p0y, pz - p0z
        d2 = dx * dx + dy * dy + dz * dz
        if d2 > best_d:
            best_d = d2
            i1 = i
    if best_d < 1e-16:
        return None
    inv01 = 1.0 / math.sqrt(best_d)
    e01x, e01y, e01z = (P_k[i1][0] - p0x) * inv01, (P_k[i1][1] - p0y) * inv01, (P_k[i1][2] - p0z) * inv01
    i2, best_d = -1, -1.0
    for i, (px, py, pz) in enumerate(P_k):
        dx, dy, dz = px - p0x, py - p0y, pz - p0z
        t = dx * e01x + dy * e01y + dz * e01z
        rx, ry, rz = dx - t * e01x, dy - t * e01y, dz - t * e01z
        d2 = rx * rx + ry * ry + rz * rz
        if d2 > best_d:
            best_d = d2
            i2 = i
    if best_d < 1e-16:
        return None
    p2x, p2y, p2z = P_k[i2][0] - p0x, P_k[i2][1] - p0y, P_k[i2][2] - p0z
    n0x = e01y * p2z - e01z * p2y
    n0y = e01z * p2x - e01x * p2z
    n0z = e01x * p2y - e01y * p2x
    n0l = math.sqrt(n0x * n0x + n0y * n0y + n0z * n0z)
    if n0l < 1e-14:
        return None
    n0x /= n0l
    n0y /= n0l
    n0z /= n0l
    i3, best_d, best_s = -1, -1.0, 0.0
    for i, (px, py, pz) in enumerate(P_k):
        s = (px - p0x) * n0x + (py - p0y) * n0y + (pz - p0z) * n0z
        a = abs(s)
        if a > best_d:
            best_d = a
            best_s = s
            i3 = i
    if best_d < 1e-9:
        return None
    if best_s > 0.0:
        i1, i2 = i2, i1

    ix = 0.25 * (P_k[i0][0] + P_k[i1][0] + P_k[i2][0] + P_k[i3][0])
    iy = 0.25 * (P_k[i0][1] + P_k[i1][1] + P_k[i2][1] + P_k[i3][1])
    iz = 0.25 * (P_k[i0][2] + P_k[i1][2] + P_k[i2][2] + P_k[i3][2])

    def make_face(a: int, b: int, c_i: int):
        pax, pay, paz = P_k[a]
        pbx, pby, pbz = P_k[b]
        pcx, pcy, pcz = P_k[c_i]
        ux, uy, uz = pbx - pax, pby - pay, pbz - paz
        vx, vy, vz = pcx - pax, pcy - pay, pcz - paz
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl <= 1e-14:
            return None
        inv = 1.0 / nl
        nx *= inv
        ny *= inv
        nz *= inv
        df = nx * pax + ny * pay + nz * paz
        if nx * ix + ny * iy + nz * iz > df:
            return None
        return [a, b, c_i, nx, ny, nz, df, []]  # last slot: conflict list of (dist, pt_idx)

    init_faces = [make_face(i0, i1, i2), make_face(i0, i3, i1), make_face(i1, i3, i2), make_face(i2, i3, i0)]
    if any(f is None for f in init_faces):
        return None
    faces = init_faces

    def assign_points(pt_indices: list[int], target_faces: list) -> None:
        for p in pt_indices:
            px, py, pz = P_k[p]
            best_f = None
            best_sd = 1e-10
            for f in target_faces:
                sd = f[3] * px + f[4] * py + f[5] * pz - f[6]
                if sd > best_sd:
                    best_sd = sd
                    best_f = f
            if best_f is not None:
                best_f[7].append((best_sd, p))

    assign_points([i for i in range(m) if i != i0 and i != i1 and i != i2 and i != i3], faces)

    while True:
        # Pick face with farthest outside conflict point (deterministic tie-break by face & pt index)
        best_p = -1
        best_d = 1e-10
        for f in faces:
            for sd, p in f[7]:
                if sd > best_d:
                    best_d = sd
                    best_p = p
        if best_p < 0:
            break
        px, py, pz = P_k[best_p]
        vis = [f[3] * px + f[4] * py + f[5] * pz - f[6] > 1e-11 for f in faces]
        if not any(vis):
            # Remove best_p from conflict lists and continue
            for f in faces:
                if f[7]:
                    f[7] = [(sd, p) for sd, p in f[7] if p != best_p]
            continue
        while True:
            edge_owner: dict[tuple[int, int], int] = {}
            for fi, f in enumerate(faces):
                if not vis[fi]:
                    a, b, c_i = f[0], f[1], f[2]
                    edge_owner[(a, b)] = fi
                    edge_owner[(b, c_i)] = fi
                    edge_owner[(c_i, a)] = fi
            horizon = []
            expanded = False
            for fi, f in enumerate(faces):
                if not vis[fi]:
                    continue
                a, b, c_i = f[0], f[1], f[2]
                for u, v in ((a, b), (b, c_i), (c_i, a)):
                    opp = edge_owner.get((v, u))
                    if opp is not None:
                        nf = make_face(u, v, best_p)
                        if nf is None:
                            vis[opp] = True
                            expanded = True
                        else:
                            horizon.append(nf)
            if not expanded:
                break
        if not horizon:
            return None
        orphan_pts: list[int] = []
        kept_faces = []
        for f, is_v in zip(faces, vis):
            if is_v:
                for _, p in f[7]:
                    if p != best_p:
                        orphan_pts.append(p)
            else:
                kept_faces.append(f)
        assign_points(orphan_pts, horizon)
        faces = kept_faces + horizon

    vmap: dict[int, int] = {}
    used_orig: list[int] = []
    f_out: list[tuple[int, int, int]] = []
    for f in faces:
        a, b, c_i = f[0], f[1], f[2]
        ra = vmap.get(a)
        if ra is None:
            ra = len(used_orig)
            vmap[a] = ra
            used_orig.append(keep[a])
        rb = vmap.get(b)
        if rb is None:
            rb = len(used_orig)
            vmap[b] = rb
            used_orig.append(keep[b])
        rc = vmap.get(c_i)
        if rc is None:
            rc = len(used_orig)
            vmap[c_i] = rc
            used_orig.append(keep[c_i])
        f_out.append((ra, rb, rc))
    if len(f_out) < 4:
        return None
    hv = np.ascontiguousarray(pts[used_orig], dtype=np.float64)
    hf = np.array(f_out, dtype=np.uint32)
    h = m3d.Manifold(m3d.Mesh64(hv, hf))
    if not h.is_empty() and h.status() == m3d.Error.NoError and h.volume() > 0.0:
        return h
    return None


def _build_pair_analytic_bridges(
    info_a: _MeshInfo,
    info_b: _MeshInfo,
    info_u0: _MeshInfo,
    max_gap: float,
    res: float,
) -> list[m3d.Manifold] | None:
    """Build exact analytical convex bridge hulls for all open face-face, face-edge, and face-vertex gaps A -> B."""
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
    cand_a = cand_a[(max_q_dot_n - np.einsum("ij,ij->i", p0_all, na_all)) > 0.5 * res]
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
    gap_eff = max_gap
    min_area2 = (0.05 * res) ** 2
    arc_dphi_max = 2.0 * math.acos(min(gap_eff / (gap_eff + 0.15 * res), 1.0 - 1e-12))

    # Spatial pair pre-filtering across candidate faces of A and nearby features of B.
    ca_tris = info_a.tris[cand_a]
    ca_lo, ca_hi = info_a.tris_lo[cand_a], info_a.tris_hi[cand_a]
    ca_n = info_a.face_normals[cand_a]
    ca_d = np.einsum("ij,ij->i", ca_tris[:, 0], ca_n)

    f_pairs_a, f_pairs_b = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(near_fb):
        pairs_f = _overlapping_box_pairs(ca_lo, ca_hi, fb_lo, fb_hi, gap_eff)
        if pairs_f is None:
            return None
        ia_f, ib_f = pairs_f
        if len(ia_f):
            is_opp = np.einsum("ij,ij->i", ca_n[ia_f], fb_n[ib_f]) < -0.5
            ia_f, ib_f = ia_f[is_opp], ib_f[is_opp]
        if len(ia_f):
            h_b = np.einsum("ijk,ik->ij", fb_tris[ib_f], ca_n[ia_f]) - ca_d[ia_f, None]
            h_a = np.einsum("ijk,ik->ij", ca_tris[ia_f] - fb_tris[ib_f, 0:1, :], fb_n[ib_f])
            is_kept_f = (h_b.max(axis=1) > 0.5 * res) & (h_b.min(axis=1) < gap_eff) & (h_a.max(axis=1) > 0.0)
            f_pairs_a, f_pairs_b = ia_f[is_kept_f], ib_f[is_kept_f]

    e_pairs_a, e_pairs_b = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(near_eb):
        eb_e1 = info_b.cvx_e1[near_eb]
        pairs_e = _overlapping_box_pairs(ca_lo, ca_hi, eb_lo, eb_hi, gap_eff)
        if pairs_e is None:
            return None
        ia_e, ib_e = pairs_e
        if len(ia_e):
            c_e = np.einsum("ij,ij->i", ca_n[ia_e], eb_dir[ib_e])
            s_sq_e = 1.0 - c_e * c_e
            is_cone = s_sq_e >= 0.25 - 1e-9
            ia_e, ib_e, s_sq_e = ia_e[is_cone], ib_e[is_cone], s_sq_e[is_cone]
        if len(ia_e):
            h0_e = np.einsum("ij,ij->i", eb_e0[ib_e], ca_n[ia_e]) - ca_d[ia_e]
            h1_e = np.einsum("ij,ij->i", eb_e1[ib_e], ca_n[ia_e]) - ca_d[ia_e]
            s_e = np.sqrt(np.maximum(s_sq_e, 1e-30))
            in_slab = (np.maximum(h0_e, h1_e) > 0.5 * res) & (np.minimum(h0_e, h1_e) < gap_eff * s_e)
            ia_e, ib_e = ia_e[in_slab], ib_e[in_slab]
            if len(ia_e):
                rel_a = ca_tris[ia_e] - eb_e0[ib_e, None, :]
                in_w1 = np.einsum("ijk,ik->ij", rel_a, eb_w1[ib_e]).max(axis=1) > -1e-12
                in_w2 = np.einsum("ijk,ik->ij", rel_a, eb_w2[ib_e]).max(axis=1) > -1e-12
                is_kept_e = in_w1 & in_w2
                e_pairs_a, e_pairs_b = ia_e[is_kept_e], ib_e[is_kept_e]

    v_pairs_a, v_pairs_b = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(near_vb):
        pairs_v = _overlapping_box_pairs(ca_lo, ca_hi, vb_near_pos, vb_near_pos, gap_eff)
        if pairs_v is None:
            return None
        ia_v, ib_v = pairs_v
        if len(ia_v):
            h_v = np.einsum("ij,ij->i", vb_near_pos[ib_v], ca_n[ia_v]) - ca_d[ia_v]
            is_kept_v = (h_v > 0.5 * res) & (h_v < gap_eff)
            v_pairs_a, v_pairs_b = ia_v[is_kept_v], ib_v[is_kept_v]

    if not (len(f_pairs_a) or len(e_pairs_a) or len(v_pairs_a)):
        return []

    # Cache per-face 2D frames only for cand_a faces that have at least one surviving pair
    frames: dict[int, tuple[np.ndarray, np.ndarray, tuple[tuple[float, float], ...]]] = {}

    def _get_frame(ka: int):
        fr = frames.get(ka)
        if fr is None:
            fr = _frame_for_face(ca_tris[ka], ca_n[ka])
            frames[ka] = fr
        return fr

    raw_items: list[_RawBridgeItem] = []
    mid_chunks: list[np.ndarray] = []

    def _queue_raw(
        poly_2d: list[tuple[float, float]], a0: np.ndarray, u_a: np.ndarray, v_a: np.ndarray, i_fa: int, q_fn, nb_fn
    ):
        if len(poly_2d) < 3 or _poly_area2(poly_2d) < min_area2:
            return
        arr = np.array(poly_2d, dtype=np.float64)
        pts_p = a0 + arr[:, 0:1] * u_a + arr[:, 1:2] * v_a
        pts_q = q_fn(pts_p)
        c_p = pts_p.mean(axis=0, keepdims=True)
        mid_chunks.append(0.5 * np.concatenate([pts_p + pts_q, c_p + q_fn(c_p)], axis=0))
        raw_items.append((poly_2d, pts_p, pts_q, a0, u_a, v_a, i_fa, q_fn, nb_fn))

    # ---- Case 1: Face-Face ----
    for ka, kf in zip(f_pairs_a.tolist(), f_pairs_b.tolist()):
        a0, n_a, d_a = ca_tris[ka, 0], ca_n[ka], float(ca_d[ka])
        u_a, v_a, tri_2d = _get_frame(ka)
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
        poly = _clip_poly_halfplane(poly, un, vn, gap_eff - base_d)
        if len(poly) < 3:
            continue
        i_fa_g, i_fb_g = int(cand_a[ka]), int(near_fb[kf])

        def _q_face(pts, _b0=b0, _nb=nb):
            return pts - (((pts - _b0) @ _nb)[:, None] * _nb[None, :])

        _queue_raw(poly, a0, u_a, v_a, i_fa_g, _q_face, i_fb_g)

    # ---- Case 2: Face-Edge (exact circumscribed tangent polygon for ellipse arc) ----
    for ka, ke in zip(e_pairs_a.tolist(), e_pairs_b.tolist()):
        a0, n_a = ca_tris[ka, 0], ca_n[ka]
        u_a, v_a, tri_2d = _get_frame(ka)
        ed = eb_dir[ke]
        c_ang = float(ed[0] * n_a[0] + ed[1] * n_a[1] + ed[2] * n_a[2])
        s_ang = math.sqrt(max(1.0 - c_ang * c_ang, 1e-30))
        e0, L = eb_e0[ke], float(eb_len[ke])
        e0_rel = e0 - a0
        h0 = float(e0_rel[0] * n_a[0] + e0_rel[1] * n_a[1] + e0_rel[2] * n_a[2])
        h_max_valid = gap_eff * s_ang
        if abs(c_ang) < 1e-12:
            if h0 <= 0.5 * res or h0 >= h_max_valid:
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
            t_kink = (0.5 * gap_eff - h0) / c_ang
            if t_lo + 1e-12 < t_kink < t_hi - 1e-12:
                is_arc_first = 2.0 * (h0 + 0.5 * (t_lo + t_kink) * c_ang) > gap_eff
                sub_intervals.append((t_lo, t_kink, is_arc_first))
                sub_intervals.append((t_kink, t_hi, not is_arc_first))
            else:
                sub_intervals.append((t_lo, t_hi, 2.0 * (h0 + 0.5 * (t_lo + t_hi) * c_ang) > gap_eff))

        i_fa_g = int(cand_a[ka])

        def _q_edge(pts, _e0=e0, _ed=ed, _L=L):
            t_p = np.clip((pts - _e0) @ _ed, 0.0, _L)
            return _e0 + t_p[:, None] * _ed[None, :]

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
                rca, rcb = min(gap_eff, 2.0 * ha), min(gap_eff, 2.0 * hb)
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
                n_seg = min(max(math.ceil(dphi / arc_dphi_max), 2), 24)
                step = dphi / n_seg
                r_sec = 1.0 / math.cos(0.5 * step)
                mids = phi_hi - (np.arange(n_seg) + 0.5) * step
                u_pts = np.concatenate([[math.cos(phi_hi)], r_sec * np.cos(mids), [math.cos(phi_lo)]])
                s_pts = np.concatenate([[math.sin(phi_hi)], r_sec * np.sin(mids), [math.sin(phi_lo)]])
                hs = u_pts * h_max_valid
                ts = (hs - h0) / c_ang
                s_rad = gap_eff * s_pts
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
            _queue_raw(poly, a0, u_a, v_a, i_fa_g, _q_edge, nb_e)

    # ---- Case 3: Face-Vertex ----
    for ka, kv in zip(v_pairs_a.tolist(), v_pairs_b.tolist()):
        a0, n_a = ca_tris[ka, 0], ca_n[ka]
        u_a, v_a, tri_2d = _get_frame(ka)
        v_pos = vb_near_pos[kv]
        h = float((v_pos - a0) @ n_a)
        r_cap = min(gap_eff, 2.0 * h)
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
        cos_half = rad / (rad + 0.2 * res)
        k_gon = min(max(math.ceil(math.pi / math.acos(min(cos_half, 1.0 - 1e-12))), 10), 36)
        r_out = rad / math.cos(math.pi / k_gon)
        uc_cos, uc_sin = _get_unit_circle(k_gon)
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
        i_fa_g, nb_v = int(cand_a[ka]), vb_near_n[kv]

        def _q_vert(pts, _vp=v_pos):
            return np.broadcast_to(_vp, pts.shape).copy()

        _queue_raw(poly, a0, u_a, v_a, i_fa_g, _q_vert, nb_v)

    if not raw_items:
        return []

    # ONE batched U0 burial test + ONE batched pseudonormal lookup for both A and B!
    all_mids = np.concatenate(mid_chunks, axis=0)
    all_in_u0 = _points_inside_mesh(all_mids, info_u0)
    kept_p: list[np.ndarray] = []
    kept_q: list[np.ndarray] = []
    kept_fa: list[np.ndarray] = []
    kept_nb_spec: list[int | np.ndarray] = []
    face_b_q: list[np.ndarray] = []
    face_b_idx: list[np.ndarray] = []
    cursor = 0
    is_b_convex = info_b.is_convex
    for (poly_2d, pts_p, pts_q, a0, u_a, v_a, i_fa, q_fn, nb_spec), chunk in zip(raw_items, mid_chunks):
        n_c_m = len(chunk)
        is_buried = all_in_u0[cursor : cursor + n_c_m].all()
        cursor += n_c_m
        if is_buried:
            continue
        if not is_b_convex:
            poly = _clip_nonconvex_voronoi(poly_2d, a0, info_a.face_normals[i_fa], u_a, v_a, q_fn, info_b, res)
            if len(poly) < 3 or _poly_area2(poly) < min_area2:
                continue
            if poly is not poly_2d:
                arr = np.array(poly, dtype=np.float64)
                pts_p = a0 + arr[:, 0:1] * u_a + arr[:, 1:2] * v_a
                pts_q = q_fn(pts_p)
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
        all_pts = np.concatenate([pts_p, pts_p - embed * na_p, pts_q, pts_q - embed * nb_q], axis=0)
        h = _safe_positive_hull(all_pts)
        if h is not None:
            hulls.append(h)
    return hulls


# ---------------------------------------------------------------------------
# Cavity filtering, canonicalization, and top-level fuse()
# ---------------------------------------------------------------------------


def _canonicalize(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
    for _ in range(40):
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
        if len(centers) > 500_000:
            return True
    return False


def _filter_shells(
    verts: np.ndarray, faces: np.ndarray, max_gap: float, res: float, check_cavities: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    if not len(faces):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    faces_shell, vols = get_shell_volumes(verts, faces)
    n_shells = len(vols)
    if n_shells == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    tris = verts[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = np.bincount(faces_shell, weights=0.5 * np.linalg.norm(cross, axis=1), minlength=n_shells)
    # Drop only truly degenerate near-zero-volume shells (thickness < 1e-3 * res) so thin valid plates are preserved.
    is_kept = 2.0 * np.abs(vols) >= 1e-3 * res * areas
    if check_cavities:
        for i_s in np.flatnonzero(is_kept & (vols < 0.0)):
            is_kept[i_s] = _cavity_holds_ball(verts, faces[faces_shell == i_s], max_gap, float(-vols[i_s]))

    # Drop any positive-volume island buried inside surviving solid (e.g. after its enclosing cavity was removed).
    # Probe strictly inward into shell i_s so a narrow exterior gap cannot place the probe inside a disjoint neighbor.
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


def fuse_meshes(meshes: Sequence[tuple[np.ndarray, np.ndarray]], max_gap: float) -> FusedMesh | None:
    """Fuse closed manifold triangle meshes into one manifold surface, bridging gaps narrower than max_gap.

    Parameters
    ----------
    meshes : Sequence of (verts, faces)
        Input closed, consistently oriented edge-manifold triangle meshes.
    max_gap : float
        Maximum gap width to bridge between distinct input meshes, in the same length units as vertices.

    Returns
    -------
    FusedMesh | None
        Manifold fused ``FusedMesh(verts, faces)``, or ``None`` if boolean union or surface cleanup fails to produce a
        valid manifold output.
    """
    if not meshes:
        raise ValueError("meshes must be a non-empty sequence of (verts, faces) pairs.")
    if not np.isfinite(max_gap) or max_gap <= 0.0:
        raise ValueError(f"max_gap must be finite and positive, got {max_gap}.")
    infos = []
    for i_m, (v, f) in enumerate(meshes):
        v_arr = np.asarray(v, dtype=np.float64)
        f_arr = np.asarray(f)
        if v_arr.ndim != 2 or v_arr.shape[1] != 3 or len(v_arr) == 0:
            raise ValueError(f"meshes[{i_m}] vertices must be a non-empty (N, 3) array.")
        if f_arr.dtype.kind not in ("i", "u"):
            raise ValueError(f"meshes[{i_m}] faces must have an integer dtype, got {f_arr.dtype}.")
        f_arr = f_arr.astype(np.int64, copy=False)
        if f_arr.ndim != 2 or f_arr.shape[1] != 3 or len(f_arr) == 0:
            raise ValueError(f"meshes[{i_m}] must be a closed, consistently oriented edge-manifold mesh.")
        if f_arr.min() < 0 or f_arr.max() >= len(v_arr):
            raise ValueError(f"meshes[{i_m}] face indices are out of range for {len(v_arr)} vertices.")
        if not np.isfinite(v_arr).all():
            raise ValueError(f"meshes[{i_m}] vertices must be finite.")
        if _get_corners_fan(f_arr) is None:
            raise ValueError(f"meshes[{i_m}] must be a closed, consistently oriented edge-manifold mesh.")
        infos.append(_compute_mesh_info(v_arr, f_arr, build_features=True))
    diag = float(np.linalg.norm(np.ptp(np.concatenate([m.verts for m in infos]), axis=0)))
    res = min(1e-5 * diag, 1e-6, 0.5 * max_gap)
    n_m = len(infos)

    has_neighbor = [
        any(
            i != j and (infos[i].lo <= infos[j].hi + max_gap).all() and (infos[j].lo <= infos[i].hi + max_gap).all()
            for j in range(n_m)
        )
        for i in range(n_m)
    ]

    active_idx = [i for i in range(n_m) if has_neighbor[i]]
    isolated_idx = [i for i in range(n_m) if not has_neighbor[i]]

    if not active_idx:
        v_list = [infos[i].verts for i in isolated_idx]
        f_list = []
        v_off = 0
        for i in isolated_idx:
            f_list.append(infos[i].faces + v_off)
            v_off += len(infos[i].verts)
        verts, faces = _canonicalize(np.concatenate(v_list), np.concatenate(f_list))
        return FusedMesh(verts, faces)

    input_manifolds: list[m3d.Manifold] = []
    for i in active_idx:
        info = infos[i]
        v_in = _offset_outward(info.verts, info.faces, info.face_normals, 0.28 * res)
        mesh = m3d.Mesh64(
            np.ascontiguousarray(v_in, dtype=np.float64), np.ascontiguousarray(info.faces, dtype=np.uint32)
        )
        try:
            m = m3d.Manifold(mesh)
        except m3d.ManifoldError:
            m = None
        if m is None or m.status() != m3d.Error.NoError:
            mesh.merge()
            try:
                m = m3d.Manifold(mesh)
            except m3d.ManifoldError:
                return None
        if m.status() != m3d.Error.NoError:
            return None
        input_manifolds.append(m)

    # Step 1: Initial union U0 seals sub-resolution cracks and tags strictly buried features.
    u0 = m3d.Manifold.batch_boolean(input_manifolds, m3d.OpType.Add)
    if u0.status() != m3d.Error.NoError or u0.is_empty():
        return None
    out0 = u0.to_mesh64()
    info_u0 = _compute_mesh_info(out0.vert_properties[:, :3], out0.tri_verts.astype(np.int64), build_features=False)
    for i in active_idx:
        _precompute_u0_buried(infos[i], info_u0, max_gap, res)

    # Step 2: Analytical feature-footprint gap bridges for all close ordered pairs (i, j)
    bridges: list[m3d.Manifold] = []
    for i in active_idx:
        for j in active_idx:
            if i == j:
                continue
            if (infos[i].lo > infos[j].hi + max_gap).any() or (infos[j].lo > infos[i].hi + max_gap).any():
                continue
            pair_bridges = _build_pair_analytic_bridges(infos[i], infos[j], info_u0, max_gap, res)
            if pair_bridges is None:
                return None
            bridges.extend(pair_bridges)

    if bridges:
        union = m3d.Manifold.batch_boolean([u0, *bridges], m3d.OpType.Add)
        if union.status() != m3d.Error.NoError or union.is_empty():
            return None
    else:
        union = u0
    # Collapse sub-resolution micro-slivers and near-coincident vertices emitted along boolean intersection curves.
    union = union.simplify(min(5e-5 * diag, 0.01 * max_gap))
    if union.status() != m3d.Error.NoError or union.is_empty():
        return None
    out = union.to_mesh64()
    verts = np.ascontiguousarray(out.vert_properties[:, :3], dtype=np.float64)
    faces = np.ascontiguousarray(out.tri_verts, dtype=np.int64)

    # Step 3: Filter degenerate shells and cavities too small to hold a ball of diameter max_gap
    verts, faces = _filter_shells(verts, faces, max_gap, res)
    if not len(faces):
        return None

    # Step 4: Canonicalize, then run localized cleanup (up to 4 global passes) strictly on flagged faces
    verts, faces = _canonicalize(verts, faces)
    is_clean = False
    for _ in range(4):
        bad_mask = _get_faces_inner(verts, faces, res)
        if not bad_mask.any():
            is_clean = True
            break
        cleaner = _LocalSurfaceCleaner(verts, faces, 0.5 * res)
        all_clean, _ = cleaner.clean_bad_regions(res, bad_mask, n_rounds=12)
        verts, faces = cleaner.get_mesh()
        verts, faces = _filter_shells(verts, faces, max_gap, res, check_cavities=False)
        if not len(faces):
            return None
        verts, faces = _canonicalize(verts, faces)
        if all_clean:
            is_clean = True
            break

    if not is_clean and _get_faces_inner(verts, faces, res).any():
        return None

    if isolated_idx:
        v_list = [verts] + [infos[i].verts for i in isolated_idx]
        f_list = [faces]
        v_off = len(verts)
        for i in isolated_idx:
            f_list.append(infos[i].faces + v_off)
            v_off += len(infos[i].verts)
        verts, faces = _canonicalize(np.concatenate(v_list), np.concatenate(f_list))

    return FusedMesh(verts, faces)
