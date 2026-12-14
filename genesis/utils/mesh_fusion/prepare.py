"""Input validation, offsets for interacting meshes, and data for gap filling."""

from collections.abc import Sequence
from typing import NamedTuple

import numba as nb
import numpy as np

from .bvh import build_bvh
from .config import DEFAULT_CONFIG, FusionConfig, get_resolution
from .footprints import FusionMesh
from .needles import face_components, is_closed_oriented_edges
from .types import MeshPrecomp


class PreparedMeshes(NamedTuple):
    """Input mesh geometry, offset solids, and tolerances used to build gap fills."""

    infos: list[FusionMesh]
    solids: list[tuple[np.ndarray, np.ndarray]]
    depths: list[np.ndarray]
    precomps: list[MeshPrecomp]
    resolution: float
    eps: float
    sagitta: float
    flat_angle: float


def prepare_meshes(
    meshes: Sequence[tuple[np.ndarray, np.ndarray]], max_gap: float, config: FusionConfig
) -> PreparedMeshes:
    """Validate the input meshes and prepare their offsets, face bounds, and gap tolerances."""
    if not meshes:
        raise ValueError("meshes must contain at least one mesh.")
    if not np.isfinite(max_gap) or max_gap <= 0.0:
        raise ValueError(f"max_gap must be finite and positive, got {max_gap}.")
    normalized: list[tuple[np.ndarray, np.ndarray]] = []
    for i_m, (verts, faces) in enumerate(meshes):
        verts_arr = np.asarray(verts, dtype=np.float64)
        faces_raw = np.asarray(faces)
        if faces_raw.dtype.kind not in ("i", "u"):
            raise ValueError(f"meshes[{i_m}] faces must have an integer dtype, got {faces_raw.dtype}.")
        faces_arr = np.asarray(faces_raw, dtype=np.int64)
        if verts_arr.ndim != 2 or verts_arr.shape[1] != 3 or len(verts_arr) == 0:
            raise ValueError(f"meshes[{i_m}] vertices must be a non-empty (N, 3) array, got shape {verts_arr.shape}.")
        if not np.isfinite(verts_arr).all():
            raise ValueError(f"meshes[{i_m}] vertices must be finite.")
        if faces_arr.ndim != 2 or faces_arr.shape[1] != 3 or len(faces_arr) == 0:
            raise ValueError(f"meshes[{i_m}] faces must be a non-empty (M, 3) array, got shape {faces_arr.shape}.")
        if faces_arr.min() < 0 or faces_arr.max() >= len(verts_arr):
            raise ValueError(f"meshes[{i_m}] face indices out of range for {len(verts_arr)} vertices.")
        used_verts, inv_idx = np.unique(faces_arr, return_inverse=True)
        if len(used_verts) < len(verts_arr):
            verts_arr = verts_arr[used_verts]
            faces_arr = inv_idx.reshape((-1, 3))
        if (
            (faces_arr[:, 0] == faces_arr[:, 1]).any()
            or (faces_arr[:, 1] == faces_arr[:, 2]).any()
            or (faces_arr[:, 2] == faces_arr[:, 0]).any()
        ):
            raise ValueError(f"meshes[{i_m}] contains a triangle with duplicate vertex indices.")
        if not is_closed_oriented_edges(faces_arr):
            raise ValueError(f"meshes[{i_m}] must be a closed, consistently oriented edge-manifold mesh.")
        normalized.append((verts_arr, faces_arr))

    verts_all = np.concatenate([verts for verts, _ in normalized])
    diag = np.linalg.norm(np.ptp(verts_all, axis=0))
    resolution = get_resolution(diag)
    eps = config.eps_rel * resolution
    sagitta = config.sagitta_rel * resolution
    flat_angle = np.sqrt(config.flat_angle_scale * eps / max_gap)

    infos = [
        FusionMesh(verts, faces, flat_angle, mesh_label=f"meshes[{i_m}]")
        for i_m, (verts, faces) in enumerate(normalized)
    ]
    spread = 1.0 - config.offset_spread_base
    offsets = eps * (config.offset_spread_base + spread * np.arange(len(infos)) / max(len(infos) - 1, 1))
    solids = localized_offset_outward(infos, offsets, max_gap, config)
    depths: list[np.ndarray] = []
    precomps: list[MeshPrecomp] = []
    for mesh_info, (verts_off, _) in zip(infos, solids):
        faces_depth = np.einsum(
            "fkd,fd->fk", (verts_off - mesh_info.verts)[mesh_info.faces], mesh_info.faces_normal
        ).min(axis=1)
        verts_depth = np.full(len(mesh_info.verts), np.inf)
        for i_corner in range(3):
            np.minimum.at(verts_depth, mesh_info.faces[:, i_corner], faces_depth)
        depths.append(verts_depth[mesh_info.faces].min(axis=1))
        face_tris = mesh_info.verts[mesh_info.faces]
        box_lo = face_tris.min(axis=1)
        box_hi = face_tris.max(axis=1)
        precomps.append(MeshPrecomp(box_lo, box_hi, build_bvh(box_lo, box_hi)))
    return PreparedMeshes(infos, solids, depths, precomps, resolution, eps, sagitta, flat_angle)


@nb.njit(cache=True)
def _has_close_tri_pair(lo_a, hi_a, lo_b, hi_b, pad):
    for i_a in range(len(lo_a)):
        lo_x, lo_y, lo_z = lo_a[i_a, 0] - pad, lo_a[i_a, 1] - pad, lo_a[i_a, 2] - pad
        hi_x, hi_y, hi_z = hi_a[i_a, 0] + pad, hi_a[i_a, 1] + pad, hi_a[i_a, 2] + pad
        for i_b in range(len(lo_b)):
            if (
                lo_x <= hi_b[i_b, 0]
                and hi_x >= lo_b[i_b, 0]
                and lo_y <= hi_b[i_b, 1]
                and hi_y >= lo_b[i_b, 1]
                and lo_z <= hi_b[i_b, 2]
                and hi_z >= lo_b[i_b, 2]
            ):
                return True
    return False


def get_shells(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-face shell component labels and signed volumes."""
    faces_shell = face_components(faces)
    n_shells = int(faces_shell.max()) + 1
    tris = verts[faces]
    centers = np.zeros((n_shells, 3))
    np.add.at(centers, faces_shell, tris.mean(axis=1))
    centers /= np.bincount(faces_shell, minlength=n_shells)[:, None]
    tris = tris - centers[faces_shell, None]
    vols = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])) / 6.0
    return faces_shell, np.bincount(faces_shell, weights=vols, minlength=n_shells)


def offset_outward(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    eps: float,
    mitre_max: float = DEFAULT_CONFIG.mitre_max,
) -> np.ndarray:
    """Move each vertex so that the planes of its faces move outward by about eps."""
    lhs = np.zeros((len(verts), 3, 3))
    rhs = np.zeros((len(verts), 3))
    for k in range(3):
        np.add.at(lhs, faces[:, k], normals[:, :, None] * normals[:, None, :])
        np.add.at(rhs, faces[:, k], normals)
    # Discard small singular values so nearly parallel planes do not amplify the offset.
    mitre_rcond = 1e-2
    shift = np.einsum("nij,nj->ni", np.linalg.pinv(lhs, rcond=mitre_rcond, hermitian=True), rhs)
    # The mitre of a sharp tip would push it far past the input. Bevelled, it still closes the cracks along its faces.
    length = np.linalg.norm(shift, axis=1)
    is_over = length > mitre_max
    shift[is_over] *= (mitre_max / length[is_over])[:, None]
    return verts + eps * shift


def localized_offset_outward(
    infos: list[FusionMesh],
    offsets: np.ndarray,
    contact_band: float,
    config: FusionConfig = DEFAULT_CONFIG,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Offset positive-volume shells that interact with another mesh within contact_band."""
    # Staggered outward offsets separate coplanar touching faces into parallel planes.
    n_meshes = len(infos)
    tri_lo = [info.verts[info.faces].min(axis=1) for info in infos]
    tri_hi = [info.verts[info.faces].max(axis=1) for info in infos]
    has_contact = np.zeros(n_meshes, dtype=bool)
    for i_a in range(n_meshes):
        for i_b in range(i_a + 1, n_meshes):
            if np.any(infos[i_a].lo > infos[i_b].hi + contact_band) or np.any(
                infos[i_b].lo > infos[i_a].hi + contact_band
            ):
                continue
            if _has_close_tri_pair(tri_lo[i_a], tri_hi[i_a], tri_lo[i_b], tri_hi[i_b], contact_band):
                has_contact[i_a] = True
                has_contact[i_b] = True
    solids = []
    for i_m, (info, offset) in enumerate(zip(infos, offsets)):
        if not has_contact[i_m]:
            solids.append((info.verts.copy(), info.faces))
            continue
        faces_shell, shells_vol = get_shells(info.verts, info.faces)
        verts_off = offset_outward(info.verts, info.faces, info.faces_normal, offset, config.mitre_max)
        if np.all(shells_vol > 0.0):
            solids.append((verts_off, info.faces))
            continue
        is_pos_vert = np.zeros(len(info.verts), dtype=bool)
        is_pos_vert[info.faces[shells_vol[faces_shell] > 0.0]] = True
        verts_out = info.verts.copy()
        verts_out[is_pos_vert] = verts_off[is_pos_vert]
        solids.append((verts_out, info.faces))
    return solids
