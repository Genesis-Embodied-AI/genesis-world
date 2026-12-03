import math
from typing import NamedTuple

import numpy as np

import fast_simplification
import trimesh

import genesis as gs

from . import geom as gu
from .assets import get_asset_path
from .mesh import Y_UP_TRANSFORM, load_trimesh


class HeightFieldGrid(NamedTuple):
    """The regular grid a height field samples its heights on, its first axis along x and its origin at a corner."""

    x: np.ndarray
    """The x coordinate (m) of every sample."""
    y: np.ndarray
    """The y coordinate (m) of every sample."""
    horizontal_scale: float
    """The distance (m) between two neighbouring samples along x or y."""

    @property
    def size(self) -> tuple[float, float]:
        """The extent (m) of the grid along x and y."""
        return self.x[-1, 0], self.y[0, -1]


def parse_terrain(morph: "gs.morphs.Terrain", surface):
    """Sample the height field of a terrain morph and build the meshes of its surface.

    Returns
    -------
    vmesh : Mesh | None
        The visual mesh, None when the morph disables visualization.
    mesh : Mesh
        The collision mesh.
    heights : np.ndarray
        The height (m) of every sample of the grid, one row per sample along x.
    """
    x, y = np.meshgrid(*(np.arange(n) * morph.horizontal_scale for n in morph.n_samples), indexing="ij")
    grid = HeightFieldGrid(x, y, morph.horizontal_scale)
    heights = morph.height_field.sample(grid, np.random.default_rng(morph.seed))
    if heights.shape != x.shape:
        gs.raise_exception(
            f"{type(morph.height_field).__name__} sampled heights of shape {heights.shape} on a grid of shape "
            f"{x.shape}."
        )
    heights = heights.astype(gs.np_float, copy=False)

    need_uvs = getattr(surface, "diffuse_texture", None) is not None
    tmesh, sdf_tmesh = convert_heightfield_to_watertight_trimesh(
        heights,
        horizontal_scale=morph.horizontal_scale,
        surface=surface,
        uv_scale=morph.uv_scale if need_uvs else None,
    )
    vmesh = None
    if morph.visualization:
        vmesh = gs.Mesh.from_trimesh(mesh=tmesh, surface=surface, metadata={})
    mesh = gs.Mesh.from_trimesh(
        mesh=tmesh,
        surface=gs.surfaces.Collision(),
        metadata={
            "horizontal_scale": morph.horizontal_scale,
            "sdf_mesh": sdf_tmesh,
        },
    )
    return vmesh, mesh, heights


def convert_heightfield_to_watertight_trimesh(heights, horizontal_scale, surface, uv_scale=None):
    """Build the closed triangle mesh of a height field, with the mesh its signed distance field is computed from.

    Parameters
    ----------
    heights : np.ndarray
        The height (m) of every sample, one row per sample along x.
    horizontal_scale : float
        The distance (m) between two neighbouring samples.
    surface : gs.surfaces.Surface
        The surface of the terrain, whose 'double_sided' decides whether the mesh is closed underneath.
    uv_scale : float or None, optional
        The scale of the texture coordinates, None for a mesh without them. Defaults to None.

    Returns
    -------
    mesh : trimesh.Trimesh
        The mesh of the terrain.
    sdf_mesh : trimesh.Trimesh
        The mesh its signed distance field is computed from.
    """
    num_rows, num_cols = heights.shape

    x = np.linspace(0, (num_rows - 1) * horizontal_scale, num_rows)
    y = np.linspace(0, (num_cols - 1) * horizontal_scale, num_cols)
    yy, xx = np.meshgrid(y, x)

    # create triangle mesh vertices and triangles from the heightfield grid
    vertices_top = np.stack((xx.flat, yy.flat, heights.flat), axis=-1, dtype=np.float32)
    triangles_top = -np.ones((2 * (num_rows - 1) * (num_cols - 1), 3), dtype=np.uint32)
    for i in range(num_rows - 1):
        ind0 = np.arange(0, num_cols - 1) + i * num_cols
        ind1 = ind0 + 1
        ind2 = ind0 + num_cols
        ind3 = ind2 + 1
        start = 2 * i * (num_cols - 1)
        stop = start + 2 * (num_cols - 1)
        # Triangulate along the diagonal (i+1,j)<->(i,j+1) to match the collision mesh built by func_contact_mpr_terrain
        # in narrowphase.py. The opposite diagonal would set the rendered terrain apart from the contact surface by up
        # to the height difference across a cell.
        triangles_top[start:stop:2, 0] = ind0
        triangles_top[start:stop:2, 1] = ind2
        triangles_top[start:stop:2, 2] = ind1
        triangles_top[start + 1 : stop : 2, 0] = ind1
        triangles_top[start + 1 : stop : 2, 1] = ind2
        triangles_top[start + 1 : stop : 2, 2] = ind3

    if not surface.double_sided:
        if uv_scale is not None:
            uv_top = np.column_stack(
                (
                    (xx.flat - xx.min()) / (xx.max() - xx.min()) * uv_scale,
                    (yy.flat - yy.min()) / (yy.max() - yy.min()) * uv_scale,
                )
            )
            visual = trimesh.visual.TextureVisuals(uv=uv_top)
        else:
            visual = None

        # The normals are computed here and handed over, the way trimesh computes them, because trimesh would
        # otherwise keep every intermediate of their computation cached on the surface, several times its size.
        triangles = vertices_top.astype(np.float64)[triangles_top]
        faces_normal_valid, is_face_valid = trimesh.triangles.normals(triangles)
        faces_normal = np.zeros((len(triangles_top), 3))
        faces_normal[is_face_valid] = faces_normal_valid
        verts_normal = trimesh.geometry.weighted_vertex_normals(
            len(vertices_top), triangles_top, faces_normal, trimesh.triangles.angles(triangles)
        )
        vmesh_single = trimesh.Trimesh(
            vertices_top, triangles_top, vertex_normals=verts_normal, visual=visual, process=False
        )

    # bottom plane
    z_min = np.min(vertices_top[:, 2]) - 1.0
    vertices_bottom = np.zeros((num_rows * num_cols, 3), dtype=np.float32)
    vertices_bottom[:, 0] = xx.flat
    vertices_bottom[:, 1] = yy.flat
    vertices_bottom[:, 2] = z_min
    triangles_bottom = -np.ones((2 * (num_rows - 1) * (num_cols - 1), 3), dtype=np.uint32)
    for i in range(num_rows - 1):
        ind0 = np.arange(0, num_cols - 1) + i * num_cols
        ind1 = ind0 + 1
        ind2 = ind0 + num_cols
        ind3 = ind2 + 1
        start = 2 * i * (num_cols - 1)
        stop = start + 2 * (num_cols - 1)
        triangles_bottom[start:stop:2, 0] = ind0
        triangles_bottom[start:stop:2, 2] = ind3
        triangles_bottom[start:stop:2, 1] = ind1
        triangles_bottom[start + 1 : stop : 2, 0] = ind0
        triangles_bottom[start + 1 : stop : 2, 2] = ind2
        triangles_bottom[start + 1 : stop : 2, 1] = ind3
    triangles_bottom += num_rows * num_cols

    # side face
    triangles_side_0 = np.zeros([2 * (num_rows - 1), 3], dtype=np.uint32)
    for i in range(num_rows - 1):
        ind0 = i * num_cols
        ind1 = (i + 1) * num_cols
        ind2 = ind0 + num_rows * num_cols
        ind3 = ind1 + num_rows * num_cols
        triangles_side_0[2 * i] = [ind0, ind2, ind1]
        triangles_side_0[2 * i + 1] = [ind1, ind2, ind3]

    triangles_side_1 = np.zeros([2 * (num_cols - 1), 3], dtype=np.uint32)
    for i in range(num_cols - 1):
        ind0 = i
        ind1 = i + 1
        ind2 = ind0 + num_rows * num_cols
        ind3 = ind1 + num_rows * num_cols
        triangles_side_1[2 * i] = [ind0, ind1, ind2]
        triangles_side_1[2 * i + 1] = [ind1, ind3, ind2]

    triangles_side_2 = np.zeros([2 * (num_rows - 1), 3], dtype=np.uint32)
    for i in range(num_rows - 1):
        ind0 = i * num_cols + num_cols - 1
        ind1 = (i + 1) * num_cols + num_cols - 1
        ind2 = ind0 + num_rows * num_cols
        ind3 = ind1 + num_rows * num_cols
        triangles_side_2[2 * i] = [ind0, ind1, ind2]
        triangles_side_2[2 * i + 1] = [ind1, ind3, ind2]

    triangles_side_3 = np.zeros([2 * (num_cols - 1), 3], dtype=np.uint32)
    for i in range(num_cols - 1):
        ind0 = i + (num_rows - 1) * num_cols
        ind1 = i + 1 + (num_rows - 1) * num_cols
        ind2 = ind0 + num_rows * num_cols
        ind3 = ind1 + num_rows * num_cols
        triangles_side_3[2 * i] = [ind0, ind2, ind1]
        triangles_side_3[2 * i + 1] = [ind1, ind2, ind3]

    vertices = np.concatenate([vertices_top, vertices_bottom], axis=0)
    triangles = np.concatenate(
        [triangles_top, triangles_bottom, triangles_side_0, triangles_side_1, triangles_side_2, triangles_side_3],
        axis=0,
    )

    if uv_scale is not None:
        uv_top = np.zeros((num_rows * num_cols, 2), dtype=np.float32)
        uv_top[:, 0] = (xx.flat - xx.min()) / (xx.max() - xx.min()) * uv_scale
        uv_top[:, 1] = (yy.flat - yy.min()) / (yy.max() - yy.min()) * uv_scale

        uvs = np.concatenate([uv_top, uv_top], axis=0)
        visual = trimesh.visual.TextureVisuals(uv=uvs)
    else:
        uvs = None
        visual = None

    sdf_mesh = trimesh.Trimesh(vertices, triangles, process=False, visual=visual)

    # This is the mesh used for non-sdf purposes. A single-sided surface uses the top face alone. A double-sided surface
    # uses the full mesh, losslessly simplified to save memory cost for storing verts and faces.
    if not surface.double_sided:
        return vmesh_single, sdf_mesh

    v_simp, f_simp = fast_simplification.simplify(sdf_mesh.vertices, sdf_mesh.faces, target_count=0, lossless=True)

    if uvs is not None:
        idx_map = np.empty(len(v_simp), dtype=np.int64)
        for i, v in enumerate(v_simp):
            dists = np.square(vertices - v).sum(axis=1)
            idx_map[i] = np.argmin(dists)

        uv_simp = uvs[idx_map]
        visual = trimesh.visual.TextureVisuals(uv=uv_simp)
    vmesh_full = trimesh.Trimesh(v_simp, f_simp, visual=visual)

    return vmesh_full, sdf_mesh


def mesh_to_heightfield(
    path: str,
    spacing: float | tuple[float, float],
    oversample: int = 1,
    *,
    up_axis: str = "z",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parameters
    ----------
    path : str
        .glb / .obj / … file containing the terrain mesh.
    spacing : float  |  (float, float)
        Desired grid spacing  Δx  (and  Δy).  Units must match the mesh.
    oversample : int, default 3
        Number of extra rays per coarse‑grid axis.  k = 1 reproduces the
        simple single‑ray method; k ≥ 2 captures peaks inside a cell.
    up_axis : {"z", "y"}, default "z"
        Mesh’s up direction.  If "y" (common in glTF), the function
        rotates the mesh so Z is up before sampling.

    Returns
    -------
    heights : (nx, ny)  float32 ndarray
        Highest elevation per coarse cell (NaN if no hit).
    xs      : (nx,)     float32 ndarray
    ys      : (ny,)     float32 ndarray
        Coordinates of grid lines (cell centres).

    Notes
    -----
    • Memory cost grows as  oversample².
    """
    if np.isscalar(spacing):
        spacing = (spacing, spacing)

    mesh = load_trimesh(get_asset_path(path), force="mesh")

    # -------------------------------- axis handling ---------------------------
    if up_axis.lower() == "y":
        mesh.apply_transform(Y_UP_TRANSFORM.T)

    (minx, miny, _), (maxx, maxy, maxz) = mesh.bounds

    # -------------------------------- coarse grid ----------------------------
    dx, dy = spacing
    nx = math.ceil((maxx - minx) / dx) + 1
    ny = math.ceil((maxy - miny) / dy) + 1

    xs = np.linspace(minx, maxx, nx, dtype=np.float32)
    ys = np.linspace(miny, maxy, ny, dtype=np.float32)

    # -------------------------------- fine grid ------------------------------
    fx = nx * oversample
    fy = ny * oversample
    fx_lin = np.linspace(minx, maxx, fx, dtype=np.float32)
    fy_lin = np.linspace(miny, maxy, fy, dtype=np.float32)
    fxx, fyy = np.meshgrid(fx_lin, fy_lin, indexing="ij")

    origins = np.stack((fxx.ravel(), fyy.ravel(), np.full(fxx.size, maxz + 1.0)), axis=-1)
    directions = np.tile([0.0, 0.0, -1.0], (origins.shape[0], 1))

    # -------------------------------- ray cast -------------------------------
    locs, hit_ids, _ = mesh.ray.intersects_location(ray_origins=origins, ray_directions=directions, multiple_hits=False)

    h_fine = np.full(fxx.size, np.nan, dtype=np.float32)
    h_fine[hit_ids] = locs[:, 2]
    h_fine = h_fine.reshape((fx, fy))  # (fx, fy) = (nx*k, ny*k)

    # -------------------------------- down‑sample ----------------------------
    # reshape to (nx, k, ny, k) then take max over the 2 fine axes
    h_coarse = np.nanmax(h_fine.reshape(nx, oversample, ny, oversample).swapaxes(1, 2), axis=(2, 3))

    # change nan to min
    minz = mesh.bounds[0][2]
    h_coarse = np.where(np.isnan(h_coarse), minz, h_coarse)

    return h_coarse, xs, ys
