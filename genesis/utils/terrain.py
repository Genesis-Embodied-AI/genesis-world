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
    vertical_scale: float
    """The height step (m) the built-in height fields round their heights to."""

    @property
    def size(self) -> tuple[float, float]:
        """The extent (m) of the grid along x and y."""
        return self.x[-1, 0], self.y[0, -1]


def fractal_heights(shape: tuple[int, int], levels: int, scale: float, rng: np.random.Generator) -> np.ndarray:
    """Sample fractal noise by the diamond-square algorithm, refined octave by octave.

    Parameters
    ----------
    shape : tuple of int
        The number of samples along x and y.
    levels : int
        The number of octaves of the noise.
    scale : float
        The amplitude (m) of the noise.
    rng : np.random.Generator
        The generator of every random number drawn.
    """
    n_rows, n_cols = shape
    heights = np.zeros(shape, dtype=gs.np_float)
    # An octave refines the samples on a grid of spacing 'step' that the coarser grid of spacing '2 * step' lacks. Each
    # one averages the samples of the coarser grid around it, two along an edge and four at the center of a cell, so the
    # samples of one octave are refined together.
    for level in range(1, levels + 1):
        step = 2 ** (levels - level)
        i_r, i_c = np.meshgrid(np.arange(0, n_rows, step), np.arange(0, n_cols, step), indexing="ij")
        offset_r, offset_c = step * (i_r // step % 2), step * (i_c // step % 2)
        is_refined = (offset_r > 0) | (offset_c > 0)
        i_r, i_c, offset_r, offset_c = i_r[is_refined], i_c[is_refined], offset_r[is_refined], offset_c[is_refined]
        heights_sum = np.zeros(i_r.shape, dtype=gs.np_float)
        n_neighbors = np.zeros(i_r.shape, dtype=gs.np_int)
        # The neighbors past the far border are left out, and a zero offset names one neighbor rather than two
        for i_r_nb, is_r_valid in (
            (i_r - offset_r, True),
            (i_r + offset_r, (offset_r > 0) & (i_r + offset_r < n_rows)),
        ):
            for i_c_nb, is_c_valid in (
                (i_c - offset_c, True),
                (i_c + offset_c, (offset_c > 0) & (i_c + offset_c < n_cols)),
            ):
                is_valid = is_r_valid & is_c_valid
                heights_sum += np.where(
                    is_valid, heights[np.minimum(i_r_nb, n_rows - 1), np.minimum(i_c_nb, n_cols - 1)], 0.0
                )
                n_neighbors += is_valid
        # The samples are drawn in row-major order, as the boolean mask lists them
        noise = rng.uniform(-1.0, 1.0, i_r.shape)
        heights[i_r, i_c] = heights_sum / n_neighbors + scale * 2 ** (-level) * noise
    return heights


def random_uniform_heights(
    shape: tuple[int, int],
    horizontal_scale: float,
    vertical_scale: float,
    min_height: float,
    max_height: float,
    step: float,
    downsampled_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw heights uniformly at random on a coarse grid, and interpolate them by cubic splines in between.

    Parameters
    ----------
    shape : tuple of int
        The number of samples along x and y.
    horizontal_scale : float
        The distance (m) between two neighbouring samples.
    vertical_scale : float
        The height step (m) the heights are rounded to.
    min_height : float
        The lowest height (m) drawn.
    max_height : float
        The highest height (m) drawn.
    step : float
        The step (m) between two heights that can be drawn.
    downsampled_scale : float
        The size (m) of a cell of the coarse grid, at most half the extent of the grid.
    rng : np.random.Generator
        The generator of every random number drawn.
    """
    extent_x, extent_y = (n * horizontal_scale for n in shape)
    heights_choice = np.arange(
        int(min_height / vertical_scale),
        int(max_height / vertical_scale) + int(step / vertical_scale),
        int(step / vertical_scale),
    )
    heights_coarse = rng.choice(heights_choice, (int(extent_x / downsampled_scale), int(extent_y / downsampled_scale)))
    x_coarse = np.linspace(0.0, extent_x, heights_coarse.shape[0])
    y_coarse = np.linspace(0.0, extent_y, heights_coarse.shape[1])
    x, y = np.linspace(0.0, extent_x, shape[0]), np.linspace(0.0, extent_y, shape[1])
    heights_y = gu.cubic_spline_1d(y_coarse, heights_coarse.T, y).T
    return vertical_scale * np.rint(gu.cubic_spline_1d(x_coarse, heights_y, x))


def sloped_heights(shape: tuple[int, int], horizontal_scale: float, vertical_scale: float, slope: float) -> np.ndarray:
    """Sample a plane sloping along x, its rise over the whole grid rounded to the vertical scale.

    Parameters
    ----------
    shape : tuple of int
        The number of samples along x and y.
    horizontal_scale : float
        The distance (m) between two neighbouring samples.
    vertical_scale : float
        The height step (m) the rise is rounded to.
    slope : float
        The rise over run of the plane.
    """
    n_rows = shape[0]
    rise = vertical_scale * int(slope * horizontal_scale / vertical_scale * n_rows)
    return np.broadcast_to(rise * np.arange(n_rows)[:, None] / n_rows, shape).copy()


def pyramid_sloped_heights(
    shape: tuple[int, int], horizontal_scale: float, vertical_scale: float, slope: float, platform_size: float
) -> np.ndarray:
    """Sample planes sloping from the border towards a flat platform at the center.

    Parameters
    ----------
    shape : tuple of int
        The number of samples along x and y.
    horizontal_scale : float
        The distance (m) between two neighbouring samples.
    vertical_scale : float
        The height step (m) the rise is rounded to.
    slope : float
        The rise over run of the planes, negative for a pit.
    platform_size : float
        The side (m) of the flat platform at the center.
    """
    n_rows, n_cols = shape
    center_x, center_y = n_rows // 2, n_cols // 2
    ramp_x = (center_x - np.abs(center_x - np.arange(n_rows))) / center_x
    ramp_y = (center_y - np.abs(center_y - np.arange(n_cols))) / center_y
    rise = vertical_scale * int(slope * horizontal_scale / vertical_scale * (n_rows / 2))
    heights = rise * ramp_x[:, None] * ramp_y[None, :]
    platform_half = int(platform_size / horizontal_scale / 2)
    height_platform = heights[center_x - platform_half, center_y - platform_half]
    return np.clip(heights, min(height_platform, 0.0), max(height_platform, 0.0))


def discrete_obstacles_heights(
    shape: tuple[int, int],
    horizontal_scale: float,
    vertical_scale: float,
    max_height: float,
    min_size: float,
    max_size: float,
    num_rects: int,
    platform_size: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample rectangular obstacles of random sizes and heights around a flat platform at the center.

    Parameters
    ----------
    shape : tuple of int
        The number of samples along x and y.
    horizontal_scale : float
        The distance (m) between two neighbouring samples.
    vertical_scale : float
        The height step (m) the heights are rounded to.
    max_height : float
        The highest obstacle (m). Obstacles rise or sink by this height or half of it.
    min_size : float
        The smallest side (m) of an obstacle.
    max_size : float
        The largest side (m) of an obstacle.
    num_rects : int
        The number of obstacles.
    platform_size : float
        The side (m) of the flat platform at the center.
    rng : np.random.Generator
        The generator of every random number drawn.
    """
    n_rows, n_cols = shape
    max_height_steps = int(max_height / vertical_scale)
    min_size_samples, max_size_samples = int(min_size / horizontal_scale), int(max_size / horizontal_scale)
    widths_choice = np.arange(min(min_size_samples, n_rows - 1), min(max_size_samples, n_rows - 1) + 1, 4)
    lengths_choice = np.arange(min(min_size_samples, n_cols - 1), min(max_size_samples, n_cols - 1) + 1, 4)
    heights_choice = np.array((-max_height_steps, -max_height_steps // 2, max_height_steps // 2, max_height_steps))
    heights = np.zeros(shape, dtype=gs.np_float)
    # A later obstacle overwrites the ones it overlaps, so the obstacles are laid in sequence
    for _ in range(num_rects):
        width, length = rng.choice(widths_choice), rng.choice(lengths_choice)
        height = rng.choice(heights_choice)
        start_x = rng.choice(np.arange(0, n_rows - width, 4))
        start_y = rng.choice(np.arange(0, n_cols - length, 4))
        heights[start_x : start_x + width, start_y : start_y + length] = vertical_scale * height
    platform_samples = int(platform_size / horizontal_scale)
    rows = slice((n_rows - platform_samples) // 2, (n_rows + platform_samples) // 2)
    cols = slice((n_cols - platform_samples) // 2, (n_cols + platform_samples) // 2)
    heights[rows, cols] = 0.0
    return heights


def wave_heights(shape: tuple[int, int], num_waves: float, amplitude: float) -> np.ndarray:
    """Sample the sum of a sine wave along x and a cosine wave along y.

    Parameters
    ----------
    shape : tuple of int
        The number of samples along x and y.
    num_waves : float
        The number of waves across the samples along y, which also sets their wavelength along x.
    amplitude : float
        The amplitude (m) of the sum of the two waves.
    """
    n_rows, n_cols = shape
    if num_waves <= 0.0:
        return np.zeros(shape, dtype=gs.np_float)
    wavenumber = 2.0 * np.pi * num_waves / n_cols
    return 0.5 * amplitude * (np.sin(wavenumber * np.arange(n_rows))[:, None] + np.cos(wavenumber * np.arange(n_cols)))


def stairs_heights(
    shape: tuple[int, int], horizontal_scale: float, vertical_scale: float, step_width: float, step_height: float
) -> np.ndarray:
    """Sample straight stairs climbing along x, the samples past the last whole step staying at zero height.

    Parameters
    ----------
    shape : tuple of int
        The number of samples along x and y.
    horizontal_scale : float
        The distance (m) between two neighbouring samples.
    vertical_scale : float
        The height step (m) the rise of a step is rounded to.
    step_width : float
        The depth (m) of a step, at least the horizontal scale.
    step_height : float
        The rise (m) of a step, negative for stairs going down.
    """
    n_rows = shape[0]
    step_samples = int(step_width / horizontal_scale)
    if step_samples < 1:
        gs.raise_exception(f"The step width ({step_width}) is less than the horizontal scale ({horizontal_scale}).")
    i_step = np.arange(n_rows) // step_samples
    rise = vertical_scale * int(step_height / vertical_scale)
    heights_x = np.where(i_step < n_rows // step_samples, rise * (i_step + 1), 0.0)
    return np.broadcast_to(heights_x[:, None], shape).copy()


def pyramid_stairs_heights(
    shape: tuple[int, int],
    horizontal_scale: float,
    vertical_scale: float,
    step_width: float,
    step_height: float,
    platform_size: float,
) -> np.ndarray:
    """Sample stairs climbing from the border towards a flat platform at the center.

    Parameters
    ----------
    shape : tuple of int
        The number of samples along x and y.
    horizontal_scale : float
        The distance (m) between two neighbouring samples.
    vertical_scale : float
        The height step (m) the rise of a step is rounded to.
    step_width : float
        The depth (m) of a step, at least the horizontal scale.
    step_height : float
        The rise (m) of a step, negative for stairs going down.
    platform_size : float
        The side (m) of the platform the stairs stop around.
    """
    n_rows, n_cols = shape
    step_samples = int(step_width / horizontal_scale)
    if step_samples < 1:
        gs.raise_exception(f"The step width ({step_width}) is less than the horizontal scale ({horizontal_scale}).")
    platform_samples = int(platform_size / horizontal_scale)
    # Step k spans the samples at least k steps from every border, and the stairs stop at the first step whose inner
    # side spans no more than the platform
    gap = min(shape) - platform_samples
    n_steps = (gap - 1) // (2 * step_samples) + 1 if gap > 0 else 0
    i_x, i_y = np.arange(n_rows), np.arange(n_cols)
    steps_x = np.minimum(i_x, n_rows - 1 - i_x) // step_samples
    steps_y = np.minimum(i_y, n_cols - 1 - i_y) // step_samples
    i_step = np.minimum(np.minimum(steps_x[:, None], steps_y[None, :]), n_steps)
    return vertical_scale * int(step_height / vertical_scale) * i_step


def stepping_stones_heights(
    shape: tuple[int, int],
    horizontal_scale: float,
    vertical_scale: float,
    stone_size: float,
    stone_distance: float,
    max_height: float,
    platform_size: float,
    rng: np.random.Generator,
    depth: float = -10.0,
) -> np.ndarray:
    """Sample square stones of random heights separated by gaps, in rows of random offsets along the longer axis.

    Parameters
    ----------
    shape : tuple of int
        The number of samples along x and y.
    horizontal_scale : float
        The distance (m) between two neighbouring samples.
    vertical_scale : float
        The height step (m) the heights are rounded to.
    stone_size : float
        The side (m) of a stone, at least the horizontal scale.
    stone_distance : float
        The gap (m) between two stones.
    max_height : float
        The highest stone (m), stones rising or sinking by up to this height.
    platform_size : float
        The side (m) of the flat platform at the center.
    rng : np.random.Generator
        The generator of every random number drawn.
    depth : float, optional
        The height (m) of the gaps. Defaults to -10.0.
    """
    stone_samples = int(stone_size / horizontal_scale)
    if stone_samples < 1:
        gs.raise_exception(f"The stone size ({stone_size}) is less than the horizontal scale ({horizontal_scale}).")
    period = stone_samples + int(stone_distance / horizontal_scale)
    max_height_steps = int(max_height / vertical_scale)
    heights_choice = vertical_scale * np.arange(-max_height_steps - 1, max_height_steps)
    # The rows of stones run across the shorter axis, so the samples are laid out with that axis first
    is_transposed = shape[0] > shape[1]
    n_across, n_along = shape[::-1] if is_transposed else shape
    heights = np.full((n_across, n_along), vertical_scale * int(depth / vertical_scale), dtype=gs.np_float)
    i_across = np.arange(n_across)
    for start_along in range(0, n_along, period):
        offset = rng.integers(0, stone_samples)
        # The stone before the offset fills the samples up to one gap before the first whole stone
        i_stone = np.where(i_across < offset, 0, (i_across - offset) // period + 1)
        is_stone = (i_across < offset - (period - stone_samples)) | (
            (i_across >= offset) & ((i_across - offset) % period < stone_samples)
        )
        heights_row = rng.choice(heights_choice, i_stone[-1] + 1)[i_stone]
        along = slice(start_along, start_along + stone_samples)
        heights[:, along] = np.where(is_stone[:, None], heights_row[:, None], heights[:, along])
    if is_transposed:
        heights = heights.T
    n_rows, n_cols = shape
    platform_samples = int(platform_size / horizontal_scale)
    rows = slice((n_rows - platform_samples) // 2, (n_rows + platform_samples) // 2)
    cols = slice((n_cols - platform_samples) // 2, (n_cols + platform_samples) // 2)
    heights[rows, cols] = 0.0
    return heights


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
    n_samples = [int(size_axis / morph.horizontal_scale + gs.EPS) + 1 for size_axis in morph.size]
    x, y = np.meshgrid(*(np.arange(n) * morph.horizontal_scale for n in n_samples), indexing="ij")
    grid = HeightFieldGrid(x, y, morph.horizontal_scale, morph.vertical_scale)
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
        vertical_scale=1.0,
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
            # In units of the vertical scale, as read by code written before 'TerrainEntity.heights'
            "height_field": heights / morph.vertical_scale,
        },
    )
    return vmesh, mesh, heights


def convert_heightfield_to_watertight_trimesh(
    height_field_raw,
    horizontal_scale,
    vertical_scale,
    surface,
    slope_threshold=None,
    uv_scale=None,
):
    """
    Adapted from Issac Gym's `convert_heightfield_to_trimesh` function.
    Convert a heightfield array to a triangle mesh represented by vertices and triangles.
    Optionally, corrects vertical surfaces above the provide slope threshold:

        If (y2-y1)/(x2-x1) > slope_threshold -> Move A to A' (set x1 = x2). Do this for all directions.
                   B(x2,y2)
                  /|
                 / |
                /  |
        (x1,y1)A---A'(x2',y1)

    Parameters:
        height_field_raw (np.array): input heightfield
        horizontal_scale (float): horizontal scale of the heightfield [meters]
        vertical_scale (float): vertical scale of the heightfield [meters]
        slope_threshold (float): the slope threshold above which surfaces are made vertical. If None no correction is applied (default: None)
    Returns:
        vertices (np.array(float)): array of shape (num_vertices, 3). Each row represents the location of each vertex [meters]
        triangles (np.array(int)): array of shape (num_triangles, 3). Each row represents the indices of the 3 vertices connected by this triangle.
    """
    hf = height_field_raw
    num_rows, num_cols = hf.shape

    x = np.linspace(0, (num_rows - 1) * horizontal_scale, num_rows)
    y = np.linspace(0, (num_cols - 1) * horizontal_scale, num_cols)
    yy, xx = np.meshgrid(y, x)

    if slope_threshold is not None:
        assert False  # our sdf representation doesn't support steep slopes well

        slope_threshold *= horizontal_scale / vertical_scale
        move_x = np.zeros((num_rows, num_cols))
        move_y = np.zeros((num_rows, num_cols))
        move_corners = np.zeros((num_rows, num_cols))
        move_x[: num_rows - 1, :] += hf[1:num_rows, :] - hf[: num_rows - 1, :] > slope_threshold
        move_x[1:num_rows, :] -= hf[: num_rows - 1, :] - hf[1:num_rows, :] > slope_threshold
        move_y[:, : num_cols - 1] += hf[:, 1:num_cols] - hf[:, : num_cols - 1] > slope_threshold
        move_y[:, 1:num_cols] -= hf[:, : num_cols - 1] - hf[:, 1:num_cols] > slope_threshold
        move_corners[: num_rows - 1, : num_cols - 1] += (
            hf[1:num_rows, 1:num_cols] - hf[: num_rows - 1, : num_cols - 1] > slope_threshold
        )
        move_corners[1:num_rows, 1:num_cols] -= (
            hf[: num_rows - 1, : num_cols - 1] - hf[1:num_rows, 1:num_cols] > slope_threshold
        )
        xx += (move_x + move_corners * (move_x == 0)) * horizontal_scale
        yy += (move_y + move_corners * (move_y == 0)) * horizontal_scale

    # create triangle mesh vertices and triangles from the heightfield grid
    zz = hf * vertical_scale
    vertices_top = np.stack((xx.flat, yy.flat, zz.flat), axis=-1, dtype=np.float32)
    triangles_top = -np.ones((2 * (num_rows - 1) * (num_cols - 1), 3), dtype=np.uint32)
    for i in range(num_rows - 1):
        ind0 = np.arange(0, num_cols - 1) + i * num_cols
        ind1 = ind0 + 1
        ind2 = ind0 + num_cols
        ind3 = ind2 + 1
        start = 2 * i * (num_cols - 1)
        stop = start + 2 * (num_cols - 1)
        # Triangulate along the diagonal (i+1,j)<->(i,j+1) to match the collision mesh built by func_contact_mpr_terrain
        # in narrowphase.py. The opposite diagonal would surface up to one vertical_scale of mismatch between the
        # rendered terrain and the contact surface.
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
