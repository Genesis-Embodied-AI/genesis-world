"""The height fields a terrain is made of, each sampling its heights on the grid its parent hands it.

A height field is a pattern fully specified by its own options. Where it stands, how finely it is sampled and which
random numbers it draws come from the ``gs.morphs.Terrain`` holding it, or from the height field combining it with
others, such as ``TiledHeightField``.
"""

from abc import abstractmethod
from typing import Any, NamedTuple

import numpy as np
from pydantic import ConfigDict, field_validator

import genesis as gs
import genesis.utils.geom as gu
from genesis.typing import FGridArrayType, NonNegativeFloat, PositiveFloat, PositiveInt, ValidFloat

from .options import Options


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


class HeightField(Options):
    """Base class of the height fields a terrain is made of."""

    # Frozen, since assigning a field skips the validators
    model_config = ConfigDict(frozen=True)

    @abstractmethod
    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        """Return the height (m) of every sample of the grid, as an array of the shape of 'grid.x'.

        Parameters
        ----------
        grid : HeightFieldGrid
            The grid to sample the heights on.
        rng : np.random.Generator
            The generator of every random number the height field draws.
        """

    def check(self, shape: tuple[int, int], horizontal_scale: float) -> None:
        """Raise when the height field cannot sample a grid of this shape and spacing.

        The terrain calls it as it is created, before any height is sampled.

        Parameters
        ----------
        shape : tuple of int
            The number of samples along x and y.
        horizontal_scale : float
            The distance (m) between two neighbouring samples.
        """


class Flat(HeightField):
    """A flat surface at zero height."""

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        return np.zeros(grid.x.shape, dtype=gs.np_float)


class Fractal(HeightField):
    """Fractal noise, refined octave by octave by the diamond-square algorithm.

    Parameters
    ----------
    levels : int, optional
        The number of octaves of the noise. Defaults to 8.
    scale : float, optional
        The amplitude of the noise in meters. Defaults to 5.0.
    """

    levels: PositiveInt = 8
    scale: ValidFloat = 5.0

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_rows, n_cols = grid.x.shape
        heights = np.zeros(grid.x.shape, dtype=gs.np_float)
        # An octave refines the samples on a grid of spacing 'step' that the coarser grid of spacing '2 * step' lacks.
        # Each one averages the samples of the coarser grid around it, two along an edge and four at the center of a
        # cell, so the samples of one octave are refined together.
        for level in range(1, self.levels + 1):
            step = 2 ** (self.levels - level)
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
            heights[i_r, i_c] = heights_sum / n_neighbors + self.scale * 2 ** (-level) * noise
        return heights


class RandomUniform(HeightField):
    """Heights drawn uniformly at random on a coarse grid and interpolated in between.

    Parameters
    ----------
    min_height : float, optional
        The lowest height in meters. Defaults to -0.1.
    max_height : float, optional
        The highest height in meters. Defaults to 0.1.
    step : float, optional
        The step between two drawable heights in meters. Defaults to 0.1.
    downsampled_scale : float, optional
        The size of a cell of the coarse grid the heights are drawn on, in meters. The grid it samples must span at
        least four cells along each axis. Defaults to 0.5.
    """

    min_height: ValidFloat = -0.1
    max_height: ValidFloat = 0.1
    step: PositiveFloat = 0.1
    downsampled_scale: PositiveFloat = 0.5

    def model_post_init(self, context: Any) -> None:
        if self.min_height > self.max_height:
            gs.raise_exception(f"'min_height' ({self.min_height}) exceeds 'max_height' ({self.max_height}).")

    def check(self, shape: tuple[int, int], horizontal_scale: float) -> None:
        # The generator draws int(extent / downsampled_scale) heights along each axis, and the not-a-knot spline
        # interpolating them needs four
        extent = min(shape) * horizontal_scale
        if int(extent / self.downsampled_scale) < 4:
            gs.raise_exception(
                f"'downsampled_scale' ({self.downsampled_scale}) of 'RandomUniform' exceeds a quarter of the extent of "
                f"the grid it samples ({extent})."
            )

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        extent_x, extent_y = (n * grid.horizontal_scale for n in grid.x.shape)
        heights_choice = self.min_height + self.step * np.arange(
            int((self.max_height - self.min_height) / self.step + gs.EPS) + 1
        )
        n_coarse = (int(extent_x / self.downsampled_scale), int(extent_y / self.downsampled_scale))
        heights_coarse = rng.choice(heights_choice, n_coarse)
        x_coarse = np.linspace(0.0, extent_x, heights_coarse.shape[0])
        y_coarse = np.linspace(0.0, extent_y, heights_coarse.shape[1])
        x, y = np.linspace(0.0, extent_x, grid.x.shape[0]), np.linspace(0.0, extent_y, grid.x.shape[1])
        heights_y = gu.cubic_spline_1d(y_coarse, heights_coarse.T, y).T
        return gu.cubic_spline_1d(x_coarse, heights_y, x)


class Sloped(HeightField):
    """A plane sloping along x.

    Parameters
    ----------
    slope : float, optional
        The rise over run of the slope. Defaults to -0.5.
    """

    slope: ValidFloat = -0.5

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_rows = grid.x.shape[0]
        rise = self.slope * grid.horizontal_scale * n_rows
        return np.broadcast_to(rise * np.arange(n_rows)[:, None] / n_rows, grid.x.shape).copy()


class PyramidSloped(HeightField):
    """Planes sloping from the border towards the center.

    Parameters
    ----------
    slope : float, optional
        The rise over run of the slope, negative for a pit. Defaults to -0.1.
    platform_size : float, optional
        The side of the flat platform at the center in meters. Defaults to 1.0.
    """

    slope: ValidFloat = -0.1
    platform_size: NonNegativeFloat = 1.0

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_rows, n_cols = grid.x.shape
        center_x, center_y = n_rows // 2, n_cols // 2
        ramp_x = (center_x - np.abs(center_x - np.arange(n_rows))) / center_x
        ramp_y = (center_y - np.abs(center_y - np.arange(n_cols))) / center_y
        rise = self.slope * grid.horizontal_scale * (n_rows / 2)
        heights = rise * ramp_x[:, None] * ramp_y[None, :]
        # A platform wider than the grid flattens all of it
        platform_half = min(int(self.platform_size / grid.horizontal_scale / 2), center_x, center_y)
        height_platform = heights[center_x - platform_half, center_y - platform_half]
        return np.clip(heights, min(height_platform, 0.0), max(height_platform, 0.0))


class DiscreteObstacles(HeightField):
    """Rectangular obstacles of random sizes and heights.

    Parameters
    ----------
    max_height : float, optional
        The highest obstacle in meters. Defaults to 0.05.
    min_size : float, optional
        The smallest side of an obstacle in meters. Defaults to 1.0.
    max_size : float, optional
        The largest side of an obstacle in meters. Defaults to 5.0.
    num_rects : int, optional
        The number of obstacles. Defaults to 20.
    platform_size : float, optional
        The side of the flat platform at the center in meters. Defaults to 1.0.
    """

    max_height: ValidFloat = 0.05
    min_size: PositiveFloat = 1.0
    max_size: PositiveFloat = 5.0
    num_rects: PositiveInt = 20
    platform_size: NonNegativeFloat = 1.0

    def model_post_init(self, context: Any) -> None:
        if self.min_size > self.max_size:
            gs.raise_exception(f"'min_size' ({self.min_size}) exceeds 'max_size' ({self.max_size}).")

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_rows, n_cols = grid.x.shape
        min_size_samples = int(self.min_size / grid.horizontal_scale)
        max_size_samples = int(self.max_size / grid.horizontal_scale)
        widths_choice = np.arange(min(min_size_samples, n_rows - 1), min(max_size_samples, n_rows - 1) + 1, 4)
        lengths_choice = np.arange(min(min_size_samples, n_cols - 1), min(max_size_samples, n_cols - 1) + 1, 4)
        heights_choice = self.max_height * np.array((-1.0, -0.5, 0.5, 1.0))
        heights = np.zeros(grid.x.shape, dtype=gs.np_float)
        # A later obstacle overwrites the ones it overlaps, so the obstacles are laid in sequence
        for _ in range(self.num_rects):
            width, length = rng.choice(widths_choice), rng.choice(lengths_choice)
            height = rng.choice(heights_choice)
            start_x = rng.choice(np.arange(0, n_rows - width, 4))
            start_y = rng.choice(np.arange(0, n_cols - length, 4))
            heights[start_x : start_x + width, start_y : start_y + length] = height
        platform_samples = int(self.platform_size / grid.horizontal_scale)
        rows = slice((n_rows - platform_samples) // 2, (n_rows + platform_samples) // 2)
        cols = slice((n_cols - platform_samples) // 2, (n_cols + platform_samples) // 2)
        heights[rows, cols] = 0.0
        return heights


class Wave(HeightField):
    """Sine waves along x and y.

    Parameters
    ----------
    num_waves : float, optional
        The number of waves across the extent. Defaults to 2.0.
    amplitude : float, optional
        The amplitude of the waves in meters. Defaults to 0.1.
    """

    num_waves: ValidFloat = 2.0
    amplitude: ValidFloat = 0.1

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_rows, n_cols = grid.x.shape
        if self.num_waves <= 0.0:
            return np.zeros(grid.x.shape, dtype=gs.np_float)
        wavenumber = 2.0 * np.pi * self.num_waves / n_cols
        waves_x, waves_y = np.sin(wavenumber * np.arange(n_rows)), np.cos(wavenumber * np.arange(n_cols))
        return 0.5 * self.amplitude * (waves_x[:, None] + waves_y)


class Stairs(HeightField):
    """Straight stairs climbing along x.

    Parameters
    ----------
    step_width : float, optional
        The depth of a step in meters. Defaults to 0.75.
    step_height : float, optional
        The rise of a step in meters, negative for stairs going down. Defaults to -0.1.
    """

    step_width: PositiveFloat = 0.75
    step_height: ValidFloat = -0.1

    def check(self, shape: tuple[int, int], horizontal_scale: float) -> None:
        if int(self.step_width / horizontal_scale) < 1:
            gs.raise_exception(
                f"The step width ({self.step_width}) is less than the horizontal scale ({horizontal_scale})."
            )

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_rows = grid.x.shape[0]
        step_samples = int(self.step_width / grid.horizontal_scale)
        i_step = np.arange(n_rows) // step_samples
        heights_x = np.where(i_step < n_rows // step_samples, self.step_height * (i_step + 1), 0.0)
        return np.broadcast_to(heights_x[:, None], grid.x.shape).copy()


class PyramidStairs(Stairs):
    """Stairs climbing from the border towards the center.

    Parameters
    ----------
    step_width : float, optional
        The depth of a step in meters. Defaults to 0.75.
    step_height : float, optional
        The rise of a step in meters, negative for stairs going down. Defaults to -0.1.
    platform_size : float, optional
        The side of the flat platform at the center in meters. Defaults to 1.0.
    """

    platform_size: NonNegativeFloat = 1.0

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_rows, n_cols = grid.x.shape
        step_samples = int(self.step_width / grid.horizontal_scale)
        platform_samples = int(self.platform_size / grid.horizontal_scale)
        # Step k spans the samples at least k steps from every border, and the stairs stop at the first step whose inner
        # side spans no more than the platform
        gap = min(grid.x.shape) - platform_samples
        n_steps = (gap - 1) // (2 * step_samples) + 1 if gap > 0 else 0
        i_x, i_y = np.arange(n_rows), np.arange(n_cols)
        steps_x = np.minimum(i_x, n_rows - 1 - i_x) // step_samples
        steps_y = np.minimum(i_y, n_cols - 1 - i_y) // step_samples
        i_step = np.minimum(np.minimum(steps_x[:, None], steps_y[None, :]), n_steps)
        return self.step_height * i_step


class SteppingStones(HeightField):
    """Square stones of random heights, separated by gaps.

    Parameters
    ----------
    stone_size : float, optional
        The side of a stone in meters. Defaults to 1.0.
    stone_distance : float, optional
        The gap between two stones in meters. Defaults to 0.25.
    max_height : float, optional
        The highest stone in meters. Defaults to 0.2.
    platform_size : float, optional
        The side of the flat platform at the center in meters. Defaults to 0.0.
    """

    stone_size: PositiveFloat = 1.0
    stone_distance: NonNegativeFloat = 0.25
    max_height: ValidFloat = 0.2
    platform_size: NonNegativeFloat = 0.0

    def check(self, shape: tuple[int, int], horizontal_scale: float) -> None:
        if int(self.stone_size / horizontal_scale) < 1:
            gs.raise_exception(
                f"The stone size ({self.stone_size}) is less than the horizontal scale ({horizontal_scale})."
            )

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        # The gaps sink deep enough to read as holes
        DEPTH = -10.0
        stone_samples = int(self.stone_size / grid.horizontal_scale)
        period = stone_samples + int(self.stone_distance / grid.horizontal_scale)
        # The rows of stones run across the shorter axis, so the samples are laid out with that axis first
        is_transposed = grid.x.shape[0] > grid.x.shape[1]
        n_across, n_along = grid.x.shape[::-1] if is_transposed else grid.x.shape
        heights = np.full((n_across, n_along), DEPTH, dtype=gs.np_float)
        i_across = np.arange(n_across)
        for start_along in range(0, n_along, period):
            offset = rng.integers(0, stone_samples)
            # The stone before the offset fills the samples up to one gap before the first whole stone
            i_stone = np.where(i_across < offset, 0, (i_across - offset) // period + 1)
            is_stone = (i_across < offset - (period - stone_samples)) | (
                (i_across >= offset) & ((i_across - offset) % period < stone_samples)
            )
            heights_row = rng.uniform(-self.max_height, self.max_height, i_stone[-1] + 1)[i_stone]
            along = slice(start_along, start_along + stone_samples)
            heights[:, along] = np.where(is_stone[:, None], heights_row[:, None], heights[:, along])
        if is_transposed:
            heights = heights.T
        n_rows, n_cols = grid.x.shape
        platform_samples = int(self.platform_size / grid.horizontal_scale)
        rows = slice((n_rows - platform_samples) // 2, (n_rows + platform_samples) // 2)
        cols = slice((n_cols - platform_samples) // 2, (n_cols + platform_samples) // 2)
        heights[rows, cols] = 0.0
        return heights


class SampledHeightField(HeightField):
    """Heights given sample by sample, such as a height map loaded from a file.

    Parameters
    ----------
    heights : array-like
        The height (m) of every sample, one row per sample along x, spaced by the horizontal scale of the terrain.
    """

    heights: FGridArrayType

    def check(self, shape: tuple[int, int], horizontal_scale: float) -> None:
        if self.heights.shape != tuple(shape):
            gs.raise_exception(f"The samples {self.heights.shape} differ in shape from the grid {tuple(shape)}.")

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        return self.heights


class TiledHeightField(HeightField):
    """Height fields laid out in a grid of tiles of equal size, stitched along their shared borders.

    The tiles split the extent the tiled height field is given, so each side of a tile must be a multiple of the
    horizontal scale of the terrain. A border shared by two tiles takes the higher of their two heights. Each tile draws
    from its own random stream, which depends on its position in the grid.

    Parameters
    ----------
    tiles : tuple of tuple of HeightField
        The height fields of the tiles, one tuple per row of tiles along x, each holding one per tile along y.
    """

    tiles: tuple[tuple[HeightField, ...], ...]

    @field_validator("tiles", mode="before")
    @classmethod
    def _rows_to_tuples(cls, tiles: Any) -> Any:
        if isinstance(tiles, (list, tuple)):
            return tuple(tuple(row) if isinstance(row, list) else row for row in tiles)
        return tiles

    def __init__(self, tiles: Any = None, /, **data: Any) -> None:
        if tiles is not None:
            data["tiles"] = tiles
        super().__init__(**data)

    def model_post_init(self, context: Any) -> None:
        if not self.tiles or not self.tiles[0]:
            gs.raise_exception("A tiled height field takes at least one tile.")
        if len({len(row) for row in self.tiles}) > 1:
            gs.raise_exception("Every row of tiles of a tiled height field holds the same number of tiles.")

    def check(self, shape: tuple[int, int], horizontal_scale: float) -> None:
        n_tiles = (len(self.tiles), len(self.tiles[0]))
        for n_cells, n_tiles_axis in zip((shape[0] - 1, shape[1] - 1), n_tiles):
            if n_cells % n_tiles_axis:
                gs.raise_exception(
                    f"The {n_cells} cells of the terrain along an axis do not split into {n_tiles_axis} tiles, so the "
                    "side of a tile is no multiple of the horizontal scale."
                )
        shape_tile = tuple((n - 1) // n_tiles_axis + 1 for n, n_tiles_axis in zip(shape, n_tiles))
        for row in self.tiles:
            for tile in row:
                tile.check(shape_tile, horizontal_scale)

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_tiles = (len(self.tiles), len(self.tiles[0]))
        n_samples = [(n - 1) // n_tiles_axis + 1 for n, n_tiles_axis in zip(grid.x.shape, n_tiles)]
        heights = np.full(grid.x.shape, fill_value=float("-inf"), dtype=gs.np_float)
        # The streams are spawned in row-major order, so that the stream of a tile depends on its position alone
        for (i_r, i_c), rng_tile in zip(np.ndindex(n_tiles), rng.spawn(n_tiles[0] * n_tiles[1])):
            rows = slice(i_r * (n_samples[0] - 1), (i_r + 1) * (n_samples[0] - 1) + 1)
            cols = slice(i_c * (n_samples[1] - 1), (i_c + 1) * (n_samples[1] - 1) + 1)
            grid_tile = HeightFieldGrid(
                grid.x[rows, cols] - grid.x[rows.start, 0],
                grid.y[rows, cols] - grid.y[0, cols.start],
                grid.horizontal_scale,
            )
            heights[rows, cols] = np.maximum(heights[rows, cols], self.tiles[i_r][i_c].sample(grid_tile, rng_tile))
        return heights
