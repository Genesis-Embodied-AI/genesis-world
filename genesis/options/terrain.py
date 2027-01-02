from abc import abstractmethod
from typing import Annotated, Any, NamedTuple

import numpy as np
from pydantic import ConfigDict, Field

import genesis as gs
import genesis.utils.geom as gu
from genesis.typing import FGridArrayType, NonNegativeFloat, NonNegativeInt, PositiveFloat, ValidFloat

from .options import Options


def _count_whole(length: float, unit: float) -> int:
    """Return how many whole units fit in a length."""
    # The quotient of an exact multiple may round to just below the integer, such as 0.3 / 0.1
    return int(length / unit + 1e-6)


def _flatten_platform(heights: np.ndarray, platform_samples: int) -> None:
    """Set the samples of the square platform at the center to zero height, in place."""
    # A platform wider than the grid flattens all of it
    platform = (slice(max((n - platform_samples) // 2, 0), (n + platform_samples) // 2) for n in heights.shape)
    heights[tuple(platform)] = 0.0


class HeightFieldGrid(NamedTuple):
    """The regular grid a height field samples its heights on, its first axis along x and its origin at a corner."""

    x: np.ndarray
    """The x coordinate (m) of every sample."""
    y: np.ndarray
    """The y coordinate (m) of every sample."""
    cell_size: float
    """The distance (m) between two neighbouring samples along x or y."""


class HeightField(Options):
    """Base class of the height fields a terrain is made of.

    Loading an exported scene whose terrain uses a height field of your own needs its class defined first.
    """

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

    def check(self, grid: HeightFieldGrid) -> None:
        """Raise when the height field cannot sample this grid.

        The terrain calls it as it is created, before any height is sampled.

        Parameters
        ----------
        grid : HeightFieldGrid
            The grid the heights will be sampled on.
        """


class Flat(HeightField):
    """A flat surface at zero height."""

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        return np.zeros(grid.x.shape, dtype=gs.np_float)


class Fractal(HeightField):
    """Fractal noise, refined octave by octave by midpoint displacement.

    Parameters
    ----------
    levels : int, optional
        The number of octaves of the noise. Defaults to 8.
    scale : float, optional
        The amplitude of the noise in meters. Defaults to 5.0.
    """

    levels: NonNegativeInt = 8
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
        The lowest height drawn in meters. The interpolated surface can go slightly below it. Defaults to -0.1.
    max_height : float, optional
        The highest height drawn in meters. The interpolated surface can go slightly above it. Defaults to 0.1.
    step : float, optional
        The step between two drawable heights in meters. Defaults to 0.1.
    downsampled_scale : float, optional
        The approximate distance between two heights of the coarse grid in meters. A larger value gives a smoother
        surface. It must not exceed half the extent of the terrain, or of the tile. Defaults to 0.5.
    """

    min_height: ValidFloat = -0.1
    max_height: ValidFloat = 0.1
    step: PositiveFloat = 0.1
    downsampled_scale: PositiveFloat = 0.5

    def model_post_init(self, context: Any) -> None:
        if self.min_height > self.max_height:
            gs.raise_exception(f"'min_height' ({self.min_height}) exceeds 'max_height' ({self.max_height}).")

    def check(self, grid: HeightFieldGrid) -> None:
        # The spline needs two heights along each axis
        extent = min(grid.x.shape) * grid.cell_size
        if _count_whole(extent, self.downsampled_scale) < 2:
            gs.raise_exception(
                f"'downsampled_scale' ({self.downsampled_scale}) of 'RandomUniform' exceeds half the extent of the "
                f"grid it samples ({extent})."
            )

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        extent_x, extent_y = (n * grid.cell_size for n in grid.x.shape)
        n_steps = _count_whole(self.max_height - self.min_height, self.step)
        heights_choice = self.min_height + self.step * np.arange(n_steps + 1)
        n_coarse = [_count_whole(extent, self.downsampled_scale) for extent in (extent_x, extent_y)]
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
        return self.slope * grid.x


class PyramidSloped(HeightField):
    """A pyramid rising from the border towards the center, its faces flattening towards the corners.

    Parameters
    ----------
    slope : float, optional
        The rise over run along x through the center, negative for a pit. The slope along y differs from it on a
        terrain that is not square, the peak being shared. Defaults to -0.1.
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
        rise = self.slope * grid.cell_size * (n_rows / 2)
        heights = rise * ramp_x[:, None] * ramp_y[None, :]
        # A platform wider than the grid flattens all of it
        platform_half = min(_count_whole(0.5 * self.platform_size, grid.cell_size), center_x, center_y)
        height_platform = heights[center_x - platform_half, center_y - platform_half]
        return np.clip(heights, min(height_platform, 0.0), max(height_platform, 0.0))


class DiscreteObstacles(HeightField):
    """Rectangular obstacles and pits of random sizes and heights.

    The sizes are rounded down to whole cells of the terrain.

    Parameters
    ----------
    max_height : float, optional
        The height of the highest obstacle and the depth of the deepest pit in meters. Defaults to 0.05.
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
    num_rects: NonNegativeInt = 20
    platform_size: NonNegativeFloat = 1.0

    def model_post_init(self, context: Any) -> None:
        if self.min_size > self.max_size:
            gs.raise_exception(f"'min_size' ({self.min_size}) exceeds 'max_size' ({self.max_size}).")

    def check(self, grid: HeightFieldGrid) -> None:
        if _count_whole(self.max_size, grid.cell_size) < 1:
            gs.raise_exception(f"The obstacle size ({self.max_size}) is less than the cell size ({grid.cell_size}).")

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_rows, n_cols = grid.x.shape
        min_size_samples = _count_whole(self.min_size, grid.cell_size)
        max_size_samples = _count_whole(self.max_size, grid.cell_size)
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
        _flatten_platform(heights, _count_whole(self.platform_size, grid.cell_size))
        return heights


class Wave(HeightField):
    """Sine waves along x and y.

    Parameters
    ----------
    num_waves : float, optional
        The number of waves across the extent along y, the waves along x keeping the same wavelength. Defaults to 2.0.
    amplitude : float, optional
        The highest height the waves along x and y reach together in meters, each having half of it as amplitude.
        Defaults to 0.1.
    """

    num_waves: NonNegativeFloat = 2.0
    amplitude: ValidFloat = 0.1

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_rows, n_cols = grid.x.shape
        if self.num_waves < gs.EPS:
            return np.zeros(grid.x.shape, dtype=gs.np_float)
        wavenumber = 2.0 * np.pi * self.num_waves / n_cols
        waves_x, waves_y = np.sin(wavenumber * np.arange(n_rows)), np.cos(wavenumber * np.arange(n_cols))
        return 0.5 * self.amplitude * (waves_x[:, None] + waves_y)


class Stairs(HeightField):
    """Straight stairs climbing along x, whose samples past the last whole step sit at zero height.

    Parameters
    ----------
    step_width : float, optional
        The depth of a step in meters, rounded down to whole cells of the terrain. Defaults to 0.75.
    step_height : float, optional
        The rise of a step in meters, negative for stairs going down. Defaults to -0.1.
    """

    step_width: PositiveFloat = 0.75
    step_height: ValidFloat = -0.1

    def check(self, grid: HeightFieldGrid) -> None:
        if _count_whole(self.step_width, grid.cell_size) < 1:
            gs.raise_exception(f"The step width ({self.step_width}) is less than the cell size ({grid.cell_size}).")

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_rows = grid.x.shape[0]
        step_samples = _count_whole(self.step_width, grid.cell_size)
        i_step = np.arange(n_rows) // step_samples
        heights_x = np.where(i_step < n_rows // step_samples, self.step_height * (i_step + 1), 0.0)
        return np.broadcast_to(heights_x[:, None], grid.x.shape).copy()


class PyramidStairs(Stairs):
    """Stairs climbing from the border towards the center.

    Parameters
    ----------
    step_width : float, optional
        The depth of a step in meters, rounded down to whole cells of the terrain. Defaults to 0.75.
    step_height : float, optional
        The rise of a step in meters, negative for stairs going down. Defaults to -0.1.
    platform_size : float, optional
        The largest side of the flat platform at the center in meters. The stairs climb by whole steps until the
        platform is no wider, which can leave it up to two steps narrower. Defaults to 1.0.
    """

    platform_size: NonNegativeFloat = 1.0

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_rows, n_cols = grid.x.shape
        step_samples = _count_whole(self.step_width, grid.cell_size)
        platform_samples = _count_whole(self.platform_size, grid.cell_size)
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
    """Square stones of random heights, separated by gaps 10 m deep.

    Parameters
    ----------
    stone_size : float, optional
        The side of a stone in meters, rounded down to whole cells of the terrain. Defaults to 1.0.
    stone_distance : float, optional
        The gap between two stones in meters, rounded down to whole cells of the terrain. A gap shorter than a cell
        leaves the stones side by side. Defaults to 0.25.
    max_height : float, optional
        The largest height in meters by which a stone rises or sinks. Defaults to 0.2.
    platform_size : float, optional
        The side of the flat platform at the center in meters. Defaults to 0.0.
    """

    stone_size: PositiveFloat = 1.0
    stone_distance: NonNegativeFloat = 0.25
    max_height: NonNegativeFloat = 0.2
    platform_size: NonNegativeFloat = 0.0

    def check(self, grid: HeightFieldGrid) -> None:
        if _count_whole(self.stone_size, grid.cell_size) < 1:
            gs.raise_exception(f"The stone size ({self.stone_size}) is less than the cell size ({grid.cell_size}).")

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        # The gaps sink deep enough to read as holes
        DEPTH = -10.0
        stone_samples = _count_whole(self.stone_size, grid.cell_size)
        period = stone_samples + _count_whole(self.stone_distance, grid.cell_size)
        # The rows of stones run across the shorter axis, so the samples are laid out with that axis first
        is_transposed = grid.x.shape[0] > grid.x.shape[1]
        n_across, n_along = grid.x.shape[::-1] if is_transposed else grid.x.shape
        heights = np.full((n_across, n_along), DEPTH, dtype=gs.np_float)
        for start_along in range(0, n_along, period):
            # The first whole stone starts at a random offset, and stone 0 fills the samples before it up to a gap
            i_from_offset = np.arange(n_across) - rng.integers(0, stone_samples)
            i_stone = i_from_offset // period + 1
            heights_row = rng.uniform(-self.max_height, self.max_height, i_stone[-1] + 1)[i_stone]
            heights_row = np.where(i_from_offset % period < stone_samples, heights_row, DEPTH)
            heights[:, start_along : start_along + stone_samples] = heights_row[:, None]
        if is_transposed:
            heights = heights.T
        _flatten_platform(heights, _count_whole(self.platform_size, grid.cell_size))
        return heights


class SampledHeightField(HeightField):
    """Heights given sample by sample, such as a height map loaded from a file.

    Parameters
    ----------
    heights : array-like
        The height (m) of every sample, one row per sample along x, spaced by the cell size of the terrain.
        Every height must be finite, and each axis takes at least two samples.
    """

    heights: FGridArrayType

    def model_post_init(self, context: Any) -> None:
        if min(self.heights.shape) < 2:
            gs.raise_exception(f"The samples {self.heights.shape} do not hold at least two samples along each axis.")
        if not np.isfinite(self.heights).all():
            gs.raise_exception("The samples hold heights that are not finite.")

    def check(self, grid: HeightFieldGrid) -> None:
        if self.heights.shape != grid.x.shape:
            gs.raise_exception(f"The samples {self.heights.shape} differ in shape from the grid {grid.x.shape}.")

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        return self.heights


class TiledHeightField(HeightField):
    """Height fields laid out in a grid of tiles of equal size, stitched along their shared borders.

    The tiles split the extent the tiled height field is given, so each side of a tile must be a multiple of the
    cell size of the terrain. A border shared by two tiles takes the higher of their two heights. Each tile draws
    from its own random stream, set by the seed of the terrain and the position of the tile in the grid.

    Parameters
    ----------
    tiles : tuple of tuple of HeightField
        The height fields of the tiles, one tuple per row of tiles along x, each holding one per tile along y.
    """

    tiles: Annotated[tuple[Annotated[tuple[HeightField, ...], Field(strict=False)], ...], Field(strict=False)]

    def __init__(self, tiles: Any = None, /, **data: Any) -> None:
        if tiles is not None:
            data["tiles"] = tiles
        super().__init__(**data)

    def model_post_init(self, context: Any) -> None:
        if not self.tiles or not self.tiles[0]:
            gs.raise_exception("A tiled height field takes at least one tile.")
        if len({len(row) for row in self.tiles}) > 1:
            gs.raise_exception("Every row of tiles of a tiled height field holds the same number of tiles.")

    def _split(self, grid: HeightFieldGrid):
        """Yield the samples of every tile in row-major order, with the grid of the tile, its origin at its corner."""
        n_tiles = (len(self.tiles), len(self.tiles[0]))
        n_samples = [(n - 1) // n_tiles_axis + 1 for n, n_tiles_axis in zip(grid.x.shape, n_tiles)]
        for i_r, i_c in np.ndindex(n_tiles):
            rows = slice(i_r * (n_samples[0] - 1), (i_r + 1) * (n_samples[0] - 1) + 1)
            cols = slice(i_c * (n_samples[1] - 1), (i_c + 1) * (n_samples[1] - 1) + 1)
            grid_tile = HeightFieldGrid(
                grid.x[rows, cols] - grid.x[rows.start, 0],
                grid.y[rows, cols] - grid.y[0, cols.start],
                grid.cell_size,
            )
            yield (rows, cols), self.tiles[i_r][i_c], grid_tile

    def check(self, grid: HeightFieldGrid) -> None:
        for n_samples_axis, n_tiles_axis in zip(grid.x.shape, (len(self.tiles), len(self.tiles[0]))):
            n_cells = n_samples_axis - 1
            if n_cells % n_tiles_axis:
                gs.raise_exception(
                    f"The {n_cells} cells of the terrain along an axis do not split into {n_tiles_axis} tiles, so the "
                    "side of a tile is no multiple of the cell size."
                )
        for _, tile, grid_tile in self._split(grid):
            tile.check(grid_tile)

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        heights = np.full(grid.x.shape, fill_value=float("-inf"), dtype=gs.np_float)
        # A stream per tile, so that changing one tile leaves the random numbers of the others unchanged
        rngs_tile = rng.spawn(len(self.tiles) * len(self.tiles[0]))
        for (samples, tile, grid_tile), rng_tile in zip(self._split(grid), rngs_tile):
            heights_tile = tile.sample(grid_tile, rng_tile)
            # An array of another shape would broadcast over the tile
            if np.shape(heights_tile) != grid_tile.x.shape:
                gs.raise_exception(
                    f"{type(tile).__name__} sampled heights of shape {np.shape(heights_tile)} on a tile of shape "
                    f"{grid_tile.x.shape}."
                )
            heights[samples] = np.maximum(heights[samples], heights_tile)
        return heights
