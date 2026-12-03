"""The height fields a terrain is made of, each sampling its heights on the grid its parent hands it.

A height field is a pattern fully specified by its own options. Where it stands, how finely it is sampled and which
random numbers it draws come from the ``gs.morphs.Terrain`` holding it, or from the height field combining it with
others, such as ``TiledHeightField``.
"""

from typing import Any

import numpy as np
from pydantic import ConfigDict, field_validator

import genesis as gs
import genesis.utils.terrain as tu
from genesis.typing import FGridArrayType, NonNegativeFloat, PositiveFloat, PositiveInt, ValidFloat
from genesis.utils.terrain import HeightFieldGrid

from .options import Options


class HeightField(Options):
    """Base class of the height fields a terrain is made of.

    A user defines a height field by subclassing this class and overriding 'sample', which returns the height (m) of
    every sample of the grid it is given. The random numbers it draws come from the generator it is given, so the seed
    of the terrain decides them::

        class Ridges(gs.options.terrain.HeightField):
            spacing: float = 0.5
            height: float = 0.08

            def sample(self, grid, rng):
                return self.height * (np.sin(2.0 * np.pi * grid.x / self.spacing) > 0.0)
    """

    # Frozen, since assigning a field skips the validators
    model_config = ConfigDict(frozen=True)

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        """Return the height (m) of every sample of the grid, as an array of the shape of 'grid.x'.

        Parameters
        ----------
        grid : HeightFieldGrid
            The grid to sample the heights on.
        rng : np.random.Generator
            The generator of every random number the height field draws.
        """
        gs.raise_exception(f"{type(self).__name__} defines no 'sample'.")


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
        return tu.fractal_heights(grid.x.shape, self.levels, self.scale, rng)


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
        The size of a cell of the coarse grid the heights are drawn on, in meters. It is clamped to half the extent of
        the grid it samples, with a warning, so that at least two heights are drawn along each axis. Defaults to 0.5.
    """

    min_height: ValidFloat = -0.1
    max_height: ValidFloat = 0.1
    step: PositiveFloat = 0.1
    downsampled_scale: PositiveFloat = 0.5

    def model_post_init(self, context: Any) -> None:
        if self.min_height > self.max_height:
            gs.raise_exception(f"'min_height' ({self.min_height}) exceeds 'max_height' ({self.max_height}).")

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        # The generator draws int(extent / downsampled_scale) heights along each axis, and the spline needs two
        extent = min(grid.x.shape) * grid.horizontal_scale
        downsampled_scale = self.downsampled_scale
        if int(extent / downsampled_scale) < 2:
            downsampled_scale = 0.5 * extent * (1.0 - gs.EPS)
            gs.logger.warning(
                f"'downsampled_scale' ({self.downsampled_scale}) of 'RandomUniform' exceeds half the extent of the "
                f"grid ({extent}). Clamping it to {downsampled_scale}."
            )
        return tu.random_uniform_heights(
            grid.x.shape,
            grid.horizontal_scale,
            grid.vertical_scale,
            self.min_height,
            self.max_height,
            self.step,
            downsampled_scale,
            rng,
        )


class Sloped(HeightField):
    """A plane sloping along x.

    Parameters
    ----------
    slope : float, optional
        The rise over run of the slope. Defaults to -0.5.
    """

    slope: ValidFloat = -0.5

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        return tu.sloped_heights(grid.x.shape, grid.horizontal_scale, grid.vertical_scale, self.slope)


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
        return tu.pyramid_sloped_heights(
            grid.x.shape, grid.horizontal_scale, grid.vertical_scale, self.slope, self.platform_size
        )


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
        return tu.discrete_obstacles_heights(
            grid.x.shape,
            grid.horizontal_scale,
            grid.vertical_scale,
            self.max_height,
            self.min_size,
            self.max_size,
            self.num_rects,
            self.platform_size,
            rng,
        )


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
        return tu.wave_heights(grid.x.shape, self.num_waves, self.amplitude)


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

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        return tu.stairs_heights(
            grid.x.shape, grid.horizontal_scale, grid.vertical_scale, self.step_width, self.step_height
        )


class PyramidStairs(HeightField):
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

    step_width: PositiveFloat = 0.75
    step_height: ValidFloat = -0.1
    platform_size: NonNegativeFloat = 1.0

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        return tu.pyramid_stairs_heights(
            grid.x.shape,
            grid.horizontal_scale,
            grid.vertical_scale,
            self.step_width,
            self.step_height,
            self.platform_size,
        )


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

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        return tu.stepping_stones_heights(
            grid.x.shape,
            grid.horizontal_scale,
            grid.vertical_scale,
            self.stone_size,
            self.stone_distance,
            self.max_height,
            self.platform_size,
            rng,
        )


class SampledHeightField(HeightField):
    """Heights given sample by sample, such as a height map loaded from a file.

    Parameters
    ----------
    heights : array-like
        The height (m) of every sample, one row per sample along x.
    horizontal_scale : float or None, optional
        The distance (m) between two neighbouring samples, which must match the one of the grid. None takes the one of
        the grid. Defaults to None.
    """

    heights: FGridArrayType
    horizontal_scale: PositiveFloat | None = None

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        if self.horizontal_scale is not None and not np.isclose(
            self.horizontal_scale, grid.horizontal_scale, atol=gs.EPS
        ):
            gs.raise_exception(
                f"The samples are spaced by {self.horizontal_scale} m and the grid by {grid.horizontal_scale} m."
            )
        if self.heights.shape != grid.x.shape:
            gs.raise_exception(f"The samples {self.heights.shape} differ in shape from the grid {grid.x.shape}.")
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

    def sample(self, grid: HeightFieldGrid, rng: np.random.Generator) -> np.ndarray:
        n_tiles = (len(self.tiles), len(self.tiles[0]))
        n_samples = []
        for n_cells, n_tiles_axis in zip((grid.x.shape[0] - 1, grid.x.shape[1] - 1), n_tiles):
            if n_cells % n_tiles_axis:
                gs.raise_exception(
                    f"The {n_cells} cells of the terrain along an axis do not split into {n_tiles_axis} tiles, so the "
                    "side of a tile is no multiple of the horizontal scale."
                )
            n_samples.append(n_cells // n_tiles_axis + 1)
        heights = np.full(grid.x.shape, fill_value=float("-inf"), dtype=gs.np_float)
        # The streams are spawned in row-major order, so that the stream of a tile depends on its position alone
        for (i_r, i_c), rng_tile in zip(np.ndindex(n_tiles), rng.spawn(n_tiles[0] * n_tiles[1])):
            rows = slice(i_r * (n_samples[0] - 1), (i_r + 1) * (n_samples[0] - 1) + 1)
            cols = slice(i_c * (n_samples[1] - 1), (i_c + 1) * (n_samples[1] - 1) + 1)
            grid_tile = HeightFieldGrid(
                grid.x[rows, cols] - grid.x[rows.start, 0],
                grid.y[rows, cols] - grid.y[0, cols.start],
                grid.horizontal_scale,
                grid.vertical_scale,
            )
            heights[rows, cols] = np.maximum(heights[rows, cols], self.tiles[i_r][i_c].sample(grid_tile, rng_tile))
        return heights
