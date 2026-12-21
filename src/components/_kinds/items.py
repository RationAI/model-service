"""Items: what flows through a pipeline, placed on a slide.

A value is a set of items placed on a slide: the slide itself, many tiles, or
one stitched map. `Items` is some of them, with their keys, data and
`Placement`s; a split also describes the grid it cut as a `Grid`, which
gathers read to put pieces back; a stitched map is NaN where no tile covered
it. The `Producer` names the model whose outputs a gather collects.

Integer coordinates on a real slide level are the ground truth of where an
item is; positions at level 0 are derived from them and never stored.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from ratiopath.openslide import OpenSlide


type Key = tuple[int, ...]


@dataclass(frozen=True)
class Placement:
    """Where one item's data sits on a slide level.

    Attributes:
        level: The slide level the coordinates count in.
        x: Left edge, in pixels of that level.
        y: Top edge, in pixels of that level.
        width: Width, in pixels of that level.
        height: Height, in pixels of that level.
        downsample: The level's downsample from level 0.
        level_size: The level's whole width and height. Levels of a slide
            file have their own sizes, so a downsample alone does not map a
            window of one level onto another exactly; a picture mask maps
            through these sizes.
        level_mpp: The level's microns per pixel, `(x, y)`.
        scale: The resolution of the data: data pixels per pixel of the
            level. 1 for a tile read from the level; a map with one cell per
            8 level pixels has 0.125.
    """

    level: int
    x: int
    y: int
    width: int
    height: int
    downsample: float
    level_size: tuple[int, int]
    level_mpp: tuple[float, float]
    scale: float = 1.0

    @classmethod
    def of_level(cls, slide: OpenSlide, level: int) -> Placement:
        """The whole of a slide level, as a placement.

        Args:
            slide: The open slide.
            level: The slide level.

        Returns:
            A placement over the level at scale 1, with the level's real size,
            downsample and resolution.
        """
        width, height = slide.level_dimensions[level]
        mpp_x, mpp_y = slide.slide_resolution(level)
        return cls(
            level,
            0,
            0,
            width,
            height,
            float(slide.level_downsamples[level]),
            (width, height),
            (float(mpp_x), float(mpp_y)),
        )

    def over(self, rows: int, columns: int) -> Placement:
        """The placement of a map of `rows` x `columns` cells at this scale.

        A gathered map can cover more than the level it was cut from, because
        its grid is padded to whole tiles; its cells, not its extent, say how
        far it reaches.

        Args:
            rows: The map's height in cells.
            columns: The map's width in cells.

        Returns:
            This placement with the extent the cells cover.
        """
        return replace(
            self, width=round(columns / self.scale), height=round(rows / self.scale)
        )


UNPLACED = Placement(0, 0, 0, 0, 0, 1.0, (0, 0), (0.0, 0.0))
"""For a value that sits nowhere on a slide, such as a file the caller gave."""


@dataclass(frozen=True)
class Grid:
    """How a split cut a slide level into tiles, for what puts them back.

    Sizes are in pixels of the level.

    Attributes:
        source: The whole slide level that was cut; what a gather makes is
            placed over it.
        tile_extent: Tile width and height, `(x, y)`.
        stride: Distance between neighbouring tiles, `(x, y)`.
        mpp: The microns per pixel the split was asked for, which picked the level.
        drop_edges: Whether tiles overhanging the level were left out, so the
            tiles cover less than the level.
    """

    source: Placement
    tile_extent: tuple[int, int]
    stride: tuple[int, int]
    mpp: float
    drop_edges: bool = False

    @property
    def extent(self) -> tuple[int, int]:
        """The level's width and height, `(x, y)`."""
        return (self.source.width, self.source.height)

    @property
    def covered(self) -> tuple[int, int]:
        """The width and height, `(x, y)`, the tiles reach.

        The level's own extent, or with dropped edge tiles the span of the
        whole tiles that fit, at least one tile.
        """
        if not self.drop_edges:
            return self.extent
        (width, height), (tile_x, tile_y), (step_x, step_y) = (
            self.extent,
            self.tile_extent,
            self.stride,
        )
        return (
            (max(width - tile_x, 0) // step_x) * step_x + tile_x,
            (max(height - tile_y, 0) // step_y) * step_y + tile_y,
        )

    def tile(self, key: Key) -> Placement:
        """Where the tile with this key sits.

        Args:
            key: A tile key `(y, x)`, its corner in level pixels.

        Returns:
            The tile's window over the level.
        """
        y, x = key
        width, height = self.tile_extent
        return replace(
            self.source,
            x=self.source.x + x,
            y=self.source.y + y,
            width=width,
            height=height,
        )


@dataclass(frozen=True)
class Producer:
    """The model that made an item's data.

    Attributes:
        model_id: The model's ID.
        summary_names: The names of the vectors it gives per tile.
    """

    model_id: str
    summary_names: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Items:
    """Some items of a value: their keys, data and placements.

    The slide and what a gather makes are keyed `()`; the tiles of a grid are
    keyed `(y, x)` by their corner, which sorts row-major.

    Attributes:
        keys: One key per item.
        values: The data, `(items, *shape)`; an object array for data that
            is not an array, such as a `slide` or the file of a `table`.
        placements: One placement per item.
    """

    keys: tuple[Key, ...]
    values: np.ndarray
    placements: tuple[Placement, ...]

    def __post_init__(self) -> None:
        """Check every item has a key, data and a placement.

        Raises:
            ValueError: If the counts differ.
        """
        if not len(self.keys) == len(self.values) == len(self.placements):
            raise ValueError(
                f"{len(self.keys)} keys, {len(self.values)} values and "
                f"{len(self.placements)} placements must be one each per item"
            )

    def __len__(self) -> int:
        """The number of items."""
        return len(self.keys)

    @classmethod
    def one(cls, value: object, placement: Placement, key: Key = ()) -> Items:
        """A single item.

        Args:
            value: Its data. An array is viewed, not copied, so a memory map
                stays one; anything else is held in an object array.
            placement: Where it sits.
            key: Its key.

        Returns:
            The items.
        """
        if isinstance(value, np.ndarray):
            values = value[np.newaxis]
        else:
            values = np.empty(1, dtype=object)
            values[0] = value
        return cls((key,), values, (placement,))

    def with_values(self, values: np.ndarray) -> Items:
        """The same items with new data, as a transform gives them.

        Args:
            values: One value per item.

        Returns:
            Items with `values`, and these items' keys and placements.

        Raises:
            ValueError: If `values` is not one value per item.
        """
        return replace(self, values=values)
