"""Masks: where on a slide something holds, as a picture.

A `Mask` is a yes/no raster on a slide level, like the tissue a step found or
a mask file a caller gave. It answers the two questions a step asks:

- `passes`: does a tile window pass, with a minimum share of it;
- `covers`: which cells of a grid it holds.

Drawn regions are not masks: they are polygons in level-0 pixels with no grid
to count, publish or intersect. `Drawn` answers the one question `tiles` asks
of them. Steps ask these and do no index maths of their own. Masks are never
resampled into each other: a window is asked of each mask at the mask's own
scale, and `Mask.intersect` puts one on another's grid only to give a new mask.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
from shapely import STRtree, box


if TYPE_CHECKING:
    from numpy.typing import NDArray
    from shapely.geometry.base import BaseGeometry

    from components._kinds.items import Placement


@dataclass(frozen=True, eq=False)
class Mask:
    """A boolean raster laid over part of a slide level, at its own scale.

    The raster spans the placement's extent, so its scale is its shape over
    that extent; `Placement.scale` is not consulted. Other masks and the
    windows asked about may sit on other levels and have other scales.

    Levels of a slide file are sized on their own, so the downsample between
    two levels only approximates how their pixels line up. The picture maps
    through the levels' real sizes (`level_size`), and a window reads every
    cell it touches.

    Attributes:
        pixels: `(rows, columns)`, True where the spot is in.
        placement: The part of a slide level the raster spans.
    """

    pixels: NDArray[np.bool_]
    placement: Placement

    def passes(self, window: Placement, min_fraction: float) -> bool:
        """Whether at least `min_fraction` of the window's pixels are in.

        The window is mapped into the raster and covers every cell it touches:
        the origin floored, the far edge rounded up, so a window smaller than
        a cell still reads that cell. A window outside the raster does not
        pass. A share of 0 asks for any pixel in, since every window has at
        least that much.

        Args:
            window: A tile, on the level it is read from.
            min_fraction: The share the window must reach.

        Returns:
            True when the window's share is high enough.
        """
        rows, columns = self.pixels.shape
        own = self.placement
        extent_x, extent_y = self._extent_in(window)
        offset_x = own.x * extent_x / own.width
        offset_y = own.y * extent_y / own.height
        # Multiplied before divided, so an edge on a cell boundary is exact.
        left = math.floor((window.x - offset_x) * columns / extent_x)
        top = math.floor((window.y - offset_y) * rows / extent_y)
        right = max(
            math.ceil((window.x + window.width - offset_x) * columns / extent_x),
            left + 1,
        )
        bottom = max(
            math.ceil((window.y + window.height - offset_y) * rows / extent_y),
            top + 1,
        )
        seen = self.pixels[max(top, 0) : max(bottom, 0), max(left, 0) : max(right, 0)]
        if seen.size == 0:
            return False
        share = float(seen.mean())
        return share >= min_fraction if min_fraction > 0 else share > 0

    def _extent_in(self, window: Placement) -> tuple[float, float]:
        """The width and height of the raster's span in the window's pixels.

        Args:
            window: A placement on the level the answer is wanted in.

        Returns:
            The span, mapped through the two levels' real sizes.
        """
        own = self.placement
        (own_w, own_h), (level_w, level_h) = own.level_size, window.level_size
        return own.width * level_w / own_w, own.height * level_h / own_h

    def covers(self, grid: Placement, rows: int, columns: int) -> NDArray[np.bool_]:
        """Which cells of a grid the picture says yes at, by each cell's centre.

        Args:
            grid: The part of a slide level the grid spans.
            rows: The grid's height in cells.
            columns: The grid's width in cells.

        Returns:
            `(rows, columns)`; cells outside the picture are False.
        """
        own = self.placement
        pixel_rows, pixel_columns = self.pixels.shape
        # Each centre as a share of its level, then in the picture's own level.
        x = grid.x + (np.arange(columns) + 0.5) * grid.width / columns
        y = grid.y + (np.arange(rows) + 0.5) * grid.height / rows
        x = x / grid.level_size[0] * own.level_size[0]
        y = y / grid.level_size[1] * own.level_size[1]
        column = np.floor((x - own.x) * pixel_columns / own.width).astype(int)
        row = np.floor((y - own.y) * pixel_rows / own.height).astype(int)
        inside_columns = (column >= 0) & (column < pixel_columns)
        inside_rows = (row >= 0) & (row < pixel_rows)
        covered = np.zeros((rows, columns), bool)
        covered[np.ix_(inside_rows, inside_columns)] = self.pixels[
            np.ix_(row[inside_rows], column[inside_columns])
        ]
        return covered

    def intersect(self, other: Mask) -> Mask:
        """The part of this mask that another holds, on this mask's grid.

        Args:
            other: The mask to meet.

        Returns:
            A picture of the same grid, yes only where both say yes.
        """
        return Mask(
            self.pixels & other.covers(self.placement, *self.pixels.shape),
            self.placement,
        )

    @property
    def cell_size(self) -> tuple[float, float]:
        """The pixels of the placement's level one raster cell spans, `(x, y)`."""
        rows, columns = self.pixels.shape
        placement = self.placement
        # Rounded: a span over its cells can miss a whole size by an ulp.
        return (
            round(placement.width / columns, 9),
            round(placement.height / rows, 9),
        )

    def share(self) -> float:
        """The share of the picture's cells that are in.

        Returns:
            True cells over all cells of the raster.
        """
        return int(np.count_nonzero(self.pixels)) / self.pixels.size


@dataclass(frozen=True, eq=False)
class Drawn:
    """Regions in level-0 pixels, such as the area a pathologist drew.

    Attributes:
        regions: The polygons. None leaves nothing in.
    """

    regions: tuple[BaseGeometry, ...]

    @cached_property
    def _tree(self) -> STRtree:
        """The regions' spatial index, built once for every window asked."""
        return STRtree(self.regions)

    def passes(self, window: Placement) -> bool:
        """Whether a window shares some area with the regions; touching is not enough.

        Ratiopath's `annotations_intersection` cuts the regions to the window.
        A drawn region smaller than a tile still gets every tile it touches.

        Args:
            window: The window, on the level it is read from.

        Returns:
            True when they share area.
        """
        from ratiopath.tiling.annotations import annotations_intersection

        scale = window.downsample
        level_0 = box(
            window.x * scale,
            window.y * scale,
            (window.x + window.width) * scale,
            (window.y + window.height) * scale,
        )
        return annotations_intersection(self._tree, level_0).area > 0
