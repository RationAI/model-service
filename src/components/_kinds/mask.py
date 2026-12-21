"""Masks: where on a slide something holds.

A mask is a value of its own, in one of two variants. A `PictureMask` is a
yes/no raster on a slide level, like the tissue a step found or a mask file a
caller gave. A `PolygonMask` is regions in level-0 pixels, like the area a
pathologist drew. Each answers for itself the two questions a step asks:

- `passes`: does a tile window pass, with a minimum share of it;
- `covers`: which cells of a grid it holds.

Steps ask these and do no index maths of their own. Masks are never resampled
into each other: a window is asked of each mask at the mask's own scale, and
`intersect` puts two on one grid only when a mask is wanted as a result.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
from shapely import STRtree, box, unary_union

from components._kinds.problems import InvalidInvocation


if TYPE_CHECKING:
    from numpy.typing import NDArray
    from shapely.geometry.base import BaseGeometry

    from components._kinds.items import Placement


class Mask(ABC):
    """Where on a slide something holds."""

    @abstractmethod
    def passes(self, window: Placement, min_fraction: float) -> bool:
        """Whether a tile window is inside the mask enough to work on.

        Args:
            window: The tile, on the level it is read from.
            min_fraction: The share of the window that must be in.

        Returns:
            True when the window passes.
        """

    @abstractmethod
    def covers(self, grid: Placement, rows: int, columns: int) -> NDArray[np.bool_]:
        """Which cells of a grid the mask holds, by each cell's centre.

        Args:
            grid: The part of a slide level the grid spans.
            rows: The grid's height in cells.
            columns: The grid's width in cells.

        Returns:
            `(rows, columns)`, True where the cell's centre is in the mask.
        """

    @abstractmethod
    def share(self) -> float:
        """The share of the mask's own grid that is in.

        Returns:
            True cells over all cells, from 0 to 1.

        Raises:
            InvalidInvocation: If the mask has no grid.
        """

    @abstractmethod
    def as_picture(self) -> PictureMask:
        """The mask as a picture, for what is written as a file.

        Returns:
            The picture.

        Raises:
            InvalidInvocation: If the mask has no grid to write.
        """


@dataclass(frozen=True, eq=False)
class PictureMask(Mask):
    """A boolean raster laid over part of a slide level, at its own scale.

    The raster spans the placement's extent, so its scale is its shape over
    that extent; `Placement.scale` is not consulted. Other masks and the
    windows asked about may sit on other levels and have other scales.

    Levels of a slide file are sized on their own, so the downsample between
    two levels only approximates how their pixels line up. The picture maps
    through the levels' real sizes (`level_size`), as the original service
    did for a tissue mask; it differs in reading every cell a window touches.

    Attributes:
        pixels: `(rows, columns)`, True where the spot is in.
        placement: The part of a slide level the raster spans.
    """

    pixels: NDArray[np.bool_]
    placement: Placement

    @property
    def cell(self) -> float:
        """The width of a cell as a share of the slide, to tell a finer picture from a coarser."""
        return (
            self.placement.width / self.placement.level_size[0] / self.pixels.shape[1]
        )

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

    def within(self, other: Mask) -> PictureMask:
        """The part of this picture that another mask holds, on this picture's grid.

        Args:
            other: The mask to meet.

        Returns:
            A picture of the same grid, yes only where both say yes.
        """
        return PictureMask(
            self.pixels & other.covers(self.placement, *self.pixels.shape),
            self.placement,
        )

    def share(self) -> float:
        """The share of the picture's cells that are in.

        Returns:
            True cells over all cells of the raster.
        """
        return int(np.count_nonzero(self.pixels)) / self.pixels.size

    def as_picture(self) -> PictureMask:
        """The picture itself.

        Returns:
            This picture.
        """
        return self


@dataclass(frozen=True, eq=False)
class PolygonMask(Mask):
    """Regions in level-0 pixels.

    Attributes:
        regions: The polygons. None leaves nothing in.
    """

    regions: tuple[BaseGeometry, ...]

    @classmethod
    def rectangle(cls, width: int, height: int) -> PolygonMask:
        """A whole slide as one region.

        Args:
            width: The slide's width at level 0.
            height: The slide's height at level 0.

        Returns:
            The mask.
        """
        return cls((box(0, 0, width, height),))

    @cached_property
    def _tree(self) -> STRtree:
        """The regions' spatial index, built once for every window asked."""
        return STRtree(self.regions)

    def passes(self, window: Placement, min_fraction: float) -> bool:
        """Whether a window shares some area with the regions; touching is not enough.

        Ratiopath's `annotations_intersection` cuts the regions to the window.
        The minimum share is not consulted: a drawn region smaller than a tile
        still gets every tile it touches.

        Args:
            window: The window, on the level it is read from.
            min_fraction: Unused.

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

    def covers(self, grid: Placement, rows: int, columns: int) -> NDArray[np.bool_]:
        """Which cells of a grid have their centre inside a region.

        Args:
            grid: The part of a slide level the grid spans.
            rows: The grid's height in cells.
            columns: The grid's width in cells.

        Returns:
            `(rows, columns)`, True for the cells inside.
        """
        from rasterio.features import geometry_mask
        from rasterio.transform import Affine

        shapes = [region for region in self.regions if not region.is_empty]
        if not shapes:
            return np.zeros((rows, columns), bool)
        scale = grid.downsample
        transform = Affine(
            grid.width / columns * scale,
            0,
            grid.x * scale,
            0,
            grid.height / rows * scale,
            grid.y * scale,
        )
        return geometry_mask(shapes, (rows, columns), transform, invert=True)

    def share(self) -> float:
        """Refuse: regions have no cells to count.

        Raises:
            InvalidInvocation: Always.
        """
        raise InvalidInvocation(
            "a mask of regions has no cells to take a share of; intersect it "
            "with a picture mask, such as tissue, first"
        )

    def as_picture(self) -> PictureMask:
        """Refuse: regions have no grid.

        Raises:
            InvalidInvocation: Always.
        """
        raise InvalidInvocation(
            "a mask of regions has no grid to write; intersect it with a "
            "picture mask, such as tissue, first"
        )


def intersect(first: Mask, second: Mask) -> Mask:
    """The part both masks hold.

    Two pictures meet on the finer grid, a picture and regions on the
    picture's, and two sets of regions as regions.

    Args:
        first: One mask.
        second: Another.

    Returns:
        The mask of what both hold.
    """
    match first, second:
        case PolygonMask(), PolygonMask():
            shared = unary_union(first.regions).intersection(
                unary_union(second.regions)
            )
            return PolygonMask((shared,))
        case PictureMask(), PictureMask() if second.cell < first.cell:
            return second.within(first)
        case PictureMask(), _:
            return first.within(second)
        case _, PictureMask():
            return second.within(first)
    raise TypeError(f"cannot intersect {first!r} with {second!r}")
