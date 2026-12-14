"""A yes/no raster on a slide level: one layer of a validity band."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from numpy.typing import NDArray

    from components._kinds.items import Placement


@dataclass(frozen=True, eq=False)
class RasterLayer:
    """A boolean raster laid over part of a slide level, at its own scale.

    The raster spans the placement's extent, so its scale is its shape over
    that extent; `Placement.scale` is not consulted. Other layers and the
    windows asked about may sit on other levels and have other scales; each
    layer answers on its own and is never resampled into another.

    Levels of a slide file are sized on their own, so the downsample between
    two levels only approximates how their pixels line up. The layer maps
    through the levels' real sizes (`level_size`), as the original service
    did for a tissue mask; it differs in reading every cell a window touches.

    Attributes:
        pixels: `(rows, columns)`, True where the spot is valid.
        placement: The part of a slide level the raster spans.
    """

    pixels: NDArray[np.bool_]
    placement: Placement

    def passes(self, window: Placement, min_fraction: float) -> bool:
        """Whether more than `min_fraction` of the window's pixels are valid.

        The window is mapped into the raster and covers every cell it touches:
        the origin floored, the far edge rounded up, so a window smaller than
        a cell still reads that cell. A window outside the raster does not
        pass.

        Args:
            window: A tile, on the level it is read from.
            min_fraction: The share that must be exceeded; 0 passes any
                window with a valid pixel.

        Returns:
            True when the window's valid share is above the minimum.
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
        return seen.size > 0 and float(seen.mean()) > min_fraction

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
