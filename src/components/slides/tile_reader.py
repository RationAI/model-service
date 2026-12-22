"""Read model tiles at the slide level closest to a model's resolution.

Which tiles to read is the masks' call (`Mask.passes`, `Drawn.passes`);
this module reads the ones it is told to. Reads are synchronous and run in the
pipeline runner's read threads; x/y are coordinates at the selected slide level.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
from openslide import PROPERTY_NAME_MPP_X, PROPERTY_NAME_MPP_Y, OpenSlideError
from ratiopath.openslide import OpenSlide

from components import InvalidInvocation


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from numpy.typing import NDArray


@contextmanager
def open_slide(path: Path, name: str) -> Iterator[OpenSlide]:
    """Open an input slide; an unreadable file is the caller's error, not a retry.

    Args:
        path: Slide file.
        name: Input name used in the error message.

    Yields:
        The open slide, closed on exit.

    Raises:
        InvalidInvocation: OpenSlide cannot read the file.
    """
    try:
        slide = OpenSlide(str(path))
    except OpenSlideError as error:
        raise InvalidInvocation(f"input {name!r} is not a readable slide") from error
    with slide:
        yield slide


@contextmanager
def open_scan(path: Path, name: str) -> Iterator[OpenSlide]:
    """Open the run's slide, which must state a finite positive resolution.

    Every level choice divides by it; a mask file needs none.

    Args:
        path: Slide file.
        name: Input name used in the error message.

    Yields:
        The open slide, closed on exit.

    Raises:
        InvalidInvocation: OpenSlide cannot read the file, or its mpp-x or
            mpp-y is missing, not positive or not finite.
    """
    with open_slide(path, name) as slide:
        for key in (PROPERTY_NAME_MPP_X, PROPERTY_NAME_MPP_Y):
            value = slide.properties.get(key)
            try:
                usable = math.isfinite(float(value)) and float(value) > 0
            except (TypeError, ValueError):
                usable = False
            if not usable:
                problem = "missing" if value is None else f"{value!r}"
                raise InvalidInvocation(
                    f"input {name!r} ({path.name}) has no usable resolution: "
                    f"{key} is {problem}"
                )
        yield slide


# The most a level may be off the resolution asked for: what a pyramid that
# halves each level gives at worst. A pyramid that steps by 4 may have no
# level in range.
MAX_LEVEL_MISMATCH = 1.5
# A level read whole is held in memory; a slide without a coarse level would not fit.
MAX_PIXELS = 64_000_000


def read_whole_level(slide: OpenSlide, level: int) -> np.ndarray:
    """Read a whole level, transparent regions composited onto white.

    Args:
        slide: Open slide.
        level: The level to read.

    Returns:
        The level's RGB pixels, `(height, width, 3)`.

    Raises:
        InvalidInvocation: The level exceeds `MAX_PIXELS`.
    """
    width, height = slide.level_dimensions[level]
    if width * height > MAX_PIXELS:
        raise InvalidInvocation(
            f"level {level} of the slide is {width}x{height} px, more than can "
            "be read whole; ask for a coarser level"
        )
    return slide.read_tile(0, 0, width, height, level)


def level_for_mpp(slide: OpenSlide, mpp: float) -> int:
    """Pick the slide level closest to `mpp`, refusing one that is not close.

    A level is never resized, so a slide without a level near the resolution
    asked for would be read at a resolution the model was not made for.

    Args:
        slide: Open slide with an mpp.
        mpp: The microns per pixel asked for.

    Returns:
        The level.

    Raises:
        InvalidInvocation: The level's resolution differs from `mpp` by more
            than a factor of `MAX_LEVEL_MISMATCH`.
    """
    level = slide.closest_level(mpp)
    actual = slide.slide_resolution(level)[0]
    if max(actual / mpp, mpp / actual) > MAX_LEVEL_MISMATCH:
        raise InvalidInvocation(
            f"the slide's level nearest to {mpp:g} µm/px is {actual:g} µm/px, "
            f"more than {MAX_LEVEL_MISMATCH:g}x away; the slide needs a level "
            "closer to the resolution asked for"
        )
    return level


class TileReader:
    """Reads model-sized tiles from one slide level."""

    def __init__(self, slide: OpenSlide, mpp: float) -> None:
        """Pick the slide level for the model.

        Args:
            slide: Open slide to read tiles from.
            mpp: Model resolution; the closest slide level is read.

        Raises:
            InvalidInvocation: No slide level is near `mpp`.
        """
        self.slide = slide
        self.level = level_for_mpp(slide, mpp)

    def read(self, x: int, y: int, tile_size: int) -> NDArray[np.uint8]:
        """Read one tile.

        Args:
            x: Tile origin x at the selected level.
            y: Tile origin y at the selected level.
            tile_size: Tile width and height in pixels.

        Returns:
            A CHW uint8 tile.
        """
        tile = self.slide.read_tile(
            x=x, y=y, extent_x=tile_size, extent_y=tile_size, level=self.level
        )
        # Contiguous here, in the read thread, so Ray need not copy it on the event loop.
        return np.ascontiguousarray(tile.transpose(2, 0, 1))
