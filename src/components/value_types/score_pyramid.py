"""`score_pyramid` v1: a one-channel score map as an 8-bit image of its slide level.

Media type `application/vnd.rationai.score-pyramid+tiff; version=1`. A tiled,
pyramidal BigTIFF (`.tif`), DEFLATE-compressed in 512 px tiles, as ratiopath's
`write_big_tiff` saves masks:

- the first page is the whole slide level the scores were computed at, one
  uint8 band: a score of 0..1 times 255, truncated; a cell no tile scored is 0;
- each page after it halves the one before, so a viewer reads only the
  resolution and region it shows;
- the resolution tags hold that level's pixels per millimetre (1000 / mpp).

A map with cells coarser than the level's pixels is scaled up by repeating
each cell, then cut to the level's size. The file opens lazily in any viewer
that reads pyramidal TIFF (QuPath, xOpat, OpenSlide, pyvips). Written when a
pipeline ends in `stitch` and then `score_pyramid`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from components.value_types.declaration import (
    Format,
    UnsupportedFormat,
    ValueType,
)


if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray

    from components import Items


FORMAT = Format(
    name="score_pyramid",
    version=1,
    extension="tif",
    type_name="score-pyramid",
    container="tiff",
)

__all__ = [
    "FORMAT",
    "VALUE_TYPE",
    "ScorePyramid",
    "UnsupportedFormat",
    "read",
]


@dataclass(frozen=True, slots=True)
class ScorePyramid:
    """A score pyramid's full-resolution page, as described in the module docstring.

    Attributes:
        values: uint8 (height, width), the slide level's pixels.
        mpp: Microns per pixel of that level, x and y.
    """

    values: NDArray[np.uint8]
    mpp: tuple[float, float]


def read(path: Path, media_type: str = FORMAT.media_type) -> ScorePyramid:
    """Read a score pyramid's first page whole.

    For a slide-sized file, open it lazily with pyvips or OpenSlide instead.

    Args:
        path: `.tif` file to read.
        media_type: The media type the file was stored with.

    Returns:
        The first page and its resolution.

    Raises:
        UnsupportedFormat: For a media type or version this reader doesn't know.
    """
    import pyvips

    FORMAT.require(media_type)
    image = pyvips.Image.new_from_file(str(path))
    return ScorePyramid(image.numpy(), (1000 / image.xres, 1000 / image.yres))


def write_item(path: Path, item: Items) -> None:
    """Write a one-channel score map as a `score_pyramid` file.

    pyvips streams the map from where it lies, a memory map for a stitched
    one, so no full-size copy is made in memory.

    Args:
        path: The file to write.
        item: One score map `(1, rows, columns)`, NaN where no tile scored,
            placed over a slide level.
    """
    import pyvips
    from ratiopath.masks.write_big_tiff import write_big_tiff

    ((scores,),), (placement,) = item.values, item.placements
    cells = pyvips.Image.new_from_array(scores)
    # NaN, a cell no tile scored, is the one value unequal to itself.
    scored = (cells == cells).ifthenelse(cells, 0)  # noqa: PLR0124
    # Rounded: 1 / (1 / cell) can miss a whole cell size by an ulp.
    cell_size = round(1 / placement.scale, 9)
    width, height = placement.level_size
    level = scored.resize(cell_size, kernel="nearest").crop(0, 0, width, height)
    mpp_x, mpp_y = placement.level_mpp
    write_big_tiff((level * 255).cast("uchar"), path, mpp_x, mpp_y)


VALUE_TYPE = ValueType(
    description=(
        "A one-channel float score map, shaped (1, height, width), written "
        "as a pyramidal 8-bit image of its slide level."
    ),
    format=FORMAT,
    writer=write_item,
)
