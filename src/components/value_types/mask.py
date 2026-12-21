"""`mask_grid` v1: yes/no, one per cell of a grid laid over a slide level.

Media type `application/vnd.rationai.mask-grid+npz; version=1`. A NumPy
`.npz` archive holding a picture mask at the resolution it was made:

- `values`: bool, shaped (rows, columns), True where the cell is in;
- `level`: int64, the slide level the grid is laid over;
- `level_size`: int64 (2,), that level's width and height in pixels;
- `cell_size`: float64 (2,), pixels of that level one cell covers along x and
  y; a mask file a caller gave can be slightly off square against the level;
- `mpp`: float64 (2,), microns per pixel of that level, x and y.

Cell (r, c) covers the level's pixels from (c * cell_size x, r * cell_size y).
The `tissue_otsu` mask is the whole coarse level with a cell of 1. Reading it
needs only NumPy (`numpy.load`). Only a picture mask has a grid; a mask of
regions is not written.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from components.value_types.declaration import (
    Format,
    UnsupportedFormat,
    ValueType,
)


if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from components import Items


FORMAT = Format(
    name="mask_grid",
    version=1,
    extension="npz",
    type_name="mask-grid",
    container="npz",
)

__all__ = [
    "FORMAT",
    "VALUE_TYPE",
    "MaskGrid",
    "UnsupportedFormat",
    "read",
    "write",
]


@dataclass(frozen=True, slots=True)
class MaskGrid:
    """A mask grid, as described in the module docstring.

    Attributes:
        values: Bool (rows, columns), True where the cell is in.
        level: The slide level the grid is laid over.
        level_size: That level's width and height in pixels.
        cell_size: Pixels of that level one cell covers, `(x, y)`.
        mpp: Microns per pixel of that level, x and y.
    """

    values: NDArray[np.bool_]
    level: int
    level_size: tuple[int, int]
    cell_size: tuple[float, float]
    mpp: tuple[float, float]


def write(path: Path, grid: MaskGrid) -> None:
    """Write a mask grid as a compressed `.npz` archive.

    Args:
        path: File to write; NumPy keeps the name as given.
        grid: The mask and its placement on the slide level.
    """
    # A file object, so NumPy keeps the name as given.
    with path.open("wb") as file:
        np.savez_compressed(
            file,
            values=grid.values,
            level=np.int64(grid.level),
            level_size=np.asarray(grid.level_size, dtype=np.int64),
            cell_size=np.asarray(grid.cell_size, dtype=np.float64),
            mpp=np.asarray(grid.mpp, dtype=np.float64),
        )


def read(path: Path, media_type: str = FORMAT.media_type) -> MaskGrid:
    """Read a mask grid.

    Args:
        path: `.npz` file to read; pickled arrays are refused.
        media_type: The media type the file was stored with.

    Returns:
        The mask grid.

    Raises:
        UnsupportedFormat: For a media type or version this reader doesn't know.
    """
    FORMAT.require(media_type)
    with np.load(path, allow_pickle=False) as stored:
        width, height = (int(value) for value in stored["level_size"])
        cell_x, cell_y = (float(value) for value in stored["cell_size"])
        mpp_x, mpp_y = (float(value) for value in stored["mpp"])
        return MaskGrid(
            values=stored["values"],
            level=int(stored["level"]),
            level_size=(width, height),
            cell_size=(cell_x, cell_y),
            mpp=(mpp_x, mpp_y),
        )


def write_item(path: Path, item: Items) -> None:
    """Write a mask as a `mask_grid` file.

    The grid's geometry comes from the picture's placement: the level, its
    size and resolution, and the cell as the span over the cells.

    Args:
        path: The file to write.
        item: One item holding a mask.

    Raises:
        InvalidInvocation: If the mask is of regions, which have no grid.
    """
    picture = item.values[0].as_picture()
    placement = picture.placement
    rows, columns = picture.pixels.shape
    write(
        path,
        MaskGrid(
            values=picture.pixels,
            level=placement.level,
            level_size=placement.level_size,
            # Rounded: a span over its cells can miss a whole size by an ulp.
            cell_size=(
                round(placement.width / columns, 9),
                round(placement.height / rows, 9),
            ),
            mpp=placement.level_mpp,
        ),
    )


VALUE_TYPE = ValueType(
    description="Where on a slide something holds: a picture or regions.",
    format=FORMAT,
    writer=write_item,
)
