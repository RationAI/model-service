"""Read a mask file the caller gave: a pyramidal image where non-zero means keep.

The mask spans the whole slide but is made elsewhere (QC, an earlier job, by
hand), so its levels are matched to the slide by size and not by resolution,
which a mask file may not record.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from components import InvalidInvocation
from components.slides.tile_reader import open_slide
from components.slides.tissue import MAX_PIXELS, TISSUE_MPP


if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray
    from ratiopath.openslide import OpenSlide

MAX_SHAPE_DIFFERENCE = 0.02
"""How far the mask level's width/height ratio may differ from the slide level's."""


def read_mask(path: Path, name: str, slide: OpenSlide) -> tuple[int, NDArray[np.bool_]]:
    """Read the level of a mask file that is closest in size to the slide's tissue level.

    Args:
        path: The mask file.
        name: Input name used in error messages.
        slide: The open slide the mask belongs to.

    Returns:
        The slide level that tissue detection uses, which the mask spans, and
        the mask's pixels, True where non-zero. Transparent pixels are zero.

    Raises:
        InvalidInvocation: The file is not a readable image, the level
            closest to the slide's tissue level has another shape (width over
            height) by more than `MAX_SHAPE_DIFFERENCE`, or has more than
            `MAX_PIXELS`.
    """
    level = slide.closest_level(TISSUE_MPP)
    slide_width, slide_height = slide.level_dimensions[level]
    with open_slide(path, name) as mask:
        widths = [width for width, _ in mask.level_dimensions]
        closest = min(
            range(len(widths)), key=lambda i: abs(math.log(widths[i] / slide_width))
        )
        width, height = mask.level_dimensions[closest]
        if (
            abs((width / height) / (slide_width / slide_height) - 1)
            > MAX_SHAPE_DIFFERENCE
        ):
            raise InvalidInvocation(
                f"input {name!r} has a {width}x{height} px level, a different shape "
                f"from the slide's tissue level ({slide_width}x{slide_height} px); "
                "give a mask of the whole slide"
            )
        if width * height > MAX_PIXELS:
            raise InvalidInvocation(
                f"input {name!r} has no level near the slide's tissue level "
                f"(closest is {width}x{height} px); give a mask with a coarser level"
            )
        rgb = mask.read_tile(0, 0, width, height, closest, background=0)
    return level, rgb.any(axis=-1)
