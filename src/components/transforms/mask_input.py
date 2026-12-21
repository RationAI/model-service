"""The `mask_input` item transform: a mask of an image the run was given."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from components import Argument, Placement, Validity, Value
from components.transforms._narrowing import SlideNarrowing


if TYPE_CHECKING:
    from collections.abc import Mapping

    from ratiopath.openslide import OpenSlide

    from components import Others


class MaskInput(SlideNarrowing):
    """Makes a mask of an image the run was given.

    Tiles the slide only where a mask made elsewhere (by QC, by an earlier
    job, by hand) says yes. The `image` argument is a pyramidal image over
    the whole slide, and any non-zero pixel means keep. The level read is the one closest in size to the slide's coarse
    tissue level, the level `tissue_otsu` works on, so a mask of any
    resolution can be used.
    """

    name = "mask_input"

    others: ClassVar[Mapping[str, Argument]] = {
        "image": Argument(
            Value(type="image", dtype="uint8", shape=(3, None, None), count="one")
        )
    }

    def narrowed(self, slide: OpenSlide, others: Others) -> Validity:
        """Give the mask file as a layer over the whole slide.

        Args:
            slide: The open slide.
            others: `image`, the item holding the file's path.

        Returns:
            The band of the file's layer.

        Raises:
            InvalidInvocation: The input is not a readable image, or has no
                level small enough to read whole.
        """
        from components.slides.mask_file import read_mask

        level, pixels = read_mask(others["image"].values[0], "image", slide)
        return Validity().narrow_raster(pixels, Placement.of_level(slide, level))
