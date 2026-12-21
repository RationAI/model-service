"""The `mask_input` item transform: narrows the slide's band to a mask the run was given."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from components import TISSUE_MASK, Argument, Value
from components.transforms._narrowing import SlideNarrowing


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import RunContext, Validity


class MaskInput(SlideNarrowing):
    """Narrows the band to a mask given as the run input `tissue_mask`.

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

    def narrowed(self, band: Validity, run: RunContext) -> Validity:
        """Add the mask file as a layer over the whole slide.

        Args:
            band: Where the slide is valid so far.
            run: The run's artifacts.

        Returns:
            The band with the mask's layer added.

        Raises:
            InvalidInvocation: The input is not a readable image, or has no
                level small enough to read whole.
        """
        from components.slides.mask_file import read_mask

        level, pixels = read_mask(run.inputs[TISSUE_MASK], TISSUE_MASK, run.slide())
        return band.narrow_raster(pixels, run.level_placement(level))
