"""The `roi` item transform: narrows the slide's band to the regions the user drew."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from components import Argument, Validity, Value
from components.transforms._narrowing import SlideNarrowing


if TYPE_CHECKING:
    from collections.abc import Mapping

    from ratiopath.openslide import OpenSlide

    from components import Others


class Roi(SlideNarrowing):
    """Makes a mask of the regions of interest the run was given.

    Bind the optional input of regions to `regions:`; a tile is cut only if it
    shares some area with a drawn region. A run that gives none is valid
    everywhere. A file of zero regions leaves nothing valid.
    """

    name = "roi"
    others: ClassVar[Mapping[str, Argument]] = {
        "regions": Argument(
            Value(type="regions", dtype="object", count="one", optional=True)
        )
    }

    def narrowed(self, slide: OpenSlide, others: Others) -> Validity:
        """Limit the band to the regions the run gave.

        Args:
            slide: Unused.
            others: `regions`, the item holding the regions or None.

        Returns:
            The band limited to the regions, or valid everywhere if none.
        """
        band = Validity()
        regions = others["regions"]
        if regions is None:
            return band
        return band.narrow_regions(r.geometry for r in regions.values[0])
