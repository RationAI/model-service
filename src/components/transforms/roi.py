"""The `roi` item transform: narrows the slide's band to the regions the user drew."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from components import REGION_OF_INTEREST, Argument, Value
from components.transforms._narrowing import SlideNarrowing


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import RunContext, Validity


class Roi(SlideNarrowing):
    """Narrows the band to the regions of interest the run was given.

    Bind the optional input of regions to `regions:`; a tile is cut only if it
    shares some area with a drawn region. A run that gives none is not
    narrowed. A file of zero regions leaves nothing valid.
    """

    name = "roi"
    others: ClassVar[Mapping[str, Argument]] = {
        "regions": Argument(
            Value(type="regions", dtype="object", count="one", optional=True)
        )
    }

    def narrowed(self, band: Validity, run: RunContext) -> Validity:
        """Limit the band to the regions the run gave.

        Args:
            band: Where the slide is valid so far.
            run: The run's artifacts.

        Returns:
            The band limited to the regions, or `band` if the run gave none.

        Raises:
            InvalidInvocation: The regions input is not readable regions.
        """
        from components.slides.tile_reader import read_regions

        path = run.inputs.get(REGION_OF_INTEREST)
        if path is None:
            return band
        return band.narrow_regions(r.geometry for r in read_regions(path))
