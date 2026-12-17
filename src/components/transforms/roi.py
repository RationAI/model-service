"""The `roi` item transform: narrows the slide's band to the regions the user drew."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from pydantic import Field

from components import REGION_OF_INTEREST, Options
from components.transforms._narrowing import SlideNarrowing


if TYPE_CHECKING:
    from components import RunContext, Validity


class RoiOptions(Options):
    """Options of `roi`.

    Attributes:
        required: Whether the run must give regions of interest.
    """

    required: Annotated[
        bool,
        Field(
            description=(
                "Whether a run must give regions of interest, as a `regions` "
                "file. Without them, an optional `roi` narrows nothing."
            )
        ),
    ] = False


class Roi(SlideNarrowing):
    """Narrows the band to the regions of interest the run was given.

    `steps: [roi, tiles, <model>]` cuts only tiles that share some area with
    a drawn region. With `required: true` the run must give regions; without
    it a run that gives none is not narrowed. A file of zero regions leaves
    nothing valid.
    """

    name = "roi"
    Options = RoiOptions
    example_options: ClassVar[dict[str, Any]] = {"required": False}
    options: RoiOptions

    def inputs(self) -> dict[str, bool]:
        """The regions of interest, required or not by the option.

        Returns:
            Input name to whether it is required.
        """
        return {REGION_OF_INTEREST: self.options.required}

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
