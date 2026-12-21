"""The `saturation_tissue` item transform: a mask of tissue by colour saturation."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pydantic import Field

from components import (
    MASK,
    UNPLACED,
    Items,
    ItemTransform,
    Options,
    PictureMask,
    Placement,
    Value,
)


if TYPE_CHECKING:
    from components import Others


class SaturationTissueOptions(Options):
    """Options of `saturation_tissue`.

    Attributes:
        level: The slide level, by index, to find tissue on.
    """

    level: int = Field(
        6,
        ge=0,
        strict=True,
        description=(
            "The slide level, by index, the tissue is found on; a slide with "
            "fewer levels uses its last."
        ),
    )


class SaturationTissue(ItemTransform):
    """Finds tissue by saturation on one level of the slide and makes a mask of it.

    `{step: saturation_tissue, from: {slide: slide}, keep_as: tissue}`. The
    prostate cancer app's method: the HSV saturation of the level, split in
    two by Otsu's threshold (tissue is above it), then closing and opening
    with a disc of 10 px. The level is read whole, so it must be coarse
    enough to fit in memory. The mask is a picture of that level, so it can
    be published.
    """

    name = "saturation_tissue"
    Options = SaturationTissueOptions
    main: ClassVar[str] = "slide"
    takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    gives: ClassVar[Value] = MASK
    options: SaturationTissueOptions

    def transform(self, items: Items, others: Others) -> Items:
        """Give the tissue as a picture over the level it was found on.

        Args:
            items: The one item whose data is the open slide.
            others: Unused.

        Returns:
            One item with the slide's key, holding the mask.

        Raises:
            InvalidInvocation: The level is too large to read whole.
        """
        from components.slides.tissue import find_saturation_tissue

        (slide,) = items.values
        tissue = find_saturation_tissue(slide, self.options.level)
        mask = PictureMask(tissue.pixels, Placement.of_level(slide, tissue.level))
        return Items.one(mask, UNPLACED, items.keys[0])
