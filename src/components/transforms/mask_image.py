"""The `mask_image` item transform: a mask of an image the run was given."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from components import (
    MASK,
    Argument,
    Items,
    ItemTransform,
    PictureMask,
    Placement,
    Value,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Others


class MaskImage(ItemTransform):
    """Makes a mask of an image the run was given.

    Tiles the slide only where a mask made elsewhere (by QC, by an earlier
    job, by hand) says yes. The `image` argument is a pyramidal image over
    the whole slide, and any non-zero pixel means yes. The level read is the
    one closest in size to the slide's coarse tissue level, the level
    `tissue_otsu` works on, so a mask of any resolution can be used.
    """

    name = "mask_image"
    main: ClassVar[str] = "slide"
    others: ClassVar[Mapping[str, Argument]] = {
        "image": Argument(
            Value(type="image", dtype="uint8", shape=(3, None, None), count="one")
        )
    }
    takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    gives: ClassVar[Value] = MASK

    def transform(self, items: Items, others: Others) -> Items:
        """Give the image as a picture over the whole slide.

        Args:
            items: The one item whose data is the open slide.
            others: `image`, the item holding the file's path.

        Returns:
            One item with the slide's key and placement, holding the mask.

        Raises:
            InvalidInvocation: The input is not a readable image, or has no
                level small enough to read whole.
        """
        from components.slides.mask_file import read_mask

        (slide,), (placement,) = items.values, items.placements
        level, pixels = read_mask(others["image"].values[0], "image", slide)
        mask = PictureMask(pixels, Placement.of_level(slide, level))
        return Items.one(mask, placement, items.keys[0])
