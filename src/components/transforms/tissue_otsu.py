"""The `tissue_otsu` item transform: a mask of the tissue multi-Otsu finds."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from components import MASK, Items, ItemTransform, PictureMask, Placement, Value


if TYPE_CHECKING:
    from components import Others


class TissueOtsu(ItemTransform):
    """Finds tissue on the slide's coarse level and makes a mask of it.

    Put it before `tiles` to leave empty glass out: a `{step: tissue_otsu, from: {slide: slide},
    keep_as: tissue}` step whose name `tiles` lists under `masks`. Detection is ratiopath's `tissue_mask` (grayscale,
    multi-Otsu, closing and opening) on the level closest to 8 µm/px, with
    transparent regions counted as white. Multi-Otsu treats only the
    brightest class as glass, so on a slide with little tissue and a large
    white fill real glass can come out as tissue: filtering then skips less,
    it never drops tissue. A slide with no level coarse enough, or too
    uniform to threshold, is refused; use a pipeline without this transform.
    The mask is a picture of the whole level, so it can be published.
    """

    name = "tissue_otsu"
    main: ClassVar[str] = "slide"
    takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    gives: ClassVar[Value] = MASK

    def transform(self, items: Items, others: Others) -> Items:
        """Give the tissue as a picture over the level it was found on.

        Args:
            items: The one item whose data is the open slide.
            others: Unused.

        Returns:
            One item with the slide's key and placement, holding the mask.

        Raises:
            InvalidInvocation: The slide has no level coarse enough for
                tissue detection or is too uniform for it.
        """
        from components.slides.tissue import find_tissue

        (slide,), (placement,) = items.values, items.placements
        tissue = find_tissue(slide)
        mask = PictureMask(tissue.pixels, Placement.of_level(slide, tissue.level))
        return Items.one(mask, placement, items.keys[0])
