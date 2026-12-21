"""The base of the item transforms that take the slide and give a mask."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar

from components import MASK, Items, ItemTransform, Value


if TYPE_CHECKING:
    from ratiopath.openslide import OpenSlide

    from components import Others, Validity


class SlideNarrowing(ItemTransform):
    """An item transform from the slide to a mask.

    A subclass says where the slide stays valid by implementing `narrowed`.
    Until masks are values of their own, the mask it gives is that band: an
    item that holds no data, with the slide's placement.
    """

    main: ClassVar[str] = "slide"
    takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    gives: ClassVar[Value] = MASK

    @abstractmethod
    def narrowed(self, slide: OpenSlide, others: Others) -> Validity:
        """Where the slide is valid.

        Args:
            slide: The open slide.
            others: What the step bound to the other arguments, by name.

        Returns:
            The band.
        """

    def transform(self, items: Items, others: Others) -> Items:
        """Give the mask of the slide.

        Args:
            items: The one item whose data is the open slide.
            others: What the step bound to the other arguments, by name.

        Returns:
            One item with the slide's key and placement, carrying the band.
        """
        (slide,), (placement,) = items.values, items.placements
        return Items.one(None, placement, items.keys[0], self.narrowed(slide, others))
