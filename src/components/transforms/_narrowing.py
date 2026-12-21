"""The base of the item transforms that take the slide and give it back with a narrower band."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar

from components import MASK, ItemTransform, Value


if TYPE_CHECKING:
    from components import Items, RunContext, Validity


class SlideNarrowing(ItemTransform):
    """An item transform from the slide to a mask whose only work is to narrow the band.

    A subclass says where the value stays valid by implementing `narrowed`.
    Until masks are values of their own, the mask it gives is the slide's band
    itself: the item flows on as the slide, narrowed.
    """

    main: ClassVar[str] = "slide"
    takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    gives: ClassVar[Value] = MASK

    @abstractmethod
    def narrowed(self, band: Validity, run: RunContext) -> Validity:
        """The band after this transform.

        Args:
            band: Where the slide is valid so far.
            run: The run's artifacts.

        Returns:
            `band` narrowed; never wider.
        """

    def transform(self, items: Items, run: RunContext) -> Items:
        """Give the slide with the band narrowed.

        Args:
            items: The one item whose data is the open slide.
            run: The run's artifacts.

        Returns:
            The item with its band narrowed.
        """
        return items.with_validity(self.narrowed(items.validity, run))
