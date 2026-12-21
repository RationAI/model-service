"""The `fraction` item transform: how much of its own grid a mask holds."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from components import MASK, NUMBER, Items, ItemTransform, Value


if TYPE_CHECKING:
    from components import Others


class Fraction(ItemTransform):
    """Gives the share of a mask's cells that are in, from 0 to 1.

    `{step: fraction, from: {mask: positive}, keep_as: positive_share}`.
    Every cell of the mask's own grid counts, those no tile scored included, so
    the share of a threshold mask is of the whole map. A mask of regions has
    no cells and is refused; intersect it with a picture first.
    """

    name = "fraction"
    main: ClassVar[str] = "mask"
    takes: ClassVar[Value] = MASK
    gives: ClassVar[Value] = NUMBER

    def transform(self, items: Items, others: Others) -> Items:
        """Give the share.

        Args:
            items: The one item holding the mask.
            others: Unused.

        Returns:
            One item holding the number.
        """
        (mask,), (placement,) = items.values, items.placements
        return Items.one(mask.share(), placement, items.keys[0])
