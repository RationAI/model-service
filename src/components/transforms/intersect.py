"""The `intersect` item transform: the part several masks all hold."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from components import MASK, UNPLACED, Argument, Items, ItemTransform, Value


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Others


class Intersect(ItemTransform):
    """Makes one mask of what the main mask holds and every other mask holds too.

    `{step: intersect, from: {mask: positive, within: [tissue]}, keep_as: kept}`.
    The result is on the main mask's grid; each mask in `within` is asked by
    the cells' centres, whatever its own grid. Use it to publish or reuse one
    mask; `tiles` takes the list itself. The difference: `tiles` asks each mask
    on its own, so `min_valid_fraction` applies to each, while the mask
    `intersect` gives is a single picture, to which the fraction applies.
    """

    name = "intersect"
    main: ClassVar[str] = "mask"
    others: ClassVar[Mapping[str, Argument]] = {"within": Argument(MASK, many=True)}
    takes: ClassVar[Value] = MASK
    gives: ClassVar[Value] = MASK

    def transform(self, items: Items, others: Others) -> Items:
        """Give the mask all hold.

        Args:
            items: The one item holding the main mask.
            others: `within`, the items holding the other masks.

        Returns:
            One item with the main mask's key, holding the intersection.
        """
        (mask,) = items.values
        for held in others.many("within"):
            mask = mask.within(held.values[0])
        return Items.one(mask, UNPLACED, items.keys[0])
