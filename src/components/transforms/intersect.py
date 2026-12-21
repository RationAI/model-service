"""The `intersect` item transform: the part several masks all hold."""

from __future__ import annotations

from functools import reduce
from typing import TYPE_CHECKING, ClassVar

from components import MASK, Argument, Items, ItemTransform, Value, intersect


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Others


class Intersect(ItemTransform):
    """Makes one mask of what several masks all hold.

    `{step: intersect, from: {mask: tissue, also: [roi]}, keep_as: kept}`.
    Two pictures meet on the finer grid, a picture and regions on the
    picture's, and two sets of regions as regions. Use it to publish or reuse
    one mask; `tiles` takes the list itself. The difference: `tiles` asks each
    mask on its own, so regions never change `min_valid_fraction`, while the
    mask `intersect` gives is a single picture, to which the fraction applies.
    """

    name = "intersect"
    main: ClassVar[str] = "mask"
    others: ClassVar[Mapping[str, Argument]] = {"also": Argument(MASK, many=True)}
    takes: ClassVar[Value] = MASK
    gives: ClassVar[Value] = MASK

    def transform(self, items: Items, others: Others) -> Items:
        """Give the mask both hold.

        Args:
            items: The one item holding the first mask.
            others: `also`, the items holding the other masks.

        Returns:
            One item with the first mask's key and placement, holding the
            intersection.
        """
        (first,), (placement,) = items.values, items.placements
        meet = reduce(intersect, (m.values[0] for m in others["also"]), first)
        return Items.one(meet, placement, items.keys[0])
