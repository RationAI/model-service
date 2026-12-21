"""The `divide` item transform: one number over another."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from components import NUMBER, Argument, Items, ItemTransform, Value


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Others


class Divide(ItemTransform):
    """Gives the numerator over the denominator.

    `{step: divide, from: {numerator: positive_share, denominator: tissue_share}}`.
    A zero denominator gives 0.0, as a statistic of nothing does.
    """

    name = "divide"
    main: ClassVar[str] = "numerator"
    others: ClassVar[Mapping[str, Argument]] = {"denominator": Argument(NUMBER)}
    takes: ClassVar[Value] = NUMBER
    gives: ClassVar[Value] = NUMBER

    def transform(self, items: Items, others: Others) -> Items:
        """Give the quotient.

        Args:
            items: The one item holding the numerator.
            others: `denominator`, the item holding the denominator.

        Returns:
            One item holding the number.
        """
        (top,), (placement,) = items.values, items.placements
        (bottom,) = others["denominator"].values
        return Items.one(top / bottom if bottom else 0.0, placement, items.keys[0])
