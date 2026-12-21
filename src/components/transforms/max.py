"""The `max` item transform: the highest score of a stitched map."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from components import NUMBER, Items, ItemTransform, Value
from components.transforms._rows import row_blocks


if TYPE_CHECKING:
    from components import Others


class Max(ItemTransform):
    """Gives the highest score of a stitched map.

    `{step: max, from: {scores: probability}, publish: maximum_prediction}`.
    Cells no tile scored are ignored; a map with none gives 0.0.
    """

    name = "max"
    main: ClassVar[str] = "scores"
    takes: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=(1, None, None), count="one"
    )
    gives: ClassVar[Value] = NUMBER

    def transform(self, items: Items, others: Others) -> Items:
        """Give the highest score.

        Args:
            items: The one map, NaN where no tile scored it.
            others: Unused.

        Returns:
            One item holding the number.
        """
        ((scores,),), (placement,) = items.values, items.placements
        # fmax skips NaN; -inf is what an empty or unscored map is left with.
        highest = max(
            float(np.fmax.reduce(scores[rows], axis=None, initial=-np.inf))
            for rows in row_blocks(len(scores))
        )
        return Items.one(
            highest if np.isfinite(highest) else 0.0, placement, items.keys[0]
        )
