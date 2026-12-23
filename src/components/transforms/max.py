"""The `max` item transform: the highest score of a stitched map."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from components import NUMBER, SCORE_MAP, Items, ItemTransform, Value


if TYPE_CHECKING:
    from components import Others


class Max(ItemTransform):
    """Gives the highest score of a stitched map.

    `{step: max, from: {scores: probability}, publish: maximum_prediction}`.
    Cells no tile scored are ignored; a map with none gives 0.0.
    """

    name = "max"
    main: ClassVar[str] = "scores"
    takes: ClassVar[Value] = SCORE_MAP
    gives: ClassVar[Value] = NUMBER

    def transform(self, items: Items, others: Others) -> Items:
        """Give the highest score.

        Args:
            items: The one map, NaN where no tile scored it.
            others: Unused.

        Returns:
            One item holding the number.
        """
        ((scores,),) = items.values
        # fmax skips NaN; -inf is what an empty or unscored map is left with.
        highest = float(np.fmax.reduce(scores, axis=None, initial=-np.inf))
        return Items.one(highest if np.isfinite(highest) else 0.0)
