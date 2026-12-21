"""The `mean` item transform: the average score of a stitched map, over chosen cells."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from components import MASK, NUMBER, UNPLACED, Argument, Items, ItemTransform, Value
from components.transforms._rows import row_blocks


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Others


class Mean(ItemTransform):
    """Gives the average score of a stitched map.

    `{step: mean, from: {scores: probability, masks: [positive]}, publish: average_prediction}`.
    With `masks`, only cells every mask holds count; each mask is asked by the
    cells' centres, whatever its own grid. Cells no tile scored are ignored.
    Nothing to average gives 0.0.
    """

    name = "mean"
    main: ClassVar[str] = "scores"
    others: ClassVar[Mapping[str, Argument]] = {
        "masks": Argument(MASK, many=True),
    }
    takes: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=(1, None, None), count="one"
    )
    gives: ClassVar[Value] = NUMBER

    def transform(self, items: Items, others: Others) -> Items:
        """Give the average of the chosen cells.

        Args:
            items: The one map, NaN where no tile scored it.
            others: `masks`, the items holding the masks that choose cells.

        Returns:
            One item holding the number.
        """
        ((scores,),), (placement,) = items.values, items.placements
        rows, columns = scores.shape
        grid = placement.over(rows, columns)
        chosen = np.ones((rows, columns), bool)
        for held in others.many("masks"):
            chosen &= held.values[0].covers(grid, rows, columns)
        total, count = 0.0, 0
        for block in row_blocks(rows):
            cells = chosen[block] & ~np.isnan(scores[block])
            total += float(np.sum(scores[block], where=cells, dtype=np.float64))
            count += int(np.count_nonzero(cells))
        return Items.one(total / count if count else 0.0, UNPLACED, items.keys[0])
