"""The `mask_scores` item transform: a mask as scores of 0 and 1, to publish."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from components import MASK, SCORE_MAP, InvalidInvocation, Items, ItemTransform, Value


if TYPE_CHECKING:
    from components import Others


class MaskScores(ItemTransform):
    """Gives a mask as a score map: 1 where the mask is in, 0 elsewhere.

    `{step: mask_scores, from: {mask: tissue}, publish: background_mask}`.
    Every cell of the map is scored, so a cell outside the mask is a known
    answer, not one nobody gave. A mask is published through this step, as
    the score map any `stitch` makes would be. The mask's cells must be square.
    """

    name = "mask_scores"
    main: ClassVar[str] = "mask"
    takes: ClassVar[Value] = MASK
    gives: ClassVar[Value] = SCORE_MAP

    def transform(self, items: Items, others: Others) -> Items:
        """Give the scores.

        Args:
            items: The one item holding the mask.
            others: Unused.

        Returns:
            One item with the mask's key and grid, holding the scores
            `(1, rows, columns)`.

        Raises:
            InvalidInvocation: If the mask's cells are not square.
        """
        (mask,) = items.values
        grid = mask.placement
        rows, columns = mask.pixels.shape
        scale = columns / grid.width
        if not math.isclose(scale, rows / grid.height, rel_tol=1e-9):
            raise InvalidInvocation(
                "mask_scores needs a mask of square cells; this one's are "
                f"{grid.width / columns:g} x {grid.height / rows:g} pixels"
            )
        scores = mask.pixels.astype("float32")[None]
        return Items.one(scores, replace(grid, scale=scale), items.keys[0])
