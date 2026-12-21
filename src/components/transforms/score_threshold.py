"""The `score_threshold` item transform: a mask of where a stitched score map is high."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, ClassVar

import numpy as np
from pydantic import Field

from components import MASK, Items, ItemTransform, Options, Validity, Value


if TYPE_CHECKING:
    from components import Others


# Rows of the map compared with the threshold at once, so a map the size of a
# slide level is never held as floats beside its boolean result.
ROWS_AT_ONCE = 1024


class ScoreThresholdOptions(Options):
    """Options of `score_threshold`.

    Attributes:
        threshold: The score at or above which a cell is valid.
    """

    threshold: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            allow_inf_nan=False,
            description=(
                "The score at or above which a cell stays valid, from 0 to 1. "
                "Cells no tile scored are never valid."
            ),
        ),
    ] = 0.5


class ScoreThreshold(ItemTransform):
    """Turns a stitched score map into a mask of where the steps after it work.

    Placed right after a `stitch`, its mask, listed under a later `tiles`,
    has it cut the slide again only where the first model found something.
    The mask is valid where the map reaches the threshold and some tile scored
    it. A map with no such cell leaves nothing valid, so that `tiles` cuts
    nothing.
    """

    name = "score_threshold"
    Options = ScoreThresholdOptions
    main: ClassVar[str] = "scores"
    takes: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=(1, None, None), count="one"
    )
    gives: ClassVar[Value] = MASK
    options: ScoreThresholdOptions

    def transform(self, items: Items, others: Others) -> Items:
        """Give the mask of the cells of the map at the threshold.

        Args:
            items: The one map, NaN where no tile scored it, with its placement.
            others: Unused.

        Returns:
            One item with the map's key and placement, carrying the band.

        Raises:
            ValueError: If there is not exactly one map.
        """
        if len(items) != 1:
            raise ValueError("score_threshold reads one stitched map")
        ((scores,),), (stitched,) = items.values, items.placements
        positive = np.empty(scores.shape, bool)
        for first in range(0, len(scores), ROWS_AT_ONCE):
            rows = slice(first, first + ROWS_AT_ONCE)
            # NaN, a cell no tile scored, is below every threshold.
            positive[rows] = scores[rows] >= self.options.threshold
        band = Validity().narrow_raster(positive, stitched.over(*positive.shape))
        return Items.one(None, stitched, items.keys[0], band)
