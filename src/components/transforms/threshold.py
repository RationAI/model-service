"""The `threshold` item transform: a mask of where a stitched score map is high."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, ClassVar

import numpy as np
from pydantic import Field

from components import MASK, Items, ItemTransform, Options, PictureMask, Value


if TYPE_CHECKING:
    from components import Others


# Rows of the map compared with the threshold at once, so a map the size of a
# slide level is never held as floats beside its boolean result.
ROWS_AT_ONCE = 1024


class ThresholdOptions(Options):
    """Options of `threshold`.

    Attributes:
        at_least: The score at or above which a cell is in.
    """

    at_least: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            allow_inf_nan=False,
            description=(
                "The score at or above which a cell is in the mask, from 0 to 1. "
                "Cells no tile scored are never in."
            ),
        ),
    ] = 0.5


class Threshold(ItemTransform):
    """Turns a stitched score map into a mask of the cells that score high.

    `{step: threshold, from: {scores: probability}, at_least: 0.5, keep_as: positive}`.
    A later `tiles` lists the mask under `masks` to cut the slide again only
    where the first model found something, or a statistic reads it. The mask
    is a picture on the map's own grid. A map with no such cell holds nothing.
    """

    name = "threshold"
    Options = ThresholdOptions
    main: ClassVar[str] = "scores"
    takes: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=(1, None, None), count="one"
    )
    gives: ClassVar[Value] = MASK
    options: ThresholdOptions

    def transform(self, items: Items, others: Others) -> Items:
        """Give the mask of the cells of the map at the threshold.

        Args:
            items: The one map, NaN where no tile scored it, with its placement.
            others: Unused.

        Returns:
            One item with the map's key and placement, holding the mask.

        Raises:
            ValueError: If there is not exactly one map.
        """
        if len(items) != 1:
            raise ValueError("threshold reads one stitched map")
        ((scores,),), (stitched,) = items.values, items.placements
        positive = np.empty(scores.shape, bool)
        for first in range(0, len(scores), ROWS_AT_ONCE):
            rows = slice(first, first + ROWS_AT_ONCE)
            # NaN, a cell no tile scored, is below every threshold.
            positive[rows] = scores[rows] >= self.options.at_least
        mask = PictureMask(positive, stitched.over(*positive.shape))
        return Items.one(mask, stitched, items.keys[0])
