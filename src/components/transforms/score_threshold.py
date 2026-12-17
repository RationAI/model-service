"""The `score_threshold` item transform: narrows the slide's band to where a stitched score map is high."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, ClassVar

import numpy as np
from pydantic import Field

from components import Items, ItemTransform, Options, Value


if TYPE_CHECKING:
    from components import RunContext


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
    """Turns a stitched score map into a limit on where the steps after it work.

    `steps: [tissue_otsu, tiles, <segmenter>, stitch, score_threshold, tiles,
    <grader>]` cuts the slide again only where the first model found
    something. It gives back the run's slide; its band is the map's own
    band, which holds every earlier narrowing, with a layer added that is
    valid where the map reaches the threshold and some tile scored it. A map
    with no such cell leaves nothing valid, so the `tiles` after it cut
    nothing.
    """

    name = "score_threshold"
    Options = ScoreThresholdOptions
    takes: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=(1, None, None), count="one"
    )
    gives: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    options: ScoreThresholdOptions

    def transform(self, items: Items, run: RunContext) -> Items:
        """Give the slide, limited to the cells of the map at the threshold.

        Args:
            items: The one map, NaN where no tile scored it, with its
                placement and band.
            run: The run's artifacts, for the slide.

        Returns:
            The run's slide, under the map's key, whose band is the map's with
            the new layer added.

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
        band = items.validity.narrow_raster(positive, stitched.over(*positive.shape))
        return replace(run.slide_item(), keys=items.keys, validity=band)
