"""The `score_pyramid` item transform: a stitched score map to be written as a pyramidal TIFF."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from components import Items, ItemTransform, Value


if TYPE_CHECKING:
    from components import RunContext


class ScorePyramid(ItemTransform):
    """Has a pipeline write its stitched score map as a pyramidal 8-bit TIFF.

    A `score_pyramid` step after a loop that ends in `stitch` writes the map in
    the `score_pyramid` format, an image of the slide level that viewers open
    lazily, instead of a `score_grid`. The map must have one channel. The
    data is not touched: the map's value type changes, and the file is made
    from the map when the pipeline's output is written.
    """

    name = "score_pyramid"
    main: ClassVar[str] = "scores"
    takes: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=(1, None, None), count="one"
    )
    gives: ClassVar[Value] = Value(
        type="score_pyramid", dtype="float32", shape=None, count="one"
    )

    def transform(self, items: Items, run: RunContext) -> Items:
        """Give the map as it came.

        Args:
            items: The one stitched map, with its placement and band.
            run: Unused.

        Returns:
            The same items.
        """
        return items
