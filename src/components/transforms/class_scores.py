"""The `class_scores` transform: a classifier's scores as a score map of one cell."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from components import Transform, Value


class ClassScores(Transform):
    """Gives a classifier's per-tile scores the axes of a score map.

    `post: [{use: class_scores}]` turns `(classes,)` per item into `(classes,
    1, 1)`: one cell per tile, as `stitch` places it.
    """

    name = "class_scores"
    takes: ClassVar[Value] = Value(type=None, dtype="float32", shape=("c",))
    gives: ClassVar[Value] = Value(type="scores", dtype="float32", shape=("c", 1, 1))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Add the height and width axes to each item's scores.

        Args:
            values: Scores, `(items, classes)`.

        Returns:
            The scores, `(items, classes, 1, 1)`.
        """
        return values[:, :, np.newaxis, np.newaxis]
