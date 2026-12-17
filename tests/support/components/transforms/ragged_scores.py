from __future__ import annotations

from typing import ClassVar

import numpy as np

from components import Transform, Value


class RaggedScores(Transform):
    """Test transform: score maps whose size the catalog cannot know."""

    name = "ragged_scores"
    takes: ClassVar[Value] = Value(type="image", dtype="uint8", shape=(3, None, None))
    gives: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=(1, None, None)
    )

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """The first channel as the score."""
        return values[:, :1].astype(np.float32)
