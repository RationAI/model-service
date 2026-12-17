from typing import ClassVar

import numpy as np

from components import Transform, Value


class LooseTransform(Transform):
    """Test transform placed beside the kind folders instead of in `transforms/`."""

    name = "loose_transform"
    takes: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)
    gives: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Pass the values through."""
        return values
