from typing import ClassVar

import numpy as np

from components import Transform, Value


class Twin(Transform):
    """Test transform whose name a gather also uses."""

    name = "twin"
    takes: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)
    gives: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Pass the values through."""
        return values
