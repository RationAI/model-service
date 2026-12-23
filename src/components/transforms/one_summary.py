"""The `one_summary` transform: a model's one vector as its one summary."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from components import Transform, Value


class OneSummary(Transform):
    """Gives a model's vector the summaries axis an embedding has.

    `post: [{use: one_summary}]` turns an encoder's `(dim,)` per item into
    `(1, dim)`, the one summary its `output.summaries` names, e.g.
    Prov-GigaPath's class token.
    """

    name = "one_summary"
    takes: ClassVar[Value] = Value(type=None, dtype="float32", shape=("dim",))
    gives: ClassVar[Value] = Value(type="embedding", dtype="float32", shape=(1, "dim"))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Add the summaries axis to each item's vector.

        Args:
            values: Vectors, `(items, dim)`.

        Returns:
            The vectors, `(items, 1, dim)`.
        """
        return values[:, np.newaxis]
