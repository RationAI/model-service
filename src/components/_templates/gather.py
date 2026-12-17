"""The `my_component` gather: <what one item it collects many into>.

Copy to `src/components/gathers/<name>.py` and replace
`my_component`, `MyComponent` and the placeholders in <angle brackets>.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from components import Gather, Items, Value


if TYPE_CHECKING:
    from components import Grid, Producer


class MyComponent(Gather):
    """<One sentence: what the tiles are collected into>.

    `steps: [{use: my_component}, …]`, after a split. Its result is one item
    backed by a temporary file, which the runner releases once the step after
    it has read it.
    """

    name = "my_component"
    # A name such as "c" in both keeps that size: one map as big as one tile's.
    takes: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=("c", "h", "w")
    )
    gives: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=("c", "h", "w"), count="one"
    )

    def open(self, grid: Grid, value: Value, producer: Producer | None) -> None:
        """Start collecting; called once, before any batch.

        Args:
            grid: How the split before cut the item.
            value: The value taken, with every size known.
            producer: The model that makes the items; unused.
        """
        shape = tuple(d for d in value.shape or () if isinstance(d, int))
        self._grid = grid
        self._total = np.zeros(shape, np.float64)
        self._count = 0
        self._path: Path | None = None

    def add(self, items: Items) -> None:
        """Collect one batch.

        Args:
            items: The tiles' scores, with their placements.
        """
        self._total += items.values.sum(axis=0)
        self._count += len(items)

    def close(self) -> Items:
        """Average the tiles into one map held in a temporary file.

        Returns:
            One item, keyed `()` and placed over the level that was cut.
        """
        handle, name = tempfile.mkstemp(suffix=".npy")
        os.close(handle)
        self._path = Path(name)
        mean = np.lib.format.open_memmap(
            self._path, mode="w+", dtype=np.float32, shape=self._total.shape
        )
        mean[:] = self._total / max(self._count, 1)
        grid = self._grid
        # The mean map spans the whole cut item, so its scale is its width
        # over the item's width in level pixels.
        scale = self._total.shape[-1] / grid.source.width
        return Items.one(mean, replace(grid.source, scale=scale))

    def release(self) -> None:
        """Delete the temporary file."""
        if self._path is not None:
            self._path.unlink(missing_ok=True)
