"""Run a split on one item, the way the pipeline runner would."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from components import Items, RunContext


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from components import Grid, ItemTransform, Key, Split


@dataclass(frozen=True)
class SplitRun:
    """What a split produced.

    Attributes:
        grid: How the item was cut.
        keys: Every position, in run order.
        items: The items loaded for all keys, after any the split dropped.
    """

    grid: Grid
    keys: list[Key]
    items: Items


def run_split(
    split: Split,
    inputs: Mapping[str, Path],
    item: Items | None = None,
    narrowing: Sequence[ItemTransform] = (),
) -> SplitRun:
    """Cut an item and load every position.

    Args:
        split: The split.
        inputs: The run's inputs by name; `slide` is required.
        item: The item to cut; by default the run's slide.
        narrowing: Item transforms to run the item through first, as the pipeline runner
            would, e.g. `tissue_otsu`.

    Returns:
        The grid, the keys and the items loaded.
    """
    with RunContext(inputs) as run:
        cut_item = run.slide_item() if item is None else item
        for transform in narrowing:
            cut_item = transform.transform(cut_item, run)
        with split.cut(cut_item, run) as cut:
            keys = list(cut.keys)
            loaded = [cut.load(key) for key in keys]
            items = Items(
                tuple(k for one in loaded for k in one.keys),
                np.concatenate([one.values for one in loaded]),
                tuple(p for one in loaded for p in one.placements),
                cut_item.validity,
            )
            return SplitRun(cut.grid, keys, items)
