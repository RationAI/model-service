"""Run a split on one item, the way the pipeline runner would."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from components import Items, Others
from components.transforms.tissue_otsu import TissueOtsu
from components.value_types import regions
from components.value_types import slide as slide_type


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from components import Grid, Key, Split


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


def tissue_mask(slide: Path) -> Items:
    """Run `tissue_otsu` on a slide file.

    Args:
        slide: The slide file.

    Returns:
        The item holding the mask.
    """
    with slide_type.as_input(slide, "slide") as item:
        return TissueOtsu.from_options({}).transform(item, Others())


def run_split(
    split: Split,
    inputs: Mapping[str, Path],
    item: Items | None = None,
    masks: Sequence[Items] = (),
) -> SplitRun:
    """Cut an item and load every position.

    Args:
        split: The split.
        inputs: The run's inputs by name; `slide` is required and
            `region_of_interest` is bound to the split's `regions`.
        item: The item to cut; by default the run's slide.
        masks: Masks for the split to read, e.g. `tissue_mask(slide)`.

    Returns:
        The grid, the keys and the items loaded.
    """
    with ExitStack() as stack:
        slide = stack.enter_context(slide_type.as_input(inputs["slide"], "slide"))
        drawn_file = inputs.get("region_of_interest")
        drawn = (
            None
            if drawn_file is None
            else stack.enter_context(regions.as_input(drawn_file, "region_of_interest"))
        )
        with split.cut(
            slide if item is None else item,
            Others({"regions": drawn}, {"masks": tuple(masks)}),
        ) as cut:
            keys = list(cut.keys)
            loaded = [cut.load(key) for key in keys]
            items = Items(
                tuple(k for one in loaded for k in one.keys),
                np.concatenate([one.values for one in loaded]),
                tuple(p for one in loaded for p in one.placements),
            )
            return SplitRun(cut.grid, keys, items)
