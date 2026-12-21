"""Run a split on one item, the way the pipeline runner would."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from components import Items, Others
from components.value_types import image_file, regions
from components.value_types import slide as slide_type


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from components import Grid, ItemTransform, Key, Split


# The input a test names for each type of argument a mask step takes.
READERS = {"image_file": ("tissue_mask", image_file)}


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


def make_mask(
    transform: ItemTransform,
    slide: Items,
    inputs: Mapping[str, Path],
    stack: ExitStack,
) -> Items:
    """Run a step that makes a mask, binding its other arguments from the inputs.

    Args:
        transform: The step, e.g. `tissue_otsu`.
        slide: The open slide item.
        inputs: Input name to path: `tissue_mask` for `image_file`.
        stack: Closes what is opened for the arguments.

    Returns:
        The mask.
    """
    others: dict[str, Items | None] = {}
    for name, argument in transform.arguments(transform.takes).items():
        if name == transform.main:
            continue
        input_name, module = READERS[argument.value.type or ""]
        path = inputs.get(input_name)
        others[name] = (
            None
            if path is None
            else stack.enter_context(module.as_input(path, input_name))
        )
    return transform.transform(slide, Others(others))


def run_split(
    split: Split,
    inputs: Mapping[str, Path],
    item: Items | None = None,
    mask_steps: Sequence[ItemTransform] = (),
    masks: Sequence[Items] = (),
) -> SplitRun:
    """Cut an item and load every position.

    Args:
        split: The split.
        inputs: The run's inputs by name; `slide` is required and
            `region_of_interest` is bound to the split's `regions`.
        item: The item to cut; by default the run's slide.
        mask_steps: Steps that make masks of the slide for the split to read,
            e.g. `tissue_otsu`.
        masks: Masks made already, read by the split too.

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
        made = [make_mask(t, slide, inputs, stack) for t in mask_steps]
        with split.cut(
            slide if item is None else item,
            Others({"regions": drawn}, {"masks": (*made, *masks)}),
        ) as cut:
            keys = list(cut.keys)
            loaded = [cut.load(key) for key in keys]
            items = Items(
                tuple(k for one in loaded for k in one.keys),
                np.concatenate([one.values for one in loaded]),
                tuple(p for one in loaded for p in one.placements),
            )
            return SplitRun(cut.grid, keys, items)
