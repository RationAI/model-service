"""Conformance of the kinds that sit in a pipeline's chain: split and gather.

A split cuts the run's fake slide (or a fake item of what it takes) and its
pieces must fit what it gives. A gather runs on fake items placed on a 256 x 256
level, with no batch and with some, and its result is one item that fits what
it gives.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from components import (
    Gather,
    Grid,
    Items,
    Mask,
    Others,
    Placement,
    Producer,
    Split,
    Value,
)
from components.value_types.slide import as_input as as_slide
from tests.components.helpers.running import UNKNOWN_SIZE, fake_values
from tests.components.helpers.slides import fake_slide, mask_file


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from components import Chained, Cut


FAKE_LEVEL = Placement(0, 0, 0, 256, 256, 1.0, (256, 256), (0.5, 0.5))
FAKE_GRID = Grid(
    source=FAKE_LEVEL,
    tile_extent=(64, 64),
    stride=(32, 32),
    mpp=0.5,
    covered=(256, 256),
)
FAKE_PRODUCER = Producer("fake", ("global", "local_mean"))


def declared_arguments(component: Chained) -> list[str]:
    """What a component says it reads, checked: the main argument first and as `takes`.

    Args:
        component: A chained component built from its example options.

    Returns:
        What failed.
    """
    arguments = component.arguments(component.takes)
    failures = []
    if next(iter(arguments)) != component.main:
        failures.append(f"the main argument `{component.main}` is not the first")
    if arguments[component.main].value != component.link(component.takes).takes:
        failures.append("the main argument does not take what `takes` declares")
    return failures


@contextmanager
def fake_run(component: Chained, work_dir: Path) -> Iterator[tuple[Items, Others]]:
    """The slide, open, and a value for every argument that is not the main one.

    Args:
        component: A chained component built from its example options.
        work_dir: An empty directory for the files.

    Yields:
        The slide item, and the other arguments: an empty list for a list, None
        for an optional, and an item holding a mask file's path for an `image_file`.
    """
    single: dict[str, Items | None] = {}
    lists: dict[str, tuple[Items, ...]] = {}
    with ExitStack() as stack:
        slide = stack.enter_context(
            as_slide(fake_slide(work_dir / "slide.tiff"), "slide")
        )
        for name, argument in component.arguments(component.takes).items():
            if name == component.main:
                continue
            if argument.many:
                lists[name] = ()
            elif argument.value.optional:
                single[name] = None
            elif argument.value.type == "value":
                single[name] = Items.one(0.5)
            elif argument.value.type == "image_file":
                path = mask_file(work_dir / f"{name}.tiff", np.ones((64, 64), bool))
                single[name] = Items.one(path)
        yield slide, Others(single, lists)


def known(value: Value) -> Value:
    """A resolved value with every unknown size set as `fake_values` does.

    Args:
        value: A resolved declaration.

    Returns:
        The value with a number for every size.
    """
    shape = value.shape if value.shape is not None else (None,)
    return Value(
        type=value.type,
        dtype=value.dtype,
        shape=tuple(d if isinstance(d, int) else UNKNOWN_SIZE for d in shape),
        count=value.count,
        resolution=value.resolution,
    )


def fake_items(value: Value, count: int, first: int = 0) -> Items:
    """Items of a declared value, placed side by side on a fake level.

    Args:
        value: A declaration with every size known.
        count: How many items.
        first: The index of the first item, so later batches follow earlier ones.

    Returns:
        The items, keyed `(0, 8 i)` from `i = first`; a mask is a picture of
        the whole tile.
    """
    indices = range(first, first + count)
    values = fake_values(value, count)
    if value.type == "mask":
        values = np.empty(count, dtype=object)
        for i in range(count):
            values[i] = Mask(np.ones((4, 4), bool), FAKE_LEVEL)
    return Items(
        tuple((0, 8 * i) for i in indices),
        values,
        tuple(replace(FAKE_LEVEL, x=8 * i, width=64, height=64) for i in indices),
    )


def split(component: Split, work_dir: Path) -> list[str]:
    """Check a split cuts an item into pieces that fit what it gives.

    Args:
        component: The split, built from its example options.
        work_dir: An empty directory for the fake slide and regions.

    Returns:
        What failed.
    """
    taken = known(component.takes.resolve(component.options))
    contract = component.link(taken)
    if not contract.takes.fits(taken):
        return [f"link({taken}) takes {contract.takes}, which does not fit it"]
    with fake_run(component, work_dir) as (slide, others):
        item = (
            slide
            if taken.type == "slide"
            else Items.one(fake_values(taken, 1)[0], FAKE_LEVEL)
        )
        with component.cut(item, others) as cut:
            return _cut(cut, contract.gives)


def _cut(cut: Cut, gives: Value) -> list[str]:
    """Check an open cut: its grid, keys and loaded items.

    Args:
        cut: The open cut.
        gives: What the split gives, with the sizes the link knows.

    Returns:
        What failed.
    """
    failures = []
    if not isinstance(cut.grid, Grid):
        failures.append(f"cut.grid is a {type(cut.grid).__name__}, not a Grid")
    keys = list(cut.keys)
    if not keys:
        failures.append("cut no positions; a split gives at least one key")
    if any(not isinstance(k, tuple) for k in keys):
        failures.append("every key is a tuple")
    if len(set(keys)) != len(keys):
        failures.append("a key appears twice")
    if keys != sorted(keys):
        failures.append("keys are not in order; a split lists them row by row")
    for key in keys:
        loaded = cut.load(key)
        if not isinstance(loaded, Items):
            return [*failures, f"load returned {type(loaded).__name__}, not Items"]
        if loaded.keys not in ((), (key,)):
            return [*failures, f"load({key}) returned the keys {loaded.keys}"]
        if failure := _fits(gives, loaded.values, "gives"):
            return failures + failure
    return failures


def _fits(declared: Value, values: np.ndarray, what: str) -> list[str]:
    """Check items' data fits a declaration.

    Args:
        declared: The declared value.
        values: One item's data per row.
        what: Which declaration, e.g. `gives`.

    Returns:
        What failed.
    """
    have = Value(type=None, dtype=str(values.dtype), shape=tuple(values.shape[1:]))
    loose = Value(
        type=declared.type, dtype=declared.dtype, shape=declared.shape, count="many"
    )
    if not loose.fits(have):
        return [f"{what} is declared as {loose}, but the values are {have}"]
    return []


def gather(component: Gather, work_dir: Path) -> list[str]:
    """Check a gather collects items into one that fits what it gives.

    Args:
        component: The gather, built from its example options.
        work_dir: An empty directory.

    Returns:
        What failed.
    """
    taken = known(component.takes.resolve(component.options))
    contract = component.link(taken)
    failures = []
    if not contract.takes.fits(taken):
        failures.append(f"link({taken}) takes {contract.takes}, which does not fit it")
    if failures:
        return failures
    gives = contract.gives.given(contract.takes, taken)
    for label, batches in (("no batch", 0), ("two batches", 2)):
        component.open(FAKE_GRID, taken, FAKE_PRODUCER)
        for batch in range(batches):
            component.add(fake_items(taken, 2, 2 * batch))
        result = component.close()
        try:
            failures += [f"{label}: {f}" for f in _result(result, gives)]
        finally:
            component.release()
    component.open(FAKE_GRID, taken, FAKE_PRODUCER)
    component.add(fake_items(taken, 2))
    component.release()
    return failures


def _result(result: Items, gives: Value) -> list[str]:
    """Check a gather's result is one item that fits what it gives.

    The data's dtype and shape are compared with the declaration, so a
    gather whose data is an object, such as a table's file, declares one; an
    empty array has no sizes to compare.

    Args:
        result: What `close` returned.
        gives: What the gather gives, with the sizes the link knows.

    Returns:
        What failed.
    """
    if not isinstance(result, Items):
        return [f"close returned {type(result).__name__}, not Items"]
    if len(result) != 1:
        return [f"close returned {len(result)} items; a gather gives one"]
    failures = []
    if result.keys[0] != ():
        failures.append(f"the result's key is {result.keys[0]}, not ()")
    declared = gives if result.values.size else replace(gives, shape=None)
    failures += _fits(declared, result.values, "gives")
    return failures
