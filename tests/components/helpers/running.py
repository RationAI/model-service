"""Run one component in isolation, the way the runner would call it."""

from __future__ import annotations

from typing import Any

import numpy as np

from components import Transform, Value


# The size a fake value has where its declaration leaves one open. Not 1, so
# a component that keeps a size it declares reduced is told from one that
# reduces it.
UNKNOWN_SIZE = 2


def fake_values(value: Value, items: int) -> np.ndarray:
    """Random values as declared; unknown sizes become `UNKNOWN_SIZE`.

    A value of any rank (`Value(None, dtype, None)`) gets one dimension.

    Args:
        value: A resolved declaration.
        items: Items to make.

    Returns:
        `(items, *shape)`: uint8 and int values take 0..255, floats 0..1.
    """
    rng = np.random.default_rng(0)
    declared = (None,) if value.shape is None else value.shape
    dims = tuple(d if isinstance(d, int) else UNKNOWN_SIZE for d in declared)
    dtype = np.dtype(value.dtype)
    shape = (items, *dims)
    if np.issubdtype(dtype, np.integer):
        return rng.integers(0, 256, shape).astype(dtype)
    return rng.random(shape).astype(dtype)


def run_component(
    component: type[Transform] | Transform,
    data: Any = None,
    *,
    options: dict[str, Any] | None = None,
) -> Any:
    """Run a transform once on arrays, as the pipeline runner would.

    Args:
        component: A transform class (built from `options` or its example
            options) or instance.
        data: The transform's values; random values as it takes them by default.
        options: Options when `component` is a class.

    Returns:
        The transform's output values.
    """
    built = (
        component.from_options(
            component.example_options if options is None else options
        )
        if isinstance(component, type)
        else component
    )
    if data is None:
        data = fake_values(built.takes.resolve(built.options), 2)
    return built(data)
