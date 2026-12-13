"""Checks on what goes into and comes out of a model, on every request.

A model returning logits instead of probabilities, the wrong shape or NaNs
fails loudly on its first batch instead of drawing a plausible heatmap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from components import Value
from model_service.catalog.models.outputs import OutputMismatch


if TYPE_CHECKING:
    from model_service.catalog.models import Model


class ModelInputError(ValueError):
    """A value the model does not take."""


class ModelOutputError(ValueError):
    """An output that breaks the model's `output:` declaration."""


class ModelVersionError(RuntimeError):
    """A call that expects another declaration than the replica runs.

    Ray reconfigures a live replica in place when its `user_config` changes,
    so a run's later tiles could reach the new model.
    """


def check_input(model: Model, value: object) -> None:
    """Refuse a value that is not what the model takes.

    Args:
        model: The model.
        value: One item's value, e.g. uint8 `(3, 512, 512)`.

    Raises:
        ModelInputError: For another type, dtype or shape.
    """
    if isinstance(value, np.ndarray):
        given = Value(type=None, dtype=str(value.dtype), shape=tuple(value.shape))
        if model.takes.fits(given):
            return
        got = str(given)
    else:
        got = type(value).__name__
    raise ModelInputError(f"{model.id} takes {model.takes} per tile, got {got}")


def check_rows(model: Model, output: np.ndarray, rows: int) -> None:
    """Refuse a runtime output without one row per tile.

    Args:
        model: The model.
        output: The runtime's output for a batch.
        rows: Tiles in the batch.

    Raises:
        ModelOutputError: If the first axis is not the batch.
    """
    if output.ndim == 0 or len(output) != rows:
        raise ModelOutputError(
            f"{model.id} returned {output.shape} for a batch of {rows} tiles; "
            "the first axis must be the batch"
        )


def check_weights_output(model: Model, output: np.ndarray) -> None:
    """Refuse a tile's output from the weights that the first `post:` transform does not take.

    The weights' output is not declared, so loading takes the first `post:`
    transform to get what it takes; this holds it to that.

    Args:
        model: The model.
        output: One tile's output from the runtime.

    Raises:
        ModelOutputError: For another dtype or shape than the transform takes.
    """
    if not model.post:
        return
    first = model.post[0]
    takes = first.takes.resolve(first.options)
    given = Value(type=None, dtype=str(output.dtype), shape=tuple(output.shape))
    if not takes.fits(given):
        raise _error(
            model,
            f"{given} per tile from the weights, but `{first.name}` at post[0] "
            f"takes {takes}",
            "fix the `post:` transforms",
        )


def check_output(model: Model, output: np.ndarray) -> None:
    """Check one tile's output against `output:`: its exact shape and float32.

    Args:
        model: The model.
        output: One tile's output after `post:`.

    Raises:
        ModelOutputError: For a wrong shape, dtype, a non-finite value or a
            value outside the declared range.
    """
    declared = model.output
    try:
        if output.shape != declared.shape:
            raise declared.shape_mismatch(output.shape)
        if output.dtype != np.float32:
            raise OutputMismatch(
                f"{output.dtype}, but every model output is float32",
                "cast the output to float32 in the runtime or a `post:` transform",
            )
        if not np.isfinite(output).all():
            raise OutputMismatch(
                "a value that is not finite",
                "check the weights and the input normalisation",
            )
        declared.check_values(output)
    except OutputMismatch as error:
        raise _error(model, error.returned, error.hint) from error


def _error(model: Model, returned: str, hint: str) -> ModelOutputError:
    """An output error naming the model, what it returned and a fix.

    Args:
        model: The model.
        returned: What the output was.
        hint: How to fix the model or its file.

    Returns:
        The error to raise.
    """
    return ModelOutputError(f"{model.id} returned {returned}. Hint: {hint}")
