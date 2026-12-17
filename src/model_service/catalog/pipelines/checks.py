"""The load-time check of a pipeline's steps that is not the chain: the inputs.

A run gets the slide and what the steps read beside it. The chain check, that
each step takes the value the one before it gives, is `chain.follow`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterable

    from model_service.catalog.pipelines.steps import PipelineStep


def inputs(steps: Iterable[PipelineStep]) -> dict[str, bool]:
    """The inputs a run gets: the slide, and what the steps declare.

    Args:
        steps: The pipeline's steps.

    Returns:
        Input name to whether a run must give it; a component that requires
        an input wins over one that only reads it.
    """
    declared = {"slide": True}
    for step in steps:
        for name, required in step.inputs().items():
            declared[name] = declared.get(name, False) or required
    return declared
