"""What every pipeline run is resolved and checked against before it is dispatched or admitted.

Synchronous runs and scheduled admissions both go through `prepared_run`, so
the two accept and refuse the same requests.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from components import InvalidInvocation


if TYPE_CHECKING:
    from model_service.catalog.pipelines import Pipeline, ResolvedPipeline
    from model_service.contracts.invocation import Invocation
    from model_service.control_plane.scheduler.protocols import PipelineResolver


def prepared_run(
    resolve: PipelineResolver, pipeline_id: str, invocation: Invocation
) -> tuple[ResolvedPipeline, Invocation]:
    """Resolve a pipeline with the invocation's parameters and check the invocation against it.

    Args:
        resolve: Gives a deployed pipeline resolved with a run's parameters.
        pipeline_id: The pipeline to run.
        invocation: The run; its parameters are the caller's values.

    Returns:
        The resolved pipeline, and the invocation recording every parameter the
        run uses.

    Raises:
        UnknownPipelineError: If no deployed pipeline has this ID.
        InvalidInvocation: For an invalid parameter, or unknown or missing inputs.
    """
    resolved = resolve(pipeline_id, invocation.parameters)
    invocation = replace(invocation, parameters=resolved.pipeline.parameter_values())
    _check_invocation(resolved.pipeline, invocation)
    return resolved, invocation


def _check_invocation(pipeline: Pipeline, invocation: Invocation) -> None:
    """Refuse inputs the pipeline cannot take.

    Args:
        pipeline: The resolved pipeline.
        invocation: The run's inputs.

    Raises:
        InvalidInvocation: For unknown or missing inputs.
    """
    inputs = ", ".join(sorted(pipeline.inputs))
    if unknown := sorted(invocation.inputs.keys() - pipeline.inputs.keys()):
        raise InvalidInvocation(
            f"unknown inputs: {', '.join(unknown)}; {pipeline.id} reads {inputs}"
        )
    required = {name for name, declared in pipeline.inputs.items() if declared.required}
    if missing := sorted(required - invocation.inputs.keys()):
        raise InvalidInvocation(f"missing inputs: {', '.join(missing)}")
