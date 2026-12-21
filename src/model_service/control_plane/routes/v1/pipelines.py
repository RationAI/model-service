"""`/v1/pipelines`: the deployed pipelines, and synchronous and scheduled runs of one.

`POST /v1/pipelines/{id}/run` takes the run's request (inputs, their access,
`parameters`, output path, deadline); the pipeline names its
models. The control plane resolves the pipeline with the
parameters and sends the resolved document to the pipeline runner.

`POST /v1/pipelines/{id}/schedule` takes the same request with a timeout
instead of a deadline, and an `Idempotency-Key` header holding a UUID. Admission resolves
the pipeline and stores the document on the execution; every attempt sends
that document. `/v1/executions` reads and cancels it.
"""

from __future__ import annotations

import uuid
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Header, Request, Response, status
from pydantic import Field

from model_service.contracts.caller_request import RunRequest
from model_service.contracts.invocation import Deadline
from model_service.contracts.json_values import JsonValue
from model_service.contracts.result import RunResult
from model_service.contracts.scheduling import (
    PipelineScheduleRequest,
    ScheduleResult,
)
from model_service.control_plane.http.synchronous import (
    run_synchronously,
)
from model_service.http.auth import Access, Action
from model_service.http.errors import ERRORS, RUN_ERRORS


if TYPE_CHECKING:
    from collections.abc import Callable

    from model_service.catalog import Catalog
    from model_service.catalog.pipelines import Pipeline
    from model_service.contracts.scheduling import ProviderName, Scheduler
    from model_service.control_plane.synchronous_runs import SynchronousPipelineService


class ImmediatePipelineRequest(RunRequest):
    """A synchronous pipeline run: the request plus a deadline.

    Attributes:
        deadline_at: When the run must have finished.
    """

    deadline_at: Deadline


class ScheduledPipelineRequest(RunRequest):
    """A request plus a timeout; the `Idempotency-Key` header names it."""

    requested_timeout_seconds: Annotated[int, Field(strict=True, gt=0)] | None = None

    def stored_body(self) -> dict[str, JsonValue]:
        """Serialize the request without the scheduling timeout.

        Returns:
            The JSON body stored with the execution.
        """
        return self.model_dump(mode="json", exclude={"requested_timeout_seconds"})


@dataclass(frozen=True, slots=True)
class PipelineInputView:
    """A pipeline input, as the catalog lists it.

    Attributes:
        type: The input's value type.
        required: Whether a run must give it.
    """

    type: str
    required: bool


@dataclass(frozen=True, slots=True)
class PipelineOutputView:
    """A published value, as the catalog lists it; a run writes it as a file on shared storage.

    Attributes:
        file_name: The file's name in the run's output directory,
            `<name>.<extension>`.
        format: The data format's name, e.g. `score_grid`.
        media_type: The format's versioned media type.
    """

    file_name: str
    format: str
    media_type: str


@dataclass(frozen=True, slots=True)
class PipelineParameterView:
    """A pipeline parameter, as the catalog lists it.

    Attributes:
        schema: The JSON Schema of its values: type, limits, description.
        default: The value a run uses unless the caller sets one.
    """

    schema: dict[str, JsonValue]
    default: JsonValue


@dataclass(frozen=True, slots=True)
class PipelineView:
    """A pipeline, as the catalog lists it.

    Attributes:
        id: The pipeline ID, also its route.
        summary: What it does.
        inputs: What the components read, by name.
        outputs: The values the pipeline publishes, by name, each with its file.
        parameters: What a run's `parameters` may set, by name.
        models: The models it calls, in step order.
        providers: Where else it is offered (the file's `providers`); empty for none.
    """

    id: str
    summary: str
    inputs: dict[str, PipelineInputView]
    outputs: dict[str, PipelineOutputView]
    parameters: dict[str, PipelineParameterView]
    models: list[str]
    providers: dict[str, JsonValue]


def pipeline_view(pipeline: Pipeline) -> PipelineView:
    """Describe a pipeline for the public catalog.

    Args:
        pipeline: The resolved pipeline.

    Returns:
        Its inputs, outputs with formats, parameters, models and providers.
    """
    outputs = {
        name: PipelineOutputView(o.file_name, o.format.name, o.format.media_type)
        for name, o in pipeline.outputs.items()
    }
    return PipelineView(
        id=pipeline.id,
        summary=pipeline.summary,
        inputs={
            name: PipelineInputView(declared.type, declared.required)
            for name, declared in pipeline.inputs.items()
        },
        outputs=outputs,
        parameters={
            name: PipelineParameterView(p.schema, p.default)
            for name, p in pipeline.parameters.items()
        },
        models=list(pipeline.models),
        providers=deepcopy(pipeline.declaration.get("providers") or {}),
    )


def create_router(
    catalog: Callable[[], Catalog],
    runner: SynchronousPipelineService,
    scheduler: Scheduler,
    access: Access,
    provider: ProviderName,
) -> APIRouter:
    """Build the `/v1/pipelines` router: the catalog, synchronous and scheduled runs.

    Args:
        catalog: Gives the catalog in use.
        runner: Runs pipelines synchronously.
        scheduler: Admits durable executions.
        access: Guards the routes.
        provider: The provider whose files scheduled executions read and write.

    Returns:
        The router.
    """
    router = APIRouter(prefix="/v1/pipelines")

    @router.get("", dependencies=[access.require(Action.READ_CATALOG)])
    async def list_pipelines() -> list[PipelineView]:
        """List the deployed pipelines.

        Returns:
            Every pipeline with its inputs, outputs, parameters and models.
        """
        return [pipeline_view(pipeline) for pipeline in catalog().pipelines.values()]

    @router.post(
        "/{pipeline_id}/run",
        responses=RUN_ERRORS,
        dependencies=[access.require(Action.RUN)],
    )
    async def run_pipeline(
        request: Request, pipeline_id: str, body: ImmediatePipelineRequest
    ) -> RunResult:
        """Run a pipeline and wait for its result.

        The run is abandoned when the client disconnects.

        Args:
            request: The HTTP request, watched for disconnects.
            pipeline_id: The pipeline to run.
            body: Inputs, parameters, output path and deadline.

        Returns:
            Each output's file and media type.

        Raises:
            HTTPException: The pipeline is
                unknown, the request invalid, or the run failed (e.g.
                `model_contract_mismatch` when a model runs another
                declaration than the one resolved here).
        """
        invocation = body.invocation(body.deadline_at)
        return await run_synchronously(request, runner.run(pipeline_id, invocation))

    @router.post(
        "/{pipeline_id}/schedule",
        status_code=status.HTTP_202_ACCEPTED,
        responses={200: {"model": ScheduleResult}, **ERRORS},
        dependencies=[access.require(Action.SCHEDULE)],
    )
    async def schedule_pipeline(
        pipeline_id: str,
        body: ScheduledPipelineRequest,
        response: Response,
        idempotency_key: Annotated[uuid.UUID, Header()],
    ) -> ScheduleResult:
        """Schedule a pipeline run as a durable execution.

        Args:
            pipeline_id: The pipeline to run.
            body: Inputs, parameters, output path and
                requested timeout.
            response: The response, 202 for a new execution or 200 for a
                repeat.
            idempotency_key: The caller's UUID; repeating it returns the same
                execution.

        Returns:
            The execution's ID and status.

        Raises:
            UnknownPipelineError, ScheduleConflictError,
            InvalidScheduleRequestError, SchedulingUnavailableError: Answered
                as 404, 409, 422 and 503 by the app's error handlers.
        """
        result = await scheduler.schedule(
            PipelineScheduleRequest(
                pipeline_id=pipeline_id,
                provider=provider,
                body=body.stored_body(),
                requested_timeout_seconds=body.requested_timeout_seconds,
                idempotency_key=str(idempotency_key),
            )
        )
        response.status_code = 202 if result.created else 200
        return result

    return router
