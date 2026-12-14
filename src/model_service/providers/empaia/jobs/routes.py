"""`/v1/empaia`: the remote execution protocol of EMPAIA's Job Execution Service.

An EMPAIA app registered as `http::<target>/pipelines/<id>` reaches
`POST /pipelines/<id>` with what an app container would get: the App API URL,
the job ID and the job token. The registration names what runs; the job's
inputs and configuration are read from the App API like a container would.
Submission is idempotent per job ID: repeating it returns the existing
execution. The response's `Location` is then polled with `GET` and cancelled
with `DELETE`. Remote statuses are `ExecutionStatus` values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Response, status
from pydantic import Field

from model_service.contracts.scheduling import ExecutionStatus, PipelineScheduleRequest
from model_service.http.auth import Access, Action
from model_service.http.errors import ERRORS
from model_service.providers.empaia.app_service.gateway import PROVIDER_NAME
from model_service.providers.empaia.jobs.payload import EmpaiaSchedulePayload


if TYPE_CHECKING:
    from model_service.contracts.json_values import JsonValue
    from model_service.contracts.scheduling import ExecutionView, Scheduler


@dataclass(frozen=True, slots=True)
class EmpaiaExecutionRequest:
    """The job JES asks model-service to run.

    Attributes:
        app_api: The job's App Service URL.
        job_id: The EMPAIA job id.
        access_token: The job's App Service token.
    """

    app_api: Annotated[str, Field(min_length=1)]
    job_id: Annotated[str, Field(min_length=1)]
    access_token: Annotated[str, Field(min_length=1)]


@dataclass(frozen=True, slots=True)
class EmpaiaExecutionStatus:
    """A job's status, as JES reads it.

    Attributes:
        status: The execution status.
        message: Why it failed, when it did.
    """

    status: ExecutionStatus
    message: str | None = None


def create_router(scheduler: Scheduler, access: Access | None = None) -> APIRouter:
    """Build JES's remote execution routes under `/v1/empaia`.

    Args:
        scheduler: Admits, reads and cancels executions.
        access: Guards the routes; everyone is let in by default.

    Returns:
        The router.
    """
    access = access or Access()
    router = APIRouter(prefix="/v1/empaia")

    @router.post(
        "/pipelines/{pipeline_id}",
        status_code=status.HTTP_202_ACCEPTED,
        responses={200: {"model": EmpaiaExecutionStatus}, **ERRORS},
        dependencies=[access.require(Action.SUBMIT_PROVIDER_JOB)],
    )
    async def execute_pipeline(
        pipeline_id: str,
        body: EmpaiaExecutionRequest,
        response: Response,
    ) -> EmpaiaExecutionStatus:
        """Admit an EMPAIA job as a run of the pipeline its app exposes, idempotently per job ID.

        Args:
            pipeline_id: The pipeline the app runs.
            body: The job's App Service URL, id and token.
            response: The response, 202 for a new execution or 200 for a
                repeat, with `Location` pointing at the execution.

        Returns:
            The execution's status.

        Raises:
            UnknownPipelineError, ScheduleConflictError,
            InvalidScheduleRequestError, SchedulingUnavailableError: The
                pipeline is not deployed, or not offered in EMPAIA, or the job
                is invalid or cannot be admitted; answered as 404, 409, 422
                and 503 by the app's error handlers.
        """
        request = PipelineScheduleRequest(
            pipeline_id=pipeline_id, provider=PROVIDER_NAME, body=_payload(body)
        )
        result = await scheduler.schedule(request)
        response.status_code = 202 if result.created else 200
        response.headers["Location"] = f"/v1/empaia/executions/{result.execution.id}"
        return remote_status(result.execution)

    @router.get(
        "/executions/{execution_id}",
        responses=ERRORS,
        dependencies=[access.require(Action.READ_EXECUTION)],
    )
    async def get_status(execution_id: str) -> EmpaiaExecutionStatus:
        """Get a job's status.

        Args:
            execution_id: The execution's id.

        Returns:
            The status as JES reads it.

        Raises:
            UnknownExecutionError: Answered as 404 by the app's error handlers.
            SchedulingUnavailableError: Answered as a retryable 503.
        """
        return remote_status(await scheduler.get(execution_id))

    @router.delete(
        "/executions/{execution_id}",
        responses=ERRORS,
        dependencies=[access.require(Action.CANCEL_EXECUTION)],
    )
    async def cancel(execution_id: str) -> EmpaiaExecutionStatus:
        """Cancel a job.

        Args:
            execution_id: The execution's id.

        Returns:
            The status after cancellation.

        Raises:
            UnknownExecutionError: Answered as 404 by the app's error handlers.
            SchedulingUnavailableError: Answered as a retryable 503.
        """
        return remote_status(await scheduler.cancel(execution_id))

    return router


def _payload(body: EmpaiaExecutionRequest) -> dict[str, JsonValue]:
    """The schedule body of a job JES posts.

    Args:
        body: The job's App Service URL, id and token.

    Returns:
        The EMPAIA schedule payload.
    """
    return EmpaiaSchedulePayload(
        # Job IDs are unique per installation; its App API URL names it.
        installation_id=body.app_api.rstrip("/"),
        api_url=body.app_api,
        job_id=body.job_id,
        credential=body.access_token,
    ).model_dump(mode="json")


def remote_status(execution: ExecutionView) -> EmpaiaExecutionStatus:
    """Translate an execution into JES's status; a failure or cancellation is final only once EMPAIA has been told.

    JES ends the job as soon as it sees a final status; if the App Service had
    not received the failure report yet, the job would end without its reason.

    Args:
        execution: The execution.

    Returns:
        `RUNNING` while provider finish is pending; otherwise the execution's
        status, with its error message if it failed.
    """
    if execution.provider_pending:
        return EmpaiaExecutionStatus(ExecutionStatus.RUNNING)
    if execution.status is ExecutionStatus.FAILED:
        message = execution.error.message if execution.error is not None else None
        return EmpaiaExecutionStatus(ExecutionStatus.FAILED, message)
    return EmpaiaExecutionStatus(execution.status)
