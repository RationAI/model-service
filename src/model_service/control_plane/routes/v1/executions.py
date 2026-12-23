"""`/v1/executions`: status, lookup and cancellation.

Submitting work is `/v1/pipelines/{id}/schedule` in pipelines.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter
from pydantic import Field

from model_service.contracts.scheduling import ExecutionView
from model_service.http.auth import Access, Action
from model_service.http.errors import ERRORS


if TYPE_CHECKING:
    from model_service.contracts.scheduling import Scheduler


MAX_LOOKUP_IDS = 1000


@dataclass(frozen=True, slots=True)
class ExecutionLookup:
    """A batch lookup of executions.

    Attributes:
        ids: The execution ids, at most `MAX_LOOKUP_IDS`.
    """

    ids: Annotated[list[str], Field(max_length=MAX_LOOKUP_IDS)]


def create_router(scheduler: Scheduler, access: Access) -> APIRouter:
    """Build the `/v1/executions` router: status, lookup and cancellation.

    Args:
        scheduler: Reads and cancels executions.
        access: Guards the routes.

    Returns:
        The router.
    """
    router = APIRouter(prefix="/v1/executions")

    @router.get(
        "/{execution_id}",
        responses=ERRORS,
        dependencies=[access.require(Action.READ_EXECUTION)],
    )
    async def get_execution(execution_id: str) -> ExecutionView:
        """Get an execution's status.

        Args:
            execution_id: The execution's id.

        Returns:
            The execution as callers see it.

        Raises:
            UnknownExecutionError: Answered as 404 by the app's error handlers.
            SchedulingUnavailableError: Answered as a retryable 503.
        """
        return await scheduler.get(execution_id)

    @router.post(
        "/lookup",
        responses=ERRORS,
        dependencies=[access.require(Action.READ_EXECUTION)],
    )
    async def lookup_executions(body: ExecutionLookup) -> list[ExecutionView]:
        """Views of the listed executions that exist; unknown IDs are left out."""
        return await scheduler.get_many(body.ids)

    @router.post(
        "/{execution_id}/cancel",
        responses=ERRORS,
        dependencies=[access.require(Action.CANCEL_EXECUTION)],
    )
    async def cancel_execution(execution_id: str) -> ExecutionView:
        """Cancel an execution that has not finished.

        Args:
            execution_id: The execution's id.

        Returns:
            The execution after cancellation.

        Raises:
            UnknownExecutionError: Answered as 404 by the app's error handlers.
            SchedulingUnavailableError: Answered as a retryable 503.
        """
        return await scheduler.cancel(execution_id)

    return router
