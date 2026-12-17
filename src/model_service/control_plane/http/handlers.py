"""Answer the errors routes let propagate in the error envelope.

Routes, the public API's and the providers', call the scheduler and read the
catalog without translating their errors: a storage outage is a retryable 503,
an unknown execution, pipeline or model a 404, a reused idempotency key a 409
and an invalid schedule request a 422.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastapi.exception_handlers import http_exception_handler

from model_service.contracts.failures import UnknownModelError, UnknownPipelineError
from model_service.contracts.scheduling import (
    InvalidScheduleRequestError,
    ScheduleConflictError,
    SchedulingUnavailableError,
    UnknownExecutionError,
)
from model_service.http.errors import ApiErrorCode, http_error


if TYPE_CHECKING:
    from fastapi import FastAPI, Request
    from starlette.responses import Response


@dataclass(frozen=True, slots=True)
class _Answer:
    """How one error type is answered.

    Attributes:
        status: The HTTP status.
        code: The API error code.
        message: The message, or None for the error's own, which is safe to show.
        retryable: Whether the same request may succeed later.
    """

    status: int
    code: ApiErrorCode
    message: str | None = None
    retryable: bool = False

    async def __call__(self, request: Request, error: Exception) -> Response:
        """Answer the error in the envelope.

        Args:
            request: The request.
            error: The error a route let propagate.

        Returns:
            The error response.
        """
        return await http_exception_handler(
            request,
            http_error(
                self.status,
                self.code,
                self.message or str(error),
                retryable=self.retryable,
            ),
        )


_ANSWERS: dict[type[Exception], _Answer] = {
    SchedulingUnavailableError: _Answer(
        503, ApiErrorCode.SCHEDULING_UNAVAILABLE, retryable=True
    ),
    UnknownExecutionError: _Answer(
        404, ApiErrorCode.UNKNOWN_EXECUTION, "execution does not exist"
    ),
    UnknownPipelineError: _Answer(
        404, ApiErrorCode.UNKNOWN_PIPELINE, "pipeline is not deployed"
    ),
    UnknownModelError: _Answer(
        404, ApiErrorCode.UNKNOWN_MODEL, "model is not deployed"
    ),
    ScheduleConflictError: _Answer(409, ApiErrorCode.SCHEDULE_CONFLICT),
    InvalidScheduleRequestError: _Answer(422, ApiErrorCode.INVALID_REQUEST),
}


def install_error_handlers(app: FastAPI) -> None:
    """Answer the scheduler's and the catalog's errors in the envelope wherever a route raises them.

    Args:
        app: The application.
    """
    for error_type, answer in _ANSWERS.items():
        app.add_exception_handler(error_type, answer)
