"""The runner's exception handlers: failures become its HTTP error envelope.

The envelope and the failure codes are contracts/failures.py's; the envelope
is built by model_service/http/errors.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from components import InvalidInvocation
from model_service.contracts.failures import FailureCode, RunFailure, failure_status
from model_service.http.errors import ApiErrorCode, error_envelope
from model_service.pipeline_runner.models import ModelNotReady


if TYPE_CHECKING:
    from fastapi import FastAPI, Request


def install_error_handlers(app: FastAPI) -> None:
    """Answer the runner's failures in the envelope the control plane's dispatch reads.

    A malformed request and an invalid invocation answer 422, a model with no
    replica ready 429 (the job goes back to the queue at no cost), and a run
    failure the status `failure_status` gives: 503 retryable, 504 deadline,
    502 invalid model output, 500 otherwise.

    Args:
        app: The runner's FastAPI app.
    """
    # FastAPI types every handler as taking Exception; each takes its own type.
    app.add_exception_handler(RequestValidationError, _invalid_request)  # type: ignore[arg-type]
    app.add_exception_handler(InvalidInvocation, _invalid_invocation)  # type: ignore[arg-type]
    app.add_exception_handler(ModelNotReady, _model_not_ready)  # type: ignore[arg-type]
    app.add_exception_handler(RunFailure, _run_failure)  # type: ignore[arg-type]


async def _invalid_request(
    _request: Request, _error: RequestValidationError
) -> JSONResponse:
    """Refuse a malformed request without echoing it, since it may hold credentials."""
    return _answer(
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        FailureCode.INVALID_REQUEST,
        "pipeline run request is invalid",
        retryable=False,
    )


async def _invalid_invocation(
    _request: Request, error: InvalidInvocation
) -> JSONResponse:
    """Refuse a run whose inputs, access or parameters don't fit the pipeline."""
    return _answer(
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        FailureCode.INVALID_REQUEST,
        str(error),
        retryable=False,
    )


async def _model_not_ready(_request: Request, error: ModelNotReady) -> JSONResponse:
    """Send the job back to the queue: a model can't take it now."""
    return _answer(
        status.HTTP_429_TOO_MANY_REQUESTS,
        ApiErrorCode.MODEL_NOT_READY,
        str(error),
        retryable=True,
    )


async def _run_failure(_request: Request, error: RunFailure) -> JSONResponse:
    """Answer a run failure with its code, safe message and retry decision."""
    return _answer(
        failure_status(error.code, error.retryable),
        error.code,
        error.safe_message,
        retryable=error.retryable,
    )


def _answer(
    status_code: int, code: str, message: str, *, retryable: bool
) -> JSONResponse:
    """Build an error response in the envelope.

    Args:
        status_code: The HTTP status.
        code: The error code.
        message: A message safe to show the caller.
        retryable: Whether the caller may retry the same request.

    Returns:
        The response.
    """
    return JSONResponse(
        status_code=status_code,
        content=error_envelope(code, message, retryable=retryable),
    )
