"""Answer a run request and map exceptions to the runner's HTTP error envelope.

The envelope and the failure codes are contracts/failures.py's; the envelope
is built by model_service/http/errors.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from components import InvalidInvocation
from model_service.contracts.failures import FailureCode, RunFailure, failure_status
from model_service.http.errors import ApiErrorCode, http_error
from model_service.pipeline_runner.models import ModelNotReady


if TYPE_CHECKING:
    from collections.abc import Awaitable

    from model_service.contracts.result import RunResult


async def answer_http(run: Awaitable[RunResult]) -> RunResult:
    """Await a run and translate its exceptions into the safe error envelope.

    Args:
        run: The run of one request.

    Returns:
        The run's result.

    Raises:
        HTTPException: 422 for an invalid invocation, 429 for a model with no
            replica ready (the job goes back to the queue at no cost), and for
            a run failure the status `failure_status` gives: 503 retryable,
            504 deadline, 502 invalid model output, 500 otherwise.
    """
    try:
        return await run
    except InvalidInvocation as exc:
        raise http_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            FailureCode.INVALID_REQUEST,
            str(exc),
            retryable=False,
        ) from exc
    except ModelNotReady as exc:
        raise http_error(
            status.HTTP_429_TOO_MANY_REQUESTS,
            ApiErrorCode.MODEL_NOT_READY,
            str(exc),
            retryable=True,
        ) from exc
    except RunFailure as exc:
        raise http_error(
            failure_status(exc.code, exc.retryable),
            exc.code,
            exc.safe_message,
            retryable=exc.retryable,
        ) from exc


async def invalid_request(
    _request: Request, _error: RequestValidationError
) -> JSONResponse:
    """Answer a malformed request without echoing it, since it may hold credentials.

    Args:
        _request: The rejected request.
        _error: The validation error.

    Returns:
        A 422 response with the `invalid_request` envelope.
    """
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "detail": {
                "code": FailureCode.INVALID_REQUEST,
                "message": "pipeline run request is invalid",
                "retryable": False,
            }
        },
    )
