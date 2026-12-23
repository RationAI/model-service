"""The runner answers failures in the envelope the control plane's dispatch reads."""

from __future__ import annotations

from typing import Never

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from components import InvalidInvocation
from model_service.contracts.failures import FailureCode, RunFailure
from model_service.pipeline_runner.http_errors import install_error_handlers
from model_service.pipeline_runner.models import ModelNotReady


def answer(failure: Exception) -> tuple[dict[str, object], int]:
    app = FastAPI()
    install_error_handlers(app)

    @app.post("/run", response_model=None)
    async def run() -> Never:
        raise failure

    response = TestClient(app).post("/run")
    return response.json()["detail"], response.status_code


def test_an_invalid_invocation_is_a_permanent_client_error() -> None:
    detail, status_code = answer(InvalidInvocation("missing slide"))

    assert status_code == 422
    assert detail == {
        "code": FailureCode.INVALID_REQUEST,
        "message": "missing slide",
        "retryable": False,
    }


@pytest.mark.parametrize(("retryable", "status_code"), [(True, 503), (False, 500)])
def test_a_failure_keeps_its_safe_classification(
    retryable: bool, status_code: int
) -> None:
    detail, actual = answer(
        RunFailure(
            code=FailureCode.MODEL_FAILED,
            safe_message="model is unavailable",
            retryable=retryable,
        )
    )

    assert actual == status_code
    assert detail == {
        "code": "model_failed",
        "message": "model is unavailable",
        "retryable": retryable,
    }


def test_a_model_not_ready_is_backpressure_so_the_job_is_requeued() -> None:
    detail, status_code = answer(ModelNotReady("m1"))

    assert status_code == 429
    assert detail["code"] == "model_not_ready"
    assert "m1" in str(detail["message"])
