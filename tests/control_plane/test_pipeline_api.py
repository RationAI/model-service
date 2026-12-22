"""The pipeline routes: the catalog listing and synchronous runs, with a fake runner."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from httpx import ASGITransport, AsyncClient

from components.value_types import scores as score_grid
from model_service.contracts.failures import FailureCode, RunFailure
from model_service.contracts.result import ModelRun, RunResult, SharedArtifact
from model_service.control_plane.app_factory import pipeline_resolver
from model_service.control_plane.scheduler.protocols import (
    ConfirmedRejectionError,
    UnknownOutcomeError,
)
from model_service.control_plane.synchronous_runs import SynchronousPipelineService
from tests.support.app import create_app
from tests.support.scheduling import resolve_test_pipeline, scheduling_catalog


if TYPE_CHECKING:
    from fastapi import FastAPI

    from model_service.contracts.pipeline_http import PipelineRunRequest


pytestmark = pytest.mark.anyio

CATALOG = scheduling_catalog()
RUN = "/v1/pipelines/a1/run"
RESULT = RunResult(
    {"heatmap": SharedArtifact("/mnt/shared/out.npz", score_grid.FORMAT.media_type)},
    models={
        "m1": ModelRun(
            digest="d" * 64,
            weights_revision="/weights/model.onnx",
            execution_providers=["CPUExecutionProvider"],
        )
    },
)


class FakeRunner:
    """Records the runs sent to the pipeline runner."""

    def __init__(self, error: Exception | None = None) -> None:
        self.requests: list[PipelineRunRequest] = []
        self.error = error

    async def run_pipeline(self, request: PipelineRunRequest) -> RunResult:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return RESULT


class NoScheduler:
    alive = True


def app(runner: FakeRunner) -> FastAPI:
    return create_app(
        NoScheduler(),
        catalog=lambda: CATALOG,
        pipeline_runner=SynchronousPipelineService(
            pipeline_resolver(lambda: CATALOG), runner
        ),
    )


async def post(
    runner: FakeRunner, path: str = RUN, **changes: object
) -> tuple[int, dict[str, object]]:
    body: dict[str, object] = {
        "inputs": {"slide": {"kind": "shared_path", "path": "slides/a.mrxs"}},
        "input_access": {"kind": "shared_storage", "state": {"root": "/mnt/shared"}},
        "output_dir": "out",
        "deadline_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        **changes,
    }
    async with AsyncClient(
        transport=ASGITransport(app=app(runner)), base_url="http://model-service"
    ) as client:
        response = await client.post(path, json=body)
    return response.status_code, response.json()


async def test_pipelines_list_inputs_outputs_parameters_and_models() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=app(FakeRunner())), base_url="http://model-service"
    ) as client:
        response = await client.get("/v1/pipelines")

    assert response.status_code == 200
    listed = {a["id"]: a for a in response.json()}["a1"]
    strides = listed["parameters"]["stride_fraction"]["schema"]
    valid = listed["parameters"]["min_valid_fraction"]["schema"]
    assert (strides["minimum"], strides["maximum"]) == (0.0625, 1)
    assert (valid["minimum"], valid["exclusiveMaximum"]) == (0, 1)
    assert listed == {
        "id": "a1",
        "summary": "Scores each tile of a slide into a heatmap.",
        "inputs": {
            "slide": {"type": "slide", "required": True},
            "region_of_interest": {"type": "regions", "required": False},
        },
        "outputs": {
            "heatmap": {
                "file_name": "heatmap.npz",
                "format": score_grid.FORMAT.name,
                "media_type": score_grid.FORMAT.media_type,
            }
        },
        "parameters": {
            "stride_fraction": {"schema": strides, "default": 0.5},
            "min_valid_fraction": {"schema": valid, "default": 0.0},
        },
        "models": ["m1"],
        "providers": {},
    }


async def test_a_run_sends_the_pipeline_resolved_with_its_parameters() -> None:
    runner = FakeRunner()

    status, body = await post(runner, parameters={"stride_fraction": 1.0})

    assert status == 200, body
    assert body == {
        "outputs": {
            "heatmap": {
                "path": "/mnt/shared/out.npz",
                "media_type": score_grid.FORMAT.media_type,
            }
        },
        "models": {
            "m1": {
                "digest": "d" * 64,
                "weights_revision": "/weights/model.onnx",
                "execution_providers": ["CPUExecutionProvider"],
            }
        },
    }
    (sent,) = runner.requests
    expected = resolve_test_pipeline("a1", {"stride_fraction": 1.0})
    assert sent.pipeline == expected.document
    assert sent.invocation.output_dir == "out"
    assert sent.invocation.parameters == {
        "min_valid_fraction": 0.0,
        "stride_fraction": 1.0,
    }


@pytest.mark.parametrize(
    ("path", "changes", "status", "code", "named"),
    [
        ("/v1/pipelines/missing/run", {}, 404, "unknown_pipeline", "pipeline"),
        (RUN, {"parameters": {"model_id": "x"}}, 422, "invalid_request", "model_id"),
        (
            RUN,
            {"configuration": {"stride_fraction": 1.0}},
            422,
            "invalid_request",
            "configuration",
        ),
        (
            RUN,
            {"parameters": {"stride_fraction": 0.01}},
            422,
            "invalid_request",
            "stride_fraction",
        ),
        (RUN, {"inputs": {}}, 422, "invalid_request", "slide"),
        (
            RUN,
            {
                "inputs": {
                    "slide": {"kind": "shared_path", "path": "a.mrxs"},
                    "mask": {"kind": "shared_path", "path": "m.tiff"},
                }
            },
            422,
            "invalid_request",
            "mask",
        ),
        (
            RUN,
            {"deadline_at": "2000-01-01T00:00:00+00:00"},
            422,
            "invalid_request",
            "deadline_at",
        ),
        (
            RUN,
            {"deadline_at": "2100-01-01T00:00:00"},
            422,
            "invalid_request",
            "deadline_at",
        ),
        (
            RUN,
            {"deadline_at": "SECRET-not-a-date"},
            422,
            "invalid_request",
            "deadline_at",
        ),
    ],
)
async def test_a_run_the_pipeline_cannot_take_is_refused_before_dispatch(
    path: str, changes: dict[str, object], status: int, code: str, named: str
) -> None:
    runner = FakeRunner()

    answered, body = await post(runner, path, **changes)

    detail = body["detail"]
    assert (answered, detail["code"]) == (status, code)  # type: ignore[index]
    assert named in detail["message"]  # type: ignore[index]
    assert "SECRET" not in detail["message"]  # type: ignore[index]
    assert runner.requests == []


async def test_malformed_json_is_refused_without_echoing_the_body() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=app(FakeRunner())), base_url="http://model-service"
    ) as client:
        response = await client.post(
            RUN, content=b'{"secret": ', headers={"content-type": "application/json"}
        )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_request"
    assert "secret" not in response.text


@pytest.mark.parametrize(
    ("error", "status", "code", "retryable"),
    [
        (
            RunFailure(
                code=FailureCode.INVALID_MODEL_OUTPUT,
                safe_message="model returned an invalid output",
                retryable=False,
            ),
            502,
            "invalid_model_output",
            False,
        ),
        (
            RunFailure(
                code=FailureCode.MODEL_FAILED, safe_message="down", retryable=True
            ),
            503,
            "model_failed",
            True,
        ),
        (
            ConfirmedRejectionError(timedelta(seconds=7)),
            429,
            "pipeline_runner_backpressure",
            True,
        ),
        (UnknownOutcomeError("lost"), 503, "pipeline_runner_unavailable", True),
        (
            RunFailure(
                code=FailureCode.INVALID_REQUEST,
                safe_message="no slide",
                retryable=False,
            ),
            422,
            "invalid_request",
            False,
        ),
        (
            RunFailure(
                code=FailureCode.DEADLINE_EXCEEDED, safe_message="late", retryable=False
            ),
            504,
            "run_deadline_exceeded",
            False,
        ),
    ],
)
async def test_the_runners_failures_reach_the_caller_safely(
    error: Exception, status: int, code: str, retryable: bool
) -> None:
    answered, body = await post(FakeRunner(error))

    assert (answered, body["detail"]) == (
        status,
        {"code": code, "message": body["detail"]["message"], "retryable": retryable},  # type: ignore[index]
    )


async def test_models_list_models_with_declarations_and_pipelines() -> None:
    app = create_app(NoScheduler(), catalog=lambda: CATALOG)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://model-service"
    ) as client:
        listed = (await client.get("/v1/models")).json()
        single = (await client.get("/v1/models/m1")).json()
        missing = await client.get("/v1/models/missing")

    by_id = {model["id"]: model for model in listed}
    assert sorted(by_id) == ["m1", "m2"]
    assert single == by_id["m1"]
    assert set(single) == {"id", "declaration", "digest", "pipelines"}
    assert single["pipelines"] == ["a1"]
    assert by_id["m2"]["pipelines"] == ["a2"]
    assert single["declaration"]["output"] == {"type": "scores", "shape": [1, 1, 1]}
    assert (missing.status_code, missing.json()["detail"]["code"]) == (
        404,
        "unknown_model",
    )
