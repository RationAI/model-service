"""Scheduled pipeline runs through the HTTP API: admission, attempts and the execution routes."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from httpx import ASGITransport, AsyncClient

from components.value_types import scores as score_grid
from model_service.catalog import Catalog
from model_service.catalog.pipelines import resolve_run
from model_service.contracts.failures import FailureCode, RunFailure
from model_service.contracts.result import ModelRun, RunResult, SharedArtifact
from model_service.control_plane.app_factory import pipeline_resolver
from model_service.control_plane.scheduler.execution_scheduler import ExecutionScheduler
from model_service.control_plane.scheduler.internal_state import RetryPolicy
from model_service.providers.shared_storage.access import SharedStorageAccessFactory
from model_service.providers.shared_storage.adapter import SharedStorageProviderAdapter
from tests.support.app import create_app
from tests.support.catalogs import load_catalog
from tests.support.memory_repository import InMemoryExecutionRepository
from tests.support.paths import CATALOG as CATALOG_DIR
from tests.support.paths import RATIONAI_TEST


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from model_service.contracts.pipeline_http import PipelineRunRequest


pytestmark = pytest.mark.anyio

CATALOG = load_catalog(CATALOG_DIR, RATIONAI_TEST)
SCHEDULE = "/v1/pipelines/prostate-heatmap/schedule"
KEY = "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"
PARAMETERS = {
    "min_valid_fraction": 0.0,
    "stride_fraction": 1.0,
}
RAN = ModelRun(
    digest="d" * 64,
    weights_revision="file:///weights/prostate.onnx@sha256:" + "a" * 64,
    execution_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)


class FakeRunner:
    """The pipeline runner: records each attempt, failing the first ones if told to."""

    def __init__(self, root: Path, failures: int = 0) -> None:
        self.requests: list[PipelineRunRequest] = []
        self.root = root
        self.failures = failures

    async def run_pipeline(self, request: PipelineRunRequest) -> RunResult:
        self.requests.append(request)
        if len(self.requests) <= self.failures:
            raise RunFailure(
                code=FailureCode.MODEL_FAILED, safe_message="try again", retryable=True
            )
        access = await SharedStorageAccessFactory([self.root]).create(
            request.invocation, request.execution_context
        )
        assert request.invocation.output_dir is not None
        directory = access.output_dir(request.invocation.output_dir)
        directory.mkdir(parents=True)
        (directory / "heatmap.npz").write_bytes(b"the map")
        return RunResult(
            {
                "heatmap": SharedArtifact(
                    str(directory / "heatmap.npz"), score_grid.FORMAT.media_type
                )
            },
            models={"prostate-classifier-1": RAN},
        )


class Deployment:
    """The control plane with a real scheduler over the in-memory repository and a fake runner."""

    def __init__(self, root: Path, runner: FakeRunner) -> None:
        self.catalog = CATALOG
        self.runner = runner
        self.scheduler = ExecutionScheduler(
            repository=InMemoryExecutionRepository(
                processing_policy=RetryPolicy(3, timedelta(0), timedelta(0))
            ),
            dispatch=runner,
            providers={
                "shared_storage": SharedStorageProviderAdapter(
                    SharedStorageAccessFactory([root])
                )
            },
            resolve_pipeline=pipeline_resolver(lambda: self.catalog),
            default_timeout=timedelta(hours=1),
            maximum_timeout=timedelta(hours=6),
            poll_interval=0.01,
            lease_duration=timedelta(seconds=300),
        )

    def replace_catalog(self, catalog: Catalog) -> None:
        self.catalog = catalog

    async def client(self) -> AsyncIterator[AsyncClient]:
        app = create_app(self.scheduler, catalog=lambda: self.catalog)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://model-service"
        ) as client:
            yield client


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "slide.mrxs").touch()
    (tmp_path / "slide.npz").touch()
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "keep.txt").touch()
    return tmp_path


def body(root: Path, **changes: object) -> dict[str, object]:
    return {
        "inputs": {"slide": {"kind": "shared_path", "path": "slide.mrxs"}},
        "input_access": {"kind": "shared_storage", "state": {"root": str(root)}},
        "parameters": {"stride_fraction": 1.0},
        "output_dir": "out",
        **changes,
    }


async def wait_for(client: AsyncClient, execution_id: str) -> dict[str, Any]:
    async with asyncio.timeout(5):
        while True:
            view = (await client.get(f"/v1/executions/{execution_id}")).json()
            if view["status"] in {"succeeded", "failed"}:
                return view
            await asyncio.sleep(0.01)


async def test_every_attempt_sends_the_document_admitted(root: Path) -> None:
    deployment = Deployment(root, FakeRunner(root, failures=1))
    async for client in deployment.client():
        created = await client.post(
            SCHEDULE, json=body(root), headers={"Idempotency-Key": KEY}
        )
        # The pipeline leaves the catalog after admission; the run doesn't care.
        deployment.replace_catalog(Catalog())
        async with deployment.scheduler.running():
            view = await wait_for(client, created.json()["execution"]["id"])

    assert view["status"] == "succeeded", view
    # The provider's finish renamed the attempt's directory to the requested one.
    assert view["result"]["outputs"]["heatmap"]["path"] == str(
        root.resolve() / "out" / "heatmap.npz"
    )
    assert (root / "out" / "heatmap.npz").read_bytes() == b"the map"
    # What ran is kept through it too.
    assert view["result"]["models"] == {
        "prostate-classifier-1": {
            "digest": "d" * 64,
            "weights_revision": "file:///weights/prostate.onnx@sha256:" + "a" * 64,
            "execution_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        }
    }
    expected = resolve_run(CATALOG, "prostate-heatmap", {"stride_fraction": 1.0})
    first, retry = deployment.runner.requests
    assert first.pipeline == retry.pipeline == expected.document
    assert retry.invocation.parameters == PARAMETERS
    assert first.execution_context.processing_attempt_id != (
        retry.execution_context.processing_attempt_id
    )


@pytest.mark.parametrize(
    ("path", "changes", "status", "code"),
    [
        ("/v1/pipelines/missing/schedule", {}, 404, "unknown_pipeline"),
        (SCHEDULE, {"parameters": {"stride_fraction": -1}}, 422, "invalid_request"),
        (
            SCHEDULE,
            {"configuration": {"stride_fraction": 1.0}},
            422,
            "invalid_request",
        ),
        (SCHEDULE, {"inputs": {}}, 422, "invalid_request"),
        (
            SCHEDULE,
            {"inputs": {"slide": {"kind": "shared_path", "path": "absent.mrxs"}}},
            422,
            "invalid_request",
        ),
        (
            SCHEDULE,
            {"input_access": {"kind": "shared_storage", "state": {"root": "/"}}},
            422,
            "invalid_request",
        ),
        # The directory is renamed into place at the end, so it must be free.
        (SCHEDULE, {"output_dir": "slide.npz"}, 422, "invalid_request"),
        (SCHEDULE, {"output_dir": "taken"}, 422, "invalid_request"),
    ],
)
async def test_a_run_the_pipeline_cannot_take_is_not_admitted(
    root: Path, path: str, changes: dict[str, object], status: int, code: str
) -> None:
    deployment = Deployment(root, FakeRunner(root))
    async for client in deployment.client():
        refused = await client.post(
            path, json=body(root, **changes), headers={"Idempotency-Key": KEY}
        )
        # Nothing was admitted under the key: a valid request creates.
        corrected = await client.post(
            SCHEDULE, json=body(root), headers={"Idempotency-Key": KEY}
        )

    assert (refused.status_code, refused.json()["detail"]["code"]) == (status, code)
    assert corrected.status_code == 202, corrected.text
