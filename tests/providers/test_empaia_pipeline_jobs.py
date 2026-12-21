"""An EMPAIA job of a pipeline's app: JES's route, admission, the runner, publication.

Each test posts a job to `/v1/empaia/pipelines/{id}` as JES would, against a
fake App Service; the end-to-end one runs it on the pipeline-runner core
with a fake model over `fake_slide()` and publishes the heatmap.
"""

from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jwt
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from model_service.catalog.pipelines import resolve_run
from model_service.contracts.scheduling import Priority
from model_service.control_plane.http.handlers import install_error_handlers
from model_service.control_plane.scheduler.execution_scheduler import ExecutionScheduler
from model_service.control_plane.scheduler.running_work import ActiveWorkRegistry
from model_service.control_plane.scheduler.worker import ExecutionWorker
from model_service.pipeline_runner.replica import PipelineReplica
from model_service.pipeline_runner.settings import ReplicaSettings
from model_service.providers.empaia.app_service.gateway import (
    ComponentUse,
    EmpaiaInputState,
    EmpaiaJobContext,
    JobMode,
)
from model_service.providers.empaia.jobs.adapter import EmpaiaProviderAdapter
from model_service.providers.empaia.jobs.inputs import EmpaiaInputAccessFactory
from model_service.providers.empaia.jobs.routes import create_router
from tests.components.helpers import FakeHandle, fake_slide
from tests.support.catalogs import load_catalog
from tests.support.empaia_fixtures import SLIDE_ID, StrictGateway, slide_info
from tests.support.memory_repository import InMemoryExecutionRepository
from tests.support.pipeline_catalog import REGISTRY, model_file, step_option, write


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from rationai.empaia.typing import SlideInfo

    from model_service.catalog import Catalog
    from model_service.contracts.json_values import JsonValue
    from model_service.contracts.pipeline_http import PipelineRunRequest
    from model_service.contracts.result import RunResult
    from model_service.providers.empaia.app_service.gateway import MutationGuard


pytestmark = pytest.mark.anyio

API_URL = "https://empaia.invalid/app-api"
PIPELINE = """
    inputs:
      slide: {type: slide}
      region_of_interest: {type: regions, required: false}
    parameters:
      stride_fraction: {default: 0.5}
    steps:
      - {step: tissue_otsu, from: {slide: slide}, keep_as: tissue}
      - {step: region_mask, from: {slide: slide, regions: region_of_interest}, keep_as: roi}
      - foreach: {step: tiles, from: {slide: slide, masks: [tissue, roi]}, tile_size: 64, mpp: 0.5, stride_fraction: {parameter: stride_fraction}}
        do: [{model: m1}]
        combine: {step: stitch}
        publish: heatmap
    providers:
      empaia:
        name: Test heatmap
        name_short: TestHM
        description: Finds things.
        modes:
          standalone: {parameters: [stride_fraction]}
          preprocessing:
        outputs:
          heatmap: {type: continuous_pixelmap}
"""


class AppService:
    """One EMPAIA job's App Service: what it answers and what it was told."""

    def __init__(self, slide: Path, mode: JobMode) -> None:
        self.slide = slide
        self.mode = mode
        self.configuration: dict[str, JsonValue] = {"aigopath_viewer": "{}"}
        self.inputs: dict[str, JsonValue] = {
            "stride_fraction": {"type": "float", "value": 1.0},
            "region_of_interest": {
                "upper_left": [0, 0],
                "width": 256,
                "height": 128,
            },
        }
        if mode is JobMode.PREPROCESSING:
            self.inputs = {}
        self.reads: list[str] = []
        self.progress: list[float] = []
        self.published: list[tuple[str, str]] = []
        self.finalized = False


class Gateway(StrictGateway):
    """The fake App Service through the gateway's SDK call families."""

    def __init__(self, service: AppService) -> None:
        self.service = service

    def set_before_mutation(self, callback: MutationGuard) -> None:
        self.guard = callback

    async def get_configuration(self) -> dict[str, JsonValue]:
        return dict(self.service.configuration)

    async def get_mode(self) -> JobMode:
        return self.service.mode

    async def get_input_data(self, name: str) -> JsonValue:
        self.service.reads.append(name)
        if name == "slide":
            return slide_info(256, 256, 4).model_dump(mode="json")
        return self.service.inputs[name]

    async def slide_path(self, name: str) -> Path | None:
        self.service.reads.append(f"{name} (path)")
        return self.service.slide

    async def slide_info(self, name: str) -> SlideInfo:
        self.service.reads.append(f"{name} (info)")
        return slide_info(256, 256, 4)

    async def publish_pixelmap(
        self, name: str, slide_id: str, tile_sets: tuple[Any, ...]
    ) -> None:
        await self.guard()
        assert tile_sets
        self.service.published.append((name, slide_id))

    async def report_progress(self, fraction: float) -> None:
        self.service.progress.append(fraction)

    async def finalize(self) -> None:
        await self.guard()
        self.service.finalized = True

    async def close(self) -> None:
        return None


class Runner:
    """The pipeline runner's dispatch: the replica core in this process."""

    def __init__(self, replica: PipelineReplica) -> None:
        self.replica = replica

    async def run_pipeline(self, request: PipelineRunRequest) -> RunResult:
        return await self.replica.run(request)


class Deployment:
    """The JES route, scheduler, worker and runner, over one fake App Service."""

    def __init__(self, root: Path, catalog: Catalog, service: AppService) -> None:
        def gateway(context: EmpaiaJobContext) -> Gateway:
            assert context.api_url == API_URL
            return Gateway(service)

        workspace = root / "workspace"
        self.repository = InMemoryExecutionRepository()
        self.adapter = EmpaiaProviderAdapter(
            gateway,
            allowed_api_urls=(API_URL,),
            registry=REGISTRY,
            workspace_root=workspace,
            catalog=lambda: catalog,
        )
        digest = resolve_run(catalog, "a1").model_digests["m1"]
        runner = Runner(
            PipelineReplica(
                ReplicaSettings(),
                models=lambda _id, _digest: FakeHandle(digest=digest),
                access={
                    "empaia": EmpaiaInputAccessFactory(gateway, workspace, REGISTRY)
                },
                progress_interval_seconds=0.001,
            )
        )
        self.scheduler = ExecutionScheduler(
            repository=self.repository,
            dispatch=runner,
            providers={"empaia": self.adapter},
            resolve_pipeline=lambda i, s: resolve_run(catalog, i, s),
            default_timeout=timedelta(hours=1),
            maximum_timeout=timedelta(hours=6),
            lease_duration=timedelta(seconds=300),
            poll_interval=0.5,
        )
        self.worker = ExecutionWorker(
            repository=self.repository,
            active_work=ActiveWorkRegistry(),
            providers={"empaia": self.adapter},
            dispatch=runner,
            owner="worker-1",
            lease_duration=timedelta(minutes=1),
        )

    async def client(self) -> AsyncIterator[AsyncClient]:
        app = FastAPI()
        install_error_handlers(app)
        app.include_router(create_router(self.scheduler))
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://model-service"
        ) as client:
            yield client


def job(job_id: str = "job-1") -> dict[str, str]:
    """What JES posts: the job's App API, ID and token."""
    token = jwt.encode(
        {"exp": time.time() + 3600}, "a-key-nobody-checks-in-this-test-1234"
    )
    return {"app_api": API_URL, "job_id": job_id, "access_token": token}


@pytest.fixture
def catalog(tmp_path: Path) -> Catalog:
    root = tmp_path / "catalog"
    write(root, "models/m1.yaml", model_file())
    write(root, "pipelines/a1.yaml", PIPELINE)
    write(
        root,
        "pipelines/plain.yaml",
        PIPELINE[: PIPELINE.index("    providers:")],
    )
    return load_catalog(root, registry=REGISTRY)


@pytest.fixture
def slide(tmp_path: Path) -> Path:
    (tmp_path / "slides").mkdir()
    return fake_slide(tmp_path / "slides" / "slide.tiff")


async def test_a_standalone_job_runs_the_pipeline_and_publishes_its_heatmap(
    tmp_path: Path, catalog: Catalog, slide: Path
) -> None:
    service = AppService(slide, JobMode.STANDALONE)
    deployment = Deployment(tmp_path, catalog, service)
    async for client in deployment.client():
        posted = await client.post("/v1/empaia/pipelines/a1", json=job())
        execution_id = posted.headers["location"].rsplit("/", 1)[1]
        stored = await deployment.repository.get(execution_id)

        assert await deployment.worker.run_once()
        assert await deployment.worker.run_once()
        status = (await client.get(f"/v1/empaia/executions/{execution_id}")).json()

    assert posted.status_code == 202
    assert status == {"status": "succeeded", "message": None}
    # Admission: the pipeline, resolved with the user's parameter, and typed inputs.
    assert stored.target.pipeline_id == "a1"
    assert stored.target.pipeline is not None
    assert step_option(stored.target.pipeline, 2, "stride_fraction") == 1.0
    assert stored.priority == Priority.HIGH
    state = EmpaiaInputState.model_validate(stored.invocation.input_access.state)
    assert state.inputs == {
        "slide": ComponentUse(use="wsi", options={}),
        "region_of_interest": ComponentUse(use="rectangle", options={}),
    }
    # The run: the slide linked, the rectangle made a region, progress reported.
    # The slide's info is read to publish.
    assert service.reads == [
        "stride_fraction",
        "slide (path)",
        "region_of_interest",
        "slide (info)",
    ]
    assert service.progress
    # Publication: the heatmap on the job's slide, then finalization.
    assert service.published == [("heatmap", SLIDE_ID)]
    assert service.finalized
    assert not (tmp_path / "workspace").exists() or not any(
        (tmp_path / "workspace").iterdir()
    )


async def test_a_preprocessing_job_gets_the_slide_alone(
    tmp_path: Path, catalog: Catalog, slide: Path
) -> None:
    service = AppService(slide, JobMode.PREPROCESSING)
    deployment = Deployment(tmp_path, catalog, service)
    async for client in deployment.client():
        posted = await client.post("/v1/empaia/pipelines/a1", json=job())
        execution_id = posted.headers["location"].rsplit("/", 1)[1]
        stored = await deployment.repository.get(execution_id)

    assert list(stored.invocation.inputs) == ["slide"]
    # No parameters: EMPAIA starts preprocessing alone, on the file's defaults.
    assert stored.target.pipeline is not None
    assert step_option(stored.target.pipeline, 2, "stride_fraction") == 0.5
    assert stored.priority == Priority.NORMAL
    assert service.reads == []


async def test_a_standalone_parameter_overrides_the_app_configuration(
    tmp_path: Path, catalog: Catalog, slide: Path
) -> None:
    service = AppService(slide, JobMode.STANDALONE)
    service.configuration["stride_fraction"] = 0.25
    deployment = Deployment(tmp_path, catalog, service)
    async for client in deployment.client():
        posted = await client.post("/v1/empaia/pipelines/a1", json=job())
        stored = await deployment.repository.get(
            posted.headers["location"].rsplit("/", 1)[1]
        )

    assert stored.target.pipeline is not None
    assert stored.target.pipeline["parameters"] == {"stride_fraction": 1.0}


async def test_the_app_configuration_overrides_the_default(
    tmp_path: Path, catalog: Catalog, slide: Path
) -> None:
    service = AppService(slide, JobMode.PREPROCESSING)
    service.configuration["stride_fraction"] = 0.25
    deployment = Deployment(tmp_path, catalog, service)
    async for client in deployment.client():
        posted = await client.post("/v1/empaia/pipelines/a1", json=job())
        stored = await deployment.repository.get(
            posted.headers["location"].rsplit("/", 1)[1]
        )

    assert stored.target.pipeline is not None
    assert stored.target.pipeline["parameters"] == {"stride_fraction": 0.25}
    assert step_option(stored.target.pipeline, 2, "stride_fraction") == 0.25


async def test_the_same_job_posted_twice_runs_once(
    tmp_path: Path, catalog: Catalog, slide: Path
) -> None:
    deployment = Deployment(tmp_path, catalog, AppService(slide, JobMode.PREPROCESSING))
    async for client in deployment.client():
        first = await client.post("/v1/empaia/pipelines/a1", json=job())
        again = await client.post("/v1/empaia/pipelines/a1", json=job())

    assert (first.status_code, again.status_code) == (202, 200)
    assert first.headers["location"] == again.headers["location"]


@pytest.mark.parametrize(
    ("pipeline_id", "status", "code"),
    [
        ("plain", 422, "invalid_request"),
        ("missing", 404, "unknown_pipeline"),
    ],
)
async def test_a_pipeline_not_offered_in_empaia_is_refused(
    tmp_path: Path,
    catalog: Catalog,
    slide: Path,
    pipeline_id: str,
    status: int,
    code: str,
) -> None:
    deployment = Deployment(tmp_path, catalog, AppService(slide, JobMode.STANDALONE))
    async for client in deployment.client():
        refused = await client.post(f"/v1/empaia/pipelines/{pipeline_id}", json=job())

    assert refused.status_code == status
    assert refused.json()["detail"]["code"] == code
