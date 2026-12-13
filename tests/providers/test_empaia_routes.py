"""The JES remote execution protocol at `/v1/empaia`."""

from __future__ import annotations

import unittest

from fastapi import Request
from httpx import ASGITransport, AsyncClient

from model_service.catalog import Catalog
from model_service.contracts.scheduling import (
    ExecutionError,
    ExecutionStatus,
    ExecutionView,
    PipelineScheduleRequest,
    ScheduleResult,
    UnknownExecutionError,
)
from model_service.http.auth import (
    Access,
    AuthenticationError,
    Authenticator,
    Principal,
)
from model_service.providers.empaia.jobs.routes import create_router
from tests.support.app import create_app


SUBMIT = "/v1/empaia/pipelines/prostate-heatmap"
TOKEN = "secret-job-token"
JOB = {
    "app_api": "https://app-service.example/v3/",
    "job_id": "job-1",
    "access_token": TOKEN,
}


def view(status: ExecutionStatus, **fields: object) -> ExecutionView:
    return ExecutionView(
        id="execution-1",
        pipeline_id="prostate-heatmap",
        models=["prostate-classifier-1"],
        pipeline_digest="digest",
        status=status,
        **fields,  # type: ignore[arg-type]
    )


class ScriptedScheduler:
    """Admits requests and answers status and cancellation from a fixed view."""

    def __init__(self, current: ExecutionView) -> None:
        self.current = current
        self.requests: list[PipelineScheduleRequest] = []
        self.cancelled: list[str] = []

    async def check_ready(self) -> None:
        return None

    async def schedule(self, request: PipelineScheduleRequest) -> ScheduleResult:
        self.requests.append(request)
        return ScheduleResult(self.current, created=True)

    async def get(self, execution_id: str) -> ExecutionView:
        if execution_id != self.current.id:
            raise UnknownExecutionError(execution_id)
        return self.current

    async def cancel(self, execution_id: str) -> ExecutionView:
        self.cancelled.append(execution_id)
        return await self.get(execution_id)


def client(scheduler: ScriptedScheduler) -> AsyncClient:
    app = create_app(
        scheduler,  # type: ignore[arg-type]
        catalog=lambda: Catalog(),
        provider_routes=[create_router],
    )
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://ms")


class EmpaiaRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_submission_runs_the_apps_pipeline(self) -> None:
        scheduler = ScriptedScheduler(view(ExecutionStatus.QUEUED))
        async with client(scheduler) as http:
            response = await http.post(SUBMIT, json=JOB)

        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(
            response.headers["location"], "/v1/empaia/executions/execution-1"
        )
        self.assertEqual(response.json(), {"status": "queued", "message": None})
        self.assertEqual(
            scheduler.requests,
            [
                PipelineScheduleRequest(
                    pipeline_id="prostate-heatmap",
                    provider="empaia",
                    body={
                        "installation_id": "https://app-service.example/v3",
                        "api_url": "https://app-service.example/v3/",
                        "job_id": "job-1",
                        "credential": TOKEN,
                    },
                )
            ],
        )

    async def test_an_invalid_body_is_rejected_without_echoing_the_token(self) -> None:
        scheduler = ScriptedScheduler(view(ExecutionStatus.QUEUED))
        async with client(scheduler) as http:
            invalid = await http.post(SUBMIT, json={**JOB, "job_id": ""})

        self.assertEqual(invalid.status_code, 422)
        self.assertNotIn(TOKEN, invalid.text)
        self.assertEqual(scheduler.requests, [])

    async def test_status_reports_a_failure_only_after_empaia_was_told(self) -> None:
        error = ExecutionError("model_failed", "the model failed")
        cases = [
            (view(ExecutionStatus.RUNNING), {"status": "running", "message": None}),
            (
                view(ExecutionStatus.SUCCEEDED),
                {"status": "succeeded", "message": None},
            ),
            (
                view(ExecutionStatus.FAILED, error=error, provider_pending=True),
                {"status": "running", "message": None},
            ),
            (
                view(ExecutionStatus.FAILED, error=error),
                {"status": "failed", "message": "the model failed"},
            ),
            (
                view(ExecutionStatus.CANCELLED, provider_pending=True),
                {"status": "running", "message": None},
            ),
            (
                view(ExecutionStatus.CANCELLED),
                {"status": "cancelled", "message": None},
            ),
        ]
        for current, expected in cases:
            with self.subTest(status=current.status, pending=current.provider_pending):
                async with client(ScriptedScheduler(current)) as http:
                    response = await http.get("/v1/empaia/executions/execution-1")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), expected)

    async def test_delete_cancels_and_unknown_executions_are_404(self) -> None:
        scheduler = ScriptedScheduler(view(ExecutionStatus.CANCELLED))
        async with client(scheduler) as http:
            cancelled = await http.delete("/v1/empaia/executions/execution-1")
            unknown_get = await http.get("/v1/empaia/executions/other")
            unknown_delete = await http.delete("/v1/empaia/executions/other")

        self.assertEqual(cancelled.json(), {"status": "cancelled", "message": None})
        self.assertEqual(scheduler.cancelled, ["execution-1", "other"])
        self.assertEqual(unknown_get.status_code, 404)
        self.assertEqual(unknown_delete.status_code, 404)

    async def test_the_empaia_routes_have_their_own_access(self) -> None:
        class Nobody(Authenticator):
            async def authenticate(self, request: Request) -> Principal:
                raise AuthenticationError

        app = create_app(
            ScriptedScheduler(view(ExecutionStatus.QUEUED)),  # type: ignore[arg-type]
            catalog=lambda: Catalog(),
            access=Access(authenticator=Nobody()),
            provider_routes=[create_router],
        )
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://ms"
        ) as http:
            empaia = await http.get("/v1/empaia/executions/execution-1")
            public = await http.get("/v1/executions/execution-1")

        self.assertEqual(empaia.status_code, 200)
        self.assertEqual(public.status_code, 401)
