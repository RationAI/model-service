"""Check pipeline dispatch over HTTP: request shape and outcome classification."""

from __future__ import annotations

import json
import unittest
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import httpx

from model_service.contracts.failures import RunFailure
from model_service.contracts.invocation import (
    ExecutionContext,
    InputAccessContext,
    Invocation,
    SharedPathInput,
)
from model_service.contracts.pipeline_http import PipelineRunRequest
from model_service.contracts.result import RunResult, SharedArtifact
from model_service.control_plane.scheduler.dispatch import HTTPPipelineDispatch
from model_service.control_plane.scheduler.protocols import (
    ConfirmedRejectionError,
    UnknownOutcomeError,
)


if TYPE_CHECKING:
    from collections.abc import Callable


def respond(response: httpx.Response) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _request: response


def ready_then(
    handler: Callable[[httpx.Request], httpx.Response],
) -> Callable[[httpx.Request], httpx.Response]:
    """Answer the readiness check with 200 and pass the run to `handler`."""

    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/pipelines/ready":
            return httpx.Response(200, json={"ready": True})
        return handler(request)

    return answer


class HttpPipelineDispatchTests(unittest.IsolatedAsyncioTestCase):
    async def dispatch(
        self,
        handler: Callable[[httpx.Request], httpx.Response],
        context: ExecutionContext | None = None,
        *,
        ready: bool = True,
        deadline: timedelta = timedelta(minutes=1),
    ) -> RunResult:
        transport = httpx.MockTransport(ready_then(handler) if ready else handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await HTTPPipelineDispatch(
                client, origin="http://ray:8000/"
            ).run_pipeline(
                PipelineRunRequest(
                    invocation=Invocation(
                        inputs={"slide": SharedPathInput(path="slide.svs")},
                        parameters={"stride_fraction": 1.0},
                        input_access=InputAccessContext(
                            kind="shared_storage", state={"root": "/mnt/data"}
                        ),
                        deadline_at=datetime.now(UTC) + deadline,
                    ),
                    pipeline={"id": "prostate-heatmap", "digest": "abc"},
                    execution_context=context or ExecutionContext(),
                )
            )

    async def test_a_run_goes_to_the_runner_with_the_document_and_context(
        self,
    ) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200, json={"outputs": {"score": {"path": "/shared/score.json"}}}
            )

        result = await self.dispatch(
            handler,
            ExecutionContext(
                processing_attempt_id="attempt-1",
                execution_id="execution-1",
                protected_context={"credential": "secret"},
            ),
        )

        self.assertEqual(
            result, RunResult(outputs={"score": SharedArtifact("/shared/score.json")})
        )
        [request] = requests
        self.assertEqual(request.url, "http://ray:8000/pipelines/")
        body = json.loads(request.content)
        self.assertEqual(body["pipeline"], {"id": "prostate-heatmap", "digest": "abc"})
        self.assertEqual(body["invocation"]["inputs"]["slide"]["path"], "slide.svs")
        self.assertEqual(
            body["execution_context"],
            {
                "processing_attempt_id": "attempt-1",
                "execution_id": "execution-1",
                "protected_context": {"credential": "secret"},
            },
        )
        self.assertLessEqual(request.extensions["timeout"]["read"], 60)

    async def test_a_runner_that_is_not_ready_rejects_the_run_unsent(self) -> None:
        def down(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectTimeout("no replica", request=request)

        for name, handler in (
            ("no answer", down),
            ("not configured", respond(httpx.Response(503, json={}))),
        ):
            sent: list[httpx.Request] = []

            def record(
                request: httpx.Request,
                handler: Callable[[httpx.Request], httpx.Response] = handler,
                sent: list[httpx.Request] = sent,
            ) -> httpx.Response:
                sent.append(request)
                return handler(request)

            with self.subTest(name), self.assertRaises(ConfirmedRejectionError):
                await self.dispatch(record, ready=False)
            self.assertEqual([r.method for r in sent], ["GET"])

    async def test_ray_serves_own_503_is_a_confirmed_rejection(self) -> None:
        response = httpx.Response(503, text="queue full", headers={"retry-after": "7"})
        with self.assertRaises(ConfirmedRejectionError) as raised:
            await self.dispatch(respond(response))

        self.assertEqual(raised.exception.retry_after, timedelta(seconds=7))

    async def test_backpressure_is_a_confirmed_rejection(self) -> None:
        for headers, retry_after in (
            ({"retry-after": "7"}, timedelta(seconds=7)),
            ({"retry-after": "soon"}, None),
            ({}, None),
        ):
            response = httpx.Response(429, headers=headers)
            with self.subTest(headers=headers):
                with self.assertRaises(ConfirmedRejectionError) as raised:
                    await self.dispatch(respond(response))
                self.assertEqual(raised.exception.retry_after, retry_after)

    async def test_classified_failures_keep_the_safe_error(self) -> None:
        detail = {
            "code": "model_contract_mismatch",
            "message": "model changed",
            "retryable": False,
            "future_metadata": "ignored",
        }

        with self.assertRaises(RunFailure) as raised:
            await self.dispatch(
                lambda _r: httpx.Response(422, json={"detail": detail, "extra": 1})
            )

        self.assertEqual(raised.exception.code, "model_contract_mismatch")
        self.assertEqual(raised.exception.safe_message, "model changed")
        self.assertFalse(raised.exception.retryable)

    async def test_transport_errors_and_malformed_responses_are_unknown(self) -> None:
        def transport_error(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("lost", request=request)

        valid = {"code": "model_failed", "message": "failed", "retryable": True}
        bodies: list[object] = [[], "failure", {}, {"detail": None}]
        bodies.append({"detail": {**valid, "code": "not_a_failure_code"}})
        for name, values in (
            ("code", (None, "", 1)),
            ("message", (None, "", 1)),
            ("retryable", (None, "true", 0)),
        ):
            bodies.extend({"detail": {**valid, name: value}} for value in values)
        handlers: list[Callable[[httpx.Request], httpx.Response]] = [
            transport_error,
            lambda _r: httpx.Response(200, json={"outputs": {"x": {"kind": "?"}}}),
            *(respond(httpx.Response(503, json=body)) for body in bodies),
        ]
        for index, handler in enumerate(handlers):
            with self.subTest(index), self.assertRaises(UnknownOutcomeError):
                await self.dispatch(handler)

    async def test_a_timeout_past_the_deadline_is_the_deadline_not_unknown(
        self,
    ) -> None:
        def slow(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("deadline", request=request)

        with self.assertRaises(RunFailure) as raised:
            await self.dispatch(slow, deadline=timedelta(0))

        self.assertEqual(raised.exception.code, "run_deadline_exceeded")
        self.assertFalse(raised.exception.retryable)
