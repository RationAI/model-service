"""Check how the HTTP gateway classifies App Service failures, through loopback requests."""

from __future__ import annotations

import unittest

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer
from rationai.empaia.utils.scalar_output import PixelmapTile, PixelmapTileSet

from components import EmpaiaGatewayError, PrimitiveType
from components.providers.empaia.publishers.primitive import primitive_body
from model_service.providers.empaia.app_service.http import (
    HttpEmpaiaGateway,
)


SCORE = primitive_body("score", "job-1", "slide-1", PrimitiveType.FLOAT, 0.75)


async def no_guard() -> None:
    pass


class SdkGatewayContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_an_unusable_acknowledgment_of_an_output_is_outcome_unknown(
        self,
    ) -> None:
        answers = [
            web.json_response({}),
            web.json_response({"id": ""}),
            web.json_response({"id": 4}),
            web.json_response(None),
            # Not JSON at all.
            web.Response(text="private malformed response"),
        ]
        for answer in answers:
            with self.subTest(answer=answer.text):

                async def handle(
                    _request: web.Request, answer: web.Response = answer
                ) -> web.Response:
                    return answer

                app = web.Application()
                app.router.add_post("/v3/job/outputs/score", handle)
                async with TestServer(app) as server:
                    gateway = HttpEmpaiaGateway(
                        str(server.make_url("/")), "job", "token"
                    )
                    gateway.set_before_mutation(no_guard)
                    self.addAsyncCleanup(gateway.close)
                    with self.assertRaises(EmpaiaGatewayError) as raised:
                        await gateway.post_output("score", SCORE)
                    self.assertTrue(raised.exception.outcome_unknown)
                    self.assertFalse(raised.exception.retryable)
                    self.assertNotIn("private", raised.exception.safe_message)
                    await gateway.close()

    async def test_http_errors_preserve_read_and_mutation_classification(self) -> None:
        for status in (400, 401, 403, 404, 429, 500, 503):
            with self.subTest(status=status):
                received: list[str] = []

                async def handle(
                    request: web.Request,
                    received: list[str] = received,
                    status: int = status,
                ) -> web.Response:
                    received.append(request.method)
                    return web.Response(
                        status=status, text="private-token upstream detail"
                    )

                app = web.Application()
                app.router.add_route("*", "/{path:.*}", handle)
                async with TestServer(app) as server:
                    gateway = HttpEmpaiaGateway(
                        str(server.make_url("/")), "job", "token"
                    )
                    gateway.set_before_mutation(no_guard)
                    self.addAsyncCleanup(gateway.close)
                    for operation, mutation in (
                        (gateway.get_configuration, False),
                        (gateway.finalize, True),
                    ):
                        with self.assertRaises(EmpaiaGatewayError) as raised:
                            await operation()
                        transient = status == 429 or status >= 500
                        self.assertEqual(raised.exception.retryable, transient)
                        self.assertEqual(
                            raised.exception.outcome_unknown,
                            mutation and status >= 500,
                        )
                        self.assertNotIn("private", str(raised.exception))
                    await gateway.close()
                self.assertEqual(received, ["GET", "PUT"])

    async def test_a_pixelmap_keeps_the_class_of_a_throttle_and_a_guard_refusal(
        self,
    ) -> None:
        tiles = (
            PixelmapTileSet(
                0,
                256,
                256,
                0,
                0,
                0,
                0,
                (PixelmapTile(0, 0, np.zeros((256, 256), np.float32)),),
            ),
        )

        async def throttle(_request: web.Request) -> web.Response:
            return web.Response(status=429)

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", throttle)
        async with TestServer(app) as server:
            gateway = HttpEmpaiaGateway(str(server.make_url("/")), "job", "token")
            gateway.set_before_mutation(no_guard)
            self.addAsyncCleanup(gateway.close)
            with self.assertRaises(EmpaiaGatewayError) as raised:
                await gateway.publish_pixelmap("heatmap", "slide", tiles, ())
            self.assertTrue(raised.exception.retryable)
            self.assertFalse(raised.exception.outcome_unknown)

            refusal = RuntimeError("claim lost")

            async def refuse() -> None:
                raise refusal

            gateway.set_before_mutation(refuse)
            with self.assertRaises(RuntimeError) as refused:
                await gateway.publish_pixelmap("heatmap", "slide", tiles, ())
            self.assertIs(refused.exception, refusal)
