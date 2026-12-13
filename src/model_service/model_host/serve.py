"""The Ray Serve wrapper of the host: `app` serves any model.

Every model deploys this one import path,
`model_service.model_host.serve:app`, with its resolved declaration in
`user_config` (see the package docstring for the whole contract). The
wrapper only adapts Serve to `ModelHost`:

- `reconfigure(user_config)` builds a new host, on start and on every
  `user_config` change;
- handle methods: `infer(value, digest)` and `describe()`;
- `GET /describe`: the same `describe()` reply, for people and scripts;
- `POST /`: the raw-inference route (`replies.py` holds its contract).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request, Response
from ray import serve

from model_service.contracts.result import ModelRun
from model_service.http.errors import ApiErrorCode, http_error
from model_service.model_host.deployment import DEPLOYMENT_NAME, host_config
from model_service.model_host.host import ModelHost
from model_service.model_host.replies import RawRequestError


if TYPE_CHECKING:
    import numpy as np


fastapi = FastAPI()


@serve.deployment(name=DEPLOYMENT_NAME)
@serve.ingress(fastapi)
class ModelDeployment:
    """One replica of a model, configured entirely by its `user_config`."""

    host: ModelHost

    def reconfigure(self, user_config: dict[str, Any]) -> None:
        """Build the host for the model in `user_config`.

        Args:
            user_config: `id`, `declaration`, and optionally `cache_root`.
        """
        model, cache_root = host_config(user_config)
        self.host = ModelHost(model, cache_root=cache_root)

    async def infer(self, value: np.ndarray, digest: str) -> np.ndarray:
        """Infer one tile's value; see `ModelHost.infer`.

        Args:
            value: What the model takes, e.g. a uint8 RGB tile.
            digest: The declaration the caller expects.

        Returns:
            The tile's output in its declared shape.
        """
        return await self.host.infer(value, digest)

    @fastapi.get("/describe")
    def describe(self) -> ModelRun:
        """What is running; see `ModelHost.describe`.

        It is a handle method for the pipeline runner and `GET /describe` on
        the model's route, so the execution providers are visible without Ray.

        Returns:
            The `digest`, `weights_revision` and `execution_providers`.
        """
        return self.host.describe()

    @fastapi.post("/")
    async def root(self, request: Request) -> Response:
        """The raw-inference route.

        Args:
            request: An LZ4-compressed input, e.g. a uint8 tile `(3, 512, 512)`,
                with its shape in `x-input-shape`.

        Returns:
            The LZ4-compressed float32 output, its shape in `x-output-shape`.

        Raises:
            HTTPException: 400 or 422 `invalid_request`, in the control
                plane's error envelope, for a request the route refuses.
        """
        try:
            reply = await self.host.raw(await request.body(), request.headers)
        except RawRequestError as error:
            raise http_error(
                error.status, ApiErrorCode.INVALID_REQUEST, str(error)
            ) from error
        return Response(
            content=reply.content, media_type=reply.media_type, headers=reply.headers
        )


app = ModelDeployment.bind()  # type: ignore[attr-defined]
