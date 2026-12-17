"""Model steps at run time: a model's handle per tile's value, with failure codes.

`RayModel` is the handle on the cluster: the model's Serve
application, called through `infer` and `describe`.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

from model_service.contracts.failures import FailureCode, RunFailure
from model_service.model_host.guards import (
    ModelInputError,
    ModelOutputError,
    ModelVersionError,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    from model_service.catalog.models import Model
    from model_service.contracts.result import ModelRun

logger = logging.getLogger(__name__)

ATTEMPTS = 3
"""Calls per tile before a failing model fails the run."""

BUSY_FIRST_WAIT_SECONDS = 0.5
BUSY_MAX_WAIT_SECONDS = 5.0
"""A busy model's wait before the next call doubles from the first up to this."""


class ModelNotReady(RuntimeError):
    """A model can't take the run now; the job goes back to the queue at no cost.

    No replica answered `describe()` in time, or the model's queue was full
    (Ray Serve's backpressure). During a run, `model_call` waits and retries a
    full queue instead.
    """

    def __init__(self, model_id: str, reason: str = "has no replica ready yet") -> None:
        """Name the model and why it can't take the run.

        Args:
            model_id: The model.
            reason: Why, after the model's name.
        """
        super().__init__(f"model {model_id!r} {reason}")
        self.model_id = model_id


class ModelHandle(Protocol):
    """A model as the runner calls it: the host's `infer(value)`."""

    async def infer(self, value: np.ndarray) -> np.ndarray:
        """Infer one tile's value.

        Args:
            value: What the model takes, e.g. a uint8 `(3, tile_size,
                tile_size)` tile.

        Returns:
            The tile's scores or embedding.
        """
        ...


class DescribedModel(ModelHandle, Protocol):
    """A model's handle that also says what it runs: the host's `describe()`."""

    async def describe(self) -> ModelRun:
        """Report what the replica runs.

        Returns:
            The `digest` (the declaration digest), `weights_revision` and
            `execution_providers`, which the run's result records.
        """
        ...


class RayModel:
    """A model's Ray Serve application handle, bound to the declaration a run expects."""

    def __init__(self, model_id: str, digest: str) -> None:
        """Look up the application named after the model.

        Args:
            model_id: The model ID, also its application's name.
            digest: The declaration the run was resolved with; every `infer`
                sends it, and the replica refuses a call it doesn't run.
        """
        from ray import serve

        self._model_id = model_id
        self._digest = digest
        self._handle = serve.get_app_handle(model_id)

    async def infer(self, value: np.ndarray) -> np.ndarray:
        """Infer one tile's value on the model.

        Args:
            value: What the model takes.

        Returns:
            The tile's output.

        Raises:
            ModelNotReady: The model's queue is full.
            ModelVersionError: The replica runs another declaration.
        """
        with self._busy_is_not_ready():
            return cast(
                "np.ndarray", await self._handle.infer.remote(value, self._digest)
            )

    async def describe(self) -> ModelRun:
        """Ask the model what it runs.

        Returns:
            Its `describe()` reply.

        Raises:
            ModelNotReady: The model's queue is full.
        """
        with self._busy_is_not_ready():
            return cast("ModelRun", await self._handle.describe.remote())

    @contextmanager
    def _busy_is_not_ready(self) -> Iterator[None]:
        """Turn Ray Serve's backpressure into `ModelNotReady`."""
        from ray.serve.exceptions import BackPressureError

        try:
            yield
        except BackPressureError as error:
            raise ModelNotReady(self._model_id, "is at capacity") from error


def model_call(
    model: Model,
    handle: ModelHandle,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> Callable[[np.ndarray], Awaitable[np.ndarray]]:
    """Turn a model and its handle into a function of values.

    Each tile is its own call, so the model batches tiles across runs. A
    failed call is retried, up to `ATTEMPTS` calls in all. A call the model
    refuses as busy waits and tries again, without using an attempt; the run's
    deadline ends the wait. The host checks
    every output against the declaration, and every call against the digest
    the handle carries, so no run mixes two versions of a model.

    Args:
        model: The model a step calls.
        handle: The model's handle.
        sleep: Waits the given seconds before a busy model is called again.

    Returns:
        A function from a batch of one value the model takes to the value it
        gives: its output, float32, in the declared shape.

    Raises:
        RunFailure: From the returned function: `model_failed` (retryable)
            when every attempt at a call fails, `model_contract_mismatch`
            (retryable) when the replica runs another declaration; not
            retryable, `invalid_model_output` when an output breaks the model's
            `output:` declaration and `run_internal_error` when the model
            refuses the value.
    """

    def invalid() -> RunFailure:
        """The failure of an output that breaks the model's declaration.

        Returns:
            `invalid_model_output`, not retryable.
        """
        return RunFailure(
            code=FailureCode.INVALID_MODEL_OUTPUT,
            safe_message=f"model {model.id!r} returned an invalid output",
            retryable=False,
        )

    async def request(value: np.ndarray) -> np.ndarray:
        """Call the handle, retrying a failed call and waiting out a busy model.

        Args:
            value: What the model takes.

        Returns:
            The handle's output.

        Raises:
            ModelInputError: At once, since a retry would break it again.
            ModelOutputError: At once, likewise.
            ModelVersionError: At once; the replica runs another declaration.
            Exception: The last attempt's failure.
        """
        busy_wait = BUSY_FIRST_WAIT_SECONDS
        attempt = 1
        while True:
            try:
                return await handle.infer(value)
            except ModelNotReady:
                await sleep(busy_wait)
                busy_wait = min(busy_wait * 2, BUSY_MAX_WAIT_SECONDS)
            except (ModelInputError, ModelOutputError, ModelVersionError):
                raise
            except Exception:
                if attempt == ATTEMPTS:
                    raise
                logger.warning(
                    "model %s call failed, retrying (attempt %d of %d)",
                    model.id,
                    attempt,
                    ATTEMPTS,
                    exc_info=True,
                )
                attempt += 1

    async def infer(value: np.ndarray) -> np.ndarray:
        """Infer one tile's value.

        Args:
            value: What the model takes.

        Returns:
            The output, as the host checked it.

        Raises:
            RunFailure: `model_failed` (retryable) when every attempt fails,
                `model_contract_mismatch` (retryable) when the replica runs
                another declaration, `invalid_model_output` when the output
                breaks the declaration, `run_internal_error` when the model
                refuses the value.
        """
        try:
            output = await request(value)
        except ModelOutputError as error:
            raise invalid() from error
        except ModelVersionError as error:
            raise RunFailure(
                code=FailureCode.MODEL_CONTRACT_MISMATCH,
                safe_message=(
                    f"model {model.id!r} changed to another declaration during the run"
                ),
                retryable=True,
            ) from error
        except ModelInputError as error:
            # The catalog checked the chain, so the runner built a wrong value.
            raise RunFailure(
                code=FailureCode.INTERNAL_ERROR,
                safe_message=f"model {model.id!r} refused the value it was given",
                retryable=False,
            ) from error
        except Exception as error:
            raise RunFailure(
                code=FailureCode.MODEL_FAILED,
                safe_message=f"model {model.id!r} request failed",
                retryable=True,
            ) from error
        return np.asarray(output)

    async def call(values: np.ndarray) -> np.ndarray:
        """Infer one tile's value; the runner maps one key at a time.

        Args:
            values: The value the model takes, as a batch of one.

        Returns:
            The model's output, float32, as a batch of one.
        """
        (value,) = values
        return (await infer(value))[np.newaxis]

    return call
