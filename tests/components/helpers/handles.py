"""Fake model handles.

Each handle answers `infer(tile)` and `describe()` as a model host's handle
does. Outputs are exact functions of the tile, so a test can compute them
again from the slide.
"""

from __future__ import annotations

import asyncio
import zlib
from typing import TYPE_CHECKING

import numpy as np

from model_service.contracts.result import ModelRun


if TYPE_CHECKING:
    from collections.abc import Callable


FAKE_WEIGHTS = "/fake/weights"
TOGETHER_TIMEOUT = 5


def brightness(tile: np.ndarray) -> np.ndarray:
    """One score per tile: its mean over 255.

    Args:
        tile: uint8 pixels of any shape.

    Returns:
        float32 `(1, 1, 1)` in [0, 1].
    """
    return np.full((1, 1, 1), tile.mean(dtype=np.float64) / 255, np.float32)


class FakeHandle:
    """A model's handle: a function of the tile, reporting what it runs.

    Options make it fail, stall, answer out of order or wait for company, so
    one class covers every runner test.

    Attributes:
        calls: Tiles asked for so far.
        peak: The most calls open at once.
        held: Set once a call is held, from call `held_from` on.
    """

    def __init__(
        self,
        compute: Callable[[np.ndarray], np.ndarray] = brightness,
        digest: str = "digest",
        weights_revision: str = FAKE_WEIGHTS,
        *,
        fail_at: int = 0,
        failures: int | None = None,
        held_from: int = 0,
        until: asyncio.Event | None = None,
        jitter: bool = False,
        together: int = 0,
    ) -> None:
        """Take the function, what `describe()` reports, and how to misbehave.

        Args:
            compute: Maps one tile to the model's output.
            digest: The declaration digest the pipeline was resolved with.
            weights_revision: The weights it reports running.
            fail_at: The first call number that raises `ConnectionError`; 0
                for none.
            failures: How many calls from `fail_at` on raise; `None` for
                every one.
            held_from: The first call number held until `until` is set, or
                for ever without it; 0 to hold none.
            until: What held calls wait for.
            jitter: Answer after a delay set by the tile, so answers come
                back out of order.
            together: Hold each call until this many are open at once, for
                at most `TOGETHER_TIMEOUT` seconds; 0 to answer at once.
        """
        self._compute = compute
        self._digest = digest
        self._weights_revision = weights_revision
        self._fail_at = fail_at
        self._failures = failures
        self._held_from, self._until = held_from, until
        self._jitter, self._together = jitter, together
        self._open = 0
        self._crowd = asyncio.Event()
        self.calls = 0
        self.peak = 0
        self.held = asyncio.Event()

    async def describe(self) -> ModelRun:
        """Say what this handle runs.

        Returns:
            The digest, weights and execution providers.
        """
        return ModelRun(
            digest=self._digest,
            weights_revision=self._weights_revision,
            execution_providers=["CPUExecutionProvider"],
        )

    async def infer(self, tile: np.ndarray) -> np.ndarray:
        """Infer one tile.

        Args:
            tile: What the model takes.

        Returns:
            The model's output.

        Raises:
            ConnectionError: On call number `fail_at` and, per `failures`,
                the ones after it.
        """
        self.calls += 1
        failing = self._fail_at and self.calls >= self._fail_at
        if failing and (
            self._failures is None or self.calls < self._fail_at + self._failures
        ):
            raise ConnectionError("replica died")
        if self._held_from and self.calls >= self._held_from:
            self.held.set()
            await (self._until or asyncio.Event()).wait()
        self._open += 1
        self.peak = max(self.peak, self._open)
        try:
            if self._open >= self._together:
                self._crowd.set()
            await asyncio.wait_for(self._crowd.wait(), TOGETHER_TIMEOUT)
            if self._jitter:
                await asyncio.sleep(zlib.crc32(tile.tobytes()) % 5 / 1000)
            return self._compute(tile)
        finally:
            self._open -= 1
