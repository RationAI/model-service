"""Fake model handles, and functions shaped like the catalog's models.

Each handle answers `infer(tile)` and `describe()` as a model host's handle
does. Outputs are exact functions of the tile, so a test can compute them
again from the slide; on `positional_slide` pixels they also say where the
tile came from. The embeddings have the catalog's lengths, 1280 and 1536, but
only their first `EMBEDDING_DIM` values vary; the rest are zeros, to keep
fixtures small.
"""

from __future__ import annotations

import asyncio
import zlib
from typing import TYPE_CHECKING

import numpy as np

from model_service.contracts.result import ModelRun


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from model_service.catalog.pipelines import ResolvedPipeline


EMBEDDING_DIM = 8
VIRCHOW2_DIM = 1280
PROV_GIGAPATH_DIM = 1536
FAKE_WEIGHTS = "/fake/weights"
TOGETHER_TIMEOUT = 5


def prostate_classifier_1(tile: np.ndarray) -> np.ndarray:
    """One score per tile: the red channel's mean over 255.

    Args:
        tile: uint8 `(3, 512, 512)`.

    Returns:
        float32 `(1, 1, 1)` in [0, 1].
    """
    score = tile[0].sum(dtype=np.int64) / (255 * tile[0].size)
    return np.full((1, 1, 1), score, np.float32)


def episeg_1(tile: np.ndarray) -> np.ndarray:
    """A score per pixel: its red value over 255.

    Args:
        tile: uint8 `(3, 1024, 1024)`.

    Returns:
        float32 `(1, 1024, 1024)` in [0, 1].
    """
    return (tile[0].astype(np.float32) / 255)[None]


def _channel_means(tile: np.ndarray, edge: int, dim: int) -> np.ndarray:
    """The centre `edge` pixels' mean per channel over 255, cycled to `dim` values.

    Args:
        tile: uint8 `(3, size, size)`.
        edge: Edge of the centre crop in pixels.
        dim: Values to give.

    Returns:
        float64 `(dim,)`; value d is the mean of channel `d % 3`.
    """
    start = (tile.shape[1] - edge) // 2
    centre = tile[:, start : start + edge, start : start + edge]
    means = centre.reshape(3, -1).sum(axis=1, dtype=np.int64) / (255 * edge * edge)
    return means[np.arange(dim) % 3]


def _zero_padded(features: np.ndarray, dim: int) -> np.ndarray:
    """Pad the last axis with zeros to `dim` values.

    Args:
        features: float32 with `EMBEDDING_DIM` values on the last axis.
        dim: The model's embedding length.

    Returns:
        float32 with `dim` values on the last axis.
    """
    padding = [(0, 0)] * (features.ndim - 1) + [(0, dim - features.shape[-1])]
    return np.pad(features, padding)


def virchow2(tile: np.ndarray) -> np.ndarray:
    """Two summaries: the tile's channel means, and the centre half's.

    Args:
        tile: uint8 `(3, 224, 224)`.

    Returns:
        float32 `(2, 1280)`, summaries `global` and `local_mean`; values from
        `EMBEDDING_DIM` on are zeros.
    """
    features = np.stack(
        [
            _channel_means(tile, 224, EMBEDDING_DIM),
            _channel_means(tile, 112, EMBEDDING_DIM),
        ]
    ).astype(np.float32)
    return _zero_padded(features, VIRCHOW2_DIM)


def prov_gigapath(tile: np.ndarray) -> np.ndarray:
    """One summary: the centre 224 pixels' channel means plus the index.

    The real encoder crops 256 px tiles to their centre 224 px.

    Args:
        tile: uint8 `(3, 256, 256)`.

    Returns:
        float32 `(1, 1536)`; values from `EMBEDDING_DIM` on are zeros.
    """
    features = _channel_means(tile, 224, EMBEDDING_DIM) + np.arange(EMBEDDING_DIM)
    return _zero_padded(features.astype(np.float32), PROV_GIGAPATH_DIM)[np.newaxis]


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


CATALOG_MODELS: Mapping[str, Callable[[np.ndarray], np.ndarray]] = {
    "prostate-classifier-1": prostate_classifier_1,
    "episeg-1": episeg_1,
    "virchow2": virchow2,
    "prov-gigapath": prov_gigapath,
}


def handles_for(resolved: ResolvedPipeline) -> dict[str, FakeHandle]:
    """A handle per model a resolved pipeline uses, matching its declarations.

    Args:
        resolved: The pipeline as the control plane resolved it.

    Returns:
        Handle by model ID, whose `describe()` passes the replica's checks.

    Raises:
        KeyError: If the pipeline uses a model without a function in
            `CATALOG_MODELS`.
    """
    return {
        model_id: FakeHandle(
            CATALOG_MODELS[model_id],
            digest,
        )
        for model_id, digest in resolved.model_digests.items()
    }
