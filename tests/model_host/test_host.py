"""The model host core through `infer`, `describe` and the raw reply.

Built from a declaration, on stand-in ONNX graphs.
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import TYPE_CHECKING, Any, ClassVar

import lz4.frame
import numpy as np
import pytest

from components import Loader, Runtime, Transform, Value
from model_service.catalog.models import resolve_model
from model_service.contracts.result import ModelRun
from model_service.model_host.guards import (
    ModelInputError,
    ModelOutputError,
    ModelVersionError,
)
from model_service.model_host.host import ModelHost
from model_service.model_host.replies import RawRequestError
from model_service.registry import Registry, default_registry
from tests.support import onnx_graphs


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from components import BatchFunction, RuntimeContext


TILE = 8


class Recording(Runtime):
    """Test runtime: scores tiles by mean brightness and records batch sizes."""

    name = "recording"
    batches: ClassVar[list[int]] = []

    def load(self, path: Path, context: RuntimeContext) -> BatchFunction:
        def run(tiles: np.ndarray) -> np.ndarray:
            Recording.batches.append(len(tiles))
            means = tiles.reshape(len(tiles), -1).mean(axis=1, dtype=np.float32)
            return (means / 255)[:, np.newaxis]

        return run


class Downloading(Loader):
    """Test loader: writes the weights into the download folder it is given."""

    name = "downloading"
    fetched: ClassVar[list[Path]] = []

    def fetch(self, cache_dir: Path) -> Path:
        weights = cache_dir / "weights.bin"
        weights.write_bytes(b"weights")
        Downloading.fetched.append(weights)
        return weights

    def revision(self) -> str:
        return "downloaded"


class Logits(Runtime):
    """Test runtime: three logits per tile, `(tiles, 3)`."""

    name = "logits"

    def load(self, path: Path, context: RuntimeContext) -> BatchFunction:
        return lambda tiles: np.zeros((len(tiles), 3), np.float32)


class Wide(Runtime):
    """Test runtime: one float64 score map of one cell per tile."""

    name = "wide"

    def load(self, path: Path, context: RuntimeContext) -> BatchFunction:
        return lambda tiles: np.full((len(tiles), 1, 1, 1), 0.5, np.float64)


class FirstClass(Transform):
    """Test transform: the first class of a `(classes, 1, 1)` score map."""

    name = "first_class"
    takes: ClassVar[Value] = Value(type=None, dtype="float32", shape=("c", 1, 1))
    gives: ClassVar[Value] = Value(type=None, dtype="float32", shape=(1, 1, 1))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return values[:, :1]


COMPONENTS = [*default_registry(), Recording, Downloading, Logits, Wide, FirstClass]
REGISTRY = Registry({(c.kind, c.name): c for c in COMPONENTS})


def declaration(weights: Path, **blocks: Any) -> dict[str, Any]:
    return {
        "loader": {"use": "local", "path": str(weights)},
        "runtime": {"use": "onnx"},
        "post": [{"use": "class_scores"}],
        "input": {"type": "image", "shape": [3, TILE, TILE], "mpp": 0.5},
        "output": {"type": "scores", "shape": [1, 1, 1], "range": [0, 1]},
        "batching": {"max_size": 4, "wait_s": 0.01},
        "resources": {"memory_gib": 1},
    } | blocks


def host(document: dict[str, Any], cache_root: Path) -> ModelHost:
    model = resolve_model("m1", document, REGISTRY)
    return ModelHost(model, cache_root=cache_root)


def tiles(count: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return list(rng.integers(0, 256, (count, 3, TILE, TILE), dtype=np.uint8))


def sigmoid_scores(batch: list[np.ndarray]) -> np.ndarray:
    means = np.array([t.mean() for t in batch]) / 255
    return 1 / (1 + np.exp(-(8 * means - 4)))


def run(served: ModelHost, use: Callable[[ModelHost], Any]) -> Any:
    async def scenario() -> Any:
        return await use(served)

    return asyncio.run(scenario())


def test_infer_scores_each_tile_whether_batched_or_alone(tmp_path: Path) -> None:
    # Unusual tensor names: the runtime reads them from the graph.
    graph = onnx_graphs.scores(
        tmp_path / "m.onnx", input_name="pixel_values", output_name="probs"
    )
    batch = tiles(6)

    async def use(served: ModelHost) -> tuple[list[Any], list[Any]]:
        together = await asyncio.gather(*(served.infer(t) for t in batch))
        alone = [await served.infer(t) for t in batch]
        return list(together), alone

    together, alone = run(host(declaration(graph), tmp_path), use)

    assert all(s.shape == (1, 1, 1) and s.dtype == np.float32 for s in together)
    np.testing.assert_allclose(np.ravel(together), sigmoid_scores(batch), rtol=1e-6)
    assert [s.tobytes() for s in together] == [s.tobytes() for s in alone]


def test_concurrent_tiles_are_batched_up_to_the_declared_size(
    tmp_path: Path,
) -> None:
    document = declaration(
        tmp_path / "unused",
        runtime={"use": "recording"},
        batching={"max_size": 4, "wait_s": 0.05},
    )
    Recording.batches.clear()

    async def use(served: ModelHost) -> None:
        await asyncio.gather(*(served.infer(t) for t in tiles(10)))

    run(host(document, tmp_path), use)

    assert Recording.batches == [4, 4, 2]


def test_downloaded_weights_are_removed_once_the_runtime_is_loaded(
    tmp_path: Path,
) -> None:
    document = declaration(
        tmp_path / "unused",
        loader={"use": "downloading"},
        runtime={"use": "recording"},
    )
    Downloading.fetched.clear()

    host(document, tmp_path)

    [weights] = Downloading.fetched
    assert not weights.parent.exists()


def test_describe_names_the_digest_weights_and_active_providers(
    tmp_path: Path,
) -> None:
    graph = onnx_graphs.scores(tmp_path / "m.onnx")
    document = declaration(graph, runtime={"use": "onnx", "tensorrt": True})

    described = host(document, tmp_path / "cache").describe()

    digest = resolve_model("m1", document).digest
    assert described == ModelRun(
        digest=digest,
        weights_revision=str(graph),
        # TensorRT and CUDA were asked for; this machine falls back to the CPU.
        execution_providers=["CPUExecutionProvider"],
    )
    assert (tmp_path / "cache" / "m1" / digest[:12]).is_dir()


def test_building_logs_what_runs_and_warns_when_tensorrt_fell_back(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    graph = onnx_graphs.scores(tmp_path / "m.onnx")
    document = declaration(graph, runtime={"use": "onnx", "tensorrt": True})

    with caplog.at_level(logging.INFO, logger="model_service"):
        host(document, tmp_path / "cache")

    digest = resolve_model("m1", document).digest
    built = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        digest in m and str(graph) in m and "CPUExecutionProvider" in m for m in built
    ), built
    assert any("TensorrtExecutionProvider" in m for m in warnings), warnings


def test_a_runtime_without_tensorrt_builds_without_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    graph = onnx_graphs.scores(tmp_path / "m.onnx")

    with caplog.at_level(logging.INFO, logger="model_service"):
        host(declaration(graph), tmp_path / "cache")

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_call_expecting_another_declaration_is_refused(tmp_path: Path) -> None:
    # Ray replaces a replica's host when its declaration changes; a run's
    # later tiles still carry the digest the run was resolved with.
    before = host(declaration(onnx_graphs.scores(tmp_path / "a.onnx")), tmp_path)
    after = host(
        declaration(
            onnx_graphs.scores(tmp_path / "b.onnx"),
            batching={"max_size": 2, "wait_s": 0.01},
        ),
        tmp_path,
    )
    tile = tiles(1)[0]

    run(before, lambda s: s.infer(tile, before.model.digest))
    with pytest.raises(ModelVersionError):
        run(after, lambda s: s.infer(tile, before.model.digest))
    # The raw route carries no digest, so it isn't checked.
    run(after, lambda s: s.infer(tile))


def raw(served: ModelHost, body: bytes, headers: dict[str, str]) -> Any:
    return run(served, lambda s: s.raw(body, headers))


def tile_request(tile: np.ndarray) -> tuple[bytes, dict[str, str]]:
    shape = ",".join(map(str, tile.shape))
    return lz4.frame.compress(np.ascontiguousarray(tile)), {"x-input-shape": shape}


def test_a_raw_reply_is_the_float32_output_as_lz4_with_its_shape(
    tmp_path: Path,
) -> None:
    graph = onnx_graphs.scores(tmp_path / "m.onnx")
    tile = tiles(1)[0]
    served = host(declaration(graph), tmp_path)

    reply = raw(served, *tile_request(tile))

    scores = np.frombuffer(lz4.frame.decompress(reply.content), np.float32)
    assert reply.media_type == "application/octet-stream"
    assert reply.headers == {"x-output-shape": "1,1,1"}
    np.testing.assert_array_equal(scores, run(served, lambda s: s.infer(tile)).ravel())


@pytest.mark.parametrize(
    ("headers", "body", "status"),
    [
        ({}, None, 400),
        ({"x-input-shape": "(3, 8, 8)"}, None, 400),
        ({"x-input-shape": "3,8,4"}, None, 422),
        ({"x-input-shape": "8,8,3"}, None, 422),
        ({"x-input-shape": "3,8,8"}, b"not lz4", 422),
        ({"x-input-shape": "3,8,8"}, lz4.frame.compress(bytes(3 * 8 * 7)), 422),
        ({"x-input-shape": "3,8,8"}, lz4.frame.compress(bytes(3 * 8 * 9)), 422),
        ({"x-input-shape": "3,8,8"}, lz4.frame.compress(bytes(3 * 8 * 8)) + b"x", 422),
    ],
    ids=[
        "no shape",
        "a shape that is no list of integers",
        "another shape",
        "channels last",
        "no LZ4 frame",
        "too few bytes",
        "too many bytes",
        "bytes after the frame",
    ],
)
def test_a_raw_request_that_is_not_the_declared_input_is_refused(
    tmp_path: Path, headers: dict[str, str], body: bytes | None, status: int
) -> None:
    served = host(declaration(onnx_graphs.scores(tmp_path / "m.onnx")), tmp_path)
    sent = body if body is not None else tile_request(tiles(1)[0])[0]

    with pytest.raises(RawRequestError) as raised:
        raw(served, sent, headers)

    assert raised.value.status == status


@pytest.mark.parametrize(
    ("graph", "blocks", "error"),
    [
        (
            {"sigmoid": False, "shift": 2},
            {},
            r"returned \d+\.\d+, outside the declared range \[0\.0, 1\.0\]. "
            r"Hint: a graph that returns logits needs a sigmoid or softmax",
        ),
        (
            {"sigmoid": False, "shift": math.inf},
            {},
            "returned a value that is not finite",
        ),
        (
            {},
            {"post": [], "output": {"type": "scores", "shape": [1, 2, 2]}},
            r"returned \(1,\) scores per tile, declared \(1, 2, 2\)",
        ),
    ],
    ids=["logits", "infinite", "shape"],
)
def test_an_output_that_breaks_its_declaration_fails_the_request(
    tmp_path: Path, graph: dict[str, Any], blocks: dict[str, Any], error: str
) -> None:
    document = declaration(onnx_graphs.scores(tmp_path / "m.onnx", **graph), **blocks)

    with pytest.raises(ModelOutputError, match=f"^m1 {error}"):
        run(host(document, tmp_path), lambda s: s.infer(tiles(1)[0]))


def test_an_output_that_is_not_float32_fails_the_request(tmp_path: Path) -> None:
    document = declaration(tmp_path / "unused", runtime={"use": "wide"}, post=[])

    with pytest.raises(
        ModelOutputError, match=r"^m1 returned float64, but every model output"
    ):
        run(host(document, tmp_path), lambda s: s.infer(tiles(1)[0]))


def test_weights_output_the_first_post_transform_does_not_take_fails_the_request(
    tmp_path: Path,
) -> None:
    document = declaration(
        tmp_path / "unused",
        runtime={"use": "logits"},
        post=[{"use": "first_class"}],
        output={"type": "scores", "shape": [1, 1, 1]},
    )

    with pytest.raises(
        ModelOutputError,
        match=r"^m1 returned float32\[3\] per tile from the weights, but "
        r"`first_class` at post\[0\] takes float32\[c,1,1\]",
    ):
        run(host(document, tmp_path), lambda s: s.infer(tiles(1)[0]))


def test_an_embedding_of_another_length_than_declared_fails_the_request(
    tmp_path: Path,
) -> None:
    document = declaration(
        onnx_graphs.scores(tmp_path / "m.onnx"),
        post=[],
        output={"type": "embedding", "summaries": ["tile"], "shape": [1, 2]},
    )

    with pytest.raises(
        ModelOutputError,
        match=r"^m1 returned \(1,\) features per tile, declared \(1, 2\) for "
        r"summaries",
    ):
        run(host(document, tmp_path), lambda s: s.infer(tiles(1)[0]))


@pytest.mark.parametrize(
    "tile",
    [
        np.zeros((3, TILE, TILE), np.float32),
        np.zeros((TILE, TILE, 3), np.uint8),
        [[0]],
    ],
    ids=["float", "channels-last", "list"],
)
def test_a_tile_of_another_dtype_or_shape_is_refused(tmp_path: Path, tile: Any) -> None:
    served = host(declaration(onnx_graphs.scores(tmp_path / "m.onnx")), tmp_path)

    with pytest.raises(
        ModelInputError,
        match=r"^m1 takes image uint8\[3,8,8\] at 0.5 mpp per tile, got ",
    ):
        run(served, lambda s: s.infer(tile))


def head(tmp_path: Path) -> ModelHost:
    weight = np.array([[1.0, -1.0], [0.0, 0.0], [0.5, 0.5]], np.float32)
    graph = onnx_graphs.linear_head(tmp_path / "head.onnx", weight, np.zeros(2))
    document = declaration(
        graph,
        input={"type": "embedding", "shape": [3]},
        output={"type": "scores", "shape": [2, 1, 1], "range": [0, 1]},
    )
    return ModelHost(resolve_model("head", document, REGISTRY), cache_root=tmp_path)


def test_a_head_infers_the_value_its_model_gives(tmp_path: Path) -> None:
    features = np.array([2.0, 7.0, 0.0], np.float32)

    scores = run(head(tmp_path), lambda s: s.infer(features))

    expected = np.exp([2.0, -2.0]) / np.exp([2.0, -2.0]).sum()
    np.testing.assert_allclose(scores.ravel(), expected, rtol=1e-6)
    assert scores.shape == (2, 1, 1)


def test_a_heads_raw_request_is_its_value(tmp_path: Path) -> None:

    features = np.array([2.0, 7.0, 0.0], np.float32)
    served = head(tmp_path)

    reply = raw(served, *tile_request(features))

    scores = np.frombuffer(lz4.frame.decompress(reply.content), np.float32)
    np.testing.assert_allclose(scores, run(served, lambda s: s.infer(features)).ravel())
