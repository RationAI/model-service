"""The pipeline runner core: progress, failures, gathers' results, the output file.

Most tests resolve a small pipeline over `fake_slide()` (256 x 256 px at 0.5
µm/px, a pink disc on glass) read as 64 px tiles with stride 32: a 7 x 7 grid.
What a failed or cancelled run leaves on shared storage is the replica's, in
`test_replica.py`.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

import numpy as np
import pytest
from ratiopath.openslide import OpenSlide
from shapely import box

from components import InvalidInvocation
from components.value_types import regions
from components.value_types import scores as score_grid
from components.value_types import table as embedding_table
from components.value_types import value as value_file
from model_service.contracts.failures import RunFailure
from model_service.model_host.guards import (
    ModelInputError,
    ModelOutputError,
    ModelVersionError,
)
from model_service.pipeline_runner import Concurrency, run_pipeline
from model_service.pipeline_runner.models import (
    BUSY_FIRST_WAIT_SECONDS,
    ModelNotReady,
    model_call,
)
from tests.components.helpers import (
    FakeHandle,
    corner,
    fake_slide,
    mask_file,
    positional_slide,
)
from tests.components.helpers.handles import brightness
from tests.support.pipeline_catalog import (
    SLIDE,
    TISSUE,
    loop,
    model_file,
    resolve,
    run,
)


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from model_service.catalog.pipelines import ResolvedPipeline


KEYS = 49
HEATMAP = loop(
    "tile_size: 64, mpp: 0.5", "{model: m1}", "stitch", keys="publish: heatmap"
)


def heatmap(tmp_path: Path, steps: str = HEATMAP) -> ResolvedPipeline:
    return resolve(tmp_path / "catalog", steps, {"m1": model_file()})


def cascade(tags: str, log: Path) -> str:
    """Stages that each tile where the one before found something, ending in `map`."""
    steps = []
    for i, tag in enumerate(tags):
        last = i == len(tags) - 1
        steps.append(
            loop(
                "tile_size: 200, mpp: 0.475, stride_fraction: 0.5",
                f"{{model: {tag}}}",
                f"logged_stitch, log: '{log}', tag: {tag}",
                masks=",".join(f"found_{t}" for t in tags[:i]),
                keys="publish: map" if last else f"keep_as: scores_{tag}",
            )
        )
        if not last:
            steps.append(
                f"{{step: threshold, from: {{scores: scores_{tag}}}, "
                f"at_least: 0.0, keep_as: found_{tag}}}"
            )
    return ", ".join(steps)


@pytest.fixture
def slide(tmp_path: Path) -> Path:
    return fake_slide(tmp_path / "slide.tiff")


@pytest.fixture
def out(tmp_path: Path) -> Path:
    directory = tmp_path / "out"
    directory.mkdir()
    return directory


def test_progress_is_the_share_of_keys_done_skipped_tiles_included(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    model = FakeHandle()
    progress: list[float] = []

    run(
        heatmap(
            tmp_path,
            f"{TISSUE}, "
            + loop(
                "tile_size: 64, mpp: 0.5",
                "{model: m1}",
                "stitch",
                masks="tissue",
                keys="publish: heatmap",
            ),
        ),
        {"slide": slide},
        out / "heatmap",
        {"m1": model},
        concurrency=Concurrency(in_flight=1),
        report_progress=progress.append,
    )

    assert 0 < model.calls < KEYS
    assert progress == [i / KEYS for i in range(1, KEYS + 1)]


def test_progress_counts_every_key_of_a_stage_whose_tiles_are_all_dropped(
    tmp_path: Path,
) -> None:
    small = positional_slide(
        tmp_path / "small.tiff", size=(2048, 1536), downsamples=(1, 4), mpp=0.25
    )
    resolved = resolve(
        tmp_path / "catalog",
        loop(
            "tile_size: 256, mpp: 0.25, stride_fraction: 1.0",
            "{model: segmenter}",
            "stitch",
            keys="keep_as: found_map",
        )
        + ", {step: threshold, from: {scores: found_map}, keep_as: found}, "
        + loop(
            "tile_size: 128, mpp: 0.25, stride_fraction: 1.0",
            "{model: grader}",
            "stack",
            masks="found",
            keys="publish: corners",
        ),
        {
            "segmenter": model_file(
                256, 0.25, output="type: scores, shape: [1, 256, 256]"
            ),
            "grader": model_file(
                128, 0.25, output="type: embedding, summaries: [corner], shape: [1, 2]"
            ),
        },
    )
    reports: list[float] = []

    written = run(
        resolved,
        {"slide": small},
        tmp_path / "corners",
        {
            "segmenter": FakeHandle(lambda _: np.zeros((1, 256, 256), np.float32)),
            "grader": FakeHandle(lambda tile: corner(tile)[np.newaxis]),
        },
        report_progress=reports.append,
    )

    # Nothing was found, so no tile was read; the header still names the producer.
    table = embedding_table.read(written["corners"])
    assert len(table.coordinates) == 0
    assert table.header.model_id == "grader"
    first_stage, second_stage = 8 * 6, 16 * 12
    assert len(reports) == first_stage + second_stage
    assert reports == sorted(reports)
    assert reports[-1] == 1.0


def test_inputs_are_read_under_the_names_the_file_gives_them(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    regions_file = out / "where.geojson"
    regions.write(regions_file, (regions.Region("one", box(0, 0, 70, 70)),))
    resolved = resolve(
        tmp_path / "catalog",
        "{step: region_mask, from: {slide: wsi, regions: where}, keep_as: area}, "
        + loop(
            "tile_size: 64, mpp: 0.5",
            "{model: m1}",
            "stitch",
            masks="area",
            slide="wsi",
            keys="publish: heatmap",
        ),
        {"m1": model_file()},
        inputs="wsi: {type: slide}, where: {type: regions, required: false}",
    )

    def tiles_read(inputs: dict[str, Path]) -> int:
        model = FakeHandle()
        run(resolved, inputs, out / f"run-{len(inputs)}", {"m1": model})
        return model.calls

    # Tiles start every 32 px: the 70 px region reaches 3 columns and 3 rows.
    assert tiles_read({"wsi": slide, "where": regions_file}) == 9
    assert tiles_read({"wsi": slide}) == KEYS


def test_the_published_value_is_written_when_its_stage_ends_and_later_stages_still_run(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = resolve(
        tmp_path / "catalog",
        loop(
            "tile_size: 64, mpp: 0.5",
            "{model: first}",
            "stitch",
            keys="publish: first_map, keep_as: scores",
        )
        + ", {step: threshold, from: {scores: scores}, at_least: 0.0, keep_as: found}, "
        + loop(
            "tile_size: 64, mpp: 0.5",
            "{model: second}",
            "stitch",
            masks="found",
        ),
        {"first": model_file(), "second": model_file()},
    )
    second = FakeHandle()

    written = run(
        resolved,
        {"slide": slide},
        out / "first_map",
        {"first": FakeHandle(), "second": second},
    )

    assert second.calls == KEYS
    assert score_grid.read(written["first_map"]).scored.all()


def test_a_run_keeps_a_full_model_batch_in_flight(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = heatmap(tmp_path)
    batch = resolved.pipeline.models["m1"].batching.max_size
    # Each call waits until a whole batch is open, so fewer in flight times out.
    model = FakeHandle(together=batch)

    run(
        resolved,
        {"slide": slide},
        out / "heatmap",
        {"m1": model},
        concurrency=Concurrency(in_flight=1),
    )

    assert model.peak == batch


def test_stacked_embeddings_come_out_in_key_order_whatever_order_they_finish(
    tmp_path: Path, pyramid: Path
) -> None:
    resolved = resolve(
        tmp_path / "catalog",
        f"{TISSUE}, "
        + loop(
            "tile_size: 200, mpp: 0.475, stride_fraction: 0.5",
            "{model: encoder}",
            "stack",
            masks="tissue",
            keys="publish: embeddings",
        ),
        {
            "encoder": model_file(
                200,
                0.475,
                output="type: embedding, summaries: [global, local], shape: [2, 2]",
            )
        },
    )

    def two_summaries(tile: np.ndarray) -> np.ndarray:
        return np.stack([corner(tile), corner(tile) + 1])

    table = embedding_table.read(
        run(
            resolved,
            {"slide": pyramid},
            tmp_path / "embeddings",
            {"encoder": FakeHandle(two_summaries, jitter=True)},
            concurrency=Concurrency(2, 16),
        )["embeddings"]
    )

    rows = [(int(c[0]), int(c[1])) for c in table.coordinates]
    assert rows == sorted(rows, key=lambda xy: (xy[1], xy[0]))
    # Level 1 is 1600 x 1200: 15 x 11 tiles of 200 every 100; glass is skipped.
    assert 0 < len(rows) < 15 * 11
    # Each row is the model's answer to the tile at its own coordinates.
    with OpenSlide(pyramid) as opened:
        first = [
            corner(opened.read_tile(x, y, 200, 200, 1).transpose(2, 0, 1))
            for x, y in rows
        ]
    np.testing.assert_array_equal(table.features[:, 0], first)
    np.testing.assert_array_equal(table.features[:, 1], table.features[:, 0] + 1)
    header = table.header
    assert (header.model_id, header.summary_names) == ("encoder", ("global", "local"))
    assert (header.slide_level, header.slide_width, header.slide_height) == (
        1,
        1600,
        1200,
    )
    assert (header.model_mpp, header.tile_size, header.stride) == (0.475, 200, 100)
    assert header.level_downsample == 1.9


def test_a_gathers_result_is_released_once_its_last_reader_is_done(
    tmp_path: Path, pyramid: Path
) -> None:
    log = tmp_path / "log"

    def model(tag: str) -> FakeHandle:
        def compute(tile: np.ndarray) -> np.ndarray:
            with log.open("a") as lines:
                lines.write(f"model {tag}\n")
            return tile[:1].astype(np.float32)

        return FakeHandle(compute)

    resolved = resolve(
        tmp_path / "catalog",
        cascade("abc", log),
        {
            tag: model_file(200, 0.475, output="type: scores, shape: [1, 200, 200]")
            for tag in "abc"
        },
    )

    run(
        resolved,
        {"slide": pyramid},
        tmp_path / "map",
        {tag: model(tag) for tag in "abc"},
    )

    lines = log.read_text().splitlines()
    events = [line for i, line in enumerate(lines) if i == 0 or line != lines[i - 1]]
    assert events == [
        "a open",
        "model a",
        "a close",
        "a release",
        "b open",
        "model b",
        "b close",
        "b release",
        "c open",
        "model c",
        "c close",
        "c release",
    ]


@pytest.mark.parametrize("ending", ["failure", "cancellation"])
def test_a_run_that_stops_in_its_second_stage_releases_every_gather_it_opened(
    tmp_path: Path, pyramid: Path, ending: str
) -> None:
    log = tmp_path / "log"
    resolved = resolve(
        tmp_path / "catalog",
        cascade("ab", log),
        {
            tag: model_file(200, 0.475, output="type: scores, shape: [1, 200, 200]")
            for tag in "ab"
        },
    )
    first = FakeHandle(lambda tile: tile[:1].astype(np.float32))
    fail_at, held_from = (3, 0) if ending == "failure" else (0, 3)
    second = FakeHandle(
        lambda tile: tile[:1].astype(np.float32), fail_at=fail_at, held_from=held_from
    )

    async def stopped() -> None:
        task = asyncio.create_task(
            run_pipeline(
                resolved.pipeline,
                {"slide": pyramid},
                tmp_path / "map",
                {"a": first, "b": second},
            )
        )
        if ending == "cancellation":
            await asyncio.wait_for(second.held.wait(), 30)
            task.cancel()
        await task

    with pytest.raises((RunFailure, asyncio.CancelledError)):
        asyncio.run(stopped())

    lines = log.read_text().splitlines()
    assert {"a release", "b release"} <= set(lines)
    assert not (tmp_path / "map").exists()


def test_a_model_free_pipeline_runs_without_handles(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = resolve(
        tmp_path / "catalog",
        loop(
            "tile_size: 64, mpp: 0.5",
            "{step: mean_intensity}",
            "stitch",
            keys="publish: heatmap",
        ),
    )

    grid = score_grid.read(run(resolved, {"slide": slide}, out / "heatmap")["heatmap"])

    assert grid.values.shape == (1, 8, 8)
    assert grid.scored.all()


def break_declaration(_: np.ndarray) -> np.ndarray:
    """A model host refusing its output, as its output guard does."""
    raise ModelOutputError("m1 returned a value that is not finite")


def refuse(_: np.ndarray) -> np.ndarray:
    """A model host refusing the value it was sent, as its input guard does."""
    raise ModelInputError("m1 takes another value")


def swapped_after(calls: int) -> Callable[[np.ndarray], np.ndarray]:
    """A model host that Ray reconfigured to another declaration mid-run."""
    seen = 0

    def compute(tile: np.ndarray) -> np.ndarray:
        nonlocal seen
        seen += 1
        if seen > calls:
            raise ModelVersionError("m1 runs another declaration")
        return brightness(tile)

    return compute


@pytest.mark.parametrize(
    ("model", "code", "retryable"),
    [
        (FakeHandle(fail_at=5), "model_failed", True),
        (FakeHandle(break_declaration), "invalid_model_output", False),
        (FakeHandle(refuse), "run_internal_error", False),
        (FakeHandle(swapped_after(5)), "model_contract_mismatch", True),
    ],
    ids=["call fails", "output refused", "input refused", "model changed mid-run"],
)
def test_a_failing_model_fails_the_run_with_its_code_and_writes_nothing(
    tmp_path: Path,
    slide: Path,
    out: Path,
    model: FakeHandle,
    code: str,
    retryable: bool,
) -> None:
    with pytest.raises(RunFailure) as raised:
        run(heatmap(tmp_path), {"slide": slide}, out / "heatmap", {"m1": model})

    assert (raised.value.code, raised.value.retryable) == (code, retryable)
    assert list(out.iterdir()) == []


def test_a_model_call_that_fails_once_is_retried_and_the_run_succeeds(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    model = FakeHandle(fail_at=5, failures=1)

    grid = score_grid.read(
        run(heatmap(tmp_path), {"slide": slide}, out / "heatmap", {"m1": model})[
            "heatmap"
        ]
    )

    assert grid.scored.all()
    assert model.calls == KEYS + 1


def test_a_busy_model_is_called_again_after_a_growing_wait(
    tmp_path: Path,
) -> None:
    class Busy(FakeHandle):
        async def infer(self, value: np.ndarray) -> np.ndarray:
            if self.calls < 2:
                self.calls += 1
                raise ModelNotReady("m1", "is at capacity")
            return await super().infer(value)

    waits: list[float] = []

    async def wait(seconds: float) -> None:
        waits.append(seconds)

    model = Busy()
    call = model_call(heatmap(tmp_path).pipeline.models["m1"], model, wait)

    async def run() -> np.ndarray:
        return await call(np.zeros((1, 3, 64, 64), dtype=np.uint8))

    output = asyncio.run(run())

    assert output.shape[0] == 1
    assert waits == [BUSY_FIRST_WAIT_SECONDS, 2 * BUSY_FIRST_WAIT_SECONDS]


@pytest.mark.parametrize(
    ("error", "retryable"),
    [(RuntimeError("bug"), False), (OSError(28, "No space left on device"), True)],
    ids=["bug", "storage"],
)
def test_an_unexpected_error_fails_the_run_as_internal_retrying_storage_errors(
    tmp_path: Path, slide: Path, out: Path, error: Exception, retryable: bool
) -> None:
    def broken(_: float) -> None:
        raise error

    with pytest.raises(RunFailure) as raised:
        run(
            heatmap(tmp_path),
            {"slide": slide},
            out / "heatmap",
            {"m1": FakeHandle()},
            report_progress=broken,
        )

    assert (raised.value.code, raised.value.retryable) == (
        "run_internal_error",
        retryable,
    )
    assert list(out.iterdir()) == []


def test_cancelling_a_run_twice_still_waits_for_running_reads_before_closing_the_split(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = resolve(
        tmp_path / "catalog",
        loop(
            "load_s: 0.5",
            "{step: mean_intensity}",
            "stitch",
            split="slow_tiles",
            keys="publish: heatmap",
        ),
    )

    async def cancel_while_reading() -> None:
        task = asyncio.create_task(
            run_pipeline(resolved.pipeline, {"slide": slide}, out / "t", {})
        )
        await asyncio.sleep(0.1)
        task.cancel()
        await asyncio.sleep(0.05)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(cancel_while_reading())
    assert list(out.iterdir()) == []


def test_the_run_logs_the_time_each_step_takes(
    tmp_path: Path, slide: Path, out: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="model_service.pipeline_runner"):
        run(heatmap(tmp_path), {"slide": slide}, out / "h", {"m1": FakeHandle()})

    summary = caplog.records[-1].getMessage()
    assert "1 stages" in summary
    for stage in ("tiles", "model m1", "stitch", "output"):
        assert f"{stage} " in summary and " ms" in summary


@pytest.mark.parametrize(
    "output",
    ["slide.tiff", "slide.tiff/h", "x" * 250, "taken"],
    ids=["a file", "below a file", "a name too long", "a directory with entries"],
)
def test_an_output_directory_that_does_not_fit_is_refused_and_left_intact(
    tmp_path: Path, slide: Path, output: str
) -> None:
    resolved = heatmap(tmp_path)
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "keep.txt").write_text("results")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    with pytest.raises(InvalidInvocation):
        run(resolved, {"slide": slide}, tmp_path / output, {"m1": FakeHandle()})

    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_every_published_value_lands_in_one_directory_named_after_it(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = resolve(
        tmp_path / "catalog",
        loop(
            "tile_size: 64, mpp: 0.5",
            "{model: m1}",
            "stitch",
            keys="keep_as: scores, publish: heatmap",
        )
        + ", {step: max, from: {scores: scores}, publish: peak}",
        {"m1": model_file()},
    )
    destination = out / "empty"
    destination.mkdir()

    written = run(resolved, {"slide": slide}, destination, {"m1": FakeHandle()})

    assert written == {
        "heatmap": destination / "heatmap.npz",
        "peak": destination / "peak.json",
    }
    assert sorted(p.name for p in destination.iterdir()) == ["heatmap.npz", "peak.json"]
    assert score_grid.read(written["heatmap"]).scored.all()
    peak = value_file.read(written["peak"])
    assert isinstance(peak, float)
    assert 0 <= peak <= 1


def test_a_run_that_publishes_nothing_creates_no_directory(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = resolve(
        tmp_path / "catalog",
        loop(
            "tile_size: 64, mpp: 0.5", "{model: m1}", "stitch", keys="keep_as: scores"
        ),
        {"m1": model_file()},
    )

    written = run(resolved, {"slide": slide}, out / "run", {"m1": FakeHandle()})

    assert written == {}
    assert list(out.iterdir()) == []


def test_a_pipeline_runs_again_with_components_of_its_own(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = heatmap(tmp_path)

    first = run(resolved, {"slide": slide}, out / "a", {"m1": FakeHandle()})
    second = run(resolved, {"slide": slide}, out / "b", {"m1": FakeHandle()})

    a, b = score_grid.read(first["heatmap"]), score_grid.read(second["heatmap"])
    # Tiles arrive in key order, so the maps are the same to the bit.
    np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(a.scored, b.scored)


def test_a_statistic_of_a_stitched_map_is_published_as_a_value(
    tmp_path: Path, slide: Path, out: Path
) -> None:
    resolved = resolve(
        tmp_path / "catalog",
        loop(
            "tile_size: 64, mpp: 0.5",
            "{model: m1}",
            "stitch",
            keys="keep_as: scores",
        )
        + ", {step: threshold, from: {scores: scores}, at_least: 0.5, keep_as: bright}"
        + ", {step: mean, from: {scores: scores, masks: [bright]}, publish: average}",
        {"m1": model_file()},
    )
    handle = FakeHandle()

    written = run(resolved, {"slide": slide}, out / "average", {"m1": handle})

    # The disc is pinker than the glass; every cell above 0.5 averages above it.
    average = value_file.read(written["average"])
    assert isinstance(average, float)
    assert 0.5 <= average <= 1.0


# Gray tiles of 64 px on a 4 x 4 grid; the model scores a tile as its gray over
# 255, so each tile scores 0.2, 0.4, 0.6, 0.8 or 1.0.
GRAYS = np.array(
    [
        [51, 102, 153, 204],
        [255, 51, 153, 102],
        [204, 204, 51, 51],
        [153, 255, 102, 51],
    ],
    np.uint8,
)
STATISTICS = (
    "{step: mask_image, from: {slide: slide, image: tissue_mask}, keep_as: tissue}, "
    + loop(
        "tile_size: 64, mpp: 0.5, stride_fraction: 1.0, min_valid_fraction: 0.5",
        "{model: m1}",
        "stitch",
        masks="tissue",
        keys="keep_as: scores",
    )
    + ", {step: threshold, from: {scores: scores}, at_least: 0.5, keep_as: positive}"
    + ", {step: max, from: {scores: scores}, publish: maximum}"
    + ", {step: mean, from: {scores: scores, masks: [positive]}, publish: average}"
    + ", {step: fraction, from: {mask: positive}, keep_as: positive_share}"
    + ", {step: fraction, from: {mask: tissue}, keep_as: tissue_share}"
    + ", {step: divide, from: {numerator: positive_share, denominator: tissue_share},"
    " publish: coverage}"
)


def statistics(tmp_path: Path, tissue: np.ndarray) -> dict[str, float]:
    slide = fake_slide(
        tmp_path / "slide.tiff",
        np.repeat(np.repeat(GRAYS, 64, axis=0), 64, axis=1)[..., None].repeat(3, 2),
    )
    resolved = resolve(
        tmp_path / "catalog",
        STATISTICS,
        {"m1": model_file()},
        inputs=f"{SLIDE}, tissue_mask: {{type: image}}",
    )
    written = run(
        resolved,
        {"slide": slide, "tissue_mask": mask_file(tmp_path / "tissue.tiff", tissue)},
        tmp_path / "out",
        {"m1": FakeHandle()},
    )
    numbers: dict[str, float] = {}
    for name, path in written.items():
        number = value_file.read(path)
        assert isinstance(number, float)
        numbers[name] = number
    return numbers


def test_the_statistics_of_a_partly_scored_map_follow_the_old_apps_formulas(
    tmp_path: Path,
) -> None:
    # Tissue is the top half of the slide, so only the top two grid rows are scored.
    tissue = np.zeros((256, 256), bool)
    tissue[:128] = True

    got = statistics(tmp_path, tissue)

    # Scored: 51 102 153 204 / 255 51 153 102. Of the 16 cells four score at
    # least 0.5: 153, 204, 255, 153, which is 0.6, 0.8, 1.0, 0.6.
    assert got["maximum"] == pytest.approx(1.0)
    assert got["average"] == pytest.approx((0.6 + 0.8 + 1.0 + 0.6) / 4)
    # Positive share 4/16 over a tissue share of 1/2; unscored cells count in 16.
    assert got["coverage"] == pytest.approx((4 / 16) / (1 / 2))
