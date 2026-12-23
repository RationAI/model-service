"""Each pipeline shape, end to end: a catalog folder in, an output file out.

Each test writes models and a pipeline into a temporary catalog, resolves it as
the control plane does, and runs it over `positional_slide` with fake models
whose answers are exact functions of the tile. What a failed or cancelled run
leaves behind is the replica's, in `test_replica.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from ratiopath.openslide import OpenSlide
from ratiopath.tiling import grid_tiles
from shapely.geometry import box

from components import InvalidInvocation
from components.value_types import regions
from components.value_types import scores as score_grid
from components.value_types import table as embedding_table
from tests.components.helpers import (
    FakeHandle,
    corner,
    mask_file,
    positional_slide,
)
from tests.support.pipeline_catalog import SLIDE, loop, model_file, resolve, run


if TYPE_CHECKING:
    from pathlib import Path


def level_pixels(slide: Path, mpp: float) -> np.ndarray:
    """The pixels of the level closest to `mpp`, channels first."""
    with OpenSlide(slide) as opened:
        level = opened.closest_level(mpp)
        width, height = opened.level_dimensions[level]
        rgb = opened.read_tile(0, 0, width, height, level)
    return rgb.transpose(2, 0, 1)


def stripes(tile: np.ndarray) -> np.ndarray:
    """1 where the red channel, x % 256, is 128 or more."""
    return (tile[:1] >= 128).astype(np.float32)


def corner_summary(tile: np.ndarray) -> np.ndarray:
    """The tile's corner as an embedding of one summary, `(1, 2)`."""
    return corner(tile)[np.newaxis]


# ---- an encoder, a model on its embeddings, then stitch --------------------


def test_a_model_after_an_encoder_scores_each_tile_like_a_scorer_on_pixels(
    tmp_path: Path, positional: Path
) -> None:
    """An embedding has no pixel resolution, so the second model's map is placed per tile."""
    tiling = "tile_size: 200, mpp: 0.475, stride_fraction: 0.5"
    encoded = resolve(
        tmp_path / "encoded",
        loop(
            tiling,
            "{model: encoder}, {model: classifier}",
            "stitch",
            keys="publish: heatmap",
        ),
        {
            "encoder": model_file(
                200, 0.475, output="type: embedding, summaries: [tile], shape: [1, 2]"
            ),
            "classifier": model_file(
                input="type: embedding, shape: [1, 2]",
                output="type: scores, shape: [1, 1, 1]",
            ),
        },
    )
    direct = resolve(
        tmp_path / "direct",
        loop(tiling, "{model: scorer}", "stitch", keys="publish: heatmap"),
        {"scorer": model_file(200, 0.475, output="type: scores, shape: [1, 1, 1]")},
    )

    def x_of(features: np.ndarray) -> np.ndarray:
        return np.full((1, 1, 1), features[0, 0] / 1600, np.float32)

    def x_of_tile(tile: np.ndarray) -> np.ndarray:
        return x_of(corner_summary(tile))

    assert encoded.pipeline.outputs["heatmap"].value.resolution is None
    inputs = {"slide": positional}
    chained = score_grid.read(
        run(
            encoded,
            inputs,
            tmp_path / "chained",
            {"encoder": FakeHandle(corner_summary), "classifier": FakeHandle(x_of)},
        )["heatmap"]
    )
    pixels = score_grid.read(
        run(direct, inputs, tmp_path / "direct-out", {"scorer": FakeHandle(x_of_tile)})[
            "heatmap"
        ]
    )

    # Level 1 is 1600 x 1200; tiles of 200 every 100 pixels.
    assert (chained.level, chained.level_size) == (1, (1600, 1200))
    assert chained.cell_size == pixels.cell_size == 100
    np.testing.assert_array_equal(chained.values, pixels.values)
    np.testing.assert_array_equal(chained.scored, pixels.scored)


# ---- a whole level, then a model over the whole slide ---------------------


def test_a_read_level_then_a_whole_slide_model_gets_the_level_in_one_piece(
    tmp_path: Path, positional: Path
) -> None:
    resolved = resolve(
        tmp_path / "catalog",
        "{step: read_level, from: {slide: slide}, mpp: 1.0, keep_as: level}, "
        "{model: whole, from: {value: level}, publish: score}",
        {
            "whole": model_file(
                input="type: image, shape: [3, 570, 760], mpp: 1.0",
                output="type: scores, shape: [1, 1, 1]",
            )
        },
    )
    seen: list[np.ndarray] = []
    progress: list[float] = []

    def red_share(image: np.ndarray) -> np.ndarray:
        seen.append(np.array(image))
        return np.full((1, 1, 1), image[0].mean(dtype=np.float64) / 255, np.float32)

    written = run(
        resolved,
        {"slide": positional},
        tmp_path / "score",
        {"whole": FakeHandle(red_share)},
        report_progress=progress.append,
    )

    # No loop splits the work, so the run reports once, when it is done.
    assert progress == [1.0]
    level = level_pixels(positional, 1.0)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], level)
    score = score_grid.read(written["score"])
    assert score.values[0, 0, 0] == np.float32(level[0].mean(dtype=np.float64) / 255)
    # One cell spanning the whole 760 px level.
    assert score.cell_size == 760


def test_a_level_of_another_size_than_the_model_takes_is_the_callers_error(
    tmp_path: Path, positional: Path
) -> None:
    resolved = resolve(
        tmp_path / "catalog",
        "{step: read_level, from: {slide: slide}, mpp: 1.0, keep_as: level}, "
        "{model: whole, from: {value: level}, publish: score}",
        {"whole": model_file(input="type: image, shape: [3, 512, 512], mpp: 1.0")},
    )
    handle = FakeHandle(lambda image: np.zeros((1, 1, 1), np.float32))

    with pytest.raises(InvalidInvocation, match=r"takes \[3, 512, 512\]"):
        run(resolved, {"slide": positional}, tmp_path / "s", {"whole": handle})


# ---- a mask and drawn regions against an analytic fixture ------------------

# 3040 x 2272 is 95 x 71 blocks of 32 pixels, so a mask picture lines up exactly.
SIZE = (3040, 2272)
BLOCKS = np.zeros((71, 95), bool)
BLOCKS[10:40, 20:70] = True  # x 640..2240, y 320..1280
REGIONS = (
    regions.Region("inside", box(800, 400, 2000, 1000)),
    regions.Region("off the mask", box(100, 100, 500, 300)),
    regions.Region("half on it", box(1500, 800, 2600, 1500)),
)
SEGMENTER = {
    "segmenter": model_file(256, 0.25, output="type: scores, shape: [1, 256, 256]")
}
MASKS = "{step: mask_image, from: {slide: slide, image: tissue_mask}, keep_as: tissue}"
MASKED_INPUTS = (
    f"{SLIDE}, tissue_mask: {{type: image_file}}, region_of_interest: {{type: regions}}"
)
MASKED_STEPS = (
    MASKS
    + ", "
    + loop(
        "tile_size: 256, mpp: 0.25, stride_fraction: 1.0",
        "{model: segmenter}",
        "stitch",
        masks="tissue",
        regions="region_of_interest",
        keys="publish: heatmap",
    )
)


def pixels_in(region: regions.Region) -> np.ndarray:
    """A level-0 boolean picture of the region's pixels, whose corners are whole."""
    x0, y0, x1, y1 = (int(c) for c in region.geometry.bounds)
    picture = np.zeros(SIZE[::-1], bool)
    picture[y0:y1, x0:x1] = True
    return picture


def test_the_map_is_scored_exactly_where_the_mask_and_a_region_both_reach(
    tmp_path: Path,
) -> None:
    slide = positional_slide(tmp_path / "slide.tiff", size=SIZE, downsamples=(1, 4))
    mask = mask_file(tmp_path / "mask.tiff", BLOCKS)
    drawn = tmp_path / "regions.geojson"
    regions.write(drawn, REGIONS)
    resolved = resolve(tmp_path / "catalog", MASKED_STEPS, SEGMENTER, MASKED_INPUTS)

    written = run(
        resolved,
        {"slide": slide, "tissue_mask": mask, "region_of_interest": drawn},
        tmp_path / "heatmap",
        {"segmenter": FakeHandle(stripes)},
    )

    tissue = np.kron(BLOCKS, np.ones((32, 32), bool))
    stripe = (np.arange(SIZE[0]) % 256 >= 128)[None, :]
    # The map is scored exactly in the 256 px tiles that both the mask and some
    # region reach, each asked on its own.
    asked = np.zeros(SIZE[::-1], bool)
    for region in REGIONS:
        asked |= pixels_in(region)
    scored = np.zeros(SIZE[::-1], bool)
    for y in range(0, SIZE[1], 256):
        for x in range(0, SIZE[0], 256):
            window = (slice(y, y + 256), slice(x, x + 256))
            if tissue[window].any() and asked[window].any():
                scored[window] = True
    grid = score_grid.read(written["heatmap"])
    width, height = SIZE
    np.testing.assert_array_equal(grid.scored[:height, :width], scored)
    np.testing.assert_array_equal(
        grid.values[0, :height, :width][scored],
        np.broadcast_to(stripe, SIZE[::-1])[scored].astype(np.float32),
    )
    assert not grid.scored.all()


# ---- two stages: a thresholded map decides the tiles of the next -----------

GRADER = model_file(
    128, 0.25, output="type: embedding, summaries: [corner], shape: [1, 2]"
)
# Mask pixels 20..50 across and 10..30 down, 32 level-0 pixels each.
BLOCK = np.zeros((71, 95), bool)
BLOCK[10:30, 20:50] = True


def test_a_mask_image_then_a_thresholded_segmentation_limit_the_second_models_tiles(
    tmp_path: Path, positional: Path
) -> None:
    resolved = resolve(
        tmp_path / "catalog",
        "{step: mask_image, from: {slide: slide, image: tissue_mask}, keep_as: tissue}, "
        + loop(
            "tile_size: 256, mpp: 0.25, stride_fraction: 1.0",
            "{model: segmenter}",
            "stitch",
            masks="tissue",
            keys="keep_as: found_map",
        )
        + ", {step: threshold, from: {scores: found_map}, keep_as: found}, "
        + loop(
            "tile_size: 128, mpp: 0.25, stride_fraction: 1.0",
            "{model: grader}",
            "stack",
            masks="tissue, found",
            keys="publish: corners",
        ),
        {**SEGMENTER, "grader": GRADER},
        f"{SLIDE}, tissue_mask: {{type: image_file}}",
    )
    mask = mask_file(tmp_path / "mask.tiff", BLOCK)

    table = embedding_table.read(
        run(
            resolved,
            {"slide": positional, "tissue_mask": mask},
            tmp_path / "corners",
            {"segmenter": FakeHandle(stripes), "grader": FakeHandle(corner_summary)},
        )["corners"]
    )

    # Tiles of 128 px in the stripes (x % 256 = 128) over the block: the mask
    # found before the segmenter still limits the tiles after the threshold.
    # Columns are 32 level-0 pixels wide, so a tile at x spans columns x / 32
    # .. + 4, which reach the block's columns 20..50 for x from 640 to 1408.
    # Rows are 2280 / 71 = 32.11 pixels tall: a tile at y spans rows
    # y / 32.11 to (y + 128) / 32.11, which touch the block's rows 10..29 for
    # y from 256 (it reaches row 11.96) to 896.
    wanted = [(x, y) for y in range(256, 960, 128) for x in (640, 896, 1152, 1408)]
    assert [tuple(c) for c in table.coordinates] == wanted
    np.testing.assert_array_equal(
        table.features, np.array(wanted, np.float32)[:, np.newaxis]
    )
    assert table.header.model_id == "grader"


# A level whose size is no whole number of tiles: the grids and maps over it
# reach past its edge, and what is written must still name the level's size.
UNEVEN = (1000, 700)


def downsampled_stripes(tile: np.ndarray) -> np.ndarray:
    # One cell per 4 x 4 pixels, positive where x % 256 (the red channel) >= 128;
    # past the level's edge a tile reads white, which is no stripe.
    off_the_level = (tile == 255).all(axis=0, keepdims=True)
    return ((tile[:1] >= 128) & ~off_the_level)[:, ::4, ::4].astype(np.float32)


def test_a_downsampled_map_thresholded_on_an_uneven_level_picks_the_exact_tiles(
    tmp_path: Path,
) -> None:
    slide = positional_slide(
        tmp_path / "slide.tiff", size=UNEVEN, downsamples=(1, 4), mpp=0.25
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
            "stitch",
            masks="found",
            keys="publish: graded",
        ),
        {
            "segmenter": model_file(
                256, 0.25, output="type: scores, shape: [1, 64, 64]"
            ),
            "grader": model_file(128, 0.25, output="type: scores, shape: [1, 32, 32]"),
        },
    )

    graded = score_grid.read(
        run(
            resolved,
            {"slide": slide},
            tmp_path / "graded",
            {
                "segmenter": FakeHandle(downsampled_stripes),
                "grader": FakeHandle(lambda _: np.ones((1, 32, 32), np.float32)),
            },
        )["graded"]
    )

    # The grid of 128 px tiles over 1000 x 700 covers 1024 x 768: 256 x 192
    # cells of 4 px. A tile is graded when it holds a stripe x % 256 >= 128.
    wanted = np.zeros((192, 256), bool)
    for x, y in grid_tiles(
        slide_extent=UNEVEN, tile_extent=(128, 128), stride=(128, 128)
    ):
        if x % 256 == 128:
            wanted[y // 4 : y // 4 + 32, x // 4 : x // 4 + 32] = True
    np.testing.assert_array_equal(graded.scored, wanted)
    assert (graded.level, graded.level_size, graded.cell_size) == (0, UNEVEN, 4.0)
