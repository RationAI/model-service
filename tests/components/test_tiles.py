"""`tiles`: the tiles of a slide.

The slide cases cut `fake_slide` and `positional_slide` and check what must hold
of any cut. Which tiles pass is
the masks' call: the steps that make them (`tissue_otsu`, `region_mask`) give them to
`tiles`, and the cases here check tile sets against the masks worked out by
hand from rasters and polygons at known places.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from pydantic import ValidationError
from shapely import box

from components import Items, PictureMask, Placement, Value
from components.splits.tiles import Tiles
from components.transforms.region_mask import RegionMask
from components.transforms.tissue_otsu import TissueOtsu
from components.value_types import regions
from components.value_types.regions import Region
from tests.components.helpers import position_of
from tests.components.helpers.splitting import run_split


if TYPE_CHECKING:
    from pathlib import Path

    from components import ItemTransform


def write_regions(path: Path, *shapes: Any) -> Path:
    regions.write(path, tuple(Region(f"r{i}", shape) for i, shape in enumerate(shapes)))
    return path


PLAIN_MPP = (0.25, 0.25)


def cut_slide(
    tmp_path: Path,
    slide: Path,
    options: dict[str, Any],
    roi: Path | None = None,
    tissue: bool = False,
) -> Any:
    """Cut a slide with `tiles` and the options, after the mask steps asked for."""
    inputs = {"slide": slide} | ({"region_of_interest": roi} if roi else {})
    mask_steps: list[ItemTransform] = [TissueOtsu.from_options({})] if tissue else []
    if roi:
        mask_steps.append(RegionMask.from_options({}))
    return run_split(
        Tiles.from_options(options),
        inputs,
        mask_steps=mask_steps,
    )


def assert_consistent(cut: Any) -> None:
    """Keys are in grid order, kept tiles are a subset of them, placements agree."""
    assert cut.keys == sorted(cut.keys)
    assert set(cut.items.keys) <= set(cut.keys)
    assert list(cut.items.keys) == sorted(cut.items.keys)
    level = cut.grid.source
    assert (level.x, level.y, level.width, level.height) == (0, 0, *level.level_size)
    for key, placement in zip(cut.items.keys, cut.items.placements, strict=True):
        assert placement == replace(
            level,
            x=key[-1],
            y=key[-2],
            width=cut.grid.tile_extent[0],
            height=cut.grid.tile_extent[1],
        )


@pytest.mark.parametrize(
    "options",
    [
        {"tile_size": 64, "mpp": 0.5},
        {"tile_size": 32, "mpp": 0.5, "stride_fraction": 0.3125},
        {"tile_size": 64, "mpp": 0.5, "min_valid_fraction": 0.5},
        {"tile_size": 300, "mpp": 0.5},
    ],
    ids=str,
)
@pytest.mark.parametrize("tissue", [False, True])
def test_tiles_of_a_slide_on_a_tissue_slide_are_consistent(
    tmp_path: Path, tissue_slide: Path, options: dict[str, Any], tissue: bool
) -> None:
    cut = cut_slide(tmp_path, tissue_slide, options, tissue=tissue)

    assert_consistent(cut)
    assert len(cut.items) > 0


@pytest.mark.parametrize(
    "options",
    [
        {"tile_size": 256, "mpp": 0.25, "stride_fraction": 0.5},
        {"tile_size": 128, "mpp": 0.475, "stride_fraction": 0.375},
        {"tile_size": 128, "mpp": 1.0, "min_valid_fraction": 0.25},
        {"tile_size": 64, "mpp": 4.0, "stride_fraction": 0.6875},
        {"tile_size": 3500, "mpp": 0.25},
    ],
    ids=str,
)
def test_tiles_of_a_slide_skip_the_glass_of_a_pyramid_once_tissue_is_found(
    tmp_path: Path, pyramid: Path, options: dict[str, Any]
) -> None:
    cut = cut_slide(tmp_path, pyramid, options, tissue=True)

    assert_consistent(cut)
    assert len(cut.items) > 0
    if options["tile_size"] < 1000:
        assert len(cut.items) < len(cut.keys)
        assert len(cut_slide(tmp_path, pyramid, options).items) == len(cut.keys)


@pytest.mark.parametrize(
    "roi",
    [
        [box(400, 300, 1300, 900)],
        [box(0, 0, 400, 400), box(2000, 1500, 2600, 2100)],
        [box(1000, 1000, 1000.5, 1000.5)],
        [],
    ],
    ids=["one", "two", "sliver", "empty"],
)
def test_tiles_of_a_slide_are_those_overlapping_the_region_of_interest(
    tmp_path: Path, pyramid: Path, roi: list[Any]
) -> None:
    path = write_regions(tmp_path / "roi.geojson", *roi)
    options = {"tile_size": 256, "mpp": 0.475, "stride_fraction": 0.5}

    cut = cut_slide(tmp_path, pyramid, options, roi=path)

    assert_consistent(cut)
    scale = cut.grid.source.downsample
    for key in cut.items.keys:
        tile = box(
            key[-1] * scale,
            key[-2] * scale,
            (key[-1] + 256) * scale,
            (key[-2] + 256) * scale,
        )
        assert any(tile.intersection(r).area > 0 for r in roi)
    if not roi:
        assert len(cut.items) == 0


@pytest.mark.parametrize(
    ("tile_size", "fraction", "stride"),
    [
        (64, 0.5, 32),
        (64, 0.3125, 20),
        (64, 0.0625, 4),
        (16, 0.0625, 1),
        (8, 0.25, 2),
    ],
)
def test_the_stride_is_a_share_of_the_tile(
    tmp_path: Path, tissue_slide: Path, tile_size: int, fraction: float, stride: int
) -> None:
    options = {
        "tile_size": tile_size,
        "mpp": 0.5,
        "stride_fraction": fraction,
    }

    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide})

    assert cut.grid.stride == (stride, stride)


@pytest.mark.parametrize(
    ("tile_size", "fraction"),
    [(64, 0.3), (64, 0.05), (7, 0.5), (8, 0.0625)],
    ids=["off the sixteenths", "under a sixteenth", "half pixel", "under a pixel"],
)
def test_a_stride_that_is_no_whole_sixteenth_of_the_tile_is_refused(
    tile_size: int, fraction: float
) -> None:
    options = {"tile_size": tile_size, "mpp": 0.5, "stride_fraction": fraction}

    with pytest.raises(ValidationError, match="stride_fraction"):
        Tiles.from_options(options)


def test_tiles_of_a_slide_take_the_slide_and_give_many_tiles_at_the_asked_resolution() -> (
    None
):
    slide = Value(type="slide", dtype="object", count="one")

    contract = Tiles.from_options({"tile_size": 64, "mpp": 0.5}).link(slide)

    assert contract.takes == slide
    assert contract.gives == Value(
        type="image", dtype="uint8", shape=(3, 64, 64), resolution=0.5
    )
    assert contract.gives.origin == "tile_size: 64"


def test_the_grid_covers_a_tile_even_when_the_slide_is_smaller(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 400, "mpp": 0.5}

    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide})

    assert cut.keys == [(0, 0)]
    assert cut.grid.extent == (256, 256)
    assert cut.grid.tile_extent == (400, 400)


def test_a_tile_reads_the_pixels_at_its_key_and_placement(
    tmp_path: Path, positional: Path
) -> None:
    options = {"tile_size": 128, "mpp": 0.25}

    cut = run_split(Tiles.from_options(options), {"slide": positional})

    for key, tile, placement in zip(
        cut.items.keys[::17],
        cut.items.values[::17],
        cut.items.placements[::17],
        strict=True,
    ):
        assert position_of(tile[:, 0, 0]).tolist() == [key[-1], key[-2]]
        assert placement == Placement(
            0, key[-1], key[-2], 128, 128, 1.0, (3040, 2280), PLAIN_MPP
        )


def test_a_tile_of_a_coarser_level_is_placed_in_that_levels_pixels(
    tmp_path: Path, positional: Path
) -> None:
    options = {"tile_size": 128, "mpp": 0.475}

    cut = run_split(Tiles.from_options(options), {"slide": positional})

    placement = cut.items.placements[5]
    key = cut.items.keys[5]
    assert placement == Placement(
        1, key[-1], key[-2], 128, 128, 1.9, (1600, 1200), placement.level_mpp
    )
    assert placement.level_mpp == pytest.approx((0.475, 0.475), rel=2e-3)


# Level 0 of `tissue_slide`, a 256 x 256 slide at 0.5 µm/px.
TISSUE_LEVEL = Placement(0, 0, 0, 256, 256, 1.0, (256, 256), (0.5, 0.5))


def test_a_mask_given_to_the_split_decides_which_tiles_are_cut(
    tmp_path: Path, positional: Path
) -> None:
    # Level 0 is 3040 x 2280; the mask says yes for x below 1000 only.
    valid = np.zeros((228, 304), bool)
    valid[:, :100] = True
    level = Placement(0, 0, 0, 3040, 2280, 1.0, (3040, 2280), PLAIN_MPP)
    mask = Items.one(PictureMask(valid, level), level)
    options = {"tile_size": 256, "mpp": 0.25, "stride_fraction": 1.0}

    cut = run_split(Tiles.from_options(options), {"slide": positional}, masks=[mask])

    assert {key[-1] for key in cut.items.keys} == {0, 256, 512, 768}
    assert len(cut.keys) == 12 * 9
    assert len(cut.items) == 4 * 9


def test_edge_tiles_decide_whether_tiles_overhanging_the_level_are_cut(
    positional: Path,
) -> None:
    # Level 0 is 3040 x 2280: whole tiles of 256 reach x 2816 and y 2024, so
    # 11 x 8 fit, and the 12th column and 9th row overhang.
    options = {"tile_size": 256, "mpp": 0.25, "stride_fraction": 1.0}

    kept = run_split(Tiles.from_options(options), {"slide": positional})
    dropped = run_split(
        Tiles.from_options({**options, "edge_tiles": "drop"}), {"slide": positional}
    )

    assert len(kept.keys) == 12 * 9
    assert len(dropped.keys) == 11 * 8
    assert set(dropped.keys) <= set(kept.keys)


def test_dropping_edge_tiles_still_cuts_a_slide_smaller_than_a_tile(
    tissue_slide: Path,
) -> None:
    options = {"tile_size": 400, "mpp": 0.5, "edge_tiles": "drop"}

    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide})

    assert cut.keys == [(0, 0)]


def test_the_tiles_of_a_slide_are_keyed_by_row_then_column(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 128, "mpp": 0.5, "stride_fraction": 1.0}

    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide})

    assert cut.keys == [(0, 0), (0, 128), (128, 0), (128, 128)]
    assert cut.keys == sorted(cut.keys)
