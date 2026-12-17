"""The item transforms that narrow the validity band: `tissue_otsu`, `mask_input`, `roi` and `score_threshold`.

Masks have known yes/no blocks over `positional_slide` (3040 x 2280 px at level
0), whose tissue level is 95 x 71 px, 32 level-0 pixels a pixel. With tiles of
256 level-0 pixels each tile spans 8 mask pixels, so the tiles a block lets
through are worked out from level-0 coordinates by hand.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from shapely import box

from components import InvalidInvocation, Items, Placement, Validity
from components.slides.tissue import find_tissue
from components.splits.tiles import Tiles
from components.transforms.mask_input import MaskInput
from components.transforms.roi import Roi
from components.transforms.score_threshold import ScoreThreshold
from components.transforms.tissue_otsu import TissueOtsu
from components.value_types import regions
from components.value_types.regions import Region
from tests.components.helpers import fake_slide, mask_file
from tests.components.helpers.splitting import run_split


if TYPE_CHECKING:
    from pathlib import Path

    from components import ItemTransform


TILES = {"tile_size": 256, "mpp": 0.25, "stride_fraction": 1.0}
# The tissue level of the positional slide, which every layer below spans.
TISSUE_LEVEL = Placement(4, 0, 0, 95, 71, 32.0, (95, 71), (8.0, 8.0))
LEVEL_0 = Placement(0, 0, 0, 3040, 2280, 1.0, (3040, 2280), (0.25, 0.25))


def block(rows: slice, columns: slice, shape: tuple[int, int] = (71, 95)) -> Any:
    pixels = np.zeros(shape, bool)
    pixels[rows, columns] = True
    return pixels


# Mask pixels 20..50 across and 10..30 down: level-0 x 640..1600, y 320..960.
YES = block(slice(10, 30), slice(20, 50))
YES_CORNERS = {(x, y) for x in range(512, 1537, 256) for y in (256, 512, 768)}


def corners(
    narrowing: list[ItemTransform], slide: Path, tmp_path: Path, **inputs: Path
) -> Any:
    cut = run_split(
        Tiles.from_options(TILES),
        {"slide": slide, **inputs},
        narrowing=narrowing,
    )
    return {(k[-1], k[-2]) for k in cut.items.keys}


def test_a_mask_input_lets_through_exactly_the_tiles_over_its_yes_block(
    tmp_path: Path, positional: Path
) -> None:
    mask = mask_file(tmp_path / "mask.tiff", YES)

    kept = corners(
        [MaskInput.from_options({})],
        positional,
        tmp_path,
        tissue_mask=mask,
    )

    assert kept == YES_CORNERS


def test_a_mask_input_reads_the_level_closest_in_size_to_the_tissue_level(
    tmp_path: Path, positional: Path
) -> None:
    # Level 0 of the mask is 190 x 142 and holds everything; level 1 is 95 x 71
    # and holds the block. The tissue level is 95 pixels wide.
    everything = np.ones((142, 190), bool)
    mask = mask_file(tmp_path / "mask.tiff", everything, levels=[YES])

    kept = corners(
        [MaskInput.from_options({})],
        positional,
        tmp_path,
        tissue_mask=mask,
    )

    assert kept == YES_CORNERS


def test_a_mask_of_another_shape_than_the_slide_is_refused(
    tmp_path: Path, positional: Path
) -> None:
    mask = mask_file(tmp_path / "mask.tiff", np.ones((95, 95), bool))

    with pytest.raises(InvalidInvocation, match="different shape"):
        corners([MaskInput.from_options({})], positional, tmp_path, tissue_mask=mask)


def test_a_mask_input_of_another_resolution_lines_up_with_the_slide(
    tmp_path: Path, positional: Path
) -> None:
    # The same block drawn at 190 x 142: twice the rows and columns.
    mask = mask_file(
        tmp_path / "mask.tiff", block(slice(20, 60), slice(40, 100), (142, 190))
    )

    kept = corners(
        [MaskInput.from_options({})],
        positional,
        tmp_path,
        tissue_mask=mask,
    )

    assert kept == YES_CORNERS


def test_a_mask_input_asks_for_its_input_and_refuses_an_unreadable_file(
    tmp_path: Path, positional: Path
) -> None:
    assert MaskInput.from_options({}).inputs() == {"tissue_mask": True}
    garbage = tmp_path / "mask.tiff"
    garbage.write_text("not an image")

    with pytest.raises(InvalidInvocation, match="'tissue_mask' is not a readable"):
        corners(
            [MaskInput.from_options({})],
            positional,
            tmp_path,
            tissue_mask=garbage,
        )


def test_tissue_otsu_narrows_the_band_with_the_mask_find_tissue_makes(
    tmp_path: Path, pyramid: Path
) -> None:
    from components import RunContext

    with RunContext({"slide": pyramid}) as run:
        start = Validity()
        band = (
            TissueOtsu.from_options({})
            .transform(run.slide_item().with_validity(start), run)
            .validity
        )
        found = find_tissue(run.slide())

    assert start.layers == ()
    (layer,) = band.layers
    np.testing.assert_array_equal(layer.pixels, found.pixels)
    assert layer.placement.level == found.level == 4
    assert layer.placement.level_size == (95, 71)
    assert not found.pixels.all()


def test_a_slide_tissue_detection_cannot_work_on_is_the_callers_error(
    tmp_path: Path,
) -> None:
    flat = fake_slide(tmp_path / "flat.tiff", np.full((256, 256, 3), 240, np.uint8))

    with pytest.raises(InvalidInvocation) as raised:
        corners([TissueOtsu.from_options({})], flat, tmp_path)

    assert "too uniform" in str(raised.value)


def write_regions(path: Path, *shapes: Any) -> Path:
    regions.write(path, tuple(Region(f"r{i}", s) for i, s in enumerate(shapes)))
    return path


def test_roi_narrows_to_the_tiles_that_share_area_with_a_region(
    tmp_path: Path, positional: Path
) -> None:
    drawn = write_regions(tmp_path / "roi.geojson", box(300, 300, 700, 500))

    kept = corners(
        [Roi.from_options({})],
        positional,
        tmp_path,
        region_of_interest=drawn,
    )

    # x 300..700 touches tiles at 256, 512; y 300..500 touches the row at 256.
    assert kept == {(256, 256), (512, 256)}


def test_an_optional_roi_with_no_regions_narrows_nothing_and_a_required_one_says_so(
    tmp_path: Path, positional: Path
) -> None:
    unbounded = corners([Roi.from_options({})], positional, tmp_path)

    assert len(unbounded) == 12 * 9
    assert Roi.from_options({}).inputs() == {"region_of_interest": False}
    assert Roi.from_options({"required": True}).inputs() == {"region_of_interest": True}


def test_a_file_of_no_regions_leaves_nothing_valid(
    tmp_path: Path, positional: Path
) -> None:
    empty = write_regions(tmp_path / "roi.geojson")

    kept = corners(
        [Roi.from_options({})],
        positional,
        tmp_path,
        region_of_interest=empty,
    )

    assert kept == set()


def test_a_malformed_region_of_interest_is_the_callers_error(
    tmp_path: Path, positional: Path
) -> None:
    path = tmp_path / "roi.geojson"
    path.write_text("not json")

    with pytest.raises(InvalidInvocation, match="region_of_interest"):
        corners([Roi.from_options({})], positional, tmp_path, region_of_interest=path)


def test_narrowing_transforms_combine_by_intersection(
    tmp_path: Path, positional: Path
) -> None:
    mask = mask_file(tmp_path / "mask.tiff", YES)
    drawn = write_regions(tmp_path / "roi.geojson", box(1000, 0, 3040, 2280))

    kept = corners(
        [MaskInput.from_options({}), Roi.from_options({})],
        positional,
        tmp_path,
        tissue_mask=mask,
        region_of_interest=drawn,
    )

    # The block's tiles at x from 1024 on, which the region reaches (x 1000..).
    assert kept == {(x, y) for (x, y) in YES_CORNERS if x >= 768}


@pytest.mark.parametrize(
    ("fraction", "expected"),
    [(0.49, True), (0.5, False)],
)
def test_a_tile_must_be_valid_by_more_than_the_minimum_fraction(
    tmp_path: Path, positional: Path, fraction: float, expected: bool
) -> None:
    # The tile at x = 512 spans mask columns 16..24; columns 20.. are valid: half.
    mask = mask_file(tmp_path / "mask.tiff", block(slice(None), slice(20, None)))
    cut = run_split(
        Tiles.from_options({**TILES, "min_valid_fraction": fraction}),
        {"slide": positional, "tissue_mask": mask},
        narrowing=[MaskInput.from_options({})],
    )

    assert ((512, 256) in {(k[-1], k[-2]) for k in cut.items.keys}) is expected


# A map of 30 x 40 cells, 2 level pixels each, over a 60 x 80 level-0 corner.
CELLS = replace(LEVEL_0, width=80, height=60, scale=0.5)


def threshold(
    scores: np.ndarray,
    tmp_path: Path,
    slide: Path,
    band: Validity | None = None,
    **options: Any,
) -> Items:
    from components import RunContext

    threshold = ScoreThreshold.from_options(options)
    item = Items.one(scores, CELLS, validity=band or Validity())
    with RunContext({"slide": slide}) as run:
        out = threshold.transform(item, run)
        assert out.values[0] is run.slide()
    return out


def test_a_score_threshold_gives_the_slide_valid_where_cells_are_scored_and_high(
    tmp_path: Path, positional: Path
) -> None:
    scores = np.zeros((1, 30, 40), np.float32)
    scores[0, 4:10, 3:12] = 0.9
    scores[0, 20:25, 30:38] = 0.5
    # No tile scored the last four columns.
    scores[0, :, 36:] = np.nan

    out = threshold(scores, tmp_path, positional, threshold=0.5)

    assert out.keys == ((),)
    expected = np.zeros((30, 40), bool)
    expected[4:10, 3:12] = True
    expected[20:25, 30:36] = True
    (layer,) = out.validity.layers
    np.testing.assert_array_equal(layer.pixels, expected)


def test_a_score_threshold_keeps_every_earlier_narrowing_of_the_map(
    tmp_path: Path, positional: Path
) -> None:
    earlier = Validity().narrow_raster(np.ones((3, 4), bool), TISSUE_LEVEL)
    scores = np.full((1, 30, 40), 0.9, np.float32)

    out = threshold(scores, tmp_path, positional, band=earlier)

    assert len(out.validity.layers) == 2
    assert out.validity.layers[0] is earlier.layers[0]


def test_a_map_with_nothing_at_the_threshold_leaves_nothing_valid(
    tmp_path: Path, positional: Path
) -> None:
    out = threshold(np.full((1, 30, 40), 0.1, np.float32), tmp_path, positional)

    (layer,) = out.validity.layers
    assert not layer.pixels.any()
    assert not out.validity.passes(replace(LEVEL_0, width=80, height=60))
