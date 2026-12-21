"""The item transforms that make masks: `tissue_otsu`, `mask_image`, `region_mask`, `threshold` and `intersect`.

Masks have known yes/no blocks over `positional_slide` (3040 x 2280 px at level
0), whose tissue level is 95 x 71 px, 32 level-0 pixels a pixel. With tiles of
256 level-0 pixels each tile spans 8 mask pixels, so the tiles a block lets
through are worked out from level-0 coordinates by hand.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from shapely import box

from components import InvalidInvocation, Items, PictureMask, Placement, PolygonMask
from components.slides.tissue import find_tissue
from components.splits.tiles import Tiles
from components.transforms.intersect import Intersect
from components.transforms.mask_image import MaskImage
from components.transforms.region_mask import RegionMask
from components.transforms.threshold import Threshold
from components.transforms.tissue_otsu import TissueOtsu
from components.value_types import regions
from components.value_types.regions import Region
from components.value_types.slide import as_input as as_slide
from tests.components.helpers import fake_slide, mask_file
from tests.components.helpers.splitting import make_mask, run_split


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
    mask_steps: list[ItemTransform], slide: Path, tmp_path: Path, **inputs: Path
) -> Any:
    cut = run_split(
        Tiles.from_options(TILES),
        {"slide": slide, **inputs},
        mask_steps=mask_steps,
    )
    return {(k[-1], k[-2]) for k in cut.items.keys}


def test_a_mask_image_lets_through_exactly_the_tiles_over_its_yes_block(
    tmp_path: Path, positional: Path
) -> None:
    mask = mask_file(tmp_path / "mask.tiff", YES)

    kept = corners(
        [MaskImage.from_options({})],
        positional,
        tmp_path,
        tissue_mask=mask,
    )

    assert kept == YES_CORNERS


def test_a_mask_image_reads_the_level_closest_in_size_to_the_tissue_level(
    tmp_path: Path, positional: Path
) -> None:
    # Level 0 of the mask is 190 x 142 and holds everything; level 1 is 95 x 71
    # and holds the block. The tissue level is 95 pixels wide.
    everything = np.ones((142, 190), bool)
    mask = mask_file(tmp_path / "mask.tiff", everything, levels=[YES])

    kept = corners(
        [MaskImage.from_options({})],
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
        corners([MaskImage.from_options({})], positional, tmp_path, tissue_mask=mask)


def test_a_mask_image_of_another_resolution_lines_up_with_the_slide(
    tmp_path: Path, positional: Path
) -> None:
    # The same block drawn at 190 x 142: twice the rows and columns.
    mask = mask_file(
        tmp_path / "mask.tiff", block(slice(20, 60), slice(40, 100), (142, 190))
    )

    kept = corners(
        [MaskImage.from_options({})],
        positional,
        tmp_path,
        tissue_mask=mask,
    )

    assert kept == YES_CORNERS


def test_a_mask_image_refuses_an_unreadable_file(
    tmp_path: Path, positional: Path
) -> None:
    garbage = tmp_path / "mask.tiff"
    garbage.write_text("not an image")

    with pytest.raises(InvalidInvocation, match="'image' is not a readable"):
        corners(
            [MaskImage.from_options({})],
            positional,
            tmp_path,
            tissue_mask=garbage,
        )


def test_tissue_otsu_gives_the_mask_find_tissue_makes(
    tmp_path: Path, pyramid: Path
) -> None:
    with ExitStack() as stack:
        slide = stack.enter_context(as_slide(pyramid, "slide"))
        mask = make_mask(TissueOtsu.from_options({}), slide, {}, stack)
        found = find_tissue(slide.values[0])

    picture = mask.values[0]
    assert isinstance(picture, PictureMask)
    np.testing.assert_array_equal(picture.pixels, found.pixels)
    assert picture.placement.level == found.level == 4
    assert picture.placement.level_size == (95, 71)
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


def test_region_mask_lets_through_the_tiles_that_share_area_with_a_region(
    tmp_path: Path, positional: Path
) -> None:
    drawn = write_regions(tmp_path / "roi.geojson", box(300, 300, 700, 500))

    kept = corners(
        [RegionMask.from_options({})],
        positional,
        tmp_path,
        region_of_interest=drawn,
    )

    # x 300..700 touches tiles at 256, 512; y 300..500 touches the row at 256.
    assert kept == {(256, 256), (512, 256)}


def test_region_mask_with_no_regions_holds_the_whole_slide(
    tmp_path: Path, positional: Path
) -> None:
    unbounded = corners([RegionMask.from_options({})], positional, tmp_path)

    assert len(unbounded) == 12 * 9


def test_a_file_of_no_regions_holds_nothing(tmp_path: Path, positional: Path) -> None:
    empty = write_regions(tmp_path / "roi.geojson")

    kept = corners(
        [RegionMask.from_options({})],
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
        corners(
            [RegionMask.from_options({})], positional, tmp_path, region_of_interest=path
        )


def test_masks_listed_for_tiles_must_all_let_a_tile_through(
    tmp_path: Path, positional: Path
) -> None:
    mask = mask_file(tmp_path / "mask.tiff", YES)
    drawn = write_regions(tmp_path / "roi.geojson", box(1000, 0, 3040, 2280))

    kept = corners(
        [MaskImage.from_options({}), RegionMask.from_options({})],
        positional,
        tmp_path,
        tissue_mask=mask,
        region_of_interest=drawn,
    )

    # The block's tiles at x from 1024 on, which the region reaches (x 1000..).
    assert kept == {(x, y) for (x, y) in YES_CORNERS if x >= 768}


@pytest.mark.parametrize(
    ("fraction", "expected"),
    [(0.5, True), (0.51, False)],
)
def test_a_tile_must_be_valid_by_at_least_the_minimum_fraction(
    tmp_path: Path, positional: Path, fraction: float, expected: bool
) -> None:
    # The tile at x = 512 spans mask columns 16..24; columns 20.. are valid: half.
    mask = mask_file(tmp_path / "mask.tiff", block(slice(None), slice(20, None)))
    cut = run_split(
        Tiles.from_options({**TILES, "min_valid_fraction": fraction}),
        {"slide": positional, "tissue_mask": mask},
        mask_steps=[MaskImage.from_options({})],
    )

    assert ((512, 256) in {(k[-1], k[-2]) for k in cut.items.keys}) is expected


# A map of 30 x 40 cells, 2 level pixels each, over a 60 x 80 level-0 corner.
CELLS = replace(LEVEL_0, width=80, height=60, scale=0.5)


def threshold(scores: np.ndarray, **options: Any) -> Items:
    return Threshold.from_options(options).transform(Items.one(scores, CELLS), {})


def test_a_threshold_is_in_where_cells_are_scored_and_high() -> None:
    scores = np.zeros((1, 30, 40), np.float32)
    scores[0, 4:10, 3:12] = 0.9
    scores[0, 20:25, 30:38] = 0.5
    # No tile scored the last four columns.
    scores[0, :, 36:] = np.nan

    out = threshold(scores, at_least=0.5)

    assert out.keys == ((),)
    expected = np.zeros((30, 40), bool)
    expected[4:10, 3:12] = True
    expected[20:25, 30:36] = True
    mask = out.values[0]
    assert isinstance(mask, PictureMask)
    np.testing.assert_array_equal(mask.pixels, expected)
    assert mask.placement == CELLS.over(30, 40)


def test_a_map_with_nothing_at_the_threshold_holds_nothing() -> None:
    out = threshold(np.full((1, 30, 40), 0.1, np.float32))

    mask = out.values[0]
    assert not mask.pixels.any()
    assert not mask.passes(replace(LEVEL_0, width=80, height=60), 0.0)


def test_intersect_gives_the_part_every_mask_holds() -> None:
    left = PictureMask(block(slice(None), slice(0, 50)), TISSUE_LEVEL)
    top = PictureMask(block(slice(0, 40), slice(None)), TISSUE_LEVEL)
    regions = PolygonMask((box(0, 0, 3040, 1120),))

    out = Intersect.from_options({}).transform(
        Items.one(left, LEVEL_0),
        {"also": [Items.one(top, LEVEL_0), Items.one(regions, LEVEL_0)]},
    )

    meet = out.values[0]
    assert isinstance(meet, PictureMask)
    expected = block(slice(0, 35), slice(0, 50))
    np.testing.assert_array_equal(meet.pixels, expected)
    assert out.keys == ((),)


def test_intersect_of_no_other_mask_is_the_mask_itself() -> None:
    mask = PictureMask(YES, TISSUE_LEVEL)

    out = Intersect.from_options({}).transform(Items.one(mask, LEVEL_0), {"also": []})

    assert out.values[0] is mask
