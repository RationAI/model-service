"""Masks: which windows pass, and what a mask covers on a grid.

Windows are on `positional_slide`'s levels: level 1 is 1600 x 1200 at a
downsample of 1.9, level 3 is 190 x 142 at 16, level 4 is 95 x 71 at 32. The
tests on round downsamples (`on(level, ...)`) use a 1000 x 1000 level 0, a
500 x 500 level 1 and so on. Expected windows are worked out by hand from the
rule, not by calling the code under test again.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from shapely import box

from components import (
    InvalidInvocation,
    PictureMask,
    Placement,
    PolygonMask,
    intersect,
)


MPP = (0.25, 0.25)
LEVEL_1_WHOLE = Placement(1, 0, 0, 1600, 1200, 1.9, (1600, 1200), MPP)
LEVEL_3_WHOLE = Placement(3, 0, 0, 190, 142, 16.0, (190, 142), MPP)
LEVEL_4_WHOLE = Placement(4, 0, 0, 95, 71, 32.0, (95, 71), MPP)
CELLS_49 = Placement(0, 0, 0, 4802, 4802, 1.0, (4802, 4802), MPP)


def tile(x: int, y: int, size: int = 200) -> Placement:
    return replace(LEVEL_1_WHOLE, x=x, y=y, width=size, height=size)


def on(
    level: int, x: int, y: int, width: int, height: int, scale: float = 1.0
) -> Placement:
    """A window of a level whose downsample is `2 ** level` of a 1000 px level 0."""
    downsample = 2**level
    size = 1000 // downsample
    return Placement(
        level, x, y, width, height, float(downsample), (size, size), MPP, scale
    )


def raster(shape: tuple[int, int], rows: slice, columns: slice) -> np.ndarray:
    pixels = np.zeros(shape, bool)
    pixels[rows, columns] = True
    return pixels


ALL = slice(None)
LEVEL_1_PART = replace(LEVEL_1_WHOLE, x=400, y=400, width=400, height=400)


# Each case: a picture's shape, the rows and columns of it that are valid, the
# placement it spans, the tile asked about, the minimum share, and the answer.
# The expected windows are worked out in the comments.
# fmt: off
PICTURE_CASES = {
    # 120 x 160 over 1200 x 1600: the tile at (300, 300) is columns 30:50 and
    # rows 30:50, of which columns 40:50 are valid, so half; a share equal to
    # the minimum passes.
    "half valid, minimum below": ((120, 160), ALL, slice(40, 100), LEVEL_1_WHOLE, tile(300, 300), 0.49, True),
    "half valid, minimum at": ((120, 160), ALL, slice(40, 100), LEVEL_1_WHOLE, tile(300, 300), 0.5, True),
    "half valid, minimum above": ((120, 160), ALL, slice(40, 100), LEVEL_1_WHOLE, tile(300, 300), 0.51, False),
    # Zero asks for any valid pixel: one column of 20 is 0.05.
    "one column, zero": ((120, 160), ALL, slice(49, 50), LEVEL_1_WHOLE, tile(300, 300), 0.0, True),
    "one column, at its share": ((120, 160), ALL, slice(49, 50), LEVEL_1_WHOLE, tile(300, 300), 0.05, True),
    "one column, above its share": ((120, 160), ALL, slice(49, 50), LEVEL_1_WHOLE, tile(300, 300), 0.06, False),
    "one column, elsewhere": ((120, 160), ALL, slice(49, 50), LEVEL_1_WHOLE, tile(0, 0), 0.0, False),
    "nothing valid, zero": ((120, 160), slice(0, 0), ALL, LEVEL_1_WHOLE, tile(300, 300), 0.0, False),
    # 121 x 161 over 1200 x 1600 is 0.100625 columns per pixel. The tile at
    # x=317, 200 wide, spans columns 31.9 to 52.025: floor and ceil give
    # columns 31:53.
    **{
        f"fractional scale, column {c}": ((121, 161), slice(30, 50), slice(c, c + 1), LEVEL_1_WHOLE, tile(317, 300), 0.0, passes)
        for c, passes in [(30, False), (31, True), (52, True), (53, False)]
    },
    # 49 px cells over 98 x 98 columns: the tile at x=49 is exactly column 1,
    # so the neighbours (columns 0 and 2) must not pass.
    **{
        f"aligned 49 px cell, column {c}": ((98, 98), slice(0, 1), slice(c, c + 1), CELLS_49, replace(CELLS_49, x=49, y=0, width=49, height=49), 0.0, passes)
        for c, passes in [(0, False), (1, True), (2, False)]
    },
    # 0.1 columns per pixel: the tile at x=-5 starts at column floor(-0.5) = -1
    # and ends at 19.5, so it reads columns 0:20.
    "origin left of the raster, last column in": ((120, 160), ALL, slice(19, 20), LEVEL_1_WHOLE, tile(-5, 300), 0.0, True),
    "origin left of the raster, next column out": ((120, 160), ALL, slice(20, 21), LEVEL_1_WHOLE, tile(-5, 300), 0.0, False),
    # 0.01 columns per pixel: a 50 px tile is half a column, which it still reads.
    "window smaller than a raster pixel": ((12, 16), ALL, ALL, LEVEL_1_WHOLE, tile(300, 300, 50), 0.0, True),
    "window inside the raster": ((120, 160), ALL, ALL, LEVEL_1_WHOLE, tile(1500, 1100), 0.0, True),
    "window past the raster": ((120, 160), ALL, ALL, LEVEL_1_WHOLE, tile(1700, 1100), 0.0, False),
    "window before the raster": ((120, 160), ALL, ALL, LEVEL_1_WHOLE, tile(-300, 0), 0.0, False),
    # Level 3 at half scale is 32 level-0 pixels a column. The tile at level 1
    # (300, 300), 200 wide, spans columns 17.8 to 29.7: columns 17:30.
    **{
        f"picture on another level, column {c}": ((71, 95), ALL, slice(c, c + 1), LEVEL_3_WHOLE, tile(300, 300), 0.0, passes)
        for c, passes in [(16, False), (17, True), (29, True), (30, False)]
    },
    # Level 1 pixels 400..800 across, 10 px per raster pixel: the tile at x=500
    # starts 100 px in, at column 10, and is 20 columns wide.
    "picture over part of the slide, before": ((40, 40), ALL, slice(30, 31), LEVEL_1_PART, tile(500, 500), 0.0, False),
    "picture over part of the slide, on": ((40, 40), ALL, slice(30, 31), LEVEL_1_PART, tile(520, 500), 0.0, True),
    # Level 4 is 95 x 71 and level 1 is 1600 x 1200: along y a raster pixel is
    # 1200 / 71 = 16.9 level-1 pixels, not the 32 / 1.9 = 16.84 the
    # downsamples give. At y = 590 the window spans rows 34.9 to 46.7:
    # rows 34..46. By the downsample ratio it would start at 35.
    **{
        f"real level sizes, row {r}": ((71, 95), slice(r, r + 1), ALL, LEVEL_4_WHOLE, tile(0, 590), 0.0, passes)
        for r, passes in [(33, False), (34, True), (46, True), (47, False)]
    },
}
# fmt: on


@pytest.mark.parametrize(
    ("shape", "rows", "columns", "spans", "window", "minimum", "passes"),
    PICTURE_CASES.values(),
    ids=PICTURE_CASES.keys(),
)
def test_a_picture_passes_the_windows_it_holds_enough_of(
    shape: tuple[int, int],
    rows: slice,
    columns: slice,
    spans: Placement,
    window: Placement,
    minimum: float,
    passes: bool,
) -> None:
    mask = PictureMask(raster(shape, rows, columns), spans)

    assert mask.passes(window, minimum) is passes


# Level 1 at a downsample of 2: this window is level-0 200..400 on both axes.
WINDOW = on(1, 100, 100, 100, 100)
POLYGON_CASES = {
    "touching its edge": ([box(400, 200, 800, 600)], WINDOW, 0.0, False),
    "sharing a sliver": ([box(399, 200, 800, 600)], WINDOW, 0.0, True),
    "elsewhere": ([box(0, 0, 100, 100)], WINDOW, 0.0, False),
    "no regions": ([], WINDOW, 0.0, False),
    # The minimum share does not apply to regions.
    "a sliver at a high minimum": ([box(399, 399, 800, 800)], WINDOW, 0.9, True),
}


@pytest.mark.parametrize(
    ("shapes", "window", "minimum", "passes"),
    POLYGON_CASES.values(),
    ids=POLYGON_CASES.keys(),
)
def test_a_window_passes_regions_only_if_it_shares_area_with_them(
    shapes: list[Any], window: Placement, minimum: float, passes: bool
) -> None:
    assert PolygonMask(tuple(shapes)).passes(window, minimum) is passes


WHOLE = on(0, 0, 0, 1000, 1000)


def test_a_picture_covers_a_grid_by_the_cell_centres() -> None:
    # 4 x 4 pixels over 1000 px, 250 a pixel. A 5 x 5 grid has cells of 200 px
    # with centres at 100, 300, 500, 700, 900: pixel columns 0, 1, 2, 2, 3.
    pixels = np.zeros((4, 4), bool)
    pixels[:, 2] = True

    covered = PictureMask(pixels, WHOLE).covers(WHOLE, 5, 5)

    assert covered[0].tolist() == [False, False, True, True, False]
    assert covered.sum() == 10


def test_a_picture_covers_nothing_outside_itself() -> None:
    inside = on(0, 0, 0, 500, 500)
    pixels = np.ones((5, 5), bool)

    covered = PictureMask(pixels, inside).covers(WHOLE, 4, 4)

    # Cell centres at 125 and 375 are inside the 500 px the picture spans.
    assert covered.tolist() == [[True] * 2 + [False] * 2] * 2 + [[False] * 4] * 2


def test_a_picture_covers_a_grid_on_another_level() -> None:
    # A level-1 picture of 500 x 500 with only its left half yes, asked about
    # level-0 cells of 250 px: the two left cells.
    pixels = np.zeros((5, 5), bool)
    pixels[:, :3] = True
    picture = PictureMask(pixels, on(1, 0, 0, 500, 500))

    covered = picture.covers(WHOLE, 2, 4)

    assert covered[0].tolist() == [True, True, False, False]


def test_regions_cover_the_cells_whose_centre_they_hold() -> None:
    # 10 x 10 cells of 100 px have centres at 50, 150, ...; the box holds the
    # centres 250..650 across (columns 2 to 6) and 250..550 down (rows 2 to 5).
    regions = PolygonMask((box(240, 240, 700, 560),))

    covered = regions.covers(WHOLE, 10, 10)

    expected = np.zeros((10, 10), bool)
    expected[2:6, 2:7] = True
    np.testing.assert_array_equal(covered, expected)


def test_regions_cover_a_grid_of_a_deeper_level_in_level_zero_pixels() -> None:
    level_1 = on(1, 0, 0, 500, 500)
    regions = PolygonMask((box(0, 0, 500, 1000),))

    covered = regions.covers(level_1, 2, 2)

    assert covered.tolist() == [[True, False], [True, False]]


def test_no_regions_cover_nothing() -> None:
    assert not PolygonMask(()).covers(WHOLE, 3, 3).any()


def test_two_pictures_meet_on_the_finer_grid() -> None:
    coarse = np.zeros((2, 2), bool)
    coarse[:, 0] = True
    fine = np.ones((4, 4), bool)
    fine[0] = False

    for one, other in [(coarse, fine), (fine, coarse)]:
        meet = intersect(PictureMask(one, WHOLE), PictureMask(other, WHOLE))
        assert isinstance(meet, PictureMask)
        assert meet.pixels.shape == (4, 4)
        expected = np.zeros((4, 4), bool)
        expected[1:, :2] = True
        np.testing.assert_array_equal(meet.pixels, expected)


def test_a_picture_meets_regions_on_its_own_grid() -> None:
    picture = PictureMask(np.ones((4, 4), bool), WHOLE)
    regions = PolygonMask((box(0, 0, 500, 1000),))

    for meet in (intersect(picture, regions), intersect(regions, picture)):
        assert isinstance(meet, PictureMask)
        assert meet.pixels[:, :2].all() and not meet.pixels[:, 2:].any()


def test_regions_meet_regions_in_the_area_both_hold() -> None:
    meet = intersect(
        PolygonMask((box(0, 0, 500, 500),)), PolygonMask((box(400, 400, 900, 900),))
    )

    assert isinstance(meet, PolygonMask)
    assert meet.passes(on(0, 450, 450, 20, 20), 0.0)
    assert not meet.passes(on(0, 200, 200, 20, 20), 0.0)
    assert not meet.passes(on(0, 600, 600, 20, 20), 0.0)


def test_a_picture_is_its_own_picture_and_regions_have_none() -> None:
    picture = PictureMask(np.ones((2, 2), bool), WHOLE)

    assert picture.as_picture() is picture
    with pytest.raises(InvalidInvocation, match="regions"):
        PolygonMask(()).as_picture()


def test_the_placement_of_a_map_follows_its_cells_not_the_level() -> None:
    padded = on(0, 10, 20, 1000, 700, 0.25)

    over = padded.over(rows=200, columns=300)

    assert (over.width, over.height) == (1200, 800)
    assert (over.level, over.x, over.y, over.scale) == (0, 10, 20, 0.25)
