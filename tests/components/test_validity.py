"""The validity band: which windows pass.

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

from components import Placement, Validity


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


def test_a_band_with_no_layers_and_no_regions_passes_everything() -> None:
    band = Validity()

    assert band.passes(tile(0, 0), 0.0)
    assert band.passes(tile(0, 0), 0.99)


def test_narrowing_leaves_the_band_it_started_from_alone() -> None:
    band = Validity()

    narrowed = band.narrow_raster(np.zeros((12, 16), bool), LEVEL_1_WHOLE)

    assert band.layers == ()
    assert len(narrowed.layers) == 1
    assert band.passes(tile(0, 0)) and not narrowed.passes(tile(0, 0))


ALL = slice(None)
LEVEL_1_PART = replace(LEVEL_1_WHOLE, x=400, y=400, width=400, height=400)


# Each case: a raster's shape, the rows and columns of it that are valid, the
# placement it spans, the tile asked about, the minimum share, and the answer.
# The expected windows are worked out in the comments.
# fmt: off
RASTER_CASES = {
    # 120 x 160 over 1200 x 1600: the tile at (300, 300) is columns 30:50 and
    # rows 30:50, of which columns 40:50 are valid, so half; the share must be
    # strictly above the minimum.
    "half valid, minimum below": ((120, 160), ALL, slice(40, 100), LEVEL_1_WHOLE, tile(300, 300), 0.49, True),
    "half valid, minimum at": ((120, 160), ALL, slice(40, 100), LEVEL_1_WHOLE, tile(300, 300), 0.5, False),
    # Zero asks for any valid pixel: one column of 20 is 0.05.
    "one column, zero": ((120, 160), ALL, slice(49, 50), LEVEL_1_WHOLE, tile(300, 300), 0.0, True),
    "one column, below its share": ((120, 160), ALL, slice(49, 50), LEVEL_1_WHOLE, tile(300, 300), 0.04, True),
    "one column, at its share": ((120, 160), ALL, slice(49, 50), LEVEL_1_WHOLE, tile(300, 300), 0.05, False),
    "one column, elsewhere": ((120, 160), ALL, slice(49, 50), LEVEL_1_WHOLE, tile(0, 0), 0.0, False),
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
        f"raster on another level, column {c}": ((71, 95), ALL, slice(c, c + 1), LEVEL_3_WHOLE, tile(300, 300), 0.0, passes)
        for c, passes in [(16, False), (17, True), (29, True), (30, False)]
    },
    # Level 1 pixels 400..800 across, 10 px per raster pixel: the tile at x=500
    # starts 100 px in, at column 10, and is 20 columns wide.
    "raster over part of the slide, before": ((40, 40), ALL, slice(30, 31), LEVEL_1_PART, tile(500, 500), 0.0, False),
    "raster over part of the slide, on": ((40, 40), ALL, slice(30, 31), LEVEL_1_PART, tile(520, 500), 0.0, True),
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
    RASTER_CASES.values(),
    ids=RASTER_CASES.keys(),
)
def test_a_raster_layer_passes_the_windows_it_holds_enough_of(
    shape: tuple[int, int],
    rows: slice,
    columns: slice,
    spans: Placement,
    window: Placement,
    minimum: float,
    passes: bool,
) -> None:
    band = Validity().narrow_raster(raster(shape, rows, columns), spans)

    assert band.passes(window, minimum) is passes


def test_each_layer_is_asked_at_its_own_scale() -> None:
    # The tile is columns 30:50 in the level-1 raster and 17:28 in the
    # level-3 one. The first is valid on the left half of the window (30:40),
    # the second on the right half (22:28).
    coarse = raster((71, 95), slice(None), slice(22, 28))
    fine = raster((120, 160), slice(None), slice(30, 40))
    band = (
        Validity()
        .narrow_raster(fine, LEVEL_1_WHOLE)
        .narrow_raster(coarse, LEVEL_3_WHOLE)
    )

    # Each layer is half valid in its window; one raster of their AND
    # would be empty there.
    assert band.passes(tile(300, 300), 0.4)
    assert not band.passes(tile(300, 300), 0.5)


def test_every_layer_must_say_yes() -> None:
    everywhere = np.ones((120, 160), bool)
    nowhere = np.zeros((71, 95), bool)

    band = (
        Validity()
        .narrow_raster(everywhere, LEVEL_1_WHOLE)
        .narrow_raster(nowhere, LEVEL_3_WHOLE)
    )

    assert not band.passes(tile(300, 300))


# Level 1 at a downsample of 2: this window is level-0 200..400 on both axes.
WINDOW = on(1, 100, 100, 100, 100)
REGION_CASES = {
    "touching its edge": ([[box(400, 200, 800, 600)]], WINDOW, 0.0, False),
    "sharing a sliver": ([[box(399, 200, 800, 600)]], WINDOW, 0.0, True),
    "elsewhere": ([[box(0, 0, 100, 100)]], WINDOW, 0.0, False),
    "no regions": ([[]], WINDOW, 0.0, False),
    # The minimum share does not apply to regions.
    "a sliver at a high minimum": ([[box(399, 399, 800, 800)]], WINDOW, 0.9, True),
    # Narrowing twice keeps what both cover.
    **{
        f"twice, window at {x}": (
            [[box(0, 0, 500, 500)], [box(400, 400, 900, 900)]],
            on(0, x, x, 100, 100),
            0.0,
            passes,
        )
        for x, passes in [(200, False), (450, True), (500, False), (600, False)]
    },
}


@pytest.mark.parametrize(
    ("narrowings", "window", "minimum", "passes"),
    REGION_CASES.values(),
    ids=REGION_CASES.keys(),
)
def test_a_window_passes_only_if_it_shares_area_with_every_set_of_regions(
    narrowings: list[list[Any]], window: Placement, minimum: float, passes: bool
) -> None:
    band = Validity()
    for shapes in narrowings:
        band = band.narrow_regions(shapes)

    assert band.passes(window, minimum) is passes


def test_regions_and_a_raster_must_both_say_yes() -> None:
    inside = box(400, 400, 800, 800)
    window = on(0, 450, 450, 100, 100)
    elsewhere = on(0, 0, 0, 100, 100)
    whole = on(0, 0, 0, 1000, 1000)
    valid_here = raster((100, 100), slice(40, 60), slice(40, 60))
    band = Validity().narrow_regions([inside]).narrow_raster(valid_here, whole)

    assert band.passes(window)
    assert not band.passes(elsewhere)
    valid_far = raster((100, 100), slice(0, 10), slice(0, 10))
    assert (
        not Validity()
        .narrow_regions([inside])
        .narrow_raster(valid_far, whole)
        .passes(window)
    )


def test_the_placement_of_a_map_follows_its_cells_not_the_level() -> None:
    padded = on(0, 10, 20, 1000, 700, 0.25)

    over = padded.over(rows=200, columns=300)

    assert (over.width, over.height) == (1200, 800)
    assert (over.level, over.x, over.y, over.scale) == (0, 10, 20, 0.25)
