"""The steps that give a number: `max`, `mean`, `fraction` and `divide`.

Score maps are 4 rows x 6 columns on a 6 x 4 pixel level, one cell a pixel;
the expected numbers are worked out by hand from the cells written below.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from shapely import box

from components import InvalidInvocation, Items, PictureMask, Placement, PolygonMask
from components.transforms.divide import Divide
from components.transforms.fraction import Fraction
from components.transforms.max import Max
from components.transforms.mean import Mean
from components.transforms.threshold import Threshold


if TYPE_CHECKING:
    from components import ItemTransform

LEVEL = Placement(0, 0, 0, 6, 4, 1.0, (6, 4), (0.5, 0.5))
NAN = np.nan


def scores(*rows: list[float]) -> Items:
    return Items.one(np.array([rows], np.float32), LEVEL)


def mask(*rows: list[int], placement: Placement = LEVEL) -> Items:
    return Items.one(PictureMask(np.array(rows, bool), placement), placement)


def number(step: ItemTransform, items: Items, **others: object) -> float:
    (value,) = step.transform(items, others).values
    return float(value)


MAP = scores(
    [0.1, 0.9, 0.5, NAN, 0.2, 0.7],
    [0.3, 0.6, NAN, NAN, 0.4, 0.8],
    [0.0, 0.0, 0.1, 0.2, NAN, NAN],
    [NAN, NAN, NAN, NAN, NAN, NAN],
)


def test_max_is_the_highest_scored_cell() -> None:
    assert number(Max.from_options({}), MAP) == pytest.approx(0.9)


def test_max_of_a_map_nothing_scored_is_zero() -> None:
    nothing = scores([NAN, NAN], [NAN, NAN])

    assert number(Max.from_options({}), nothing) == 0.0


def test_mean_without_masks_averages_the_scored_cells() -> None:
    # 13 scored cells add up to 4.8.
    assert number(Mean.from_options({}), MAP, masks=[]) == pytest.approx(4.8 / 13)


def test_mean_averages_only_the_cells_every_mask_holds() -> None:
    positive = Threshold.from_options({"at_least": 0.5}).transform(MAP, {})
    left = mask(*[[1, 1, 1, 0, 0, 0]] * 4)

    # Cells >= 0.5 in the left three columns: 0.9, 0.5, 0.6.
    average = number(Mean.from_options({}), MAP, masks=[positive, left])

    assert average == pytest.approx((0.9 + 0.5 + 0.6) / 3)


def test_mean_reads_a_coarser_mask_by_the_cell_centres() -> None:
    # A 2 x 3 picture over the same level: each pixel holds a 2 x 2 block.
    coarse = mask([1, 0, 0], [0, 0, 0])

    # The block is rows 0..1, columns 0..1: 0.1, 0.9, 0.3, 0.6.
    average = number(Mean.from_options({}), MAP, masks=[coarse])

    assert average == pytest.approx((0.1 + 0.9 + 0.3 + 0.6) / 4)


def test_mean_of_nothing_is_zero() -> None:
    nowhere = mask(*[[0] * 6] * 4)

    assert number(Mean.from_options({}), MAP, masks=[nowhere]) == 0.0


def test_fraction_counts_every_cell_of_the_masks_own_grid() -> None:
    positive = Threshold.from_options({"at_least": 0.5}).transform(MAP, {})

    # 0.9, 0.5, 0.7, 0.6, 0.8 of 24 cells; the unscored ones stay in the 24.
    assert number(Fraction.from_options({}), positive) == pytest.approx(5 / 24)


def test_fraction_of_a_mask_of_regions_is_refused() -> None:
    drawn = Items.one(PolygonMask((box(0, 0, 3, 3),)), LEVEL)

    with pytest.raises(InvalidInvocation, match="no cells"):
        number(Fraction.from_options({}), drawn)


def test_divide_gives_the_quotient() -> None:
    top, bottom = (Items.one(x, LEVEL) for x in (0.3, 0.6))

    assert number(Divide.from_options({}), top, denominator=bottom) == pytest.approx(
        0.5
    )


def test_divide_by_zero_is_zero() -> None:
    top, bottom = (Items.one(x, LEVEL) for x in (0.3, 0.0))

    assert number(Divide.from_options({}), top, denominator=bottom) == 0.0
