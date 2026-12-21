"""The `mask_grid` data format: the npz layout under a versioned media type."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from shapely import box

from components import InvalidInvocation, Items, PictureMask, Placement, PolygonMask
from components.value_types import mask as mask_grid


if TYPE_CHECKING:
    from pathlib import Path


LEVEL_1 = Placement(1, 0, 0, 300, 200, 2.0, (300, 200), (0.52, 0.51))


def test_a_picture_is_written_as_a_mask_grid_with_the_cells_it_spans(
    tmp_path: Path,
) -> None:
    pixels = np.array([[True, False, False], [False, True, True]])
    item = Items.one(PictureMask(pixels, LEVEL_1), LEVEL_1)

    mask_grid.write_item(tmp_path / "mask.npz", item)

    grid = mask_grid.read(tmp_path / "mask.npz")
    np.testing.assert_array_equal(grid.values, pixels)
    # 300 x 200 level pixels over 3 columns and 2 rows.
    assert (grid.level, grid.level_size, grid.cell_size, grid.mpp) == (
        1,
        (300, 200),
        (100.0, 100.0),
        (0.52, 0.51),
    )


def test_a_mask_of_regions_has_no_grid_to_write(tmp_path: Path) -> None:
    item = Items.one(PolygonMask((box(0, 0, 10, 10),)), LEVEL_1)

    with pytest.raises(InvalidInvocation, match="no grid"):
        mask_grid.write_item(tmp_path / "mask.npz", item)


def test_a_reader_refuses_a_version_it_does_not_know(tmp_path: Path) -> None:
    item = Items.one(PictureMask(np.ones((2, 3), bool), LEVEL_1), LEVEL_1)
    mask_grid.write_item(tmp_path / "mask.npz", item)
    newer = mask_grid.FORMAT.media_type.replace("version=1", "version=2")

    assert mask_grid.FORMAT.media_type == (
        "application/vnd.rationai.mask-grid+npz; version=1"
    )
    with pytest.raises(mask_grid.UnsupportedFormat, match="version=2"):
        mask_grid.read(tmp_path / "mask.npz", media_type=newer)
