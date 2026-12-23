"""The `score_pyramid` data format: a score map as a pyramidal 8-bit BigTIFF."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import tifffile

from components import Items, Placement
from components.value_types import score_pyramid


if TYPE_CHECKING:
    from pathlib import Path


def test_a_score_map_is_written_as_a_pyramid_of_its_level(tmp_path: Path) -> None:
    # Cells of 2 x 2 level pixels; the grid reaches past the 600 x 400 level.
    scores = np.full((1, 201, 301), 0.6, np.float32)
    scores[0, 0, 0] = 1.0
    scores[0, 0, 1] = np.nan
    level = Placement(1, 0, 0, 602, 402, 2.0, (600, 400), (0.5, 0.25), 0.5)
    path = tmp_path / "map.tif"

    score_pyramid.write_item(path, Items.one(scores, level))

    with tifffile.TiffFile(path) as tiff:
        assert tiff.is_bigtiff
        assert [page.shape for page in tiff.pages] == [(400, 600), (200, 300)]
        first = tiff.pages.first
        assert (
            first.is_tiled and first.compression == tifffile.COMPRESSION.ADOBE_DEFLATE
        )
    pyramid = score_pyramid.read(path)
    assert pyramid.values.dtype == np.uint8
    np.testing.assert_array_equal(pyramid.values[:2, :4], [[255, 255, 0, 0]] * 2)
    assert (pyramid.values[2:, 4:] == 153).all()
    np.testing.assert_allclose(pyramid.mpp, (0.5, 0.25))
