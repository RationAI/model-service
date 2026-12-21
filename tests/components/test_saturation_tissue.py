"""`saturation_tissue`: the prostate app's tissue mask, read at a fixed level index."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING

import numpy as np

from components import Mask
from components.slides.tissue import _TwoClassOtsu
from components.transforms.saturation_tissue import SaturationTissue
from components.value_types.slide import as_input as as_slide
from tests.components.helpers import fake_slide
from tests.components.helpers.splitting import make_mask


if TYPE_CHECKING:
    from pathlib import Path


def painted() -> np.ndarray:
    """White glass with a pink block, a pink speck outside it and a glass hole inside."""
    pixels = np.full((100, 120, 3), 242, np.uint8)
    pixels[20:70, 20:80] = (190, 110, 170)
    pixels[40:43, 40:43] = 242
    pixels[85:88, 100:103] = (190, 110, 170)
    return pixels


def tissue(path: Path, **options: int) -> Mask:
    with ExitStack() as stack:
        slide = stack.enter_context(as_slide(path, "slide"))
        mask = make_mask(SaturationTissue.from_options(options), slide, {}, stack)
    picture = mask.values[0]
    assert isinstance(picture, Mask)
    return picture


def test_saturation_marks_the_coloured_block_as_tissue_and_cleans_its_edges(
    tmp_path: Path,
) -> None:
    path = fake_slide(tmp_path / "slide.tiff", painted())

    picture = tissue(path)

    assert picture.pixels.shape == (100, 120)
    assert picture.pixels[45, 50]
    # Closing fills the 3 px hole; opening drops the 3 px speck.
    assert picture.pixels[41, 41]
    assert not picture.pixels[86, 101]
    assert not picture.pixels[:15].any()
    # A disc of radius 10 does not fit into the block's corner: opening rounds it.
    assert not picture.pixels[20, 20]
    assert picture.pixels[45, 21]


def test_a_level_beyond_the_last_is_clamped_to_it(tmp_path: Path) -> None:
    big = np.kron(painted(), np.ones((16, 16, 1), np.uint8))
    path = fake_slide(tmp_path / "slide.tiff", big, pyramid=True)

    picture = tissue(path, level=50)

    # The coarsest level is smaller than the base, and the mask spans it.
    assert 0 < picture.placement.level_size[0] < 1920
    assert picture.pixels.shape == picture.placement.level_size[::-1]


def test_the_threshold_falls_on_a_populated_grey_value_and_that_value_is_background() -> (
    None
):
    import pyvips

    # The app's quirk, kept for parity: the histogram puts the threshold's own
    # bin above it, yet the comparison is `>`, so pixels at 101 are background.
    hist = np.zeros(256, np.uint32)
    hist[100], hist[101] = 50, 50
    otsu = _TwoClassOtsu()

    [threshold] = otsu.otsu_threshold(hist)
    kept = otsu.apply_threshold(
        pyvips.Image.new_from_array([[100, 101, 102]]), [threshold]
    )

    assert threshold == 101
    assert kept.numpy().tolist() == [[0, 0, 255]]
