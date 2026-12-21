"""Find tissue on a slide's coarse level so tiles of empty glass can be skipped.

Detection is ratiopath's `tissue_mask` (grayscale, multi-Otsu, closing and
opening) on the level ratiopath's `read_tile` reads, with transparent regions
(e.g. in MIRAX slides) composited onto white. Multi-Otsu treats only the
brightest class as glass, so on a slide with little tissue and a large white
fill, real glass can come out as tissue: filtering then skips less, it never
drops tissue. This is a stopgap until QC publishes tissue masks; the
`tissue_otsu` item transform runs it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyvips
from ratiopath.masks.tissue_mask import tissue_mask
from ratiopath.masks.vips_filters import (
    VipsClosing,
    VipsCompose,
    VipsMultiOtsu,
    VipsOpening,
    VipsSaturationFilter,
)

from components import InvalidInvocation


if TYPE_CHECKING:
    from numpy.typing import NDArray
    from ratiopath.openslide import OpenSlide


TISSUE_MPP = 8.0
# The level is read into memory; a slide without a coarse level would not fit.
MAX_PIXELS = 64_000_000


@dataclass(frozen=True, slots=True)
class TissueMask:
    """Tissue pixels of one slide level, which spans the whole slide.

    Attributes:
        pixels: True where a pixel is tissue.
        level: The slide level the pixels belong to.
    """

    pixels: NDArray[np.bool_]
    level: int


def find_tissue(slide: OpenSlide) -> TissueMask:
    """Find tissue on the level closest to `TISSUE_MPP`.

    Args:
        slide: Open slide with an mpp.

    Returns:
        The tissue mask.

    Raises:
        InvalidInvocation: The closest level exceeds `MAX_PIXELS`, or it has
            fewer than four grey values to threshold.
    """
    level = slide.closest_level(TISSUE_MPP)
    image = _read_level(slide, level)
    try:
        mask = tissue_mask(image, slide.slide_resolution(level))
    except ValueError as error:  # multi-Otsu needs at least four grey values
        raise InvalidInvocation(
            "the slide is too uniform for tissue detection; "
            "use a pipeline without tissue detection"
        ) from error
    return TissueMask(mask.numpy() > 0, level)


def _read_level(slide: OpenSlide, level: int) -> pyvips.Image:
    """Read a whole level, transparent regions composited onto white.

    Args:
        slide: Open slide.
        level: The level to read.

    Returns:
        The level as an sRGB image.

    Raises:
        InvalidInvocation: The level exceeds `MAX_PIXELS`.
    """
    width, height = slide.level_dimensions[level]
    if width * height > MAX_PIXELS:
        raise InvalidInvocation(
            f"level {level} of the slide is {width}x{height} px, too large to "
            "read for tissue detection; use a pipeline without tissue detection"
        )
    rgb = slide.read_tile(0, 0, width, height, level)
    return pyvips.Image.new_from_array(rgb).copy(interpretation="srgb")


class _TwoClassOtsu(VipsMultiOtsu):  # type: ignore[misc]  # ratiopath is untyped
    """Otsu's two-class threshold, kept as the prostate app computed it, with `>`.

    Ratiopath's `VipsOtsu` is the four-class grayscale variant; this one
    reproduces the app: the threshold is the first of the 256 grey values that
    minimises the weighted variance of the classes below and from it.
    """

    def otsu_threshold(self, hist: NDArray[np.uint32]) -> list[float]:
        """Find the threshold of a 256-bin histogram.

        Args:
            hist: Pixel counts per grey value.

        Returns:
            The threshold in a list, as ratiopath's filters expect.
        """
        bins = np.arange(256)
        total = hist.sum()
        best, best_criterion = 0, np.inf
        for threshold in range(1, 256):
            below, above = hist[:threshold], hist[threshold:]
            weight_below, weight_above = below.sum() / total, above.sum() / total
            if weight_below == 0 or weight_above == 0:
                continue
            mean_below = np.average(bins[:threshold], weights=below)
            mean_above = np.average(bins[threshold:], weights=above)
            criterion = weight_below * np.average(
                (bins[:threshold] - mean_below) ** 2, weights=below
            ) + weight_above * np.average(
                (bins[threshold:] - mean_above) ** 2, weights=above
            )
            if criterion < best_criterion:
                best, best_criterion = threshold, criterion
        return [best]

    def apply_threshold(
        self, image: pyvips.Image, thresholds: list[float]
    ) -> pyvips.Image:
        """Mark what is above the threshold."""
        return image > thresholds[0]


# Closing then opening with a disc of 10 px: a resolution of 1 µm/px makes
# ratiopath's `disc_factor` of 10 µm that many pixels at any level.
_PIXELS = (1.0, 1.0)


def find_saturation_tissue(slide: OpenSlide, level: int) -> TissueMask:
    """Find tissue as the prostate app did: saturation, Otsu, closing, opening.

    Args:
        slide: Open slide.
        level: The level to read, clamped to the slide's last.

    Returns:
        The tissue mask of that level.

    Raises:
        InvalidInvocation: The level exceeds `MAX_PIXELS`.
    """
    level = min(level, slide.level_count - 1)
    image = _read_level(slide, level)
    mask, _ = VipsCompose(
        [VipsSaturationFilter(), _TwoClassOtsu(), VipsClosing(), VipsOpening()]
    )(image, _PIXELS)
    return TissueMask(mask.numpy() > 0, level)
