"""Tissue detection runs on the coarse level and filters tiles by tissue share."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ratiopath.openslide import OpenSlide

from components import InvalidInvocation, Placement, Validity
from components.slides import tissue
from tests.components.helpers import fake_slide


def slide_pixels() -> np.ndarray:
    rng = np.random.default_rng(0)
    # Mild noise, as on a coarse pyramid level; multi-Otsu needs a few grey values.
    pixels = np.clip(242 + rng.normal(0, 0.5, (200, 300, 3)), 0, 255).astype(np.uint8)
    pixels[50:150, 50:150] = (190, 110, 170)  # H&E tissue
    pixels[60:70, 60:70] = (120, 60, 140)  # darker nucleus-rich patch
    return pixels


class TissueTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "slide.tiff"
        # 2400x1600 at 0.5 µm/px; the level closest to 8 µm/px is 16x smaller.
        big = np.kron(slide_pixels(), np.ones((8, 8, 1), dtype=np.uint8))
        fake_slide(self.path, big, mpp=0.5, pyramid=True)

    def test_mask_comes_from_the_coarse_level_and_finds_the_tissue(self) -> None:
        with OpenSlide(str(self.path)) as slide:
            mask = tissue.find_tissue(slide)

        self.assertEqual(mask.pixels.shape, (100, 150))
        self.assertTrue(mask.pixels[30:70, 30:70].all())
        self.assertFalse(mask.pixels[:20].any())

    def test_a_slide_without_a_coarse_level_is_refused(self) -> None:
        import pyvips

        # One level of 8100 x 8000 px: more than `MAX_PIXELS` to read at once.
        path = self.path.with_name("flat.tiff")
        image = pyvips.Image.black(8100, 8000, bands=3).cast("uchar")
        image.set_type(
            pyvips.GValue.gstr_type,
            "image-description",
            "Aperio Image Library v12.0.0\n8100x8000 |AppMag = 20|MPP = 0.5",
        )
        image.tiffsave(
            str(path), tile=True, compression="deflate", xres=2000, yres=2000
        )

        with OpenSlide(str(path)) as slide, self.assertRaises(InvalidInvocation):
            tissue.find_tissue(slide)

    def test_min_valid_fraction_skips_tiles_mostly_glass(self) -> None:
        # Level 0 tile at (300, 300) of 200 px: tissue (400..1200) covers a quarter of it.
        with OpenSlide(str(self.path)) as slide:
            width, height = slide.level_dimensions[0]
            band = Validity().narrow_raster(
                tissue.find_tissue(slide).pixels,
                level := Placement(
                    0, 0, 0, width, height, 1.0, (width, height), (0.5, 0.5)
                ),
            )

        def tile(x: int, y: int) -> Placement:
            return replace(level, x=x, y=y, width=200, height=200)

        self.assertTrue(band.passes(tile(300, 300), 0.0))
        self.assertFalse(band.passes(tile(300, 300), 0.6))
        self.assertTrue(band.passes(tile(500, 500), 0.6))
        self.assertFalse(band.passes(tile(0, 0), 0.0))
