"""Fake slides and masks for component and pipeline tests."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def fake_slide(
    path: Path,
    pixels: np.ndarray | None = None,
    *,
    mpp: float = 0.5,
    pyramid: bool = False,
) -> Path:
    """Write an Aperio-style tiled TIFF that OpenSlide and pyvips can open.

    Args:
        path: Where to write the slide.
        pixels: Level-0 RGB pixels (height, width, 3) as uint8; by default a
            256 x 256 slide of noisy pink tissue on white glass.
        mpp: Microns per pixel at level 0.
        pyramid: Whether to write lower-resolution levels too.

    Returns:
        The path written.
    """
    import pyvips

    if pixels is None:
        pixels = _tissue_on_glass()
    height, width = pixels.shape[:2]
    image = pyvips.Image.new_from_array(pixels)
    image.set_type(
        pyvips.GValue.gstr_type,
        "image-description",
        f"Aperio Image Library v12.0.0\n{width}x{height} |AppMag = 20|MPP = {mpp}",
    )
    image.tiffsave(
        str(path),
        tile=True,
        tile_width=128,
        tile_height=128,
        compression="deflate",
        xres=1000 / mpp,
        yres=1000 / mpp,
        pyramid=pyramid,
    )
    return path


def positional_pixels(width: int, height: int) -> np.ndarray:
    """Pixels that spell their own position: a level of `positional_slide`.

    The pixel at (x, y) is `(x % 256, y % 256, x // 256 + 16 * (y // 256))`,
    so a position below 4096 along each axis reads back from its three
    channels alone.

    Args:
        width: Level width in pixels.
        height: Level height in pixels.

    Returns:
        uint8 pixels (height, width, 3).
    """
    y, x = np.mgrid[:height, :width]
    return np.stack([x % 256, y % 256, x // 256 + 16 * (y // 256)], axis=-1).astype(
        np.uint8
    )


def position_of(pixels: np.ndarray) -> np.ndarray:
    """Read positions back from `positional_pixels`.

    Args:
        pixels: uint8 (..., 3) pixels, channels last.

    Returns:
        int64 (..., 2) of x and y, as the pixels' level counts them.
    """
    r, g, b = (pixels[..., i].astype(np.int64) for i in range(3))
    return np.stack([r + 256 * (b % 16), g + 256 * (b // 16)], axis=-1)


def corner(tile: np.ndarray) -> np.ndarray:
    """Where a `positional_slide` tile starts: its top-left pixel's position.

    Args:
        tile: uint8 `(3, height, width)` read from a positional slide.

    Returns:
        float32 `(2,)` of x and y in the tile's level pixels.
    """
    return position_of(tile[:, 0, 0]).astype(np.float32)


# Glass on `positional_slide`, in level-0 pixels: tissue detection skips it.
GLASS = ((0, 0, 900, 900), (2000, 1200, 3040, 2280))


def positional_slide(
    path: Path,
    *,
    size: tuple[int, int] = (3040, 2280),
    downsamples: Sequence[float] = (1, 1.9, 4, 16, 32),
    mpp: float = 0.25,
    glass: Sequence[tuple[int, int, int, int]] = (),
) -> Path:
    """Write a pyramidal Aperio-style TIFF whose pixels spell their position.

    Every level is `positional_pixels` of its own size, so a tile read at any
    level says where it came from, in that level's pixels. Level sizes are
    `round(size / downsample)`, so most downsamples are not whole numbers.

    Args:
        path: Where to write the slide.
        size: Level-0 width and height.
        downsamples: Each level's downsample from level 0, finest first; the
            first must be 1.
        mpp: Microns per pixel at level 0.
        glass: Rectangles `(x0, y0, x1, y1)` in level-0 pixels painted white on
            every level, so tissue detection has background to skip; their
            pixels no longer spell a position.

    Returns:
        The path written.
    """
    import tifffile

    width, height = size
    description = (
        f"Aperio Image Library v12.0.0\n{width}x{height} |AppMag = 20|MPP = {mpp}"
    )
    with tifffile.TiffWriter(path) as writer:
        for index, downsample in enumerate(downsamples):
            level_width = round(width / downsample)
            level_height = round(height / downsample)
            pixels = positional_pixels(level_width, level_height)
            for x0, y0, x1, y1 in glass:
                pixels[
                    int(y0 / downsample) : math.ceil(y1 / downsample),
                    int(x0 / downsample) : math.ceil(x1 / downsample),
                ] = 255
            # Pixels per centimetre, as OpenSlide reads this level's mpp.
            per_cm = 10_000 / (mpp * downsample)
            writer.write(
                pixels,
                tile=(256, 256),
                compression="deflate",
                predictor=True,
                photometric="rgb",
                description=description if index == 0 else "",
                subfiletype=0 if index == 0 else 1,
                resolution=(per_cm, per_cm),
                resolutionunit="CENTIMETER",
            )
    return path


def mask_file(
    path: Path, pixels: np.ndarray, *, levels: Sequence[np.ndarray] = ()
) -> Path:
    """Write a tiled TIFF of a yes/no mask, the way a mask input is given.

    Args:
        path: Where to write the mask.
        pixels: `(rows, columns)` booleans for level 0, True for keep; they
            are written as 255 and 0 in one grey channel.
        levels: Booleans for each coarser level, finest first.

    Returns:
        The path written.
    """
    import tifffile

    with tifffile.TiffWriter(path) as writer:
        for index, level in enumerate((pixels, *levels)):
            writer.write(
                level.astype(np.uint8) * 255,
                tile=(16, 16),
                compression="deflate",
                photometric="minisblack",
                subfiletype=0 if index == 0 else 1,
            )
    return path


def _tissue_on_glass() -> np.ndarray:
    """A deterministic slide: a pink disc of noisy tissue on white glass."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:256, :256]
    tissue = (x - 128) ** 2 + (y - 128) ** 2 < 80**2
    pixels = np.full((256, 256, 3), 245, np.uint8)
    pink = np.array([200, 120, 170]) + rng.normal(0, 12, (256, 256, 3))
    pixels[tissue] = np.clip(pink[tissue], 0, 255).astype(np.uint8)
    return pixels
