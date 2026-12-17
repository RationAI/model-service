"""The `center_crop` transform: the centre square of each tile."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from pydantic import Field

from components import Options, Transform, Value


class CenterCropOptions(Options):
    """Options of the `center_crop` transform.

    Attributes:
        size: The edge of the square kept, in pixels.
    """

    size: int = Field(
        gt=0, description="The edge of the centre square kept, in pixels.", strict=True
    )


class CenterCrop(Transform):
    """Keeps the centre square of each uint8 tile, as torchvision's `CenterCrop`.

    `pre: [{use: center_crop, size: 224}]` keeps the centre 224 px. An odd
    margin puts the extra pixel where torchvision does (it rounds half to
    even), and a tile smaller than `size` is padded with zeros first, also as
    torchvision does.
    """

    name = "center_crop"
    Options = CenterCropOptions
    example_options: ClassVar[dict[str, Any]] = {"size": 224}
    takes: ClassVar[Value] = Value(type="image", dtype="uint8", shape=(3, None, None))
    gives: ClassVar[Value] = Value(
        type="image", dtype="uint8", shape=(3, "size", "size")
    )
    options: CenterCropOptions

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Crop every tile to its centre square.

        Args:
            values: Tiles, uint8 `(items, 3, height, width)`.

        Returns:
            The tiles as `(items, 3, size, size)`.
        """
        size = self.options.size
        tiles = values
        height, width = tiles.shape[2:]
        if height < size or width < size:
            pad_h, pad_w = max(size - height, 0), max(size - width, 0)
            tiles = np.pad(
                tiles,
                (
                    (0, 0),
                    (0, 0),
                    (pad_h // 2, (pad_h + 1) // 2),
                    (pad_w // 2, (pad_w + 1) // 2),
                ),
            )
            height, width = tiles.shape[2:]
        top = round((height - size) / 2)
        left = round((width - size) / 2)
        return tiles[:, :, top : top + size, left : left + size]
