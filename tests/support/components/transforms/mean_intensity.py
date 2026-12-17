from __future__ import annotations

from typing import ClassVar

import numpy as np
from pydantic import Field

from components import Options, Transform, Value


class MeanIntensityOptions(Options):
    channels: int = Field(1, ge=1, le=3, description="Colour channels to score.")
    scale: float = Field(1.0, gt=0, description="Multiplies every score.")


class MeanIntensity(Transform):
    """Test transform: the mean of each colour channel of a tile, scaled."""

    name = "mean_intensity"
    Options = MeanIntensityOptions
    options: MeanIntensityOptions
    takes: ClassVar[Value] = Value(type="image", dtype="uint8", shape=(3, None, None))
    gives: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=("channels", 1, 1)
    )

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Score each tile: one value per channel."""
        tiles = values[:, : self.options.channels].astype(np.float32)
        scores = tiles.mean(axis=(2, 3), keepdims=True) / 255 * self.options.scale
        return scores.astype(np.float32)
