"""`mask_pixelmap`: a mask grid as an EMPAIA continuous pixelmap."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from components import Commit, EmpaiaGatewayError, EmpaiaOutput, Publisher
from components.providers.empaia.publishers.continuous_pixelmap import (
    ContinuousPixelmapOptions,
    PixelGrid,
    build_pixelmap,
)
from components.value_types import mask as mask_grid


if TYPE_CHECKING:
    from pathlib import Path

    from components import EmpaiaJobGateway


class MaskPixelmap(Publisher):
    """Publishes a mask grid as a continuous pixelmap on the app's slide.

    The pixelmap is 1 where the mask says yes and 0 elsewhere, over the whole
    raster: a cell outside the mask is a known answer, not one nobody gave.
    A mask that holds nothing is published as all zeros. It is built into the
    same pyramid as a score grid. EMPAIA pixelmaps need a whole-pixel square
    cell, so a mask whose cell is not a whole square of pixels is refused at
    publish.
    """

    name = "mask_pixelmap"
    Options = ContinuousPixelmapOptions
    reads_type = "mask"
    emits = frozenset({"continuous_pixelmap"})
    example_options: ClassVar[dict[str, Any]] = {"type": "continuous_pixelmap"}
    options: ContinuousPixelmapOptions

    def io_fragment(self, item: EmpaiaOutput) -> dict[str, Any]:
        """Declare a continuous pixelmap on the app's slide.

        Args:
            item: The output; `slide` names the app's slide.

        Returns:
            The pixelmap entry, referencing the slide.
        """
        return {"type": "continuous_pixelmap", "reference": f"io.{item.slide}"}

    async def prepare(
        self,
        gateway: EmpaiaJobGateway,
        item: EmpaiaOutput,
        artifact: Path,
        media_type: str,
    ) -> Commit:
        """Read the mask grid and build its pixelmap pyramid without writing.

        Args:
            gateway: The job's gateway; slide info is read now, the upload
                happens on commit.
            item: The output; also the pixelmap's name.
            artifact: The stored mask grid.
            media_type: Its stored media type.

        Returns:
            The commit that uploads the pixelmap.

        Raises:
            EmpaiaGatewayError: Not retryable if the file is not a readable
                mask grid, or has a cell that is not a whole
                square of pixels; as the gateway raises it if reading slide
                info fails.
        """
        try:
            grid = await asyncio.to_thread(mask_grid.read, artifact, media_type)
        except (OSError, ValueError, KeyError) as error:
            raise EmpaiaGatewayError.invalid(
                "EMPAIA output artifact is not a readable mask grid"
            ) from error
        cell_x, cell_y = grid.cell_size
        if cell_x != cell_y or cell_x != int(cell_x):
            raise EmpaiaGatewayError.invalid(
                "EMPAIA pixelmaps need a whole-pixel square cell size; "
                f"the grid's is {cell_x} x {cell_y}"
            )
        return await build_pixelmap(
            gateway,
            item,
            PixelGrid(
                grid.values.astype(np.float32),
                np.ones(grid.values.shape, bool),
                grid.level_size,
                int(cell_x),
            ),
            self.options.tile_size,
        )
