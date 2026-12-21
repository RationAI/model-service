"""`continuous_pixelmap`: a one-channel score grid as an EMPAIA continuous pixelmap."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import Field

from components import (
    Commit,
    EmpaiaGatewayError,
    EmpaiaOutput,
    Problem,
    Publisher,
    PublisherOptions,
    SlideLevel,
)
from components.value_types import scores as score_grid


if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray

    from components import EmpaiaJobGateway, Value


MIN_PIXELS_PER_SCORE = 4


class ContinuousPixelmapOptions(PublisherOptions):
    """Options of `continuous_pixelmap`."""

    tile_size: int = Field(
        512, ge=256, le=2048, description="Pixelmap tile edge in pixels.", strict=True
    )


class ContinuousPixelmap(Publisher):
    """Publishes a one-channel score grid as a continuous pixelmap on the app's slide.

    The SDK builds the pyramid from the grid: exactly what the model produced,
    in every slide level from the coarsest one that keeps
    `MIN_PIXELS_PER_SCORE` pixels per score down to the slide's coarsest
    level. Tiles are dense, so an unscored cell inside an uploaded tile reads
    0, but a tile without a scored cell is not uploaded. EMPAIA pixelmaps
    carry one channel here, so a multi-channel grid is refused when the
    pipeline loads. The SDK declares the pixelmap's range as [0, 1] and a
    grid with scores outside it is refused, so the grid must hold
    probabilities, not logits.
    """

    name = "continuous_pixelmap"
    Options = ContinuousPixelmapOptions
    reads_type = "scores"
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

    def check(self, value: Value) -> Problem | None:
        """Refuse a grid of more than one channel.

        Args:
            value: The scores the output writes, `(channels, height, width)`.

        Returns:
            The problem, or None for one channel.
        """
        channels = value.shape[0] if value.shape else None
        if channels == 1:
            return None
        return Problem(
            "channels",
            f"a continuous pixelmap carries one channel; the scores have {channels}",
            "A model step whose scores have one channel",
        )

    async def prepare(
        self,
        gateway: EmpaiaJobGateway,
        item: EmpaiaOutput,
        artifact: Path,
        media_type: str,
    ) -> Commit:
        """Read the score grid and build its pixelmap pyramid without writing.

        Args:
            gateway: The job's gateway; slide info is read now, the upload
                happens on commit.
            item: The output; also the pixelmap's name.
            artifact: The stored score grid.
            media_type: Its stored media type.

        Returns:
            The commit that uploads the pixelmap.

        Raises:
            EmpaiaGatewayError: Not retryable if the file is not a readable
                score grid, has more than one channel, scores no part of the
                slide, or scores outside [0, 1]; as the gateway raises it if
                reading slide info fails.
        """
        try:
            grid = await asyncio.to_thread(score_grid.read, artifact, media_type)
        except (OSError, ValueError, KeyError) as error:
            raise EmpaiaGatewayError.invalid(
                "EMPAIA output artifact is not a readable score grid"
            ) from error
        if grid.values.shape[0] != 1:
            raise EmpaiaGatewayError.invalid(
                "EMPAIA pixelmaps of more than one channel are not supported"
            )
        scored_cells = grid.scored
        if not scored_cells.any():
            raise EmpaiaGatewayError.invalid(
                "the model scored no part of the slide, so there is no heatmap"
            )
        if grid.cell_size != int(grid.cell_size):
            raise EmpaiaGatewayError.invalid(
                "EMPAIA pixelmaps need a whole-pixel cell size; "
                f"the grid's is {grid.cell_size}"
            )
        scored = grid.values[0][scored_cells]
        if not ((scored >= 0) & (scored <= 1)).all():
            raise EmpaiaGatewayError.invalid(
                "the scores leave [0, 1], which a continuous pixelmap holds; "
                "the model must output probabilities"
            )
        return await build_pixelmap(
            gateway,
            item,
            PixelGrid(
                grid.values[0], scored_cells, grid.level_size, int(grid.cell_size)
            ),
            self.options.tile_size,
        )


@dataclass(frozen=True)
class PixelGrid:
    """A grid of scores laid over a slide level, as a pixelmap is built from it.

    Attributes:
        values: `(rows, columns)` scores in [0, 1].
        valid: `(rows, columns)`, True where a cell holds a score.
        level_size: The width and height of the level the grid is laid over.
        cell_size: Pixels of that level one cell covers.
    """

    values: NDArray[np.float32]
    valid: NDArray[np.bool_]
    level_size: tuple[int, int]
    cell_size: int


async def build_pixelmap(
    gateway: EmpaiaJobGateway,
    item: EmpaiaOutput,
    grid: PixelGrid,
    tile_size: int,
) -> Commit:
    """Build the pixelmap pyramid of a grid of scores without writing.

    Args:
        gateway: The job's gateway; slide info is read now, the upload
            happens on commit.
        item: The output; also the pixelmap's name.
        grid: The scores and where they lie.
        tile_size: The pixelmap tile edge.

    Returns:
        The commit that uploads the pixelmap.
    """
    from rationai.empaia.utils.scalar_output import ScalarImageOutput

    slide = await gateway.slide_info(item.slide)
    levels = tuple(
        SlideLevel(index=index, width=level.extent.x, height=level.extent.y)
        for index, level in enumerate(slide.levels)
    )
    # The grid names its level by size, EMPAIA's levels by index.
    source = _matching_level(levels, *grid.level_size)
    target = _coarsest_level(levels, source, grid.cell_size)
    scores = ScalarImageOutput(
        values=grid.values,
        valid_mask=grid.valid,
        source_level=source.index,
        cell_size=grid.cell_size,
        legacy_target_level=source.index,
        pixelmap_target_level=target.index,
    )
    tile_sets = await asyncio.to_thread(
        scores.to_pixelmap_pyramid, slide, tile_size, tile_size
    )

    async def commit() -> None:
        """Upload the prepared pixelmap pyramid."""
        await gateway.publish_pixelmap(item.name, slide.id, tile_sets)

    return commit


def _coarsest_level(
    levels: tuple[SlideLevel, ...], level: SlideLevel, spacing: float
) -> SlideLevel:
    """Pick the coarsest level that keeps at least `MIN_PIXELS_PER_SCORE` pixels per score.

    Args:
        levels: The slide's pyramid levels.
        level: The level the scores were computed at.
        spacing: The score cell size, in pixels of `level`.

    Returns:
        The coarsest qualifying level, or `level` if none coarser qualifies.
    """
    best = level
    for candidate in levels:
        downsample = max(level.width / candidate.width, level.height / candidate.height)
        if (
            candidate.width < best.width
            and spacing / downsample >= MIN_PIXELS_PER_SCORE
        ):
            best = candidate
    return best


def _matching_level(
    levels: tuple[SlideLevel, ...], width: int, height: int
) -> SlideLevel:
    """Choose the pyramid level minimizing the total absolute width and height mismatch.

    Args:
        levels: The slide's pyramid levels.
        width: The width to match.
        height: The height to match.

    Returns:
        The closest level.
    """
    return min(
        levels,
        key=lambda level: abs(level.width - width) + abs(level.height - height),
    )
