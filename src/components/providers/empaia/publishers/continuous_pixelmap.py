"""`continuous_pixelmap`: a score grid as an EMPAIA continuous pixelmap."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Self

from pydantic import Field, model_validator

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

    from components import EmpaiaJobGateway, Value


MIN_PIXELS_PER_SCORE = 4

# An EAD class name: 3 to 30 letters, digits, spaces and `_`.
type ClassName = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_ ]{3,30}$")]


class ContinuousPixelmapOptions(PublisherOptions):
    """Options of `continuous_pixelmap`."""

    tile_size: int = Field(
        512, ge=256, le=2048, description="Pixelmap tile edge in pixels.", strict=True
    )
    channels: tuple[ClassName, ...] = Field(
        (),
        description="The class each channel of the scores holds, in channel order, "
        "e.g. `[Tumor, Stroma, Other]`; the app declares them as EAD classes. "
        "Unset, the scores must have one channel.",
    )

    @model_validator(mode="after")
    def _distinct_keys(self) -> Self:
        """Refuse two channels whose names give the same class key."""
        keys = [class_key(name) for name in self.channels]
        if len(set(keys)) != len(keys):
            raise ValueError(f"channels give repeated class keys: {keys}")
        return self


def class_key(name: str) -> str:
    """The EAD class key of a channel's class name: lower case, `_` for spaces.

    Args:
        name: The class name, as `channels` gives it.

    Returns:
        The key.
    """
    return name.strip().lower().replace(" ", "_")


class ContinuousPixelmap(Publisher):
    """Publishes a score grid as a continuous pixelmap on the app's slide.

    The SDK builds the pyramid from the grid: exactly what the model produced,
    in every slide level from the coarsest one that keeps
    `MIN_PIXELS_PER_SCORE` pixels per score down to the slide's coarsest
    level. Tiles are dense, so an unscored cell inside an uploaded tile reads
    0, but a tile without a scored cell is not uploaded. A grid of several
    channels needs `channels`, which names the class of each: the app
    declares them as EAD classes and the pixelmap maps each channel to its
    class. Without it the grid must have one channel. The SDK declares the pixelmap's range as [0, 1] and a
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
            The pixelmap entry, referencing the slide, with the class of each
            channel when `channels` names them.
        """
        fragment: dict[str, Any] = {
            "type": "continuous_pixelmap",
            "reference": f"io.{item.slide}",
        }
        if self.options.channels:
            fragment["channel_classes"] = list(self._channel_classes(item))
        return fragment

    def classes(self) -> dict[str, dict[str, str]]:
        """Declare the class of each channel.

        Returns:
            The EAD class entry of each named channel, by key.
        """
        return {class_key(name): {"name": name} for name in self.options.channels}

    def check(self, value: Value) -> Problem | None:
        """Refuse a grid whose channels `channels` does not name one for one.

        Args:
            value: The scores the output writes, `(channels, height, width)`.

        Returns:
            The problem, or None when the channels match.
        """
        channels = value.shape[0] if value.shape else None
        expected = len(self.options.channels) or 1
        if channels == expected:
            return None
        if not self.options.channels:
            return Problem(
                "channels",
                f"the scores have {channels} channels and `channels` names none",
                "`channels` naming the class of each channel, or one channel",
            )
        return Problem(
            "channels",
            f"`channels` names {expected} classes; the scores have {channels}",
            f"Scores with {expected} channels",
        )

    def _channel_classes(self, item: EmpaiaOutput) -> tuple[str, ...]:
        """The class value of each channel, in channel order.

        Args:
            item: The output; its namespace prefixes the class values.

        Returns:
            The class values, empty without `channels`.
        """
        return tuple(
            item.class_value(class_key(name)) for name in self.options.channels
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
                score grid, has other channels than the options name, scores no
                part of the slide, or scores outside [0, 1]; as the gateway
                raises it if reading slide info fails.
        """
        try:
            grid = await asyncio.to_thread(score_grid.read, artifact, media_type)
        except (OSError, ValueError, KeyError) as error:
            raise EmpaiaGatewayError.invalid(
                "EMPAIA output artifact is not a readable score grid"
            ) from error
        if grid.values.shape[0] != (len(self.options.channels) or 1):
            raise EmpaiaGatewayError.invalid(
                "the score grid's channels differ from the ones the app declares"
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
        scored = grid.values[:, scored_cells]
        if not ((scored >= 0) & (scored <= 1)).all():
            raise EmpaiaGatewayError.invalid(
                "the scores leave [0, 1], which a continuous pixelmap holds; "
                "the model must output probabilities"
            )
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
            # Unnamed, the one channel is published as before: a 2D pixelmap.
            values=grid.values if self.options.channels else grid.values[0],
            valid_mask=scored_cells,
            source_level=source.index,
            cell_size=int(grid.cell_size),
            legacy_target_level=source.index,
            pixelmap_target_level=target.index,
        )
        size = self.options.tile_size
        tile_sets = await asyncio.to_thread(
            scores.to_pixelmap_pyramid, slide, size, size
        )
        channel_classes = self._channel_classes(item)

        async def commit() -> None:
            """Upload the prepared pixelmap pyramid."""
            await gateway.publish_pixelmap(
                item.name, slide.id, tile_sets, channel_classes
            )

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
