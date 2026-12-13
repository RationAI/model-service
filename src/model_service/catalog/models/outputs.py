"""The `output:` block of a model file: what one item the model gives is.

Each variant answers for itself: the shape of one item, how an output of
another shape or out-of-range values is reported, how it reads in the
reference, and the resolution it sits at.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, model_validator

from model_service.catalog.models.block import Block


if TYPE_CHECKING:
    import numpy as np


class OutputMismatch(ValueError):
    """One tile's output that breaks its `output:` block.

    Attributes:
        returned: What the output was, e.g. `(4,) scores per tile, …`.
        hint: Which key of the model file to fix.
    """

    def __init__(self, returned: str, hint: str) -> None:
        """Hold what was returned and how to fix it.

        Args:
            returned: What the output was.
            hint: Which key of the model file to fix.
        """
        super().__init__(f"returned {returned}. Hint: {hint}")
        self.returned = returned
        self.hint = hint


class ScoresOutput(Block):
    """A score map per tile: `(channels, height, width)`.

    Attributes:
        type: `scores`.
        shape: `[channels, height, width]`; `[1, 1, 1]` is one score per tile.
        range: The interval every score must lie in, if declared.

    Every model output is float32.
    """

    type: Literal["scores"] = Field(description="`scores` or `embedding`.")
    shape: tuple[
        Annotated[int, Field(gt=0, strict=True)],
        Annotated[int, Field(gt=0, strict=True)],
        Annotated[int, Field(gt=0, strict=True)],
    ] = Field(
        description=(
            "`[channels, height, width]` of a tile's scores; `[1, 1, 1]` is one "
            "score per tile."
        ),
    )
    range: tuple[float, float] | None = Field(
        None,
        description=(
            "`[low, high]` every score must lie in, e.g. `[0, 1]` for "
            "probabilities; a model returning logits then fails on its first batch."
        ),
    )

    @model_validator(mode="after")
    def _ordered_range(self) -> ScoresOutput:
        """Refuse a range whose low end is above its high end.

        Returns:
            The output.

        Raises:
            ValueError: If range is not `[low, high]` with low <= high.
        """
        if self.range is not None and self.range[0] > self.range[1]:
            raise ValueError("range must be [low, high] with low <= high")
        return self

    def resolution(self, mpp: float | None, taken: tuple[object, ...]) -> float | None:
        """The resolution of the scores: the input's, scaled by output over input size.

        Args:
            mpp: Microns per pixel of the input, if declared.
            taken: The input's shape.

        Returns:
            Microns per score cell, or None if the input has no resolution or
            no fixed width.
        """
        width = taken[-1]
        if mpp is None or not isinstance(width, int):
            return None
        return mpp * width / self.shape[-1]

    @property
    def summary_names(self) -> tuple[str, ...]:
        """Scores have no summaries."""
        return ()

    def shape_mismatch(self, shape: tuple[int, ...]) -> OutputMismatch:
        """Describe one tile's scores that have another shape than declared.

        Args:
            shape: The shape the tile's output had.

        Returns:
            The mismatch, with the keys to fix.
        """
        return OutputMismatch(
            f"{shape} scores per tile, declared {self.shape}",
            "fix `output.shape` or the `post:` transforms, e.g. `class_scores` "
            "for a classifier's `(classes,)`",
        )

    def check_values(self, output: np.ndarray) -> None:
        """Refuse a score outside the declared `range`.

        Args:
            output: One tile's finite scores.

        Raises:
            OutputMismatch: For a score outside the range.
        """
        if self.range is None:
            return
        low, high = self.range
        if output.min() < low or output.max() > high:
            value = output.min() if output.min() < low else output.max()
            raise OutputMismatch(
                f"{value}, outside the declared range [{low}, {high}]",
                "a graph that returns logits needs a sigmoid or softmax; "
                "otherwise fix `output.range`",
            )


class EmbeddingOutput(Block):
    """One feature vector per summary for each tile.

    Attributes:
        type: `embedding`.
        summaries: The summary names; one vector each, in this order.
        shape: One tile's shape, `[summaries, dim]`.
    """

    type: Literal["embedding"] = Field(description="`scores` or `embedding`.")
    summaries: tuple[Annotated[str, Field(min_length=1)], ...] = Field(
        min_length=1,
        description="Summary names, one vector each, e.g. `[global, local_mean]`.",
    )
    shape: tuple[
        Annotated[int, Field(gt=0, strict=True)],
        Annotated[int, Field(gt=0, strict=True)],
    ] = Field(description="A tile's shape, `[summaries, dim]`, e.g. `[2, 1280]`.")

    @model_validator(mode="after")
    def _one_vector_per_summary(self) -> EmbeddingOutput:
        """Refuse a shape that holds another number of vectors than summaries.

        Returns:
            The output.

        Raises:
            ValueError: If `shape` is not `[summaries, dim]`.
        """
        count = len(self.summaries)
        if self.shape[0] != count:
            raise ValueError(
                f"`shape` is {list(self.shape)}, but {count} summaries give a "
                f"tile [{count}, dim]"
            )
        return self

    @property
    def summary_names(self) -> tuple[str, ...]:
        """The summary names, one vector each."""
        return self.summaries

    def resolution(self, mpp: float | None, taken: tuple[object, ...]) -> None:
        """An embedding has no place on the slide.

        Args:
            mpp: Unused.
            taken: Unused.

        Returns:
            None.
        """
        return None

    def shape_mismatch(self, shape: tuple[int, ...]) -> OutputMismatch:
        """Describe one tile's features that have another shape than declared.

        Args:
            shape: The shape the tile's output had.

        Returns:
            The mismatch, with the keys to fix.
        """
        return OutputMismatch(
            f"{shape} features per tile, declared {self.shape} for "
            f"summaries {list(self.summaries)}",
            "fix `output.summaries`, `output.shape` or the `post:` transforms",
        )

    def check_values(self, output: np.ndarray) -> None:
        """Accept any finite features: an embedding declares no range.

        Args:
            output: One tile's finite features.
        """


type Output = Annotated[ScoresOutput | EmbeddingOutput, Field(discriminator="type")]
