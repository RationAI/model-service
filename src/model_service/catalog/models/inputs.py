"""The `input:` block of a model file: what one item given to the model is.

An input names a value type, a dtype, a shape and optionally a resolution
(`mpp`), the same four things a value declares, so any step giving that data
fits the model. Every size of the shape is a number: a model takes one fixed
shape.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, StrictInt, model_validator

from components import Value
from model_service.catalog.models.block import Block


if TYPE_CHECKING:
    from components import Dim


class _Input(Block):
    """What every input declares; the variants add their type and dtype default.

    Attributes:
        shape: One item's shape without the batch axis.
        mpp: Microns per pixel of the data, where it sits on a slide.
    """

    type: str
    dtype: str
    shape: tuple[Annotated[StrictInt, Field(gt=0)], ...] = Field(
        min_length=1,
        description="One item's shape without the batch axis, e.g. `[3, 512, 512]`.",
    )
    mpp: float | None = Field(
        None,
        gt=0,
        allow_inf_nan=False,
        description="Microns per pixel of the data, where it sits on a slide.",
    )

    def value(self, model_id: str) -> Value:
        """The value the model takes.

        Args:
            model_id: The model, named as the origin of the sizes.

        Returns:
            The value; a model step maps, so it takes many items.
        """
        shape: tuple[Dim, ...] = self.shape
        return Value(
            type=self.type,
            dtype=self.dtype,
            shape=shape,
            resolution=self.mpp,
            origin=f"model {model_id}",
        )


class ImageInput(_Input):
    """RGB pixels `(3, height, width)`, e.g. the tiles a pipeline cuts.

    Attributes:
        type: `image`.
        dtype: The pixels' NumPy dtype.
    """

    type: Literal["image"] = Field(description="The value type of the input.")
    dtype: Literal["uint8", "float32"] = Field(
        "uint8", description="The NumPy dtype of the pixels; `uint8` by default."
    )

    @model_validator(mode="after")
    def _rgb(self) -> ImageInput:
        """Refuse a shape that is not three channels of height and width.

        Returns:
            The input.

        Raises:
            ValueError: If `shape` is not `[3, height, width]`.
        """
        if len(self.shape) != 3 or self.shape[0] != 3:
            raise ValueError(
                f"an image is `[3, height, width]`, got {list(self.shape)}"
            )
        return self


class ArrayInput(_Input):
    """A score map or an embedding, taken as one array.

    Attributes:
        type: `scores` or `embedding`.
        dtype: `float32`, the dtype of every model output.
    """

    type: Literal["scores", "embedding"] = Field(
        description="The value type of the input."
    )
    dtype: Literal["float32"] = Field(
        "float32",
        description="`float32`, as every model output is; the only dtype taken.",
    )


type Input = Annotated[ImageInput | ArrayInput, Field(discriminator="type")]
