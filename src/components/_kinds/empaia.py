"""What converters and publishers see of an EMPAIA job: its gateway and errors.

`EmpaiaJobGateway` names exactly the App Service calls they make; the EMPAIA
provider's gateway in `model_service` has them, so it is passed in as is.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol


if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue
    from rationai.empaia.typing import SlideInfo
    from rationai.empaia.utils.scalar_output import PixelmapTileSet


class EmpaiaGatewayError(RuntimeError):
    """Carry safe integration failure metadata, including retry permission and uncertain remote mutations."""

    def __init__(
        self,
        safe_message: str,
        *,
        retryable: bool,
        outcome_unknown: bool = False,
    ) -> None:
        """Capture the safe message and outcome classification without embedding credentials in error text.

        Args:
            safe_message: A message safe to log and show the job's user.
            retryable: Whether retrying the attempt may succeed.
            outcome_unknown: Whether a remote mutation may have been applied.
        """
        super().__init__(safe_message)
        self.safe_message = safe_message
        self.retryable = retryable
        self.outcome_unknown = outcome_unknown

    @classmethod
    def invalid(cls, safe_message: str) -> EmpaiaGatewayError:
        """Create a non-retryable error for rejected or malformed integration data."""
        return cls(safe_message, retryable=False)


class PrimitiveType(StrEnum):
    """An EMPAIA primitive output type."""

    BOOL = "bool"
    INTEGER = "integer"
    FLOAT = "float"
    STRING = "string"

    def fits(self, value: object) -> bool:
        """Whether EMPAIA takes this value as a primitive of this type.

        A bool is an int in Python, so it is told apart; a float takes whole
        numbers; an empty string is refused.

        Args:
            value: The output's value.

        Returns:
            Whether the value fits.
        """
        if isinstance(value, bool):
            return self is PrimitiveType.BOOL
        match self:
            case PrimitiveType.INTEGER:
                return isinstance(value, int)
            case PrimitiveType.FLOAT:
                return isinstance(value, int | float)
            case PrimitiveType.STRING:
                return isinstance(value, str) and bool(value)
        return False


@dataclass(frozen=True, slots=True)
class SlideLevel:
    """Describe the index and pixel dimensions of one slide pyramid level."""

    index: int
    width: int
    height: int


class EmpaiaJobGateway(Protocol):
    """The App Service calls of one job that converters and publishers make.

    The calls are generic reads (raw input data, the slide-volume path, the
    typed slide), a body post and a pixelmap upload. A type that writes
    differently adds a gateway method.
    """

    @property
    def job_id(self) -> str:
        """The EMPAIA job, which creates the outputs."""
        ...

    async def get_input_data(self, name: str) -> JsonValue:
        """Fetch the job's named input as the App Service gives it.

        Args:
            name: The EMPAIA input key.

        Returns:
            The decoded input data, e.g. a primitive or a rectangle.
        """
        ...

    async def slide_path(self, name: str) -> Path | None:
        """Locate the named slide's file on the slide volume.

        Args:
            name: The EMPAIA input key.

        Returns:
            The file's real path inside the slide volume, or None if the slide
            service offers no direct access to it or names a file elsewhere.
        """
        ...

    async def slide_info(self, name: str) -> SlideInfo:
        """Fetch the job's named slide with every level's downsample factor.

        Args:
            name: The EMPAIA input key of the slide.

        Returns:
            The slide, as the SDK types it.
        """
        ...

    async def post_output(self, name: str, body: Any) -> None:
        """Post one output's body, e.g. a primitive.

        Args:
            name: The EMPAIA output key.
            body: The SDK's request model of the output.
        """
        ...

    async def publish_pixelmap(
        self,
        name: str,
        slide_id: str,
        tile_sets: tuple[PixelmapTileSet, ...],
        channel_classes: tuple[str, ...],
    ) -> None:
        """Create one output pixelmap on the slide and upload its levels.

        Args:
            name: The EMPAIA output key, also the pixelmap's name.
            slide_id: The slide the pixelmap belongs to.
            tile_sets: The pyramid levels to upload.
            channel_classes: The class value of each channel, in channel
                order; empty for a pixelmap whose channels name no class.
        """
        ...
