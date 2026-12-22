"""`primitive`: a `value` output as an EMPAIA primitive (bool, integer, float or string)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, ClassVar

from rationai.empaia.typing import primitives

from components import (
    Commit,
    EmpaiaGatewayError,
    EmpaiaOutput,
    PrimitiveType,
    Publisher,
)
from components.value_types import value


if TYPE_CHECKING:
    from pathlib import Path

    from components import EmpaiaJobGateway


class PrimitivePublisher(Publisher):
    """Posts one scalar as the primitive type the pipeline names, on the app's slide.

    The value must fit the type: a bool is not an integer, a float takes
    whole numbers, and an empty string is refused. It is checked before
    anything is posted.
    """

    name = "primitive"
    reads_type = "value"
    emits = frozenset(str(t) for t in PrimitiveType)
    example_options: ClassVar[dict[str, Any]] = {"type": "float"}

    def io_fragment(self, item: EmpaiaOutput) -> dict[str, Any]:
        """Declare a primitive of the named type on the app's slide.

        Args:
            item: The output; `slide` names the app's slide.

        Returns:
            E.g. `{"type": "float", "reference": "io.slide"}`.
        """
        return {"type": self.options.type, "reference": f"io.{item.slide}"}

    async def prepare(
        self,
        gateway: EmpaiaJobGateway,
        item: EmpaiaOutput,
        artifact: Path,
        media_type: str,
    ) -> Commit:
        """Read the value, check it fits, and build the body to post.

        Args:
            gateway: The job's gateway, posted through on commit.
            item: The output.
            artifact: The stored `value` file.
            media_type: Its stored media type.

        Returns:
            The commit that posts the primitive.

        Raises:
            EmpaiaGatewayError: Not retryable if the file is unreadable or the
                value does not fit the type; as the gateway raises it if
                reading slide info fails.
        """
        kind = PrimitiveType(self.options.type)
        try:
            scalar = await asyncio.to_thread(value.read, artifact, media_type)
        except (OSError, ValueError) as error:
            raise EmpaiaGatewayError.invalid(
                f"EMPAIA output {item.name!r} is not a readable value"
            ) from error
        if not kind.fits(scalar):
            raise EmpaiaGatewayError.invalid(
                f"EMPAIA output {item.name!r} must be a {kind} value"
            )
        slide = await gateway.slide_info(item.slide)
        body = primitive_body(item.name, gateway.job_id, slide.id, kind, scalar)

        async def commit() -> None:
            """Post the prepared primitive."""
            await gateway.post_output(item.name, body)

        return commit


def primitive_body(
    name: str, job_id: str, slide_id: str, kind: PrimitiveType, scalar: value.Scalar
) -> Any:
    """The SDK's request model of a primitive output, created by the job.

    Args:
        name: The EMPAIA output key.
        job_id: The job, recorded as the creator.
        slide_id: The slide the primitive references.
        kind: The primitive type.
        scalar: A value that fits it.

    Returns:
        The body to post.
    """
    model = {
        PrimitiveType.BOOL: primitives.PostBoolPrimitive,
        PrimitiveType.INTEGER: primitives.PostIntegerPrimitive,
        PrimitiveType.FLOAT: primitives.PostFloatPrimitive,
        PrimitiveType.STRING: primitives.PostStringPrimitive,
    }[kind]
    return model.model_validate(
        {
            "name": name,
            "type": str(kind),
            "value": scalar,
            "creator_id": job_id,
            "creator_type": "job",
            "reference_id": slide_id,
            "reference_type": "wsi",
        }
    )
