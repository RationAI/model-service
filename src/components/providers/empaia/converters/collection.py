"""`collection`: several drawn shapes of one kind on the slide, as regions."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Self

from pydantic import Field

from components import EmpaiaGatewayError, EmpaiaInput, InputConverter, Options
from components.providers.empaia.converters._drawn import ROI_CLASS, DrawnShape
from components.providers.empaia.converters._regions import write
from components.providers.empaia.converters.circle import Circle
from components.providers.empaia.converters.polygon import Polygon
from components.providers.empaia.converters.rectangle import Rectangle


if TYPE_CHECKING:
    from pathlib import Path

    from components import EmpaiaJobGateway


class Item(Enum):
    """The shapes a collection may hold, by EAD type."""

    RECTANGLE = Rectangle
    POLYGON = Polygon
    CIRCLE = Circle

    shape: type[DrawnShape]

    def __new__(cls, shape: type[DrawnShape]) -> Self:
        """Make the member's value the shape's EAD type, keeping the class beside it.

        Args:
            shape: The shape's converter class.

        Returns:
            The member.
        """
        member = object.__new__(cls)
        member._value_ = shape.ead_type
        member.shape = shape
        return member


class CollectionOptions(Options):
    """Options of `collection`."""

    items: Item = Field(description="The shape users draw, as many times as they like.")


class Collection(InputConverter):
    """Any number of one drawn shape on the app's slide, given to the pipeline as regions.

    It becomes a `regions` file with one region per item, in the
    collection's order, each keeping its annotation's ID. Each item carries
    the region-of-interest class.
    """

    name = "collection"
    ead_type = "collection"
    Options = CollectionOptions
    example_options: ClassVar[dict[str, Any]] = {"items": "polygon"}
    options: CollectionOptions

    def io_fragment(self, item: EmpaiaInput) -> dict[str, Any]:
        """Declare a collection of region-of-interest shapes on the app's slide.

        Args:
            item: The input; `slide` names the app's slide.

        Returns:
            The collection entry, its items referencing the slide.
        """
        return {
            "type": self.ead_type,
            "items": {
                "type": self.options.items.value,
                "reference": f"io.{item.slide}",
                "classes": [ROI_CLASS],
            },
        }

    async def materialize(
        self, gateway: EmpaiaJobGateway, item: EmpaiaInput, directory: Path
    ) -> Path:
        """Read the collection and write its items as regions into `directory`.

        Args:
            gateway: The job's gateway.
            item: The input.
            directory: Where to write `regions.geojson`.

        Returns:
            The regions file.

        Raises:
            EmpaiaGatewayError: Not retryable if an item is invalid; retryable
                if writing fails.
        """
        data = await gateway.get_input_data(item.name)
        entries = data.get("items") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            raise EmpaiaGatewayError.invalid(
                "EMPAIA AppService returned an invalid response"
            )
        annotation = self.options.items.shape.annotation
        return await write(
            directory,
            tuple(
                annotation.parse(entry).region(f"{item.name}-{index}")
                for index, entry in enumerate(entries)
            ),
        )
