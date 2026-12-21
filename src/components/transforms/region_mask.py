"""The `region_mask` item transform: a mask of the regions the user drew."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from components import (
    MASK,
    Argument,
    Items,
    ItemTransform,
    PolygonMask,
    Value,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Others


class RegionMask(ItemTransform):
    """Makes a mask of the regions of interest the run was given.

    Bind the optional input of regions to `regions:`; a tile is cut only if it
    shares some area with a drawn region. A run that gives none holds the
    whole slide as one region. A file of zero regions holds nothing.
    """

    name = "region_mask"
    main: ClassVar[str] = "slide"
    others: ClassVar[Mapping[str, Argument]] = {
        "regions": Argument(
            Value(type="regions", dtype="object", count="one", optional=True)
        )
    }
    takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    gives: ClassVar[Value] = MASK

    def transform(self, items: Items, others: Others) -> Items:
        """Give the regions the run gave, or the whole slide.

        Args:
            items: The one item whose data is the open slide.
            others: `regions`, the item holding the regions or None.

        Returns:
            One item with the slide's key and placement, holding the mask.
        """
        (slide,), (placement,) = items.values, items.placements
        regions = others["regions"]
        if regions is None:
            width, height = slide.level_dimensions[0]
            mask = PolygonMask.rectangle(width, height)
        else:
            mask = PolygonMask(tuple(r.geometry for r in regions.values[0]))
        return Items.one(mask, placement, items.keys[0])
