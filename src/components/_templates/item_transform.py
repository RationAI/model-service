"""The `my_component` item transform: <what it makes from the slide>.

Copy to `src/components/transforms/<name>.py` and replace
`my_component`, `MyComponent` and the placeholders in <angle brackets>.
Use it when the transform needs its items' placements or other arguments; one
that needs only the values starts from `transform.py`, so a model can use it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from pydantic import Field

from components import MASK, Items, ItemTransform, Options, Validity, Value


if TYPE_CHECKING:
    from components import Others


class MyComponentOptions(Options):
    """Options of the `my_component` item transform.

    Attributes:
        size: <What the option changes>.
    """

    size: int = Field(1024, ge=1, description="<What the option changes>.")


class MyComponent(ItemTransform):
    """<One sentence: what it does and where to use it>.

    `{step: my_component, from: {…}}` in a pipeline; a model's
    `pre:` and `post:` cannot name it.
    """

    name = "my_component"
    Options = MyComponentOptions
    example_options: ClassVar[dict[str, Any]] = {"size": 1024}
    # An item transform states its counts: here the one slide in, one mask out.
    main: ClassVar[str] = "slide"
    takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    gives: ClassVar[Value] = MASK
    options: MyComponentOptions

    def transform(self, items: Items, others: Others) -> Items:
        """Make the mask of <where the slide is valid>.

        Args:
            items: The one item whose data is the open slide.
            others: What the step bound to the other arguments, by name.

        Returns:
            The one item, keeping the slide's key and placement, whose band
            says where the slide is valid.
        """
        # Raise InvalidInvocation(message) for a run input that can't be used: the
        # caller sees its message; any other exception is an internal error without it.
        size = self.options.size
        # The top-left corner of level 0, one cell per level pixel: a tile
        # passes where its window overlaps valid cells, so keep cells no larger
        # than a tile. Windows outside a raster do not pass.
        (placement,) = items.placements
        corner = replace(placement, width=size, height=size)
        band = Validity().narrow_raster(np.ones((size, size), dtype=bool), corner)
        return Items.one(None, placement, items.keys[0], band)
