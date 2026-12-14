"""The `my_component` item transform: <what it does to the slide or its band>.

Copy to `src/components/transforms/<name>.py` and replace
`my_component`, `MyComponent` and the placeholders in <angle brackets>.
Use it when the transform needs its items' placements, band or the run; one
that needs only the values starts from `transform.py`, so a model can use it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from pydantic import Field

from components import ItemTransform, Options, Value


if TYPE_CHECKING:
    from components import Items, RunContext


class MyComponentOptions(Options):
    """Options of the `my_component` item transform.

    Attributes:
        size: <What the option changes>.
    """

    size: int = Field(1024, ge=1, description="<What the option changes>.")


class MyComponent(ItemTransform):
    """<One sentence: what it does and where to use it>.

    `steps: [{use: my_component}, tiles, <model>]` in a pipeline; a model's
    `pre:` and `post:` cannot name it.
    """

    name = "my_component"
    Options = MyComponentOptions
    example_options: ClassVar[dict[str, Any]] = {"size": 1024}
    # An item transform states its counts: here the one slide in, the slide out.
    takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    gives: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    options: MyComponentOptions

    def transform(self, items: Items, run: RunContext) -> Items:
        """Narrow the slide's band; keep every item, its key and placement.

        Args:
            items: The one item whose data is the open slide.
            run: The run's artifacts, e.g. its slide and inputs.

        Returns:
            The item with its band narrowed to <where it stays valid>.
        """
        # Raise InvalidInvocation(message) for a run input that can't be used: the
        # caller sees its message; any other exception is a non-retryable internal error.
        size = self.options.size
        # The top-left corner of level 0, one cell per level pixel: a tile
        # passes where its window overlaps valid cells, so keep cells no larger
        # than a tile. Windows outside a raster do not pass.
        corner = replace(run.level_placement(0), width=size, height=size)
        return items.with_validity(
            items.validity.narrow_raster(np.ones((size, size), dtype=bool), corner)
        )
