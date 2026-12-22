"""The `my_component` split: <what pieces it cuts one item into>.

Copy to `src/components/splits/<name>.py` and replace
`my_component`, `MyComponent` and the placeholders in <angle brackets>.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, ClassVar

from pydantic import Field

from components import SLIDE, Cut, Grid, Items, Options, Placement, Split, Value


if TYPE_CHECKING:
    from collections.abc import Iterator

    from components import Key, Others


class MyComponentOptions(Options):
    """Options of the `my_component` split.

    Attributes:
        tile_size: Tile edge in pixels.
    """

    tile_size: int = Field(64, ge=1, description="Tile edge in pixels.", strict=True)


class MyComponent(Split):
    """<One sentence: which pieces it cuts the slide into>.

    `foreach: {step: my_component, from: {…}}` in a loop. It takes one item and gives many; a
    key is `(y, x)` of the piece's corner, which sorts row by row.
    """

    name = "my_component"
    Options = MyComponentOptions
    options: MyComponentOptions
    takes: ClassVar[Value] = SLIDE
    gives: ClassVar[Value] = Value(
        type="image", dtype="uint8", shape=(3, "tile_size", "tile_size")
    )

    @contextmanager
    def cut(self, item: Items, others: Others) -> Iterator[Cut]:
        """List the non-overlapping tiles of level 0.

        Args:
            item: The slide item; its data is the open slide.
            others: What the step bound to the other arguments, by name.

        Yields:
            The open cut: how the slide was cut, every key, and the function
            loading tiles.
        """
        # Raise InvalidInvocation(message) for a run input that can't be used: the
        # caller sees its message; any other exception is an internal error without it.
        size = self.options.tile_size
        (slide,) = item.values
        level = Placement.of_level(slide, 0)
        keys = [
            (y, x)
            for y in range(0, max(level.height - size, 0) + 1, size)
            for x in range(0, max(level.width - size, 0) + 1, size)
        ]
        grid = Grid(
            source=level,
            tile_extent=(size, size),
            stride=(size, size),
            mpp=level.level_mpp[0],
            covered=(keys[-1][1] + size, keys[-1][0] + size),
        )

        def load(key: Key) -> Items:
            y, x = key
            tile = slide.read_tile(x=x, y=y, extent_x=size, extent_y=size, level=0)
            return Items.one(tile.transpose(2, 0, 1), grid.tile(key), key)

        yield Cut(grid, keys, load)
