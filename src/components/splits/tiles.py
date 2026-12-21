"""`tiles`: cuts the slide into model-sized tiles.

The geometry is the team's code: `ratiopath.tiling.grid_tiles` places the
tiles, and `components.slides.tile_reader.TileReader` picks the level
closest to `mpp` and reads them. Which tiles are cut is the masks' call
(`Mask.passes`, `Drawn.passes`), and `tiles` leaves out what they rule out.

Each tile is channels-first, as models take it. Its key is `(y, x)`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import numpy as np
from pydantic import Field, ValidationInfo, field_validator

from components import (
    MASK,
    REGIONS,
    SLIDE,
    Argument,
    Contract,
    Cut,
    Drawn,
    Grid,
    Items,
    Options,
    Placement,
    Split,
    Value,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from components import Key, Others


StrideFraction = Annotated[
    float,
    Field(
        ge=1 / 16,
        le=1,
        multiple_of=1 / 16,
        allow_inf_nan=False,
        description=(
            "How far apart tiles are, as a share of the tile size: a multiple "
            "of 1/16 (0.0625) from 0.0625 up to 1. 1 places tiles side by "
            "side; 0.5 overlaps them by half, for a finer result that takes "
            "about four times as long."
        ),
    ),
]
ValidFraction = Annotated[
    float,
    Field(
        ge=0,
        lt=1,
        allow_inf_nan=False,
        description=(
            "The share of the mask cells a tile touches that must be in, for "
            "each of `masks`, for the tile to be analysed: from 0 up to but "
            "not including 1. Each touched cell counts whole. 0 analyses every "
            "tile that touches any cell in; 0.5 needs at least half. Drawn "
            "regions only need to share some area with the tile."
        ),
    ),
]


class TilesOptions(Options):
    """Options of `tiles`.

    Attributes:
        tile_size: Tile edge in pixels.
        mpp: Microns per pixel to read at.
        stride_fraction: How far apart tiles are, as a share of `tile_size`.
        min_valid_fraction: The share of the cells a tile touches each mask must hold.
        edge_tiles: Whether tiles that overhang the level are kept.
    """

    tile_size: int = Field(gt=0, description="Tile edge in pixels.", strict=True)
    mpp: float = Field(
        gt=0,
        allow_inf_nan=False,
        description=(
            "Microns per pixel to read at (the closest slide level; "
            "a slide with no level within 1.5x of it is refused)."
        ),
    )
    # validate_default: the default stride must be whole too, e.g. for an odd tile_size.
    stride_fraction: StrideFraction = Field(0.5, validate_default=True)
    min_valid_fraction: ValidFraction = 0.0
    edge_tiles: Literal["keep", "drop"] = Field(
        "keep",
        description=(
            "Whether tiles that reach past the slide level's right or bottom "
            "edge are `keep` (read, padded with white) or `drop` (left out). "
            "A level smaller than one tile still gets that one tile."
        ),
    )

    @field_validator("stride_fraction")
    @classmethod
    def _whole_stride(cls, value: float, info: ValidationInfo) -> float:
        """Refuse a stride that is not a whole number of pixels.

        A whole stride keeps every tile on the same pixel grid, which is what
        lets `stitch` average the tiles' scores cell by cell.

        Args:
            value: The stride fraction.
            info: The fields validated so far, `tile_size` among them.

        Returns:
            The stride fraction.

        Raises:
            ValueError: If `tile_size * stride_fraction` is not whole.
        """
        tile_size = info.data.get("tile_size")
        if tile_size is not None and not (tile_size * value).is_integer():
            raise ValueError(
                f"tile_size {tile_size} times stride_fraction {value} must be "
                "a whole number of pixels"
            )
        return value

    @property
    def stride(self) -> int:
        """The distance between neighbouring tiles in pixels."""
        return int(self.tile_size * self.stride_fraction)


def grid_keys(
    extent: tuple[int, int], tile_size: int, stride: int, last: Literal["keep", "drop"]
) -> list[Key]:
    """The keys of a grid of tiles over a level, row by row.

    The grid covers at least one tile, even over a level smaller than a tile.

    Args:
        extent: The level's width and height.
        tile_size: Tile edge.
        stride: Distance between tiles.
        last: Whether tiles that overhang the level are kept or dropped.

    Returns:
        `(y, x)` for each tile corner, which sorts in grid order.
    """
    from ratiopath.tiling import grid_tiles

    return [
        (int(y), int(x))
        for x, y in grid_tiles(
            slide_extent=(max(extent[0], tile_size), max(extent[1], tile_size)),
            tile_extent=(tile_size, tile_size),
            stride=(stride, stride),
            last=last,
        )
    ]


class Tiles(Split):
    """Grid tiles of a slide level, where the masks let them through.

    Every grid position is a key, so skipped tiles still count toward
    progress. A pipeline that wants no background lists masks (`tissue_otsu`)
    in `masks:`, and one that wants only drawn regions binds them to
    `regions:`. A tile is read when every mask says at least
    `min_valid_fraction` of it is in (any of it, at 0), and the regions, if
    bound, share some area with it. Without `regions` the whole slide is cut.
    The grid covers at least one tile, even over a level smaller than a tile.
    """

    name = "tiles"
    Options = TilesOptions
    example_options: ClassVar[dict[str, Any]] = {"tile_size": 64, "mpp": 0.5}
    main: ClassVar[str] = "slide"
    others: ClassVar[Mapping[str, Argument]] = {
        "masks": Argument(MASK, many=True),
        "regions": Argument(replace(REGIONS, optional=True)),
    }
    takes: ClassVar[Value] = SLIDE
    gives: ClassVar[Value] = Value(
        type="image", dtype="uint8", shape=(3, "tile_size", "tile_size")
    )
    options: TilesOptions

    def link(self, incoming: Value) -> Contract:
        """The slide taken, RGB tiles given at the resolution `mpp` names.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract.
        """
        contract = super().link(incoming)
        return replace(
            contract, gives=replace(contract.gives, resolution=self.options.mpp)
        )

    @contextmanager
    def cut(self, item: Items, others: Others) -> Iterator[Cut]:
        """Lay out the grid over the slide level and read tiles from it.

        Args:
            item: The slide item.
            others: `masks`, the mask items, and `regions`, the drawn regions
                item or None.

        Yields:
            The open cut.

        Raises:
            InvalidInvocation: The slide is unreadable or has no level near `mpp`.
        """
        from components.slides.tile_reader import TileReader

        tile_size, stride = self.options.tile_size, self.options.stride
        mpp = self.options.mpp
        (slide,) = item.values
        reader = TileReader(slide, mpp)
        level = Placement.of_level(slide, reader.level)
        grid = Grid(
            source=level,
            tile_extent=(tile_size, tile_size),
            stride=(stride, stride),
            mpp=float(mpp),
            drop_edges=self.options.edge_tiles == "drop",
        )
        # Every test takes the tile's window; a mask's also takes its minimum share.
        passes: list[Callable[[Placement], bool]] = [
            partial(held.values[0].passes, min_fraction=self.options.min_valid_fraction)
            for held in others.many("masks")
        ]
        if drawn := others.optional("regions"):
            passes.append(Drawn(tuple(r.geometry for r in drawn.values[0])).passes)

        def load(key: Key) -> Items:
            """Read the tile at a key, unless a mask rules it out.

            Args:
                key: A tile key `(y, x)`.

            Returns:
                The tile with its placement, or no item.
            """
            placement = grid.tile(key)
            if not all(test(placement) for test in passes):
                empty = np.empty((0, 3, tile_size, tile_size), np.uint8)
                return Items((), empty, ())
            y, x = key
            return Items.one(reader.read(x, y, tile_size), placement, key)

        yield Cut(
            grid,
            grid_keys(
                (level.width, level.height),
                tile_size,
                stride,
                self.options.edge_tiles,
            ),
            load,
        )
