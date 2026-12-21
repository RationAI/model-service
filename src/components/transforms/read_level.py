"""The `read_level` item transform: the slide as one image at a chosen resolution."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

import numpy as np
from pydantic import Field

from components import Contract, InvalidInvocation, Items, ItemTransform, Options, Value


if TYPE_CHECKING:
    from ratiopath.openslide import OpenSlide

    from components import RunContext


class ReadLevelOptions(Options):
    """Options of `read_level`.

    Attributes:
        mpp: Microns per pixel of the level to read.
    """

    mpp: Annotated[
        float,
        Field(
            gt=0,
            allow_inf_nan=False,
            description=(
                "Microns per pixel to read the slide at: the closest slide level "
                "is read whole, so choose a coarse one for a whole-slide model. "
                "The model must declare that level's exact size. "
                "A slide with no level within 1.5x of it is refused."
            ),
        ),
    ]


class ReadLevel(ItemTransform):
    """Reads the slide level closest to `mpp` as one RGB image.

    `{step: read_level, from: {slide: slide}}` then a model step gives a model the whole level
    instead of tiles. The model must declare that level's exact size, so this
    suits fixed-size slides until model inputs can have a free spatial size.
    The image is held in memory, so the level must fit: a
    level above the size tissue detection allows is refused. The item is
    placed over that level at scale 1.
    """

    name = "read_level"
    main: ClassVar[str] = "slide"
    Options = ReadLevelOptions
    example_options: ClassVar[dict[str, Any]] = {"mpp": 0.5}
    takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    gives: ClassVar[Value] = Value(
        type="image", dtype="uint8", shape=(3, None, None), count="one"
    )
    options: ReadLevelOptions

    def link(self, incoming: Value) -> Contract:
        """The slide taken, and the image given at the resolution asked for.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract.
        """
        contract = super().link(incoming)
        gives = replace(contract.gives, resolution=self.options.mpp)
        return replace(contract, gives=gives)

    def transform(self, items: Items, run: RunContext) -> Items:
        """Read the slide's level and place the image over it.

        Args:
            items: The one item whose data is the open slide.
            run: The run's artifacts, for the level's size and resolution.

        Returns:
            One item with the slide's key and band, the image and its
            placement on the level read.

        Raises:
            InvalidInvocation: No level is near `mpp`, or the level is too
                large to read whole.
        """
        (slide,), (key,) = items.values, items.keys
        level, image = self._read(slide)
        return Items.one(
            image, run.level_placement(level), key=key, validity=items.validity
        )

    def _read(self, slide: OpenSlide) -> tuple[int, np.ndarray]:
        """Read the level closest to `mpp`.

        Args:
            slide: The open slide.

        Returns:
            The level and its pixels, channels first.

        Raises:
            InvalidInvocation: If no level is near `mpp`, or the level has more
                pixels than tissue detection reads.
        """
        from components.slides.tile_reader import level_for_mpp
        from components.slides.tissue import MAX_PIXELS

        level = level_for_mpp(slide, self.options.mpp)
        width, height = slide.level_dimensions[level]
        if width * height > MAX_PIXELS:
            raise InvalidInvocation(
                f"the slide's level closest to {self.options.mpp:g} µm/px is "
                f"{width}x{height} px, more than can be read whole; ask for a "
                "coarser `mpp`"
            )
        rgb = slide.read_tile(0, 0, width, height, level)
        return level, np.ascontiguousarray(rgb.transpose(2, 0, 1))
