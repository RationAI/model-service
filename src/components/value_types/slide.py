"""`slide`: the slide itself, a lazy handle on its pyramid that is never loaded whole."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

from components import SLIDE, Items, Placement
from components.value_types.declaration import ValueType


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@contextmanager
def as_input(path: Path, name: str) -> Iterator[Items]:
    """Open the slide, placed over level 0, and close it on exit.

    Args:
        path: The slide file.
        name: The input's name, for error messages.

    Yields:
        The one item whose data is the open slide.

    Raises:
        InvalidInvocation: The file is not a readable slide or states no
            usable resolution.
    """
    from components.slides.tile_reader import open_scan

    with open_scan(path, name) as slide:
        yield Items.one(slide, Placement.of_level(slide, 0))


VALUE_TYPE = ValueType(
    description="A lazy handle on the slide's pyramid, never loaded whole.",
    input=SLIDE,
    read=as_input,
)
