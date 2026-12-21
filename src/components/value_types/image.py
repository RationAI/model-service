"""`image`: uint8 RGB pixels, channel first."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

from components import UNPLACED, Items, Value
from components.value_types.declaration import ValueType


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@contextmanager
def as_input(path: Path, name: str) -> Iterator[Items]:
    """Give the image file's path as the one item; a step opens it.

    Args:
        path: The image file.
        name: The input's name, for error messages.

    Yields:
        The one item whose data is the path.
    """
    yield Items.one(path, UNPLACED)


VALUE_TYPE = ValueType(
    description="uint8 RGB pixels, shaped (3, height, width).",
    input=Value(type="image", dtype="uint8", shape=(3, None, None), count="one"),
    read=as_input,
)
