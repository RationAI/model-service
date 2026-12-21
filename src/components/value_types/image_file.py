"""`image_file`: an image file a caller gave, which a step opens itself.

The item is the file's path, not pixels, so it never fits a model; a step such
as `mask_image` reads the pyramid it needs.
"""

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
    """Give the image file's path as the one item.

    Args:
        path: The image file.
        name: The input's name, for error messages.

    Yields:
        The one item whose data is the path.
    """
    yield Items.one(path, UNPLACED)


VALUE_TYPE = ValueType(
    description="A pyramidal image file a step opens itself; the item is its path.",
    input=Value(type="image_file", dtype="object", count="one"),
    read=as_input,
)
