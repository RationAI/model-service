"""Row blocks for steps that read a whole stitched map without copying it."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterator

# Rows of a map handled at once, so a map the size of a slide level is never
# held as floats beside a same-sized temporary.
ROWS_AT_ONCE = 1024


def row_blocks(rows: int) -> Iterator[slice]:
    """Split a map's rows into blocks.

    Args:
        rows: The map's height in cells.

    Yields:
        Consecutive row slices that cover the map.
    """
    for first in range(0, rows, ROWS_AT_ONCE):
        yield slice(first, first + ROWS_AT_ONCE)
