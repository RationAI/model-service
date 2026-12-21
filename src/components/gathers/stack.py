"""`stack`: stacks per-tile embeddings into one table, in key order.

The table's rows are the tiles' features and the corners of the tiles are its
`coordinates`. The split's grid and the producing model's ID and summary names
make its header, so the rows go straight into an `embedding_table` file as
batches arrive, and a large slide never sits in memory.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from components import Gather, Items, Key, Problem, Value
from components.value_types.table import Header, TableFile, TableWriter


if TYPE_CHECKING:
    from components import Grid, Producer


class Stack(Gather):
    """Stacks each tile's embedding as a row of one table.

    `combine: {step: stack}` after a `tiles` loop over an encoder; published, it
    makes the pipeline's `embedding_table` file. Tiles arrive in key order, so
    the rows follow the grid row by row, and tiles the split skipped have no
    row. A table with no tile is empty. The item it gives holds a `TableFile`,
    the path to the finished file, not the rows.
    """

    name = "stack"
    main: ClassVar[str] = "embeddings"
    takes: ClassVar[Value] = Value(
        type="embedding", dtype="float32", shape=(None, None)
    )
    gives: ClassVar[Value] = Value(type="table", dtype="object", count="one")
    _writer: TableWriter | None = None
    _path: Path | None = None

    def check(self, incoming: Value, producer: Producer | None) -> Problem | None:
        """Refuse embeddings no model made: the table's header records the model.

        Args:
            incoming: The embeddings taken; unused.
            producer: The model that makes the embeddings.

        Returns:
            The problem, or None after a model.
        """
        if producer is not None:
            return None
        return Problem(
            "no_producer",
            "stack records the model that makes the embeddings, its ID and "
            "summary names, and no model step comes between the split and it",
            "A model step after the split that gives embeddings",
        )

    def open(self, grid: Grid, value: Value, producer: Producer | None) -> None:
        """Start the table file, with the header the grid and the model give.

        Args:
            grid: How the split before cut the item.
            value: The embeddings taken; unused.
            producer: The model that makes the embeddings, whose ID and
                summary names the header records; `check` refused None.
        """
        assert producer is not None
        self._grid = grid
        self._last: Key | None = None
        handle, name = tempfile.mkstemp(suffix=".h5")
        os.close(handle)
        path = Path(name)
        level = grid.source
        try:
            writer = TableWriter(
                path,
                Header(
                    model_id=producer.model_id,
                    summary_names=producer.summary_names,
                    slide_level=level.level,
                    level_downsample=level.downsample,
                    slide_width=level.width,
                    slide_height=level.height,
                    mpp_x=level.level_mpp[0],
                    mpp_y=level.level_mpp[1],
                    model_mpp=grid.mpp,
                    tile_size=grid.tile_extent[0],
                    stride=grid.stride[0],
                ),
            )
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        self._path, self._writer = path, writer

    def add(self, items: Items) -> None:
        """Append a batch of tiles' features as rows.

        Args:
            items: Each tile's features, in key order after the tiles before.

        Raises:
            ValueError: If a tile's key is before one added earlier.
            RowShapeError: If the features are not one vector per summary, or
                change shape between tiles.
        """
        assert self._writer is not None
        if len(items) == 0:
            return
        keys = list(items.keys)
        if keys != sorted(keys) or (self._last is not None and keys[0] < self._last):
            raise ValueError(
                "stack takes tiles in key order, but a batch came out of order"
            )
        self._last = keys[-1]
        self._writer.append(
            np.array([(p.x, p.y) for p in items.placements], dtype=np.int64),
            np.asarray(items.values, dtype=np.float32),
        )

    def close(self) -> Items:
        """Finish the table file.

        Returns:
            One item keyed `()`, whose data is the finished file, placed over
            what was cut.
        """
        assert self._writer is not None and self._path is not None
        self._writer.close()
        return Items.one(TableFile(self._path), self._grid.source)

    def release(self) -> None:
        """Delete the table file, finished or not."""
        if self._writer is not None:
            self._writer.release()
        if self._path is not None:
            self._path.unlink(missing_ok=True)
