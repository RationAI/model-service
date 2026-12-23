from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from pydantic import Field

from components import Cut, Grid, Items, Options, Placement, Split, Value


if TYPE_CHECKING:
    from collections.abc import Iterator

    from components import Key, Others


class SlowTilesOptions(Options):
    load_s: float = Field(0.5, ge=0, description="Seconds each load takes.")


class SlowTiles(Split):
    """Test split: eight blank tiles that load slowly, like a slide read.

    Closing it while a load is still running raises, as closing an OpenSlide
    handle under a running read crashes the process.
    """

    name = "slow_tiles"
    Options = SlowTilesOptions
    main: ClassVar[str] = "slide"
    takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    gives: ClassVar[Value] = Value(type="image", dtype="uint8", shape=(3, 64, 64))
    options: SlowTilesOptions

    @contextmanager
    def cut(self, item: Items, others: Others) -> Iterator[Cut]:
        """Give eight keys whose loads sleep; refuse to close under a load."""
        delay = self.options.load_s
        lock = threading.Lock()
        loading = 0

        def load(key: Key) -> Items:
            nonlocal loading
            with lock:
                loading += 1
            time.sleep(delay)
            with lock:
                loading -= 1
            return Items.one(np.zeros((3, 64, 64), np.uint8), grid.tile(key), key)

        level = Placement(0, 0, 0, 512, 64, 1.0, (512, 64), (0.5, 0.5))
        grid = Grid(level, (64, 64), (64, 64), 0.5, (512, 64))
        try:
            yield Cut(grid, [(0, 64 * i) for i in range(8)], load)
        finally:
            with lock:
                if loading:
                    raise RuntimeError(f"closed with {loading} loads running")
