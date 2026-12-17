"""Gather: turns many items into one, e.g. stitches tiles into a map."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar

from components._kinds.chained import STEPS, Chained


if TYPE_CHECKING:
    from components._kinds.items import Grid, Items, Producer
    from components._kinds.values import Count, Value


class Gather(Chained):
    """Collects the items a split cut into one item.

    The runner calls `open` once, naming the model that makes the items, then
    `add` for each batch in key order, then `close`, even when the split kept no tile. The
    result is a single item whose data may be a temporary file; the
    runner calls `release` once the next stage has read it, or instead of
    `close` when the run fails. A pipeline ends with a gather when its
    result is many items made into one: the runner writes that item in its
    value type's format.

    Attributes:
        takes: The value it takes, many items.
        gives: The value it gives, one item.
    """

    kind: ClassVar[str] = "gather"
    folder: ClassVar[str] = "gathers"
    counts: ClassVar[tuple[Count, Count]] = ("many", "one")

    @abstractmethod
    def open(self, grid: Grid, value: Value, producer: Producer | None) -> None:
        """Start collecting; called once, before any batch.

        Args:
            grid: How the split before cut the item.
            value: The value it takes with every size the catalog knows.
            producer: The last model between the split and the gather, which
                makes the items; None if no model does.
        """

    @abstractmethod
    def add(self, items: Items) -> None:
        """Collect one batch.

        Args:
            items: The items' data and placements.
        """

    @abstractmethod
    def close(self) -> Items:
        """Finish the result; called once, even when every batch was empty.

        Returns:
            One item, keyed `()`, whose placement says where it sits on the
            slide. The runner gives it
            the band of the cut item; a gather leaves `validity` alone.
        """

    def release(self) -> None:
        """Remove what backs the result, e.g. a temporary file.

        Called after `close` once the consumer of the result is done with it,
        or instead of `close` when the run fails.
        """


Gather.slots = (STEPS,)
