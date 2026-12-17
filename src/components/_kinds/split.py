"""Split: turns one item into many, e.g. cuts a slide into tiles."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from components._kinds.chained import STEPS, Chained


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractContextManager

    from components._kinds.items import Grid, Items, Key, Producer
    from components._kinds.run_context import RunContext
    from components._kinds.values import Count


@dataclass
class Cut:
    """An open split: the positions of one item's pieces and how to read them.

    Attributes:
        grid: How the item was cut, which the gather after reads.
        keys: One key per position, in run order; keys of positions that
            `load` drops still count toward progress.
        load: Reads the item at one key, with its placement and the cut
            item's `validity`; it returns no item when it drops the key
            (e.g. a background tile).
    """

    grid: Grid
    keys: Sequence[Key]
    load: Callable[[Key], Items]


class Split(Chained):
    """Turns one item into many, in a stream of keys each read on its own.

    A split takes one item and gives many; its declaration says so and a
    component that declares otherwise fails when its class is created.

    Attributes:
        takes: The value it takes, one item.
        gives: The value it gives, many items.
    """

    kind: ClassVar[str] = "split"
    folder: ClassVar[str] = "splits"
    counts: ClassVar[tuple[Count, Count]] = ("one", "many")

    @abstractmethod
    def cut(self, item: Items, run: RunContext) -> AbstractContextManager[Cut]:
        """Open the split of one item.

        Args:
            item: The one item to cut, with its placement.
            run: The run's artifacts.

        Returns:
            A context manager giving the open split and closing it after.
        """

    def producer_after(self, producer: Producer | None) -> Producer | None:
        """No model made the pieces a split cuts.

        Args:
            producer: The model before it; unused.

        Returns:
            None.
        """
        return None


Split.slots = (STEPS,)
