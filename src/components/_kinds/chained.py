"""Chained: what a pipeline's steps share.

A pipeline is one chain through which a value flows: each component takes the
value before it and gives the next. The kinds that sit in the chain are the
transform (a map: one item in, one out), the split (one item to many) and the
gather (many to one). Each answers for its own item count in `link`, so the
catalog checks a chain without asking which kind is which; the runner is the
one place that sorts them, to build its stages. A chained component is itself
a pipeline step, beside the catalog's model step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from components._kinds.component import Component
from components._kinds.slot import Slot


if TYPE_CHECKING:
    from components._kinds.items import Producer
    from components._kinds.problems import Problem
    from components._kinds.values import Count, Value


@dataclass(frozen=True)
class Contract:
    """What a component takes and gives where it sits in a chain.

    Attributes:
        takes: The value it takes, options filled in.
        gives: The value it gives, options filled in.
    """

    takes: Value
    gives: Value


class Chained(Component):
    """A component in a pipeline's chain: it takes a value and gives one.

    Attributes:
        takes: The value it takes.
        gives: The value it gives.
        counts: The item counts a kind's `takes` and `gives` must declare,
            e.g. one and many for a split; None for the transform kind,
            whose components keep the count (`ItemTransform` checks it).
    """

    declares: ClassVar[tuple[str, ...]] = ("takes", "gives")
    takes: ClassVar[Value]
    gives: ClassVar[Value]
    counts: ClassVar[tuple[Count, Count] | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Check a concrete component declares the item counts of its kind.

        Raises:
            TypeError: If `takes` or `gives` declares another count.
        """
        super().__init_subclass__(**kwargs)
        if (
            "name" in cls.__dict__
            and cls.counts is not None
            and (cls.takes.count, cls.gives.count) != cls.counts
        ):
            takes, gives = (_items(count) for count in cls.counts)
            raise TypeError(
                f"{cls.__qualname__} is a {cls.kind}: `takes` must be {takes} and "
                f"`gives` {gives}; a Value states its count, e.g. "
                '`Value(type="slide", dtype="object", count="one")`'
            )

    def link(self, incoming: Value) -> Contract:
        """What this component takes and gives after the value `incoming`.

        The default is the declared values with the options filled in, which
        is right for a component whose declaration states its item counts.
        One whose declaration depends on what it follows overrides it.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract the chain check compares with `incoming`.
        """
        return Contract(
            self.takes.resolve(self.options), self.gives.resolve(self.options)
        )

    def check(self, incoming: Value, producer: Producer | None) -> Problem | None:
        """Check, at load, that the component can take what reaches it.

        A component that needs more than its `takes` states, e.g. a known
        size or a model before it, refuses the rest here, so the catalog
        reports it instead of the first run.

        Args:
            incoming: The value at the end of the chain so far, with every
                size the catalog knows.
            producer: The last model since the last split; None if none,
                and always None in a model's `pre:` and `post:`.

        Returns:
            What doesn't fit, or None.
        """
        return None

    def producer_after(self, producer: Producer | None) -> Producer | None:
        """The model that made the items after this component.

        Args:
            producer: The one before it.

        Returns:
            The same model: a component makes no model's items.
        """
        return producer

    def inputs(self) -> dict[str, bool]:
        """The run inputs this component reads beside the slide; they may follow from options.

        Returns:
            Input name (e.g. `region_of_interest`) to whether it is required.
        """
        return {}

    def models(self) -> tuple[()]:
        """The models a pipeline step calls.

        Returns:
            None: a component calls no model.
        """
        return ()


STEPS: Slot[Chained] = Slot(
    "pipeline", "steps", Chained, what="transform, split or gather"
)


def _items(count: Count) -> str:
    """A count in words.

    Args:
        count: `one` or `many`.

    Returns:
        `one item` or `many items`.
    """
    return "one item" if count == "one" else "many items"
