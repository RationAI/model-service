"""The transform kind: `ItemTransform`, the base, and `Transform`, on bare arrays."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

from components._kinds.chained import STEPS, Chained, Contract
from components._kinds.slot import Slot


if TYPE_CHECKING:
    import numpy as np

    from components._kinds.items import Items
    from components._kinds.run_context import RunContext
    from components._kinds.values import Value


class ItemTransform(Chained):
    """A transform maps items: one item in, one item out.

    One that needs only the values derives from `Transform`, works on bare
    arrays and follows whatever item count comes before it; a model's `pre:`
    and `post:` can name it as well as a pipeline's `steps:`. One that needs
    the items' placements, their band or the run derives from `ItemTransform`
    directly: it is an item transform, its `takes` and `gives` state the same
    item count, and only a pipeline's `steps:` can name it. `ItemTransform` is
    the base because every transform on arrays can also work on items.
    """

    kind: ClassVar[str] = "transform"
    folder: ClassVar[str] = "transforms"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Check a concrete item transform takes and gives the same item count.

        Raises:
            TypeError: If `takes` and `gives` declare different counts.
        """
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__ and cls.takes.count != cls.gives.count:
            raise TypeError(
                f"{cls.__qualname__} is a transform: `takes` and `gives` must "
                "declare the same count; one item to many is a split, many to "
                "one a gather"
            )

    @classmethod
    def noun(cls) -> str:
        """What messages call a transform that only a pipeline can use.

        Returns:
            `item transform`.
        """
        return "item transform"

    @abstractmethod
    def transform(self, items: Items, run: RunContext) -> Items:
        """Transform the items of a pipeline.

        Args:
            items: The items, with their placements.
            run: The run's artifacts.

        Returns:
            One item per item taken, with the same keys. One that does not
            give the slide gives on the band it took; only one that gives
            the slide may change it.
        """


class Transform(ItemTransform):
    """Transforms each item's value, seeing only the values.

    The same transform can be in a model's `pre:` or `post:` or a step of a
    pipeline; the catalog file decides where it runs. It keeps the number of
    items, so it works on one item as on many.

    Attributes:
        takes: The value it takes; its item count is ignored, the transform
            takes whatever count it follows.
        gives: The value it gives, with the count it took.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Check a concrete transform runs on arrays, before the generic checks.

        Raises:
            TypeError: If it defines no `__call__`.
        """
        if "name" in cls.__dict__ and cls.__call__ is Transform.__call__:
            raise TypeError(
                f"{cls.__qualname__} must define `__call__(values)` on arrays; a "
                "transform that needs its items' placements, band or the run "
                "derives from `ItemTransform` and defines `transform(items, run)`"
            )
        super().__init_subclass__(**kwargs)

    @classmethod
    def noun(cls) -> str:
        """What messages call a transform on arrays.

        Returns:
            `transform`.
        """
        return "transform"

    @abstractmethod
    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Return the value of each item after this transform.

        Args:
            values: One value per item, as declared in `takes`, stacked on
                the first axis.

        Returns:
            One value per item, in order, as declared in `gives`.
        """

    def link(self, incoming: Value) -> Contract:
        """The declared values with the item count of `incoming`.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            A contract whose takes and gives have `incoming`'s count.
        """
        contract = super().link(incoming)
        return replace(
            contract,
            takes=replace(contract.takes, count=incoming.count),
            gives=replace(contract.gives, count=incoming.count),
        )

    def transform(self, items: Items, run: RunContext) -> Items:
        """Apply `__call__` to the items' values.

        Args:
            items: The items, with their placements.
            run: Unused.

        Returns:
            The items with their new values; keys, placements and band kept.
        """
        return items.with_values(self(items.values))


PRE: Slot[Transform] = Slot("model", "pre", Transform)
POST: Slot[Transform] = Slot("model", "post", Transform)
ItemTransform.slots = (STEPS,)
Transform.slots = (PRE, POST, STEPS)
