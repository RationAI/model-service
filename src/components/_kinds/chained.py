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

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar

from components._kinds.component import Component
from components._kinds.slot import Slot


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components._kinds.items import Items, Producer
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


@dataclass(frozen=True)
class Argument:
    """A value a component reads at run time, bound by a step's `from:`.

    Attributes:
        value: What it takes; `value.optional` makes it `X?`, which takes `None`.
        many: Whether `from:` binds a list of names, as `masks: [tissue, roi]`;
            an omitted list is empty.
    """

    value: Value
    many: bool = False


class Others:
    """The values a step bound to its arguments other than the main one.

    Ask by the kind of argument the component declared: `one` for a required
    argument, `optional` for an `X?` that may be left out, `many` for a list.
    """

    def __init__(
        self,
        single: Mapping[str, Items | None] | None = None,
        lists: Mapping[str, tuple[Items, ...]] | None = None,
    ) -> None:
        """Hold the values.

        Args:
            single: Each single argument's item; None for an `X?` left out.
            lists: Each list argument's items.
        """
        self._single = single or {}
        self._lists = lists or {}

    def one(self, name: str) -> Items:
        """The item of a required argument.

        Args:
            name: The argument.

        Returns:
            Its item.
        """
        value = self._single[name]
        if value is None:
            raise KeyError(name)
        return value

    def optional(self, name: str) -> Items | None:
        """The item of an `X?` argument.

        Args:
            name: The argument.

        Returns:
            Its item; None when it was left out or not given.
        """
        return self._single.get(name)

    def many(self, name: str) -> tuple[Items, ...]:
        """The items of a list argument.

        Args:
            name: The argument.

        Returns:
            Its items; empty when it was left out.
        """
        return self._lists.get(name, ())


RESERVED = frozenset(
    {"step", "model", "from", "keep_as", "publish", "foreach", "do", "combine"}
)
"""Keys of a pipeline step that no component option may use."""


class Chained(Component):
    """A component in a pipeline's chain: it takes a value and gives one.

    Attributes:
        takes: The value its main argument takes.
        gives: The value it gives.
        main: The name of the main argument, which `takes` describes and which
            a step without `from:` binds to the value of the step above.
        others: Its other arguments, by name, in order.
        counts: The item counts a kind's `takes` and `gives` must declare,
            e.g. one and many for a split; None for the transform kind,
            whose components keep the count (`ItemTransform` checks it).
    """

    declares: ClassVar[tuple[str, ...]] = ("takes", "gives")
    takes: ClassVar[Value]
    gives: ClassVar[Value]
    main: ClassVar[str] = "value"
    others: ClassVar[Mapping[str, Argument]] = {}
    counts: ClassVar[tuple[Count, Count] | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Check a concrete component declares the item counts of its kind.

        Raises:
            TypeError: If `takes` or `gives` declares another count, or an
                option or argument is named like a step key or twice.
        """
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__ and (
            clash := sorted(
                RESERVED & {*cls.Options.model_fields, cls.main, *cls.others}
            )
        ):
            raise TypeError(
                f"{cls.__qualname__}: {', '.join(clash)} is a step key, not a "
                "name for an option or an argument"
            )
        if "name" in cls.__dict__ and cls.main in cls.others:
            raise TypeError(
                f"{cls.__qualname__}: argument {cls.main!r} is declared twice"
            )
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

    def arguments(self, incoming: Value) -> dict[str, Argument]:
        """The arguments a step binds, options filled in, the main one first.

        Args:
            incoming: The value bound to the main argument.

        Returns:
            Argument name to what it takes.
        """
        return {
            self.main: Argument(self.link(incoming).takes),
            **{
                name: replace(a, value=a.value.resolve(self.options))
                for name, a in self.others.items()
            },
        }

    def as_step(self) -> dict[str, Any]:
        """The component as a pipeline step with every option written out.

        Returns:
            `step` and every option, defaults included, as JSON values.
        """
        return {"step": self.name, **self.options.model_dump(mode="json")}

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
