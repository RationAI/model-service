"""The chain check: each step takes the value the one before it gives.

A model is a chain (`input:`, `pre:`, the weights, `post:`, `output:`), and so
is a pipeline's loop (what the split cuts, the `do:` steps, the `combine:`).
Each link declares the value it takes and gives; the check follows the value
from the start, fills in the sizes it learns, and reports the first link that
takes something else, naming both ends: type, dtype, shape, item count and
resolution. A link may also refuse a value it takes, with a reason of its own
(`check`), given the last model since the last split, the producer, which the
walk tracks.

`follow` is the one walk. It keeps each `Link` it meets, with the value before
it, the producer and its contract there, so a pipeline records them and the
runner builds its stages from them without checking again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from components import Value
from model_service.catalog.errors import render_path


if TYPE_CHECKING:
    from collections.abc import Sequence

    from components import Contract, Problem, Producer
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath


class Linkable(Protocol):
    """What sits in a chain: a component, or a pipeline step."""

    @property
    def label(self) -> str:
        """How errors name it, e.g. "`normalize`" or "model `virchow2`"."""
        ...

    def link(self, incoming: Value) -> Contract:
        """What it takes and gives after the value `incoming`.

        Args:
            incoming: The value at the end of the chain so far.
        """
        ...

    def check(self, incoming: Value, producer: Producer | None) -> Problem | None:
        """Refuse, with a reason, a value it takes but cannot use.

        Args:
            incoming: The value at the end of the chain so far.
            producer: The last model since the last split; None if none.
        """
        ...

    def producer_after(self, producer: Producer | None) -> Producer | None:
        """The model that made the items after it.

        Args:
            producer: The one before it.
        """
        ...


@dataclass(frozen=True)
class Link:
    """One link of a chain, as the walk met it.

    Attributes:
        path: Where it is in the file.
        source: The component or step.
        incoming: The value at the end of the chain before it, with every size
            known so far.
        producer: The model that made `incoming`'s items since the last
            split, which a gather is told; None if none.
        contract: What it takes and gives after `incoming`.
    """

    path: YamlPath
    source: Linkable
    incoming: Value
    producer: Producer | None
    contract: Contract

    @classmethod
    def of(
        cls,
        path: YamlPath,
        source: Linkable,
        incoming: Value,
        producer: Producer | None,
    ) -> Link:
        """The link of a component or step placed after `incoming`.

        Args:
            path: Where it is in the file.
            source: The component or step.
            incoming: The value at the end of the chain so far.
            producer: The model that made its items since the last split.

        Returns:
            The link.
        """
        return cls(path, source, incoming, producer, source.link(incoming))

    @property
    def label(self) -> str:
        """How errors name it, e.g. "`normalize`" or "model `virchow2`"."""
        return self.source.label

    @property
    def named(self) -> str:
        """How errors name it as the giver of a value, with its place."""
        return f"{self.label} at {render_path(self.path)}"

    @property
    def outgoing(self) -> Value:
        """The value it gives, with every size the chain knows."""
        return self.contract.gives.given(self.contract.takes, self.incoming)


@dataclass(frozen=True)
class End:
    """Where a chain ends up.

    Attributes:
        value: The value the last link gives, with every size known so far.
        giver: The link that gives it, as errors name it.
    """

    value: Value
    giver: str


@dataclass(frozen=True)
class Walk:
    """A chain that holds.

    Attributes:
        links: One link per step, in order.
        end: Where it ends.
        producer: The last model since the last split, as after the last link.
    """

    links: tuple[Link, ...]
    end: End
    producer: Producer | None = None


def follow(
    ctx: ResolveContext, start: End, path: YamlPath, sources: Sequence[Linkable]
) -> Walk | None:
    """Follow the value through the chain, reporting the first link that doesn't fit.

    Args:
        ctx: Collects errors.
        start: The first value and who gives it.
        path: Where the sources are in the file, e.g. `("pre",)`.
        sources: The components or steps, in order.

    Returns:
        The walk, or None after an error.
    """
    end = start
    links: list[Link] = []
    producer: Producer | None = None
    for i, source in enumerate(sources):
        link = Link.of((*path, i), source, end.value, producer)
        if not takes(ctx, link, end):
            return None
        links.append(link)
        end = End(link.outgoing, link.named)
        producer = source.producer_after(producer)
    return Walk(tuple(links), end, producer)


def takes(ctx: ResolveContext, link: Link, end: End) -> bool:
    """Check one link takes the value at the end of the chain so far.

    Args:
        ctx: Collects errors.
        link: The link, e.g. a step.
        end: The value it would take and who gives it.

    Returns:
        True if it fits; False after reporting why not.
    """
    wanted = link.contract.takes
    if not wanted.fits(end.value):
        ctx.error(
            link.path,
            f"{link.label} takes {wanted}{_origin(wanted)}, but {end.giver} "
            f"gives {end.value}{_origin(end.value)}",
            f"A value {wanted}",
            f"pick a component that takes {end.value}, or put something before it "
            f"that gives {wanted}",
        )
        return False
    if (problem := link.source.check(end.value, link.producer)) is not None:
        ctx.error(
            link.path,
            f"{link.label} cannot take what {end.giver} gives: {problem.message}",
            problem.fits,
            f"change the steps before {link.label}, or pick another component",
        )
        return False
    return True


def _origin(value: Value) -> str:
    """Where a value's sizes came from, in parentheses, if known.

    Args:
        value: The value.

    Returns:
        ` (<origin>)`, or an empty string.
    """
    return f" ({value.origin})" if value.origin else ""
