"""A pipeline's steps: a component or a model, bound to values, and loops of them.

A step is `{step: <component>}` or `{model: <model id>}`, with `from:` binding
each argument to a name, `keep_as:` naming its value for later steps and
`publish:` writing it as a run output. A component step is code the runner
calls in its own process; its other keys are options a pipeline parameter may
set. A model step is a request to the model's own Serve application, which
batches items across runs on its own hardware and is pinned by its digest.
A `Loop` is where the item count changes: `foreach:` a split, `do:` per-item
steps, `combine:` a gather.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

from components import Argument, Producer
from model_service.catalog.chain import Linkable
from model_service.catalog.pipelines.inputs import Name


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Contract, Value
    from model_service.catalog.errors import YamlPath
    from model_service.catalog.models import Model
    from model_service.catalog.pipelines.output import PipelineOutput


type Bindings = dict[str, Name | list[Name]]
"""A step's `from:`: each argument's name, or list of names."""


def stage_key(index: int) -> str:
    """The run's value store key of the value the step at a position gives.

    Args:
        index: The position among the top-level steps and loops.

    Returns:
        The key.
    """
    return f"step {index}"


class PipelineStep(Linkable, Protocol):
    """What a step calls: a `Chained` component or a `ModelStep`."""

    @property
    def main(self) -> str:
        """The name of the main argument."""
        ...

    def arguments(self, incoming: Value) -> dict[str, Argument]:
        """The arguments it takes, the main one first.

        Args:
            incoming: The value bound to the main argument.
        """
        ...

    def as_step(self) -> dict[str, Any]:
        """The step as a run's document records it.

        Returns:
            A catalog value with every option written out.
        """
        ...

    def models(self) -> tuple[Model, ...]:
        """The models the step calls.

        Returns:
            One for a model step, none for a component step.
        """
        ...


@dataclass(frozen=True)
class ModelStep:
    """A request to a model's Serve application per item, `{model: <id>}`.

    It takes `model.takes` and gives `model.gives`; any value that fits
    `model.takes` can be bound to it, at the top level or inside `do:`.

    Attributes:
        model: The model.
    """

    main: ClassVar[str] = "value"
    model: Model

    @property
    def label(self) -> str:
        """`model` and the model's ID."""
        return f"model `{self.model.id}`"

    def link(self, incoming: Value) -> Contract:
        """The model's contract after `incoming`.

        Args:
            incoming: The value bound to the model's one argument.

        Returns:
            The contract.
        """
        return self.model.link(incoming)

    def arguments(self, incoming: Value) -> dict[str, Argument]:
        """The model's one argument.

        Args:
            incoming: The value bound to it.

        Returns:
            Its name and what it takes.
        """
        return {self.main: Argument(self.link(incoming).takes)}

    def check(self, incoming: Value, producer: Producer | None) -> None:
        """A model takes any value its contract fits.

        Args:
            incoming: The value bound to it; unused.
            producer: The model before it; unused.
        """
        return

    def producer_after(self, producer: Producer | None) -> Producer:
        """The model makes the items after it.

        Args:
            producer: The model before it; unused.

        Returns:
            This model, with the names of the vectors it gives per tile.
        """
        return Producer(self.model.id, self.model.output.summary_names)

    def as_step(self) -> dict[str, Any]:
        """The reference; the model's declaration is recorded beside it.

        Returns:
            `{model: <id>}`.
        """
        return {"model": self.model.id}

    def models(self) -> tuple[Model]:
        """The model.

        Returns:
            A tuple of the one model.
        """
        return (self.model,)


@dataclass(frozen=True)
class Step:
    """One step of a pipeline, as the file binds it.

    Attributes:
        path: Where it is in the file.
        source: The component or model it calls.
        sources: The `from:` map; None where the file wrote none.
        keep_as: The name later steps read its value under.
        publish: The name it is published under as a run output.
    """

    path: YamlPath
    source: PipelineStep
    sources: Bindings | None = None
    keep_as: str | None = None
    publish: str | None = None

    @property
    def steps(self) -> tuple[Step, ...]:
        """The steps that call a component or model: itself."""
        return (self,)

    def spelled_out(self) -> dict[str, Any]:
        """The step with every option written out.

        Returns:
            A catalog value.
        """
        return {
            **self.source.as_step(),
            **({"from": dict(self.sources)} if self.sources is not None else {}),
            **({"keep_as": self.keep_as} if self.keep_as else {}),
            **({"publish": self.publish} if self.publish else {}),
        }


@dataclass(frozen=True)
class Loop:
    """A loop: a split, the steps run per item, and the gather that ends it.

    As a whole it takes the split's main argument and gives one value.

    Attributes:
        path: Where it is in the file.
        split: The `foreach:` step.
        do: The per-item steps, in order.
        combine: The `combine:` step.
        keep_as: The name later steps read its value under.
        publish: The name it is published under as a run output.
    """

    path: YamlPath
    split: Step
    do: tuple[Step, ...]
    combine: Step
    keep_as: str | None = None
    publish: str | None = None

    @property
    def steps(self) -> tuple[Step, ...]:
        """The steps that call a component or model: split, per-item steps, gather."""
        return (self.split, *self.do, self.combine)

    def spelled_out(self) -> dict[str, Any]:
        """The loop with every option written out.

        Returns:
            A catalog value.
        """
        return {
            "foreach": self.split.spelled_out(),
            "do": [s.spelled_out() for s in self.do],
            "combine": self.combine.spelled_out(),
            **({"keep_as": self.keep_as} if self.keep_as else {}),
            **({"publish": self.publish} if self.publish else {}),
        }


@dataclass(frozen=True)
class Bound:
    """A top-level step or loop after the check: what it reads and what it makes.

    Keys are those of the run's store: an input's name, or `stage_key` of the
    step that gives the value.

    Attributes:
        entry: The step or loop as the file wrote it.
        main: The key of the value its main argument takes.
        reads: The key of the value each other single argument takes.
        read_lists: The keys of the values each list argument takes.
        output: The published value, if it publishes.
        collects: For a loop, the value its gather collects, with every size
            the chain knows.
        producer: For a loop, the last model among its `do:` steps.
    """

    entry: Step | Loop
    main: str
    reads: Mapping[str, str]
    read_lists: Mapping[str, tuple[str, ...]]
    output: PipelineOutput | None = None
    collects: Value | None = None
    producer: Producer | None = None
