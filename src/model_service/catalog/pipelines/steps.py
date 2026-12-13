"""A pipeline's steps: a component the runner calls, or a model it asks.

Both take a value and give one, and the catalog checks them the same way.
They differ in where they run. A component step (`{use: <name>, …}`) is code
the runner calls in its own process: a transform, a split or a gather, with
options a pipeline parameter may set. The component itself is the step. A model step
(`{model: <id>}`) is a request to the model's own Serve application, which
batches items across runs on its own hardware and is pinned by its digest.
Each answers for its kind, so nothing but the runner's compiler asks which
kind a step is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from components import Producer
from model_service.catalog.chain import Linkable


if TYPE_CHECKING:
    from components import Contract, Value
    from model_service.catalog.models import Model


class PipelineStep(Linkable, Protocol):
    """One entry of a pipeline's `steps:`: a `Chained` component or a `ModelStep`."""

    def spelled_out(self) -> dict[str, Any]:
        """The step as a run's document records it.

        Returns:
            A catalog value with every option written out.
        """
        ...

    def inputs(self) -> dict[str, bool]:
        """The run inputs the step reads beside the slide.

        Returns:
            Input name to whether it is required.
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

    It takes `model.takes` and gives `model.gives`; any step that gives the
    value `model.takes` can come before it.

    Attributes:
        model: The model.
    """

    model: Model

    @property
    def label(self) -> str:
        """`model` and the model's ID."""
        return f"model `{self.model.id}`"

    def link(self, incoming: Value) -> Contract:
        """The model's contract after `incoming`.

        Args:
            incoming: The value at the end of the chain so far.

        Returns:
            The contract.
        """
        return self.model.link(incoming)

    def check(self, incoming: Value, producer: Producer | None) -> None:
        """A model takes any value its contract fits.

        Args:
            incoming: The value at the end of the chain so far; unused.
            producer: The model before it; unused.
        """
        return None

    def producer_after(self, producer: Producer | None) -> Producer:
        """The model makes the items after it.

        Args:
            producer: The model before it; unused.

        Returns:
            This model, with the names of the vectors it gives per tile.
        """
        return Producer(self.model.id, self.model.output.summary_names)

    def spelled_out(self) -> dict[str, Any]:
        """The reference; the model's declaration is recorded beside it.

        Returns:
            `{model: <id>}`.
        """
        return {"model": self.model.id}

    def inputs(self) -> dict[str, bool]:
        """A model reads no run inputs.

        Returns:
            Nothing.
        """
        return {}

    def models(self) -> tuple[Model]:
        """The model.

        Returns:
            A tuple of the one model.
        """
        return (self.model,)
