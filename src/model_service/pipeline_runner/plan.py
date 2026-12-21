"""A compiled plan: the stages of one run, in the order the file lists them.

A pipeline is a list of top-level steps and loops, each taking values by name
and giving one. `compile_plan` makes each a stage: a step is one map; a loop is
one stage that splits its item, streams the pieces through the maps of `do:` and
gathers them into one item again. The load-time check (`checks`) already bound
every argument to the key of a value, so compiling only builds the components and
works out when each value has been read for the last time.

The maps of a stage are mappers, each turning a batch of items into one. A
transform step runs in the read pool; a model step awaits its handle. Both
take items and give items, so a stage applies them in order without asking
which is which. A model's replica sees bare arrays: the mapper puts back the
placements. The gather of a loop learns the last model before it, the
producer, from the plan when it opens. A plan holds component instances, which
keep state while they run, so a plan is built for one run.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from components import (
    Gather,
    InvalidInvocation,
    Items,
    ItemTransform,
    Others,
    Producer,
    Split,
    Value,
)
from model_service.catalog.pipelines import ModelStep
from model_service.catalog.pipelines.steps import Loop, Step, stage_key
from model_service.pipeline_runner.models import model_call
from model_service.pipeline_runner.threads import in_thread


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from concurrent.futures import Executor

    from model_service.catalog.models import Model
    from model_service.catalog.pipelines import Pipeline
    from model_service.catalog.pipelines.inputs import PipelineInput
    from model_service.catalog.pipelines.output import PipelineOutput
    from model_service.catalog.pipelines.steps import PipelineStep, Reads
    from model_service.pipeline_runner.models import ModelHandle


class Mapper(ABC):
    """One map of a stage.

    Attributes:
        label: The name timings and logs use.
        batch_size: Items the step wants in flight at once to run at full speed.
    """

    label: str
    batch_size: int = 1

    @abstractmethod
    async def apply(self, items: Items, others: Others, pool: Executor) -> Items:
        """Map some items.

        Args:
            items: The items bound to the main argument, with their placements.
            others: What the step bound to the other arguments, by name.
            pool: The read pool, for what blocks.

        Returns:
            One item per item taken, with the same keys.
        """


class TransformMapper(Mapper):
    """A transform step, run in the read pool."""

    def __init__(self, transform: ItemTransform) -> None:
        """Hold the transform.

        Args:
            transform: The transform.
        """
        self._transform = transform
        self.label = transform.name

    async def apply(self, items: Items, others: Others, pool: Executor) -> Items:
        """Run the transform's `transform` in the pool.

        Args:
            items: The items.
            others: What the step bound to the other arguments, by name.
            pool: The read pool.

        Returns:
            What the transform gives.
        """
        return await in_thread(pool, self._transform.transform, items, others)


class ModelMapper(Mapper):
    """A model step: each item is its own call to the model's handle.

    The items it gives keep their keys and placements. The replica never sees
    them; the mapper puts them back.
    """

    def __init__(self, model: Model, handle: ModelHandle) -> None:
        """Bind the model to its handle.

        Args:
            model: The model.
            handle: Its handle.
        """
        self._call = model_call(model, handle)
        self._takes = model.input.shape
        self.label = f"model {model.id}"
        # Fewer items in flight than a model's batch leaves every batch
        # waiting out `wait_s` half empty.
        self.batch_size = model.batching.max_size

    async def apply(self, items: Items, others: Others, pool: Executor) -> Items:
        """Call the model on each item's value.

        Args:
            items: The items; their values are what the model takes.
            others: Unused.
            pool: Unused.

        Returns:
            The outputs, float32, with the items' placements.

        Raises:
            InvalidInvocation: If the values are not the shape the model
                takes, e.g. a slide's level of another size.
        """
        given = items.values.shape[1:]
        if given != self._takes:
            raise InvalidInvocation(
                f"{self.label} takes {list(self._takes)}, got {list(given)}"
            )
        values = await self._call(items.values)
        outputs = items.with_values(values)
        # A map at another resolution than its image (e.g. a whole-level score
        # grid) covers the same pixels with fewer cells.
        if items.values.ndim == values.ndim == 4 and values.shape[-1] != given[-1]:
            factor = values.shape[-1] / given[-1]
            placements = tuple(
                replace(p, scale=p.scale * factor) for p in outputs.placements
            )
            outputs = replace(outputs, placements=placements)
        return outputs


@dataclass(frozen=True)
class Fan:
    """A loop's split, the maps of each piece and the gather.

    Attributes:
        split: The split.
        after_split: Maps of each piece the split cut.
        gather: The gather that ends the loop.
        collects: The value it collects, with every size the chain knows.
        producer: The last model among the maps of each piece, which the
            gather is told even when no piece is made.
    """

    split: Split
    after_split: tuple[Mapper, ...]
    gather: Gather
    collects: Value
    producer: Producer | None

    @property
    def batch_size(self) -> int:
        """The largest batch any model after the split wants in flight."""
        return max((m.batch_size for m in self.after_split), default=1)


@dataclass(frozen=True)
class Stage:
    """One top-level step or loop: what it reads, what it does and what it frees.

    A stage has a `step` or a `fan`, never both: one map of the main
    argument's items, or a loop.

    Attributes:
        key: Where its value is held in the run's store.
        main: The key of the value its main argument takes.
        others: The keys of the values its other arguments take.
        step: The map, for a stage that is one step.
        fan: The loop, for a stage that is one.
        publish: Whether its value is the pipeline's output.
        done: The keys of the values nothing reads after this stage, which the
            run releases once it is done: an input or an earlier value for
            the last time, or its own value if nothing reads it.
    """

    key: str
    main: str
    others: Reads
    step: Mapper | None
    fan: Fan | None
    publish: bool
    done: tuple[str, ...]


@dataclass(frozen=True)
class Plan:
    """What the engine runs.

    Attributes:
        name: What logs call the run.
        inputs: The declared inputs, which the run reads into the store.
        stages: The stages in order; at least one.
        output: The pipeline's output: the published value, one item, is
            written in its format.
    """

    name: str
    inputs: Mapping[str, PipelineInput]
    stages: tuple[Stage, ...]
    output: PipelineOutput

    @property
    def loops(self) -> int:
        """The number of loops, each of which has an equal share of progress."""
        return sum(stage.fan is not None for stage in self.stages)


def compile_plan(pipeline: Pipeline, handles: Mapping[str, ModelHandle]) -> Plan:
    """Make a stage of each step and loop, with a new instance of each component.

    Args:
        pipeline: The pipeline, loaded and checked.
        handles: Each model's handle by ID; one handle serves every step of
            that model.

    Returns:
        The plan, to run once.

    Raises:
        ValueError: If a model step has no handle.
    """
    missing = sorted(set(pipeline.models) - set(handles))
    if missing:
        raise ValueError(f"no handle for the models {missing}")
    last: dict[str, int] = {}
    for index, item in enumerate(pipeline.steps):
        for key in _keys(item.head.reads):
            last[key] = index
    for index in range(len(pipeline.steps)):
        last.setdefault(stage_key(index), index)
    stages = []
    for index, item in enumerate(pipeline.steps):
        reads = dict(item.head.reads)
        main = reads.pop(item.head.source.main)
        stages.append(
            Stage(
                stage_key(index),
                str(main),
                reads,
                *_work(item, handles),
                item.publish is not None,
                tuple(key for key, at in last.items() if at == index),
            )
        )
    return Plan(pipeline.id, pipeline.inputs, tuple(stages), pipeline.output)


def _keys(reads: Reads) -> Iterator[str]:
    """The keys a step reads.

    Args:
        reads: Each argument to the key of its value, or the keys of a list.

    Yields:
        Every key, once per argument it is bound to.
    """
    for key in reads.values():
        yield from (key,) if isinstance(key, str) else key


def _work(
    item: Step | Loop, handles: Mapping[str, ModelHandle]
) -> tuple[Mapper | None, Fan | None]:
    """The map or the loop a step or loop runs.

    Args:
        item: The step or loop.
        handles: Each model's handle by ID.

    Returns:
        The map and the loop; one of them is None.
    """
    match item:
        case Step(source=source):
            return _mapper(source, handles), None
        case Loop(
            split=Step(source=Split() as split),
            do=do,
            combine=Step(source=Gather() as gather),
        ):
            collects = (do[-1] if do else item.split).gives
            assert collects is not None
            producer = None
            for step in do:
                producer = step.source.producer_after(producer)
            fan = Fan(
                split.fresh(),
                tuple(_mapper(s.source, handles) for s in do),
                gather.fresh(),
                collects,
                producer,
            )
            return None, fan
    raise TypeError("a loop is a split, maps and a gather")


def _mapper(source: PipelineStep, handles: Mapping[str, ModelHandle]) -> Mapper:
    """The map a step makes of its items.

    Args:
        source: The component or model the step calls.
        handles: Each model's handle by ID.

    Returns:
        The mapper.
    """
    match source:
        case ModelStep(model=model):
            return ModelMapper(model, handles[model.id])
        case ItemTransform():
            return TransformMapper(source.fresh())
        case _:
            raise TypeError(f"{source.label} cannot sit in a chain here")
