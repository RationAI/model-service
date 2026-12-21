"""The load-time check of a pipeline's steps: names, bindings and values.

The check walks the steps in order with a table of names: the declared inputs,
then each `keep_as:` as its step is met. A top-level step or `foreach:` binds
each argument to a name with `from:`, and its main argument to exactly one; the
value bound must fit the argument (`X` fits `X` and `X?`, `X?` fits only
`X?`). The top level holds one-to-one steps and each loop gives one value as a
whole, which is checked as a chain: what the split cuts, the `do:` steps, the
`combine:` step. Each published value must be one item with a data format.

Each checked entry becomes a `Bound` that records what it reads: the key of its
main argument's value and of every other argument's, in the run's store. A key
is the input's name or the position of the step that gives it. The engine reads
those keys; it asks no names.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from model_service.catalog import chain
from model_service.catalog.pipelines import output
from model_service.catalog.pipelines.steps import Bound, Loop, Step, stage_key


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from components import Argument, Producer, Value
    from model_service.catalog.chain import Link
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath
    from model_service.catalog.pipelines.inputs import PipelineInput
    from model_service.catalog.pipelines.output import PipelineOutput
    from model_service.catalog.pipelines.steps import PipelineStep


@dataclass(frozen=True)
class Known(chain.End):
    """A name a step may read.

    Attributes:
        key: The key of the value in the run's store: the input's name, or
            the position of the step that gives it.
    """

    key: str


@dataclass(frozen=True)
class Checked:
    """A pipeline's steps, checked.

    Attributes:
        steps: The steps and loops, each with what it reads.
        outputs: The published values by name, in file order.
    """

    steps: tuple[Bound, ...]
    outputs: Mapping[str, PipelineOutput]


@dataclass(frozen=True)
class _Binding:
    """What a step's `from:` bound.

    Attributes:
        link: The step as a link after its main value.
        main: The main argument's value.
        reads: The key of each other single argument's value.
        read_lists: The keys of each list argument's values.
    """

    link: Link
    main: Known
    reads: dict[str, str]
    read_lists: dict[str, tuple[str, ...]]


def check(
    ctx: ResolveContext,
    items: Sequence[Step | Loop],
    inputs: Mapping[str, PipelineInput],
    parameters: Collection[str],
) -> Checked | None:
    """Check names, bindings and values along the steps.

    Args:
        ctx: Collects errors.
        items: The steps and loops, in order.
        inputs: The declared inputs.
        parameters: The declared parameters' names, which share the namespace.

    Returns:
        The checked steps, or None after an error.
    """
    return _Walk(ctx, inputs, parameters).run(items)


def _from_path(
    path: YamlPath, given: Mapping[str, object] | None, main: str
) -> YamlPath:
    """Where a step's main binding is wrong: the step, `from:` or the argument.

    Args:
        path: Where the step is.
        given: The step's `from:`, if it has one.
        main: The main argument.

    Returns:
        The deepest place the file has.
    """
    if given is None:
        return path
    return (*path, "from", main) if main in given else (*path, "from")


class _Walk:
    """The state of one pass over the steps."""

    def __init__(
        self,
        ctx: ResolveContext,
        inputs: Mapping[str, PipelineInput],
        parameters: Collection[str],
    ) -> None:
        """Start with the inputs as the only names.

        Args:
            ctx: Collects errors.
            inputs: The declared inputs.
            parameters: The declared parameters' names.
        """
        self._ctx = ctx
        self._inputs = inputs
        self._parameters = frozenset(parameters)
        self._names = {
            name: Known(declared.value, f"input `{name}`", name)
            for name, declared in inputs.items()
        }
        self._outputs: dict[str, output.PipelineOutput] = {}

    def run(self, items: Sequence[Step | Loop]) -> Checked | None:
        """Walk the steps in order.

        Args:
            items: The steps and loops.

        Returns:
            The checked steps, or None after an error.
        """
        done: list[Bound] = []
        for i, item in enumerate(items):
            key = stage_key(i)
            match item:
                case Step():
                    got = self._single(item, key)
                case Loop():
                    got = self._loop(item, key)
            if got is None:
                return None
            done.append(got)
        if self._ctx.errors:
            return None
        return Checked(tuple(done), self._outputs)

    def _single(self, step: Step, key: str) -> Bound | None:
        """Check one top-level step.

        Args:
            step: The step.
            key: The key of the value the step gives.

        Returns:
            The checked step; None after an error.
        """
        bound = self._bind(step)
        if bound is None:
            return None
        giving = bound.link.outgoing
        if giving.count != "one":
            self._ctx.error(
                step.path,
                f"{bound.link.label} gives {giving}, but the top level holds steps "
                "of one item to one item",
                "A step that takes one item and gives one",
                "put a split under `foreach:`, with the per-item steps under `do:` "
                "and a gather under `combine:`",
            )
            return None
        known = Known(giving, bound.link.named, key)
        return self._record(step, known, bound)

    def _loop(self, loop: Loop, key: str) -> Bound | None:
        """Check a loop: the split, the per-item steps and the gather.

        Args:
            loop: The loop.
            key: The key of the value the loop gives.

        Returns:
            The checked loop; None after an error.
        """
        bound = self._bind(loop.split)
        if bound is None:
            return None
        split = bound.link
        cut = split.outgoing
        if cut.count != "many":
            self._ctx.error(
                loop.split.path,
                f"{split.label} gives {cut}, but `foreach:` takes a split: one "
                "item in, many out",
                "A split such as `tiles`",
                "name a split under `foreach:`",
            )
            return None
        walk = chain.follow(
            self._ctx,
            chain.End(cut, split.named),
            (*loop.path, "do"),
            [s.source for s in loop.do],
        )
        if walk is None:
            return None
        gather = chain.Link.of(
            (*loop.path, "combine"), loop.combine.source, walk.end.value, walk.producer
        )
        if not chain.takes(self._ctx, gather, walk.end):
            return None
        positional = [
            self._positional(s.source, link)
            for s, link in zip(
                (*loop.do, loop.combine), (*walk.links, gather), strict=True
            )
        ]
        if not all(positional):
            return None
        giving = gather.outgoing
        if giving.count != "one":
            self._ctx.error(
                (*loop.path, "combine"),
                f"{gather.label} gives {giving}, but a loop gives one value",
                "A gather: many items in, one out",
                "name a gather such as `stitch` or `stack` under `combine:`",
            )
            return None
        known = Known(giving, f"the loop at {gather.named}", key)
        return self._record(
            loop, known, bound, collects=walk.end.value, producer=walk.producer
        )

    def _positional(self, source: PipelineStep, link: Link) -> bool:
        """Check a loop step has no argument besides the one it is bound to.

        Args:
            source: The component or model of a `do:` or `combine:` step.
            link: The step as a link.

        Returns:
            False after an error.
        """
        ok = True
        for name, wanted in source.arguments(link.incoming).items():
            if name != source.main and not (wanted.many or wanted.value.optional):
                self._ctx.error(
                    link.path,
                    f"{link.label} takes `{name}`, which a loop step cannot bind",
                    "Loop steps are bound by position: only their main argument",
                    "use the step at the top level, or a component without it",
                )
                ok = False
        return ok

    def _record(
        self,
        entry: Step | Loop,
        known: Known,
        bound: _Binding,
        *,
        collects: Value | None = None,
        producer: Producer | None = None,
    ) -> Bound | None:
        """Keep and publish the value of an entry as it asks.

        Args:
            entry: The step or loop.
            known: Its value.
            bound: What its first step read.
            collects: For a loop, what its gather collects.
            producer: For a loop, the last model of its `do:` steps.

        Returns:
            The checked entry; None after an error.
        """
        ok = self._keep(entry.keep_as, known, entry.path)
        ok = self._publish(entry.publish, known, entry.path) and ok
        if not ok:
            return None
        return Bound(
            entry,
            bound.main.key,
            bound.reads,
            bound.read_lists,
            self._outputs.get(entry.publish) if entry.publish else None,
            collects,
            producer,
        )

    def _keep(self, name: str | None, known: Known, path: YamlPath) -> bool:
        """Add a kept name.

        Args:
            name: The `keep_as:` name, if any.
            known: The value it names.
            path: Where the step is.

        Returns:
            False after an error.
        """
        if name is None:
            return True
        taken = self._names.get(name)
        if taken is not None or name in self._parameters:
            holder = "a parameter" if taken is None else taken.giver
            self._ctx.error(
                (*path, "keep_as"),
                f"the name `{name}` is already taken by {holder}",
                "Inputs, parameters and kept values share one namespace",
                "pick another name",
            )
            return False
        self._names[name] = known
        return True

    def _publish(self, name: str | None, known: Known, path: YamlPath) -> bool:
        """Check a published name and write the output down.

        Args:
            name: The `publish:` name, if any.
            known: The value published.
            path: Where the step is.

        Returns:
            False after an error.
        """
        if name is None:
            return True
        if name in self._inputs or name in self._parameters or name in self._outputs:
            what = "an input or parameter" if name not in self._outputs else "published"
            self._ctx.error(
                (*path, "publish"),
                f"`publish: {name}` repeats a name already {what}",
                "A published name differs from every other published name, "
                "input and parameter",
                "pick another name",
            )
            return False
        found = output.check(self._ctx, name, path, known)
        if found is None:
            return False
        self._outputs[name] = found
        return True

    def _bind(self, step: Step) -> _Binding | None:
        """Bind a step's arguments and check what is bound fits.

        Args:
            step: A top-level step, or a loop's split.

        Returns:
            What the step reads; None after an error.
        """
        source, path = step.source, step.path
        main, given = source.main, step.sources
        main_name = None if given is None else given.get(main)
        if not isinstance(main_name, str):
            self._ctx.error(
                _from_path(path, given, main),
                f"{source.label} needs `from:` binding its main argument `{main}` "
                "to one name",
                f"`from: {{{main}: <name>}}`",
                f"bind `{main}` to an input or a kept value",
            )
            return None
        assert given is not None
        head = self._known(main_name, (*path, "from", main))
        if head is None:
            return None
        link = chain.Link.of(path, source, head.value, None)
        ok = chain.takes(self._ctx, link, head)
        arguments = source.arguments(head.value)
        for name in sorted(set(given) - set(arguments)):
            self._ctx.error(
                (*path, "from", name),
                f"{link.label} has no argument `{name}`",
                f"Arguments: {', '.join(arguments)}",
                "bind one of its arguments",
            )
            ok = False
        reads: dict[str, str] = {}
        read_lists: dict[str, tuple[str, ...]] = {}
        for name, wanted in arguments.items():
            if name == main:
                continue
            if name not in given:
                if not (wanted.many or wanted.value.optional):
                    self._ctx.error(
                        (*path, "from"),
                        f"{link.label} needs its argument `{name}` bound",
                        f"`from: {{{name}: <name>}}` taking {wanted.value}",
                        f"add `{name}: <name>` under `from:`",
                    )
                    ok = False
                continue
            found = self._argument(path, link, name, wanted, given[name])
            if found is None:
                ok = False
            elif wanted.many:
                read_lists[name] = tuple(k.key for k in found)
            else:
                reads[name] = found[0].key
        return _Binding(link, head, reads, read_lists) if ok else None

    def _argument(
        self,
        path: YamlPath,
        link: Link,
        name: str,
        wanted: Argument,
        names: str | list[str],
    ) -> list[Known] | None:
        """Look up what a side argument is bound to and check it fits.

        Args:
            path: Where the step is.
            link: The step as a link.
            name: The argument.
            wanted: What it takes.
            names: The name or names `from:` gives it.

        Returns:
            The values bound; None after an error.
        """
        at = (*path, "from", name)
        if isinstance(names, list) != wanted.many:
            shape = "a list of names" if wanted.many else "one name, not a list"
            self._ctx.error(
                at,
                f"argument `{name}` of {link.label} takes {shape}",
                f"`{name}: {'[<name>, …]' if wanted.many else '<name>'}`",
                "write it so",
            )
            return None
        looked = [
            self._known(n, at) for n in ([names] if isinstance(names, str) else names)
        ]
        found = [k for k in looked if k is not None]
        ok = len(found) == len(looked)
        for known in found:
            if not wanted.value.fits(known.value):
                self._ctx.error(
                    at,
                    f"{link.label} takes {wanted.value} as `{name}`, but "
                    f"{known.giver} gives {known.value}",
                    f"A value {wanted.value}",
                    "bind another name, or put a step before that gives it",
                )
                ok = False
        return found if ok else None

    def _known(self, name: str, path: YamlPath) -> Known | None:
        """The value a name holds.

        Args:
            name: The name a `from:` gives.
            path: Where it is.

        Returns:
            The value, or None after an error.
        """
        if name in self._names:
            return self._names[name]
        close = difflib.get_close_matches(name, self._names, n=1)
        self._ctx.error(
            path,
            f"no input or kept value `{name}` above this step",
            f"Names here: {', '.join(self._names) or 'none'}",
            f"did you mean `{close[0]}`?"
            if close
            else "declare an input or name an earlier step's value with `keep_as:`",
        )
        return None
