"""The load-time check of a pipeline's steps: names, bindings and values.

The check walks the steps in order with a table of names: the declared inputs,
then each `keep_as:` as its step is met. A step binds each argument to a name
with `from:`, or its main argument to the value of the step above; the value
bound must fit the argument (`X` fits `X` and `X?`, `X?` fits only `X?`). The
top level holds one-to-one steps and each loop gives one value as a whole,
which is checked as a chain: what the split cuts, the `do:` steps, the
`combine:` step. Each published value must be one item with a data format.

Each checked step records what it reads: the key of its main argument's value
(`Step.main_key`) and of every other argument's (`Step.reads`), in the run's
store. A key is the input's name or the position of the step that gives it. The
engine reads those keys; it asks no names.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from model_service.catalog import chain
from model_service.catalog.pipelines import output
from model_service.catalog.pipelines.steps import Loop, Step, stage_key


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from components import Argument, Value
    from model_service.catalog.chain import Link
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath
    from model_service.catalog.pipelines.inputs import PipelineInput
    from model_service.catalog.pipelines.output import PipelineOutput
    from model_service.catalog.pipelines.steps import Reads


@dataclass(frozen=True)
class Known:
    """A name a step may read.

    Attributes:
        value: What it holds.
        giver: Who gives it, as errors name it.
        key: The key of the value in the run's store: the input's name, or
            the position of the step that gives it.
    """

    value: Value
    giver: str
    key: str


@dataclass(frozen=True)
class Checked:
    """A pipeline's steps, checked.

    Attributes:
        items: The steps and loops, each with the value it gives.
        outputs: The published values, in file order.
    """

    items: tuple[Step | Loop, ...]
    outputs: tuple[PipelineOutput, ...]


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
            name: Known(i.value, f"input `{name}`", name) for name, i in inputs.items()
        }
        self._published: set[str] = set()
        self._outputs: list[output.PipelineOutput] = []

    def run(self, items: Sequence[Step | Loop]) -> Checked | None:
        """Walk the steps in order.

        Args:
            items: The steps and loops.

        Returns:
            The checked steps, or None after an error.
        """
        above: Known | None = None
        done: list[Step | Loop] = []
        got: tuple[Step | Loop, Known] | None
        for i, item in enumerate(items):
            key = stage_key(i)
            match item:
                case Step():
                    got = self._single(item, above, key)
                case Loop():
                    got = self._loop(item, above, key)
            if got is None:
                return None
            checked, above = got
            done.append(checked)
        if self._ctx.errors:
            return None
        return Checked(tuple(done), tuple(self._outputs))

    def _single(
        self, step: Step, above: Known | None, key: str
    ) -> tuple[Step | Loop, Known] | None:
        """Check one top-level step.

        Args:
            step: The step.
            above: The value of the step above, if any.
            key: The key of the value the step gives.

        Returns:
            The step with its value, and that value as a name; None after an error.
        """
        got = self._bind(step, above)
        if got is None:
            return None
        link, main_key, reads = got
        giving = link.outgoing
        if giving.count != "one":
            self._ctx.error(
                step.path,
                f"{link.label} gives {giving}, but the top level holds steps of one "
                "item to one item",
                "A step that takes one item and gives one",
                "put a split under `foreach:`, with the per-item steps under `do:` "
                "and a gather under `combine:`",
            )
            return None
        known = Known(giving, link.named, key)
        return self._record(
            replace(step, gives=giving, main_key=main_key, reads=reads), known
        )

    def _loop(
        self, loop: Loop, above: Known | None, key: str
    ) -> tuple[Step | Loop, Known] | None:
        """Check a loop: the split, the per-item steps and the gather.

        Args:
            loop: The loop.
            above: The value of the step above, if any.
            key: The key of the value the loop gives.

        Returns:
            The loop with its value, and that value as a name; None after an error.
        """
        got = self._bind(loop.split, above)
        if got is None:
            return None
        split, main_key, reads = got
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
        checked = replace(
            loop,
            split=replace(loop.split, gives=cut, main_key=main_key, reads=reads),
            do=tuple(
                replace(s, gives=link.outgoing)
                for s, link in zip(loop.do, walk.links, strict=True)
            ),
            combine=replace(loop.combine, gives=giving),
            gives=giving,
        )
        return self._record(checked, known)

    def _record[T: Step | Loop](self, item: T, known: Known) -> tuple[T, Known] | None:
        """Keep and publish the value of a step as it asks.

        Args:
            item: The step or loop.
            known: Its value.

        Returns:
            The item and its value; None after an error.
        """
        ok = self._keep(item.keep_as, known, item.path)
        ok = self._publish(item.publish, known, item.path) and ok
        return (item, known) if ok else None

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
        if name in self._inputs or name in self._parameters or name in self._published:
            what = (
                "an input or parameter" if name not in self._published else "published"
            )
            self._ctx.error(
                (*path, "publish"),
                f"`publish: {name}` repeats a name already {what}",
                "A published name differs from every other published name, "
                "input and parameter",
                "pick another name",
            )
            return False
        found = output.check(self._ctx, name, path, chain.End(known.value, known.giver))
        if found is None:
            return False
        self._published.add(name)
        self._outputs.append(found)
        return True

    def _bind(self, step: Step, above: Known | None) -> tuple[Link, str, Reads] | None:
        """Bind a step's arguments and check what is bound fits.

        Args:
            step: The step.
            above: The value of the step above, if any.

        Returns:
            The step's link after its main value, the key of the main value,
            and what it reads besides; None after an error.
        """
        source, path = step.source, step.path
        main = source.main
        if step.sources is None:
            if above is None:
                self._ctx.error(
                    path,
                    f"the first step has no step above it for `{main}`",
                    f"`from: {{{main}: <name>}}` binding {source.label}'s "
                    f"main argument `{main}`",
                    f"add `from: {{{main}: <input>}}`",
                )
                return None
            bound = {main: [above]}
        else:
            looked = self._lookups(step)
            if looked is None:
                return None
            bound = looked
        # `bound` holds the main argument once it is read or implied.
        incoming = bound[main][0].value
        link = chain.Link.of(path, source, incoming, None)
        arguments = source.arguments(incoming)
        if not self._fit(step, link, arguments, bound):
            return None
        reads = {
            name: (
                tuple(k.key for k in bound.get(name, ()))
                if wanted.many
                else bound[name][0].key
            )
            for name, wanted in arguments.items()
            if name != main and (wanted.many or name in bound)
        }
        return link, bound[main][0].key, reads

    def _lookups(self, step: Step) -> dict[str, list[Known]] | None:
        """Read the names a `from:` binds.

        Args:
            step: The step, whose `sources` is set.

        Returns:
            Each argument's values; None after an error.
        """
        assert step.sources is not None
        path = (*step.path, "from")
        main = step.source.main
        if main not in step.sources:
            self._ctx.error(
                path,
                f"`from:` leaves out the main argument `{main}` of {step.source.label}",
                f"`from: {{{main}: <name>}}`",
                f"bind `{main}` to an input or a kept value",
            )
            return None
        found: dict[str, list[Known]] = {}
        ok = True
        for argument, given in step.sources.items():
            names = [given] if isinstance(given, str) else given
            looked = [self._known(n, (*path, argument)) for n in names]
            if None in looked:
                ok = False
                continue
            found[argument] = [k for k in looked if k is not None]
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

    def _fit(
        self,
        step: Step,
        link: Link,
        arguments: Mapping[str, Argument],
        bound: dict[str, list[Known]],
    ) -> bool:
        """Check every argument is bound to values that fit it.

        Args:
            step: The step.
            link: Its link.
            arguments: What it takes.
            bound: What `from:` bound.

        Returns:
            False after an error.
        """
        ok = True
        for name in sorted(set(bound) - set(arguments)):
            self._ctx.error(
                (*step.path, "from", name),
                f"{link.label} has no argument `{name}`",
                f"Arguments: {', '.join(arguments)}",
                "bind one of its arguments",
            )
            ok = False
        for name, wanted in arguments.items():
            values = bound.get(name)
            if values is None:
                ok = self._unbound(step, link, name, wanted) and ok
            elif not self._shaped(step, link, name, wanted):
                ok = False
            elif name == step.source.main:
                end = chain.End(values[0].value, values[0].giver)
                ok = chain.takes(self._ctx, link, end) and ok
            else:
                ok = self._fits(step, link, name, wanted, values) and ok
        return ok

    def _unbound(self, step: Step, link: Link, name: str, wanted: Argument) -> bool:
        """Check an argument `from:` leaves out is one that may be left out.

        Args:
            step: The step.
            link: Its link.
            name: The argument.
            wanted: What it takes.

        Returns:
            False after an error.
        """
        if wanted.many or wanted.value.optional or name == step.source.main:
            return True
        self._ctx.error(
            (*step.path, "from") if step.sources is not None else step.path,
            f"{link.label} needs its argument `{name}` bound",
            f"`from: {{{name}: <name>}}` taking {wanted.value}",
            f"add `{name}: <name>` under `from:`",
        )
        return False

    def _shaped(self, step: Step, link: Link, name: str, wanted: Argument) -> bool:
        """Check a bound argument got a list exactly when it takes one.

        Args:
            step: The step.
            link: Its link.
            name: The argument.
            wanted: What it takes.

        Returns:
            False after an error.
        """
        if step.sources is None or isinstance(step.sources[name], list) == wanted.many:
            return True
        shape = "a list of names" if wanted.many else "one name, not a list"
        self._ctx.error(
            (*step.path, "from", name),
            f"argument `{name}` of {link.label} takes {shape}",
            f"`{name}: {'[<name>, …]' if wanted.many else '<name>'}`",
            "write it so",
        )
        return False

    def _fits(
        self,
        step: Step,
        link: Link,
        name: str,
        wanted: Argument,
        values: list[Known],
    ) -> bool:
        """Check every value bound to a side argument fits it.

        Args:
            step: The step.
            link: Its link.
            name: The argument.
            wanted: What it takes.
            values: What it is bound to.

        Returns:
            False after an error.
        """
        ok = True
        for known in values:
            if not wanted.value.fits(known.value):
                self._ctx.error(
                    (*step.path, "from", name),
                    f"{link.label} takes {wanted.value} as `{name}`, but "
                    f"{known.giver} gives {known.value}",
                    f"A value {wanted.value}",
                    "bind another name, or put a step before that gives it",
                )
                ok = False
        return ok
