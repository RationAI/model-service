"""A pipeline's `steps:`: each entry is a step or a loop.

```yaml
steps:
  - {step: tissue_otsu, from: {slide: slide}, keep_as: tissue}   # a component step
  - {model: prostate-classifier-1, from: {value: image}, publish: score}  # a model step
  - foreach: {step: tiles, from: {slide: slide, masks: [tissue]}, tile_size: 512}
    do: [{model: prostate-classifier-1}]
    combine: {step: stitch}
    publish: heatmap                                             # a loop
```

An entry's key says which: `step`, `model` or `foreach`. Each form is parsed by
its own pydantic model, and each parsed reference resolves itself, so the
loader asks nothing about which kind it holds. Inside a loop, `do:` and
`combine:` steps are bound by position: no `from:`, `keep_as:` or `publish:`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from components import slots
from model_service.catalog.pipelines.inputs import Name
from model_service.catalog.pipelines.steps import Bindings, Loop, ModelStep, Step


if TYPE_CHECKING:
    from collections.abc import Mapping

    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath


FORMS = (
    "A step `{step: <component>, from: {…}, <option>: <value>, …}`, a model "
    "`{model: <model id>, from: {…}}` or a loop `{foreach: {…}, do: […], combine: {…}}`"
)


class Reference(BaseModel):
    """An entry of `steps:`, parsed by the form its key names.

    Attributes:
        owner: Who has the keys, for errors naming the keys that fit.
    """

    owner: ClassVar[str]


class StepKeys(Reference):
    """The keys every step has beside what it calls.

    Attributes:
        from_: Each argument's value name, or list of names.
        keep_as: The name later steps read the value under.
        publish: The name the value is published under.
    """

    from_: Bindings | None = Field(
        None,
        alias="from",
        description="Binds each argument to a name of an input or kept value, or a "
        "list of names for a list argument. The main argument takes exactly one. "
        "Without `from:` the main argument takes the value of the step above; "
        "the first step needs `from:`.",
    )
    keep_as: Name | None = Field(
        None, description="Names the value so later steps can read it."
    )
    publish: Name | None = Field(
        None, description="Writes the value as a run output under this name."
    )


class ComponentRef(StepKeys):
    """A component step: `step` names the component, the other keys are its options."""

    model_config = ConfigDict(extra="allow", title="component step")
    owner: ClassVar[str] = "a component step"

    step: str = Field(description="A transform, split or gather of `components/`.")

    def resolve(self, ctx: ResolveContext, path: YamlPath) -> Step | None:
        """Build the component, binding options to parameters.

        Args:
            ctx: Resolves components and collects errors.
            path: Where the entry is in the file.

        Returns:
            The step, or None after an error.
        """
        value = {"step": self.step, **(self.model_extra or {})}
        found = ctx.component(slots.STEPS, value, path, key="step")
        if found is None:
            return None
        return Step(path, found, self.from_, self.keep_as, self.publish)


class ModelRef(StepKeys):
    """A model step: calls a model on every item."""

    model_config = ConfigDict(extra="forbid", title="model step")
    owner: ClassVar[str] = "a model step"

    model: str = Field(description="A model ID, the name of a file in `models/`.")

    def resolve(self, ctx: ResolveContext, path: YamlPath) -> Step | None:
        """Follow the reference to the model.

        Args:
            ctx: Resolves models and collects errors.
            path: Where the entry is in the file.

        Returns:
            The step, or None after an error.
        """
        found = ctx.model(self.model, (*path, "model"))
        if found is None:
            return None
        return Step(path, ModelStep(found), self.from_, self.keep_as, self.publish)


class LoopRef(Reference):
    """A loop: `foreach` a split, `do` per-item steps, `combine` a gather."""

    model_config = ConfigDict(extra="forbid", title="loop")
    owner: ClassVar[str] = "a loop"

    foreach: dict[str, Any] = Field(
        description="The split step, with its `from:` and options."
    )
    do: list[Any] = Field(
        description="Steps run on each item the split cuts, in order; bound by position."
    )
    combine: dict[str, Any] = Field(
        description="The gather step that makes one value of the items."
    )
    keep_as: Name | None = Field(
        None, description="Names the loop's value so later steps can read it."
    )
    publish: Name | None = Field(
        None, description="Writes the loop's value as a run output under this name."
    )

    def resolve(self, ctx: ResolveContext, path: YamlPath) -> Loop | None:
        """Resolve the split, the per-item steps and the gather.

        Args:
            ctx: Resolves components and models and collects errors.
            path: Where the entry is in the file.

        Returns:
            The loop, or None after an error.
        """
        split = _inner(ctx, self.foreach, (*path, "foreach"), ("keep_as", "publish"))
        do = [
            _inner(ctx, s, (*path, "do", i), LOOP_KEYS) for i, s in enumerate(self.do)
        ]
        combine = _inner(ctx, self.combine, (*path, "combine"), LOOP_KEYS)
        if split is None or combine is None or None in do:
            return None
        return Loop(
            path,
            split,
            tuple(s for s in do if s is not None),
            combine,
            self.keep_as,
            self.publish,
        )


LOOP_KEYS = ("from", "keep_as", "publish")
STEP_FORMS: dict[str, type[ComponentRef | ModelRef]] = {
    "step": ComponentRef,
    "model": ModelRef,
}
REFERENCES: dict[str, type[ComponentRef | ModelRef | LoopRef]] = {
    **STEP_FORMS,
    "foreach": LoopRef,
}


def steps(ctx: ResolveContext, value: object) -> list[Step | Loop] | None:
    """Resolve `steps:`.

    Args:
        ctx: Collects errors and resolves references.
        value: The `steps:` value.

    Returns:
        The steps and loops in order, or None if any failed.
    """
    if not isinstance(value, list) or not value:
        ctx.error(
            ("steps",),
            "not a list of steps",
            "`steps: [{step: <component>, from: {…}}, …]`",
            "write `steps:` as a list of at least one step",
        )
        return None
    found = [_entry(ctx, item, ("steps", i)) for i, item in enumerate(value)]
    return None if None in found else [s for s in found if s is not None]


def _entry(ctx: ResolveContext, item: object, path: YamlPath) -> Step | Loop | None:
    """Parse one entry by its key and resolve it.

    Args:
        ctx: Collects errors and resolves references.
        item: The entry as the file wrote it.
        path: Where it is in the file.

    Returns:
        The step or loop, or None after an error.
    """
    reference = _parse(ctx, item, path, REFERENCES)
    return None if reference is None else reference.resolve(ctx, path)


def _inner(
    ctx: ResolveContext, item: object, path: YamlPath, refused: tuple[str, ...]
) -> Step | None:
    """Resolve a step inside a loop, which is bound by position.

    Args:
        ctx: Collects errors and resolves references.
        item: The entry as the file wrote it.
        path: Where it is in the file.
        refused: The keys the step may not have; `from:` is the split's own.

    Returns:
        The step, or None after an error.
    """
    if isinstance(item, dict) and "foreach" in item:
        ctx.error(
            path,
            "the entry is a loop inside a loop; loops don't nest",
            "A step `{step: …}` or a model `{model: …}` here",
            "move the inner loop out to the top level of `steps:`, "
            "or replace it with a step",
        )
        return None
    reference = _parse(ctx, item, path, STEP_FORMS)
    if reference is None:
        return None
    given = {
        "from": reference.from_,
        "keep_as": reference.keep_as,
        "publish": reference.publish,
    }
    found = [key for key in refused if given[key] is not None]
    for key in found:
        ctx.error(
            (*path, key),
            f"`{key}:` is not allowed inside a loop",
            "Loop steps are bound by position; `from:` goes on the `foreach:` "
            "step, `keep_as:` and `publish:` on the loop",
            f"remove `{key}:`",
        )
    return None if found else reference.resolve(ctx, path)


def _parse[R: Reference](
    ctx: ResolveContext, item: object, path: YamlPath, forms: Mapping[str, type[R]]
) -> R | None:
    """Parse an entry as the form its key names.

    Args:
        ctx: Collects errors.
        item: The entry as the file wrote it.
        path: Where it is in the file.
        forms: The forms the entry may take, by the key that names each.

    Returns:
        The parsed reference, or None after an error.
    """
    keys = [key for key in forms if isinstance(item, dict) and key in item]
    if len(keys) != 1:
        _malformed(ctx, item, path)
        return None
    form = forms[keys[0]]
    return ctx.fields(form, item, path, form.owner)


def _malformed(ctx: ResolveContext, item: object, path: YamlPath) -> None:
    """Report an entry that is no form, or more than one.

    Args:
        ctx: Collects errors.
        item: The entry.
        path: Where it is in the file.
    """
    shown: Any = sorted(item, key=str) if isinstance(item, dict) else item
    several = isinstance(item, dict) and sum(k in item for k in REFERENCES) > 1
    what = (
        "has more than one of `step:`, `model:` and `foreach:`"
        if several
        else f"is no step, model or loop: {shown}"
    )
    ctx.error(
        path,
        f"the entry {what}",
        FORMS,
        "start the entry with `step: <component>`, `model: <model id>` or `foreach:`",
    )
