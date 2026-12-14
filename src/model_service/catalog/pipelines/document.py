"""Pipeline files: resolving one with every load-time check.

A pipeline file lists steps (which may call models) and the name of its
output. One value flows through it: it starts as the run's slide, each step
takes the value the one before gives, and the last, one item, is written as
the output's file. The `parameters` block lists what callers may change;
options bind to a parameter
with `{parameter: <name>}`:

```yaml
summary: Scores each tile of a prostate slide into a heatmap.
parameters:
  stride_fraction: {default: 0.5}
steps:
  - {use: tiles, stride_fraction: {parameter: stride_fraction}}
  - {model: prostate-classifier-1}
  - {use: stitch}
output: heatmap
```
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from components import NAME
from model_service.catalog import chain
from model_service.catalog.errors import CatalogInvalid
from model_service.catalog.pipelines import checks, output, parameters, references
from model_service.catalog.pipelines.declaration import Pipeline
from model_service.catalog.pipelines.parameters import ParameterFields, ParameterName
from model_service.catalog.pipelines.section import resolve_offers


if TYPE_CHECKING:
    from collections.abc import Mapping

    from model_service.catalog.context import ResolveContext


FOLDER = "pipelines"
OutputName = Annotated[str, StringConstraints(pattern=f"^{NAME.pattern}$")]


class Fields(BaseModel):
    """Every top-level key of a pipeline file.

    The component keys are resolved through the registry; here they are only
    listed so a misspelt key names every key that fits.

    Attributes:
        summary: One line saying what the pipeline does.
        parameters: What callers may change: `{<name>: {default: …}}`.
        steps: Steps, in order.
        output: The output's name.
        providers: How the pipeline is offered beyond the public API, e.g. in EMPAIA.
    """

    model_config = ConfigDict(extra="forbid")

    summary: str = Field("", description="One line saying what the pipeline does.")
    parameters: dict[ParameterName, ParameterFields] = Field(
        default_factory=dict,
        description="What callers may change: `{<name>: {default: <value>}}`. "
        "An option binds to one with `{parameter: <name>}`.",
    )
    steps: Any = Field(
        description="Steps in order: `{use: <component>, …}` or `{model: <id>}`. "
        "The first step takes the run's slide.",
    )
    output: OutputName = Field(
        description="The pipeline's output name in snake_case, e.g. `heatmap`. "
        "The last step gives it: one item whose value type has a data format, "
        "as a `stitch` or a `stack` makes."
    )
    providers: Any = Field(
        None, description="How the pipeline is offered: `{empaia: {…}}` for an app."
    )


def build_pipeline(
    document: dict[str, Any],
    ctx: ResolveContext,
    values: Mapping[str, Any] | None = None,
) -> Pipeline | None:
    """Resolve the steps of one pipeline file and run every load-time check.

    Args:
        document: The pipeline file after the environment's patch.
        ctx: Resolves components and models and collects errors.
        values: A caller's value for a parameter, bound in place of its
            default; every check runs on it.

    Returns:
        The `Pipeline`, or None if anything failed.
    """
    fields = ctx.fields(Fields, document)
    binder = parameters.Binder(ctx, fields.parameters if fields else None, values)
    # A missing `steps` key is reported by the fields check alone.
    steps = (
        references.steps(ctx.binding(binder), document["steps"])
        if "steps" in document
        else None
    )
    # A step that failed may hold a binding, so only resolved steps can show
    # a parameter bound nowhere.
    declared = None if steps is None else binder.parameters()
    if fields is None or declared is None or steps is None or ctx.errors:
        return None
    walk = chain.follow(ctx, chain.End(chain.SLIDE, "the run's slide"), "steps", steps)
    if ctx.errors or walk is None:
        return None
    checked = output.check(ctx, fields.output, walk.end)
    if ctx.errors or checked is None:
        return None
    pipeline = Pipeline(
        id=ctx.document_id,
        summary=fields.summary,
        parameters=declared,
        steps=tuple(steps),
        links=walk.links,
        output=checked,
        inputs=checks.inputs(steps),
        declaration=document,
        reload=lambda again: resolve_pipeline(document, ctx.fresh(), again),
    )
    offers = resolve_offers(ctx, document.get("providers"), pipeline)
    if ctx.errors:
        return None
    return replace(pipeline, offers=offers)


def resolve_pipeline(
    document: dict[str, Any],
    ctx: ResolveContext,
    values: Mapping[str, Any] | None = None,
) -> Pipeline:
    """`build_pipeline`, raising what it found.

    Args:
        document: The pipeline file after the environment's patch.
        ctx: Resolves components and models and collects errors.
        values: A caller's value for a parameter, bound in place of its default.

    Returns:
        The `Pipeline`.

    Raises:
        CatalogInvalid: With every error found.
    """
    pipeline = build_pipeline(document, ctx, values)
    if ctx.errors or pipeline is None:
        raise CatalogInvalid(ctx.errors)
    return pipeline


__all__ = ["FOLDER", "Fields", "build_pipeline", "resolve_pipeline"]
