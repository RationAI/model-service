"""Pipeline files: resolving one with every load-time check.

A pipeline file declares its inputs and lists steps (which may call models)
and loops. Each step binds its arguments to inputs or to values earlier steps
kept, and what it gives can be kept or published as the run's output. The
`parameters` block lists what callers may change; options bind to a parameter
with `{parameter: <name>}`:

```yaml
summary: Scores each tile of a prostate slide into a heatmap.
inputs:
  slide: {type: slide}
parameters:
  stride_fraction: {default: 0.5}
steps:
  - foreach:
      step: tiles
      from: {slide: slide}
      tile_size: 512
      mpp: 0.468
      stride_fraction: {parameter: stride_fraction}
    do: [{model: prostate-classifier-1}]
    combine: {step: stitch}
    publish: heatmap
```
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from model_service.catalog.errors import CatalogInvalid
from model_service.catalog.pipelines import checks, inputs, parameters, references
from model_service.catalog.pipelines.declaration import Pipeline
from model_service.catalog.pipelines.inputs import InputFields, InputName
from model_service.catalog.pipelines.parameters import ParameterFields, ParameterName
from model_service.catalog.pipelines.section import resolve_offers


if TYPE_CHECKING:
    from collections.abc import Mapping

    from model_service.catalog.context import ResolveContext


FOLDER = "pipelines"


class Fields(BaseModel):
    """Every top-level key of a pipeline file.

    The component keys are resolved through the registry; here they are only
    listed so a misspelt key names every key that fits.

    Attributes:
        summary: One line saying what the pipeline does.
        inputs: What a run is given: `{<name>: {type: <value type>}}`.
        parameters: What callers may change: `{<name>: {default: …}}`.
        steps: Steps and loops, in order.
        providers: How the pipeline is offered beyond the public API, e.g. in EMPAIA.
    """

    model_config = ConfigDict(extra="forbid")

    summary: str = Field("", description="One line saying what the pipeline does.")
    inputs: dict[InputName, InputFields] = Field(
        description="What a run is given: `{<name>: {type: <value type>, "
        "required: <bool>}}`. A step reads an input by name in `from:`.",
    )
    parameters: dict[ParameterName, ParameterFields] = Field(
        default_factory=dict,
        description="What callers may change: `{<name>: {default: <value>}}`. "
        "An option binds to one with `{parameter: <name>}`.",
    )
    steps: Any = Field(
        description="Steps in order: `{step: <component>, from: {…}, …}`, "
        "`{model: <id>, from: {…}}`, or a loop `{foreach: {…}, do: […], "
        "combine: {…}}`. `keep_as: <name>` names a value for later steps and "
        "`publish: <name>` writes it as a run output.",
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
    declared_inputs = None if fields is None else inputs.resolve(ctx, fields.inputs)
    # A missing `steps` key is reported by the fields check alone.
    steps = (
        references.steps(ctx.binding(binder), document["steps"])
        if "steps" in document
        else None
    )
    # A step that failed may hold a binding, so only resolved steps can show
    # a parameter bound nowhere.
    declared = None if steps is None else binder.parameters()
    if (
        fields is None
        or declared_inputs is None
        or declared is None
        or steps is None
        or ctx.errors
    ):
        return None
    checked = checks.check(ctx, steps, declared_inputs, declared)
    if ctx.errors or checked is None:
        return None
    if len(checked.outputs) != 1:
        ctx.error(
            ("steps",),
            f"the pipeline publishes {len(checked.outputs)} values",
            "One `publish:`; several published values are delivered later",
            "keep one `publish:`",
        )
        return None
    pipeline = Pipeline(
        id=ctx.document_id,
        summary=fields.summary,
        parameters=declared,
        steps=checked.items,
        chain=checked.chain,
        links=checked.links,
        output=checked.outputs[0],
        inputs=declared_inputs,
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
