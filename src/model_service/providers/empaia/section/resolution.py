"""Resolve `providers.empaia` into converters and publishers, and run the EMPAIA checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from components import slots
from model_service.providers.empaia.ead.vocabulary import AppMode, Trigger, ViewerConfig
from model_service.providers.empaia.parameters import primitive_of
from model_service.providers.empaia.section.fields import EmpaiaFields
from model_service.providers.empaia.section.lookup import (
    TYPE,
    converters_for,
    publishers_for,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import InputConverter, Publisher
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath
    from model_service.catalog.pipelines.declaration import Pipeline
    from model_service.catalog.pipelines.inputs import PipelineInput


WSI = "wsi"
# The EMPAIA type of an input that names none, by the input's value type.
DEFAULT_INPUT_TYPES = {"slide": WSI, "regions": "rectangle"}
PATH: YamlPath = ("providers", "empaia")


@dataclass(frozen=True)
class ResolvedEmpaiaApp:
    """The EMPAIA app of a pipeline, resolved and checked.

    Attributes:
        name: The app's name.
        name_short: Its short name.
        description: What it finds, without the modes' sentences.
        modes: The offered modes, standalone first.
        parameters: The pipeline parameters users fill in per standalone job.
        triggers: The slides EMPAIA preprocesses with it.
        inputs: The converter of each input, in the pipeline's input order.
        slide: The input that is the slide, which other entries reference.
        outputs: The publisher of each published value the app offers, by its
            name, in the order of `providers.empaia.outputs`.
        viewer: The case browser's display settings.
    """

    name: str
    name_short: str
    description: str
    modes: tuple[AppMode, ...]
    parameters: tuple[str, ...]
    triggers: tuple[Trigger, ...]
    inputs: Mapping[str, InputConverter]
    slide: str
    outputs: Mapping[str, Publisher]
    viewer: ViewerConfig = field(default_factory=ViewerConfig)

    def mode_inputs(
        self, mode: AppMode | None, declared: Mapping[str, PipelineInput]
    ) -> list[str]:
        """The inputs a mode takes: every one standalone, the required ones in preprocessing.

        Args:
            mode: The mode.
            declared: The pipeline's `inputs`.

        Returns:
            Input names, in the pipeline's order.
        """
        return [
            name
            for name in self.inputs
            if mode is AppMode.STANDALONE or declared[name].required
        ]


def resolve_empaia(
    ctx: ResolveContext, value: object, pipeline: Pipeline
) -> ResolvedEmpaiaApp | None:
    """Resolve `providers.empaia` and run the EMPAIA checks.

    Args:
        ctx: Collects errors.
        value: The `providers.empaia` value.
        pipeline: The resolved pipeline.

    Returns:
        The EMPAIA app, or None after an error.
    """
    fields = ctx.fields(EmpaiaFields, value, PATH)
    if fields is None:
        return None
    inputs = _inputs(ctx, fields, pipeline)
    slide = _slide(ctx, inputs)
    parameters = _parameters(ctx, fields, pipeline)
    outputs = _outputs(ctx, fields, pipeline)
    _viewer(ctx, fields, pipeline)
    modes = fields.modes
    if (
        slide is not None
        and modes.preprocessing is not None
        and (
            needed := [
                n for n, i in pipeline.inputs.items() if i.required and n != slide
            ]
        )
    ):
        ctx.error(
            (*PATH, "modes", "preprocessing"),
            f"preprocessing starts a job with the slide alone, but {pipeline.id} "
            f"requires {', '.join(needed)}",
            "Standalone mode only, or an optional input",
            "drop `preprocessing:` or declare the input `required: false`",
        )
    if inputs is None or slide is None or parameters is None or outputs is None:
        return None
    if ctx.errors:
        return None
    return ResolvedEmpaiaApp(
        name=fields.name,
        name_short=fields.name_short,
        description=fields.description,
        modes=tuple(
            mode
            for mode, settings in (
                (AppMode.STANDALONE, modes.standalone),
                (AppMode.PREPROCESSING, modes.preprocessing),
            )
            if settings is not None
        ),
        parameters=parameters,
        triggers=modes.preprocessing.triggers if modes.preprocessing else (),
        inputs=inputs,
        slide=slide,
        outputs=outputs,
        viewer=fields.viewer,
    )


def _inputs(
    ctx: ResolveContext, fields: EmpaiaFields, pipeline: Pipeline
) -> dict[str, InputConverter] | None:
    """Pick each input's converter by its declared or default type.

    Args:
        ctx: Collects errors.
        fields: The checked `providers.empaia` keys.
        pipeline: The resolved pipeline.

    Returns:
        The converter by input name, or None after an error.
    """
    ok = True
    for name in sorted(set(fields.inputs) - set(pipeline.inputs)):
        ctx.error(
            (*PATH, "inputs", name),
            f"{pipeline.id} has no input `{name}`",
            f"Inputs: {', '.join(pipeline.inputs)}",
            "list only inputs the pipeline declares",
        )
        ok = False
    converters: dict[str, InputConverter] = {}
    for name in pipeline.inputs:
        declared = dict(fields.inputs.get(name, {}))
        ead_type = declared.pop(
            TYPE, DEFAULT_INPUT_TYPES.get(pipeline.inputs[name].type)
        )
        path: YamlPath = (*PATH, "inputs", name)
        if ead_type is None:
            ctx.error(
                path,
                f"input `{name}` has no EMPAIA type",
                f"`{name}: {{type: <EAD type>}}`",
                "declare the input's EAD type, e.g. `wsi` or `rectangle`",
            )
            ok = False
            continue
        found = converters_for(str(ead_type), ctx.registry)
        if len(found) != 1:
            ctx.error(
                (*path, TYPE),
                f"{len(found)} converters take EMPAIA type `{ead_type}`",
                f"Input types: {', '.join(_input_types(ctx))}",
                "pick a type one converter takes",
            )
            ok = False
            continue
        (converter,) = found
        built = ctx.build(converter, declared, path, slots.EMPAIA_INPUTS)
        if built is None:
            ok = False
            continue
        converters[name] = built
    return converters if ok else None


def _slide(
    ctx: ResolveContext, inputs: Mapping[str, InputConverter] | None
) -> str | None:
    """The one input that is the slide.

    Args:
        ctx: Collects errors.
        inputs: The converter by input name, or None if they failed.

    Returns:
        The slide's input name, or None after an error.
    """
    if inputs is None:
        return None
    slides = [n for n, c in inputs.items() if c.ead_type == WSI]
    if len(slides) == 1:
        (slide,) = slides
        return slide
    ctx.error(
        (*PATH, "inputs"),
        f"an EMPAIA app needs exactly one `wsi` input, found {len(slides)}",
        "One input of type `wsi`, the slide",
        "declare the slide input as `{type: wsi}` and no other",
    )
    return None


def _parameters(
    ctx: ResolveContext, fields: EmpaiaFields, pipeline: Pipeline
) -> tuple[str, ...] | None:
    """Check the standalone parameters are pipeline parameters of one plain type.

    Args:
        ctx: Collects errors.
        fields: The checked `providers.empaia` keys.
        pipeline: The resolved pipeline.

    Returns:
        The parameters, empty without standalone mode, or None after an error.
    """
    standalone = fields.modes.standalone
    if standalone is None:
        return ()
    schema = pipeline.parameters_schema()["properties"]
    ok = True
    names = standalone.parameters
    for i, name in enumerate(names):
        path: YamlPath = (*PATH, "modes", "standalone", "parameters", i)
        if name not in schema:
            ctx.error(
                path,
                f"`{name}` is not a parameter of {pipeline.id}",
                f"Parameters: {', '.join(schema) or 'none'}",
                "list parameters declared under `parameters:` only",
            )
            ok = False
        elif primitive_of(schema[name]) is None:
            ctx.error(
                path,
                f"parameter `{name}` is not a bool, number or string",
                "A parameter of one plain scalar type",
                "leave it out of the parameters",
            )
            ok = False
        elif name in pipeline.inputs or names.index(name) != i:
            ctx.error(
                path,
                f"`{name}` is listed twice or is also an input",
                "Each parameter once",
                "remove the repeat",
            )
            ok = False
    return tuple(names) if ok else None


def _viewer(ctx: ResolveContext, fields: EmpaiaFields, pipeline: Pipeline) -> None:
    """Check the viewer settings name inputs and outputs the app has.

    Args:
        ctx: Collects errors.
        fields: The checked `providers.empaia` keys.
        pipeline: The resolved pipeline.
    """
    standalone = fields.modes.standalone
    inputs = sorted({*pipeline.inputs, *(standalone.parameters if standalone else ())})
    for name in sorted(set(fields.viewer.inputs) - set(inputs)):
        ctx.error(
            (*PATH, "viewer", "inputs", name),
            f"the viewer names input `{name}`, which the app does not take",
            f"App inputs: {', '.join(inputs)}",
            "use an input or a standalone parameter",
        )
    for name in sorted(set(fields.viewer.outputs) - set(fields.outputs)):
        ctx.error(
            (*PATH, "viewer", "outputs", name),
            f"the viewer names output `{name}`, which the app does not publish",
            f"Published outputs: {', '.join(sorted(fields.outputs))}",
            "use the output listed under `outputs:`",
        )


def _outputs(
    ctx: ResolveContext, fields: EmpaiaFields, pipeline: Pipeline
) -> dict[str, Publisher] | None:
    """Pick each output's publisher by the value type it writes and its declared type.

    Args:
        ctx: Collects errors.
        fields: The checked `providers.empaia` keys.
        pipeline: The resolved pipeline.

    Returns:
        The publisher by output name, or None after an error.
    """
    published = {o.name: o for o in pipeline.outputs}
    publishers: dict[str, Publisher] = {}
    ok = True
    for name, declared in fields.outputs.items():
        path: YamlPath = (*PATH, "outputs", name)
        output = published.get(name)
        if output is None:
            ctx.error(
                path,
                f"{pipeline.id} publishes no value `{name}`",
                f"Its published values: {', '.join(published) or 'none'}",
                "name a value the pipeline publishes with `publish:`",
            )
            ok = False
            continue
        kind = str(output.value.type)
        ead_type = declared.get(TYPE)
        found = publishers_for(kind, str(ead_type), ctx.registry)
        if len(found) != 1:
            fits = sorted(
                t
                for c in ctx.registry.usable_in(slots.EMPAIA_OUTPUTS)
                if c.reads_type == kind
                for t in c.emits
            )
            ctx.error(
                (*path, TYPE),
                f"no publisher takes `{kind}` as EMPAIA type `{ead_type}`",
                f"Types for `{kind}`: {', '.join(fits) or 'none yet'}",
                "pick one of them, or leave the output out of EMPAIA",
            )
            ok = False
            continue
        (component,) = found
        publisher = ctx.build(component, declared, path, slots.EMPAIA_OUTPUTS)
        if publisher is None:
            ok = False
            continue
        if (problem := publisher.check(output.value)) is not None:
            ctx.error(
                (*path, TYPE),
                problem.message,
                problem.fits,
                "change the model or the output's type",
            )
            ok = False
            continue
        publishers[name] = publisher
    return publishers if ok else None


def _input_types(ctx: ResolveContext) -> list[str]:
    """The EAD input types the registry's converters take.

    Args:
        ctx: Holds the registry.

    Returns:
        The types, sorted.
    """
    return sorted({c.ead_type for c in ctx.registry.usable_in(slots.EMPAIA_INPUTS)})
