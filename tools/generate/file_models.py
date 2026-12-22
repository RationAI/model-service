"""JSON Schemas of catalog files, built from the component classes.

`model_schema` and `pipeline_schema` give a pydantic model of their file in
which every component slot is a union of the components usable there, each a
`{use: <name>, …options}` object. Editors read the generated schemas for
autocompletion and inline errors; the catalog loader stays the authority, so a
file the schema accepts can still fail a load-time check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal, Union, cast

from pydantic import BaseModel, ConfigDict, Field, create_model

from components import Gather, Split, slots
from model_service.catalog.models.fields import Fields as ModelFields
from model_service.catalog.pipelines.document import Fields as PipelineFields
from model_service.catalog.pipelines.parameters import ParameterRef
from model_service.catalog.pipelines.references import LoopRef, ModelRef, StepKeys
from model_service.catalog.pipelines.section import PROVIDERS_CONFIG, PROVIDERS_DOC
from tools.generate.empaia_schema import SECTION_SCHEMAS


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from components import Component
    from model_service.catalog.pipelines.section import PipelineSection
    from model_service.registry import Registry


SCALARS = frozenset({"boolean", "integer", "number", "string"})
MODEL_SUMMARY = (
    "Model files: a loader, a runtime, transforms, and what goes in and out."
)
PIPELINE_SUMMARY = (
    "Pipeline files: inputs, steps (which may call models) and loops, and the "
    "values they publish."
)


def with_use(
    component: type[Component],
    key: str = "use",
    *bound: type[BaseModel],
    suffix: str = "",
) -> type[BaseModel]:
    """A component's options plus the key that names it.

    Args:
        component: A component class.
        key: The key that names it: `use` in a model file, `step` in a pipeline.
        *bound: Bases that add the keys a pipeline step binds with.
        suffix: Ends the model's name, to tell two shapes of one component apart.

    Returns:
        A model titled `<name> (<kind>)`, which forbids unknown keys as the
        component's `Options` do.
    """
    namespace = {
        "__module__": component.__module__,
        "__doc__": first_paragraph(component.__doc__),
        "__annotations__": {key: Literal[component.name]},
        "model_config": ConfigDict(title=f"{component.name} ({component.kind})"),
        key: Field(description=f"The {component.kind} `{component.name}`."),
    }
    name = f"{component.kind}_{component.name}{suffix}"
    return cast("type[BaseModel]", type(name, (component.Options, *bound), namespace))


def with_bindings(model: type[BaseModel]) -> type[BaseModel]:
    """A component's schema model whose scalar options also take `{parameter: <name>}`.

    Args:
        model: What `with_use` gave.

    Returns:
        A subclass in which each scalar option other than its key is that
        option's type or a `ParameterRef`; the other options are unchanged.
    """
    schema = model.model_json_schema()
    defs = schema.get("$defs", {})
    fields: dict[str, Any] = {}
    for name, info in model.model_fields.items():
        if name in {"use", "step", *StepKeys.model_fields} or not _scalar(
            schema["properties"][name], defs
        ):
            continue
        spec: dict[str, Any] = {"description": info.description}
        if not info.is_required():
            spec["default"] = info.default
        kind = (
            Annotated[info.annotation, *info.metadata]
            if info.metadata
            else info.annotation
        )
        fields[name] = (Union[kind, ParameterRef], Field(**spec))  # noqa: UP007
    return create_model(
        model.__name__,
        __base__=model,
        __module__=model.__module__,
        __doc__=model.__doc__,
        **fields,
    )


def usable(
    components: Sequence[type[Component]],
    shape: Callable[[type[Component]], type[BaseModel]] = with_use,
    key: str = "use",
) -> Any:
    """The type of one `{use: …}` value in a slot: any of the components given.

    Args:
        components: The components usable there.
        shape: Gives the schema model of one component.
        key: The key that names the component, which tells the union's models apart.

    Returns:
        A type for a pydantic field: one model, a union told apart by `use`,
        or `Any` when no component fits the slot yet.
    """
    models = [shape(c) for c in components]
    if not models:
        return Any
    if len(models) == 1:
        (model,) = models
        return model
    return Annotated[Union[tuple(models)], Field(discriminator=key)]  # noqa: UP007


def _scalar(prop: dict[str, Any], defs: dict[str, Any]) -> bool:
    """Whether a JSON Schema property is one plain value, or that or null.

    Args:
        prop: The property's schema.
        defs: The schema's `$defs`, for references.

    Returns:
        True for a boolean, number, string or enumeration, optionally nullable.
    """
    if "$ref" in prop:
        return _scalar(defs[prop["$ref"].rsplit("/", 1)[-1]], defs)
    if "anyOf" in prop:
        return all(
            _scalar(branch, defs) or branch.get("type") == "null"
            for branch in prop["anyOf"]
        )
    return prop.get("type") in SCALARS or "enum" in prop or "const" in prop


def file_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The JSON Schema of a whole catalog file.

    Args:
        model: The file's model.

    Returns:
        A draft 2020-12 schema.
    """
    schema = _without_attributes(model.model_json_schema())
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", **schema}


def patch_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """The schema of an environment patch: the file's, with nothing required.

    A patch holds only what differs, so no key is required and a component's
    options may change without repeating its `use:`; unions become `anyOf`
    because, without `use:`, more than one component may fit.

    Args:
        schema: A file schema.

    Returns:
        The patch schema.
    """

    def relax(node: Any) -> Any:
        """Drop `required` and discriminators, turning `oneOf` into `anyOf`.

        Args:
            node: A part of the schema.

        Returns:
            The relaxed part.
        """
        if isinstance(node, dict):
            relaxed = {
                ("anyOf" if k == "oneOf" else k): relax(v)
                for k, v in node.items()
                if k not in {"required", "discriminator"}
            }
            return relaxed
        if isinstance(node, list):
            return [relax(v) for v in node]
        return node

    patch: dict[str, Any] = relax(schema)
    patch["title"] = f"{schema['title']} (environment patch)"
    return patch


def _without_attributes(node: Any) -> Any:
    """Drop the `Attributes:` section models' docstrings bring into descriptions.

    Args:
        node: A part of a schema.

    Returns:
        The part, descriptions trimmed.
    """
    if isinstance(node, dict):
        return {
            k: v.split("\n\nAttributes:", 1)[0]
            if k == "description" and isinstance(v, str)
            else _without_attributes(v)
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [_without_attributes(v) for v in node]
    return node


def first_paragraph(doc: str | None) -> str:
    """The first paragraph of a docstring, on one line.

    Args:
        doc: A docstring.

    Returns:
        Its first paragraph with line breaks joined; empty for no docstring.
    """
    return " ".join((doc or "").strip().split("\n\n", 1)[0].split())


def model_schema(registry: Registry) -> type[BaseModel]:
    """A model file, with the loaders, runtimes and transforms there are.

    Args:
        registry: The components files may name.

    Returns:
        The file's model, for its JSON Schema.
    """
    pre = list[usable(registry.usable_in(slots.PRE))]  # type: ignore[misc, valid-type]
    post = list[usable(registry.usable_in(slots.POST))]  # type: ignore[misc, valid-type]
    return create_model(
        "model",
        __base__=ModelFields,
        __doc__=MODEL_SUMMARY,
        loader=(usable(registry.usable_in(slots.LOADER)), _model_field("loader")),
        runtime=(usable(registry.usable_in(slots.RUNTIME)), _model_field("runtime")),
        pre=(pre, _model_field("pre")),
        post=(post, _model_field("post")),
    )


def _model_field(name: str) -> Any:
    """A component field of the file schema, with `Fields`' description and default.

    Args:
        name: The field, e.g. `loader`.

    Returns:
        The pydantic field.
    """
    info = ModelFields.model_fields[name]
    if info.is_required():
        return Field(description=info.description)
    return Field(info.default, description=info.description)


def pipeline_schema(
    registry: Registry, sections: Sequence[PipelineSection[Any]] = ()
) -> type[BaseModel]:
    """A pipeline file, with the steps and the `providers:` keys there are.

    Args:
        registry: The components files may name.
        sections: The keys `providers:` may hold.

    Returns:
        The file's model, for its JSON Schema.
    """
    steps = registry.usable_in(slots.STEPS)
    top = [c for c in steps if not issubclass(c, (Split, Gather))]
    step = usable(top, bindable, "step") | ModelRef
    inner = usable(top, positional, "step") | POSITIONAL_MODEL
    loop = create_model(
        "loop",
        __base__=LoopRef,
        foreach=(
            usable([c for c in steps if issubclass(c, Split)], bindable, "step"),
            Field(description=LoopRef.model_fields["foreach"].description),
        ),
        do=(list[inner], Field(description=LoopRef.model_fields["do"].description)),  # type: ignore[valid-type]
        combine=(
            usable([c for c in steps if issubclass(c, Gather)], positional, "step"),
            Field(description=LoopRef.model_fields["combine"].description),
        ),
    )
    info = PipelineFields.model_fields
    return create_model(
        "pipeline",
        __base__=PipelineFields,
        __doc__=PIPELINE_SUMMARY,
        steps=(
            list[step | loop],  # type: ignore[valid-type]
            Field(description=info["steps"].description),
        ),
        providers=(
            providers_schema(registry, sections),
            Field(None, description=info["providers"].description),
        ),
    )


def bindable(component: type[Component]) -> type[BaseModel]:
    """A pipeline step's schema model, its scalar options open to parameter bindings.

    Args:
        component: A component usable in a pipeline file.

    Returns:
        The model, with the keys `from:`, `keep_as:` and `publish:`.
    """
    return with_bindings(with_use(component, "step", StepKeys))


def positional(component: type[Component]) -> type[BaseModel]:
    """The schema model of a step inside a loop, bound by position.

    Args:
        component: A component usable in a pipeline file.

    Returns:
        The model, without the binding keys.
    """
    return with_bindings(with_use(component, "step", suffix="_in_loop"))


POSITIONAL_MODEL = create_model(
    "model_in_loop",
    __config__=ConfigDict(extra="forbid", title="model step"),
    model=(str, Field(description=ModelRef.model_fields["model"].description)),
)
"""A model step's schema inside a loop: the model, without the binding keys."""


def providers_schema(
    registry: Registry, sections: Sequence[PipelineSection[Any]]
) -> type[BaseModel]:
    """`providers:` for the file schema: one key per section.

    Args:
        registry: The components files may name.
        sections: The sections there are.

    Returns:
        The model of `providers:`.

    Raises:
        KeyError: If a section has no schema builder in `SECTION_SCHEMAS`.
    """
    return create_model(  # type: ignore[call-overload]
        "Providers",
        __config__=PROVIDERS_CONFIG,
        __doc__=PROVIDERS_DOC,
        **{
            s.key: (
                SECTION_SCHEMAS[s.key](registry) | None,
                Field(None, description=s.description),
            )
            for s in sections
        },
    )
