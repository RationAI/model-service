"""A pipeline's parameters: what a caller may change, and the options that follow.

A pipeline file declares each parameter with its default and binds options of
its components to it:

```yaml
parameters:
  stride: {default: 0.5}
steps:
  - {use: tiles, stride_fraction: {parameter: stride}}
```

The `Binder` fills a bound option with the parameter's value while the file
loads and records where every parameter is bound. The value is the default,
or the caller's: `Pipeline.with_parameters` loads the file again with the
caller's values, so every load-time check, the option's own validation
included, runs on what the run uses. Options bound to one parameter must have
equal JSON schemas; that schema is the parameter's.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from components import NAME
from model_service.catalog.errors import render_path
from model_service.catalog.validation import problems


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Component
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath


PATH: YamlPath = ("parameters",)
ParameterName = Annotated[str, StringConstraints(pattern=f"^{NAME.pattern}$")]


class ParameterRef(BaseModel):
    """An option bound to a pipeline parameter: `{parameter: <name>}`."""

    model_config = ConfigDict(extra="forbid", title="parameter binding")

    parameter: str = Field(description="A parameter declared under `parameters:`.")


class ParameterFields(BaseModel):
    """One entry of `parameters:`."""

    model_config = ConfigDict(extra="forbid", title="parameter")

    default: Any = Field(
        description="The value a run uses unless a caller or a provider sets one."
    )


class InvalidParameters(ValueError):
    """A caller's parameters the pipeline does not take, or whose values do not fit."""


@dataclass(frozen=True)
class Binding:
    """One option bound to a parameter.

    Attributes:
        path: Where the component sits in the pipeline file.
        option: The option's name.
    """

    path: YamlPath
    option: str


@dataclass(frozen=True)
class Parameter:
    """A declared parameter, with the options it sets.

    Attributes:
        default: The file's value, patched by the environment.
        value: The value this run uses: the default, or the caller's.
        schema: The JSON Schema of its values, the one its bound options share.
        bindings: The options it sets, in file order.
    """

    default: Any
    value: Any
    schema: dict[str, Any] = field(compare=False)
    bindings: tuple[Binding, ...]


class Binder:
    """Binds options to declared parameters as the components of one file resolve.

    The context calls `bind` for each component with the options as the file
    wrote them. `parameters` is called once every component has been seen.
    """

    def __init__(
        self,
        ctx: ResolveContext,
        declared: Mapping[str, ParameterFields] | None,
        values: Mapping[str, Any] | None = None,
    ) -> None:
        """Start with the declared parameters.

        Args:
            ctx: Collects errors.
            declared: Each parameter by name; None when `parameters:` was
                reported as wrong, so bindings are not reported again.
            values: The caller's value for a parameter, instead of its default.
        """
        self._ctx = ctx
        self._declared = declared
        self._caller = values or {}
        self._values = {
            **{name: p.default for name, p in (declared or {}).items()},
            **(values or {}),
        }
        self._named: set[str] = set()
        self._defaults: dict[YamlPath, YamlPath] = {}
        self._bindings: dict[str, list[tuple[Binding, dict[str, Any]]]] = {}

    def bind(
        self, component: type[Component], options: dict[str, Any], path: YamlPath
    ) -> dict[str, Any] | None:
        """Replace each `{parameter: <name>}` option with the parameter's value.

        Args:
            component: The component the options are for.
            options: The options as the file wrote them.
            path: Where the component sits in the file.

        Returns:
            The options, or None after an error: a binding that is malformed or
            names an undeclared parameter.
        """
        bound = dict(options)
        ok = True
        for option, value in options.items():
            if not (isinstance(value, dict) and "parameter" in value):
                continue
            self._named.add(str(value["parameter"]))
            try:
                name = ParameterRef.model_validate(value).parameter
            except ValidationError as error:
                self._malformed(error, (*path, option))
                ok = False
                continue
            if self._declared is None:
                ok = False
                continue
            if name not in self._declared:
                self._undeclared(name, (*path, option, "parameter"))
                ok = False
                continue
            if option in component.Options.model_fields:
                schema = option_schema(component, option)
                self._bindings.setdefault(name, []).append(
                    (Binding(path, option), schema)
                )
                if name not in self._caller:
                    self._defaults[(*path, option)] = (*PATH, name, "default")
            bound[option] = self._values[name]
        return bound if ok else None

    def origin(self, path: YamlPath) -> YamlPath:
        """Where a value found at `path` was written: a parameter's default.

        Args:
            path: A path in the resolved document.

        Returns:
            The default's path when `path` is an option bound to it, else `path`.
        """
        return self._defaults.get(path, path)

    def parameters(self) -> dict[str, Parameter] | None:
        """The declared parameters with their schemas and bindings.

        Returns:
            Each parameter by name, or None after an error: a parameter bound
            nowhere, or options with different schemas bound to one parameter.
        """
        found: dict[str, Parameter] = {}
        for name, declared in (self._declared or {}).items():
            bindings = self._bindings.get(name, [])
            if not bindings:
                if name not in self._named:
                    self._unbound(name)
                continue
            (first, schema), *others = bindings
            for binding, other in others:
                if other != schema:
                    self._mismatched(name, first, binding)
                    break
            else:
                found[name] = Parameter(
                    declared.default,
                    self._values[name],
                    schema,
                    tuple(b for b, _ in bindings),
                )
        return None if self._ctx.errors else found

    def _mismatched(self, name: str, first: Binding, other: Binding) -> None:
        """Report two options with different schemas bound to one parameter.

        Args:
            name: The parameter.
            first: Its first binding.
            other: A binding whose option's schema differs from the first's.
        """
        self._ctx.error(
            (*other.path, other.option),
            f"parameter `{name}` is bound to option `{first.option}` at "
            f"{render_path(first.path)} and to option `{other.option}`, whose "
            "schemas differ",
            "Options bound to one parameter must have equal JSON schemas",
            "bind them to separate parameters",
        )

    def _malformed(self, error: ValidationError, path: YamlPath) -> None:
        """Report a binding with a missing, unknown or invalid key.

        Args:
            error: What validating the binding raised.
            path: Where the binding is.
        """
        for loc, problem, hint in problems(
            error, ParameterRef, noun="key", owner="a binding"
        ):
            self._ctx.error((*path, *loc), problem.message, problem.fits, hint)

    def _undeclared(self, name: str, path: YamlPath) -> None:
        """Report a binding to a parameter the file does not declare.

        Args:
            name: The name the binding gives.
            path: Where it is.
        """
        declared = self._declared or {}
        close = difflib.get_close_matches(name, declared, n=1)
        self._ctx.error(
            path,
            f"no parameter `{name}`",
            f"Parameters: {', '.join(declared) or 'none'}",
            f"did you mean `{close[0]}`?"
            if close
            else f"declare it as `parameters: {{{name}: {{default: …}}}}`",
        )

    def _unbound(self, name: str) -> None:
        """Report a declared parameter no option is bound to.

        Args:
            name: The parameter.
        """
        self._ctx.error(
            (*PATH, name),
            f"parameter `{name}` is bound to no option",
            f"Bind it with `<option>: {{parameter: {name}}}` in a step",
            "bind it or remove it",
        )


def option_schema(component: type[Component], option: str) -> dict[str, Any]:
    """The JSON Schema of one option, with its description.

    Args:
        component: The component.
        option: The option's name.

    Returns:
        The schema without the option's title and default; enumerations are
        written out.
    """
    schema = component.Options.model_json_schema()
    prop = dict(schema["properties"][option])
    if "$ref" in prop:
        prop |= schema["$defs"][prop.pop("$ref").rsplit("/", 1)[-1]]
    return {k: v for k, v in prop.items() if k not in {"title", "default"}}
