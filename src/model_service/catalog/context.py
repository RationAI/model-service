"""What one catalog document is resolved with.

The context resolves `{use: <name>, ...options}` values against the component
registry, validates plain fields, follows `{model: <id>}` references to the
models and collects every mistake in the standard format, attributed to the
file that supplied the value (the base file or the environment's patch).
"""

from __future__ import annotations

import difflib
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import ValidationError

from model_service.catalog.errors import CatalogError, render_path
from model_service.catalog.validation import problems


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from collections.abc import Set as AbstractSet

    from pydantic import BaseModel

    from components import Component, Slot
    from model_service.catalog.errors import YamlPath
    from model_service.catalog.models import Model
    from model_service.catalog.pipelines.section import PipelineSection
    from model_service.registry import Registry


class OptionBinder(Protocol):
    """Fills in options a document binds to values declared elsewhere in it."""

    def bind(
        self, component: type[Component], options: dict[str, Any], path: YamlPath
    ) -> dict[str, Any] | None:
        """Replace each bound option with its value.

        Args:
            component: The component the options are for.
            options: The options as the file wrote them.
            path: Where the component sits in the document.

        Returns:
            The options, or None after recording what's wrong.
        """

    def origin(self, path: YamlPath) -> YamlPath:
        """Where a value found at `path` was written, if elsewhere.

        Args:
            path: A path in the resolved document.

        Returns:
            The path of the declaration the value came from, else `path`.
        """


class ResolveContext:
    """Resolves the parts of one document and collects its errors.

    Attributes:
        binder: Binds options to values declared in the document; None when
            the document has none, as in a model file.
        sections: The keys a pipeline's `providers:` may hold.
    """

    def __init__(
        self,
        registry: Registry,
        file_of: Callable[[YamlPath], str],
        document_id: str = "",
        models: Mapping[str, Model] | None = None,
        failed_models: AbstractSet[str] = frozenset(),
        binder: OptionBinder | None = None,
        sections: Sequence[PipelineSection[Any]] = (),
    ) -> None:
        """Bind the registry, the models and file attribution.

        Args:
            registry: The components catalog files may name.
            file_of: The file that supplied the value at a path.
            document_id: The document's ID, its file name without `.yaml`.
            models: The models a pipeline may refer to, by ID.
            failed_models: IDs of model files that failed to resolve.
            binder: Binds options to values declared in the document.
            sections: The keys a pipeline's `providers:` may hold.
        """
        self.document_id = document_id
        self.registry = registry
        self.models = models or {}
        self.failed_models = failed_models
        self.file_of = file_of
        self.errors: list[CatalogError] = []
        self.binder = binder
        self.sections = sections

    def fresh(self, binder: OptionBinder | None = None) -> ResolveContext:
        """A context for the same document with no errors yet.

        Args:
            binder: Binds options to values the document declares.

        Returns:
            A new context with this one's registry, models, sections and file
            attribution.
        """
        return ResolveContext(
            self.registry,
            self.file_of,
            self.document_id,
            self.models,
            self.failed_models,
            binder,
            self.sections,
        )

    def binding(self, binder: OptionBinder) -> ResolveContext:
        """A context that binds options and records into this one's errors.

        The binder reports through the context it was made with, so the
        context that resolves components shares that one's error list.

        Args:
            binder: Binds options to values the document declares.

        Returns:
            A new context.
        """
        bound = self.fresh(binder)
        bound.errors = self.errors
        return bound

    def error(self, path: YamlPath, what: str, fits: str, hint: str) -> None:
        """Record one mistake at `path`.

        Args:
            path: Where in the document.
            what: What's wrong.
            fits: What would fit instead.
            hint: How to fix it.
        """
        if self.binder is not None and (origin := self.binder.origin(path)) != path:
            path, hint = origin, "change the default"
        self.errors.append(
            CatalogError(self.file_of(path), render_path(path), what, fits, hint)
        )

    def component[K: Component](
        self, slot: Slot[K], value: object, path: YamlPath, key: str = "use"
    ) -> K | None:
        """Resolve a `{use: <name>, ...options}` value into a component.

        Args:
            slot: Where the value sits.
            value: The YAML value; None when the key is missing.
            path: The value's path in the document.
            key: The key that names the component; a pipeline's steps write
                `step`.

        Returns:
            The component, or None after recording what's wrong.
        """
        usable = [c.name for c in self.registry.usable_in(slot)]
        if not isinstance(value, dict):
            self._not_a_component(slot, value, path, usable)
            return None
        name = value.get(key)
        if not isinstance(name, str):
            self.error(
                (*path, key),
                f"missing `{key}:`",
                f"Usable under {slot}: {_names(usable)}",
                f"name the component with `{key}: <name>`",
            )
            return None
        component = self.registry.lookup(slot, name)
        if component is None:
            self._unknown(slot, name, (*path, key), usable)
            return None
        options = {k: v for k, v in value.items() if k != key}
        if self.binder is not None:
            bound = self.binder.bind(component, options, path)
            if bound is None:
                return None
            options = bound
        return self.build(component, options, path, slot)

    def components[K: Component](
        self, slot: Slot[K], value: object, path: YamlPath, *, required: bool = False
    ) -> list[K]:
        """Resolve a list of `{use: <name>, …}` values; each that fails is left out.

        Args:
            slot: Where the list sits, e.g. `pre:` or `post:`.
            value: The YAML value; None when the key is missing.
            path: The list's path in the document.
            required: Whether the list needs at least one entry.

        Returns:
            The components that resolved, in order.
        """
        if value is None or (required and value == []):
            if required:
                self.error(
                    path,
                    f"missing `{slot.key}:`",
                    f"`{slot.key}: [{{use: <name>, …}}, …]`",
                    f"add at least one entry under `{slot.key}:`",
                )
            return []
        if not isinstance(value, list):
            self.not_a_list(slot, path)
            return []
        found = [self.component(slot, item, (*path, i)) for i, item in enumerate(value)]
        return [c for c in found if c is not None]

    def not_a_list(self, slot: Slot[Any], path: YamlPath) -> None:
        """Record a slot that holds something other than a list.

        Args:
            slot: The slot.
            path: Where it is in the file.
        """
        self.error(
            path,
            "not a list",
            f"`{slot.key}: [{{use: <name>, …}}, …]`",
            f"write `{slot.key}:` as a list",
        )

    def build[C: Component](
        self,
        component: type[C],
        options: dict[str, Any],
        path: YamlPath,
        slot: Slot[Any],
    ) -> C | None:
        """Build a component from its options, reporting the ones that don't fit.

        Args:
            component: The component class.
            options: Its options from the file.
            path: Where the component sits in the file.
            slot: The slot it is used in.

        Returns:
            The component, or None after recording what's wrong.
        """
        try:
            return component(component.Options.model_validate(options))
        except ValidationError as error:
            owner = f"`{component.name}`"
            for loc, problem, hint in problems(
                error, component.Options, noun="option", owner=owner
            ):
                if problem.code == "missing_option":
                    hint += f" under {slot}"
                self.error((*path, *loc), problem.message, problem.fits, hint)
            return None

    def fields[M: BaseModel](
        self,
        model: type[M],
        value: object,
        path: YamlPath = (),
        owner: str = "this file",
    ) -> M | None:
        """Validate plain fields of the document with a pydantic model.

        Args:
            model: The fields' model.
            value: The mapping to validate.
            path: Where the mapping sits in the document.
            owner: Who has the keys, for the error naming the keys that fit.

        Returns:
            The validated model, or None after recording what's wrong.
        """
        try:
            return model.model_validate(value)
        except ValidationError as error:
            for loc, problem, hint in problems(error, model, noun="key", owner=owner):
                self.error((*path, *loc), problem.message, problem.fits, hint)
            return None

    def model(self, value: object, path: YamlPath) -> Model | None:
        """Follow a `{model: <id>}` reference to a model.

        A reference to a model that failed to resolve returns None
        without a second error; its own errors already say what's wrong.

        Args:
            value: The referenced ID.
            path: Where the reference sits.

        Returns:
            The model, or None.
        """
        if isinstance(value, str) and value in self.models:
            return self.models[value]
        self._no_model(value, path)
        return None

    def _no_model(self, value: object, path: YamlPath) -> None:
        """Record a reference to a model there is none of.

        A model that failed to resolve gets no second error; its own errors
        already say what's wrong.

        Args:
            value: The referenced ID.
            path: Where the reference sits.
        """
        if isinstance(value, str) and value in self.failed_models:
            return
        self.error(
            path,
            f"no model `{value}`",
            f"Models: {_names(sorted(self.models))}",
            f"add catalog/models/{value}.yaml or fix the name",
        )

    def _not_a_component(
        self, slot: Slot[Any], value: object, path: YamlPath, usable: list[str]
    ) -> None:
        """Record a slot value that names no component: missing, or not a mapping.

        Args:
            slot: The slot.
            value: What the file wrote there.
            path: Where in the file.
            usable: The names usable in the slot, for the example.
        """
        if value is None:
            kind = slot.noun
            example = usable[0] if usable else "<name>"
            self.error(
                path,
                f"missing `{slot.key}:`",
                f"A {kind}, e.g. `{slot.key}: {{use: {example}, …}}`",
                f"add `{slot.key}:` with `use:` and its options",
            )
            return
        name = value if isinstance(value, str) else "<name>"
        if path and isinstance(path[-1], int):
            self.error(
                path,
                f"`{value}` is not a mapping",
                f"`- {{use: <name>, <option>: <value>, …}}` as an entry of `{slot.key}:`",
                f"write `{{use: {name}}}`",
            )
            return
        self.error(
            path,
            f"`{value}` is not a mapping",
            f"`{slot.key}: {{use: <name>, <option>: <value>, …}}`",
            f"write `{slot.key}: {{use: {name}}}`",
        )

    def _unknown(
        self, slot: Slot[Any], name: str, path: YamlPath, usable: list[str]
    ) -> None:
        """Record a component name the slot can't take, with a fix.

        A name of another kind's component says where it belongs; any other name
        gets the closest usable one.

        Args:
            slot: The slot.
            name: The name the file wrote.
            path: Where in the file.
            usable: The names usable in the slot.
        """
        fits = f"Usable under {slot}: {_names(usable)}"
        elsewhere = self.registry.named(name)
        if elsewhere:
            other = elsewhere[0]
            keys = _or(list(dict.fromkeys(f"`{s.key}:`" for s in other.slots)))
            self.error(
                path,
                f"`{name}` is {_a(other.noun())} usable under {keys}, not under {slot}",
                fits,
                f"use `{name}` under {keys}",
            )
            return
        close = difflib.get_close_matches(name, usable, n=1)
        hint = f"did you mean `{close[0]}`?" if close else "pick one of them"
        self.error(path, f"no component `{name}`", fits, hint)


def _names(names: list[str]) -> str:
    """Names for a message, or a note that there are none.

    Args:
        names: Component names.

    Returns:
        The names, comma-separated, or `none yet`.
    """
    return ", ".join(names) or "none yet"


def _or(items: list[str]) -> str:
    """Items joined as alternatives.

    Args:
        items: At least one item.

    Returns:
        `a`, `a or b`, or `a, b or c`.
    """
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} or {items[-1]}"


def _a(noun: str) -> str:
    """A noun with its indefinite article.

    Args:
        noun: E.g. `loader` or `item transform`.

    Returns:
        E.g. `a loader` or `an item transform`.
    """
    return f"an {noun}" if noun[0] in "aeiou" else f"a {noun}"
