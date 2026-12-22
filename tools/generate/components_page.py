"""`docs/reference/components.md`: every registered component, by kind."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import TYPE_CHECKING, Any

from components import (
    KINDS,
    Chained,
    Gather,
    InputConverter,
    ItemTransform,
    Loader,
    Publisher,
    Runtime,
    Transform,
)
from tools.generate.markdown import (
    GENERATED,
    code,
    docstring,
    facts,
    flow,
    options_table,
    table,
)


if TYPE_CHECKING:
    from components import Component, Slot
    from model_service.registry import Registry


REPO = Path(__file__).resolve().parents[2]


def components_page(registry: Registry) -> str:
    """Render the components reference.

    Args:
        registry: The components.

    Returns:
        The page.
    """
    parts = [
        GENERATED,
        "# Components",
        (
            "A model file names a component with `{use: <name>, …options}`; a "
            "pipeline step with `{step: <name>, from: {<argument>: <name>}, …options}`. "
            "EMPAIA converters and publishers are picked by `type:` instead. A "
            "component's kind decides where it may be named, and its folder under "
            "`src/components/` says the same. To write one, see "
            "[Write a component](../guides/writing-components.md)."
        ),
        table(
            ["Kind", "Usable in", "Folder"],
            [
                [
                    f"[{kind.kind}](#{_plural(kind.kind)})",
                    _slots(_kind_slots(kind)),
                    code(f"src/components/{kind.folder}/"),
                ]
                for kind in KINDS
            ],
        ),
    ]
    for kind in KINDS:
        members = [c for c in registry if c.kind == kind.kind]
        parts += [f"## {_plural(kind.kind).capitalize()}", docstring(kind)]
        if not members:
            parts.append("None yet.")
        parts += [_component(c) for c in members]
    return "\n\n".join(p for p in parts if p) + "\n"


def _component(component: type[Component]) -> str:
    """One component's section.

    Args:
        component: The component class.

    Returns:
        The section in Markdown.
    """
    built = component.from_options(component.example_options)
    rows = [
        ["Usable in", _slots(component.slots)],
        ["Example", code(flow(_example(component)))],
        *_facts(built),
        ["Code", _source_path(component)],
    ]
    options = options_table(component.Options)
    return "\n\n".join(
        p
        for p in (
            f"### `{component.name}` ({component.noun()})",
            docstring(component),
            facts(rows),
            options,
        )
        if p
    )


def _slots(slots: tuple[Slot[Any], ...]) -> str:
    """Where a component may be named.

    Args:
        slots: Its kind's slots.

    Returns:
        Each slot's document kind and key, comma-separated.
    """
    return ", ".join(dict.fromkeys(f"{slot.document} `{slot.key}:`" for slot in slots))


def _plural(kind: str) -> str:
    """A kind's name in the plural, for headings.

    Args:
        kind: E.g. `loader`.

    Returns:
        E.g. `loaders`.
    """
    return f"{kind}s"


def _source_path(component: type[Component]) -> str:
    """The path of the file that defines a component.

    Args:
        component: The component class.

    Returns:
        The repository path as inline code.
    """
    path = Path(inspect.getfile(component)).resolve().relative_to(REPO)
    return code(path.as_posix())


def _kind_slots(kind: type[Component]) -> tuple[Slot[Any], ...]:
    """Every slot some component of a kind may be named in.

    Args:
        kind: A kind's base class.

    Returns:
        The kind's `slots`; the item transform kind also lists the slots of
        `Transform`, which may be named where an item transform may not.
    """
    return Transform.slots if kind is ItemTransform else kind.slots


def _example(component: type[Component]) -> dict[str, Any]:
    """How a file names the component, with its example options.

    Args:
        component: The component class.

    Returns:
        The YAML value a file would write.

    Raises:
        TypeError: If the component's kind has no example form.
    """
    options = component.example_options
    if issubclass(component, InputConverter):
        return {"inputs": {"<name>": {"type": component.ead_type, **options}}}
    if issubclass(component, Publisher):
        return {"outputs": {"<output>": options}}
    if issubclass(component, (Loader, Runtime, Transform)):
        return {"use": component.name, **options}
    if issubclass(component, Gather):
        # A gather stands under `combine:`, where `from:` is refused.
        return {"step": component.name, **options}
    if issubclass(component, Chained):
        required = [name for name, a in component.others.items() if a.required]
        return {
            "step": component.name,
            "from": dict.fromkeys((component.main, *required), "<name>"),
            **options,
        }
    raise TypeError(f"no example form for the {component.kind} kind")


def _facts(component: Component) -> list[tuple[str, str]]:
    """The rows particular to a component's kind, built from its example options.

    Args:
        component: An instance built from the example options.

    Returns:
        Label and Markdown value.

    Raises:
        TypeError: If the component's kind has no rows.
    """
    if isinstance(component, InputConverter):
        return [("EAD input type", f"`{component.ead_type}`")]
    if isinstance(component, Publisher):
        emits = ", ".join(f"`{kind}`" for kind in sorted(component.emits))
        return [
            ("Reads", f"value type `{component.reads_type}`"),
            ("EAD output types", emits),
        ]
    if isinstance(component, (Loader, Runtime)):
        return []
    if isinstance(component, Chained):
        return [
            ("Arguments", _arguments(component)),
            ("Gives", f"`{component.link(component.takes).gives}`"),
        ]
    raise TypeError(f"no reference rows for the {component.kind} kind")


def _arguments(component: Chained) -> str:
    """A component's arguments, the main one first, with what each takes.

    Args:
        component: An instance built from the example options.

    Returns:
        The arguments, one per line; `X?` takes `None`, a list takes names.
    """
    return "<br>".join(
        f"`{name}`{' (main)' if name == component.main else ''}: "
        f"{'list of ' if a.many else ''}`{a.value}`"
        for name, a in component.arguments(component.takes).items()
    )
