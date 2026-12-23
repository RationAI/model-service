"""Value types: what kind of data a pipeline's value is, and the file it is stored in.

A value type names a kind of data (`image`, `scores`, `embedding`, ...). One
light module per type declares a `VALUE_TYPE`, named after the module, with
what goes with it: its data format (a versioned vendor media type, a
dataclass of the contents, a writer and `read`) and the writer that stores
one item of the type in that format. The module's
docstring is the format's reference page. Publishers, the shared-storage provider
and callers' notebooks read a file with the same module. A layout change bumps
the format's version, and readers refuse versions they don't know.

The scan below finds the modules, so adding a type is adding a module.
`Value` carries only the name.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import replace

from components.value_types.declaration import (
    Format,
    UnsupportedFormat,
    ValueType,
    ValueTypeError,
    normalised,
)


def _scan() -> dict[str, ValueType]:
    """Import every module of this package and collect the types they declare.

    Returns:
        The types by name, each named after its module.
    """
    found: dict[str, ValueType] = {}
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        module = importlib.import_module(f"{__name__}.{info.name}")
        declared = getattr(module, "VALUE_TYPE", None)
        if isinstance(declared, ValueType):
            found[info.name] = replace(declared, name=info.name, module=module.__name__)
    return found


VALUE_TYPES = _scan()


def get(name: str) -> ValueType:
    """Look up a value type by name.

    Args:
        name: The type's name.

    Returns:
        The type.

    Raises:
        ValueTypeError: If no module declares that name.
    """
    try:
        return VALUE_TYPES[name]
    except KeyError:
        known = ", ".join(sorted(VALUE_TYPES))
        raise ValueTypeError(f"no value type {name!r}. Known: {known}") from None


def of_media_type(media_type: str) -> ValueType | None:
    """The value type a stored output's media type holds.

    Args:
        media_type: The stored output's media type; spacing around `;` is ignored.

    Returns:
        The type whose format's reader takes it, or None.
    """
    given = normalised(media_type)
    return next(
        (
            t
            for t in VALUE_TYPES.values()
            if t.format is not None and given == normalised(t.format.media_type)
        ),
        None,
    )


__all__ = [
    "VALUE_TYPES",
    "Format",
    "UnsupportedFormat",
    "ValueType",
    "ValueTypeError",
    "get",
    "of_media_type",
]
