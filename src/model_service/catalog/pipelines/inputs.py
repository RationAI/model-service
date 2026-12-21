"""A pipeline's `inputs:`: the named, typed values a run is given.

```yaml
inputs:
  slide: {type: slide}
  region_of_interest: {type: regions, required: false}
```

An input's type is a value type a run can take (one that declares an `input`
value). A step reads an input by its name, in `from:`. `required: false` makes
the value optional: the value or `None`, which a step that takes `X?` handles
itself.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from components import NAME
from components.value_types import VALUE_TYPES


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Value
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath


PATH: YamlPath = ("inputs",)
InputName = Annotated[str, StringConstraints(pattern=f"^{NAME.pattern}$")]


class InputFields(BaseModel):
    """One entry of `inputs:`.

    Attributes:
        type: The input's value type.
        required: Whether a run must give it.
        description: What the input is, for callers.
    """

    model_config = ConfigDict(extra="forbid", title="input")

    type: str = Field(description="The input's value type, e.g. `slide` or `regions`.")
    required: bool = Field(
        True,
        description="Whether a run must give it. Without it, a step that takes the "
        "input gets `None`, and must take an optional value (`X?`).",
    )
    description: str = Field("", description="What the input is, for callers.")


@dataclass(frozen=True)
class PipelineInput:
    """A declared input.

    Attributes:
        type: The value type's name.
        required: Whether a run must give it.
        description: What it is.
        value: The value a step reading it gets: optional if not required.
    """

    type: str
    required: bool
    description: str
    value: Value


def resolve(
    ctx: ResolveContext, fields: Mapping[str, InputFields]
) -> dict[str, PipelineInput] | None:
    """Check each input's type is one a run can take.

    Args:
        ctx: Collects errors.
        fields: The `inputs:` entries.

    Returns:
        The inputs by name, or None after an error.
    """
    found: dict[str, PipelineInput] = {}
    readable = sorted(n for n, t in VALUE_TYPES.items() if t.input is not None)
    for name, declared in fields.items():
        taken = (
            VALUE_TYPES[declared.type].input if declared.type in VALUE_TYPES else None
        )
        if taken is None:
            ctx.error(
                (*PATH, name, "type"),
                f"no input type `{declared.type}`",
                f"Input types: {', '.join(readable)}",
                "pick a type a run can take",
            )
            continue
        found[name] = PipelineInput(
            declared.type,
            declared.required,
            declared.description,
            replace(taken, optional=not declared.required),
        )
    return None if len(found) != len(fields) else found
