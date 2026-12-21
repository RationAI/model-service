"""A pipeline's published value: the name it is written under.

```yaml
steps:
  - foreach: {step: tiles, from: {slide: slide}, tile_size: 512, mpp: 0.5}
    do: [{model: prostate-classifier-1}]
    combine: {step: stitch}
    publish: heatmap
```

A published value is one item whose value type has a data format, e.g. the map
a `stitch` makes or the table a `stack` makes. It is written in that format.
The name is a fixed key of the file: it names the file, `<name>.<extension>`,
and is what callers and providers refer to, so it cannot be set from a parameter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from components.value_types import VALUE_TYPES


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from components import Items, Value
    from components.value_types import Format
    from model_service.catalog import chain
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath


@dataclass(frozen=True)
class PipelineOutput:
    """The pipeline's output, checked against the final value.

    Attributes:
        name: The published name, which callers and providers refer to.
        value: The published value, one item, with every size the catalog knows.
        format: The data format of the file it is written in.
        write: Writes the item in `format`, as its value type does.
    """

    name: str
    value: Value
    format: Format
    write: Callable[[Path, Items], None]

    @property
    def file_name(self) -> str:
        """The file the run writes it to: the name and the format's extension."""
        return f"{self.name}.{self.format.extension}"


def check(
    ctx: ResolveContext, name: str, path: YamlPath, end: chain.End
) -> PipelineOutput | None:
    """Check a published value can be written as a file.

    Args:
        ctx: Collects errors.
        name: The published name, already validated.
        path: Where the `publish:` is in the file.
        end: The published value and who gives it.

    Returns:
        The output, or None after an error.
    """
    value = end.value
    value_type = VALUE_TYPES.get(value.type) if value.type else None
    if value.count != "one":
        why = "many items, and a file holds one"
    elif value_type is None or value_type.format is None or value_type.writer is None:
        why = f"and the value type `{value.type}` has no data format"
    else:
        return PipelineOutput(name, value, value_type.format, value_type.writer)
    ctx.error(
        (*path, "publish"),
        f"`publish: {name}` cannot be written: {end.giver} gives {value}, {why}",
        "A value of one item whose value type has a data format, "
        "e.g. the map of a `stitch` or the table of a `stack`",
        "publish the value of a gather such as `stitch` or `stack`",
    )
    return None
