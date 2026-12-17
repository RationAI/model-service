"""A pipeline's `output:`: the name its final value is written under.

```yaml
steps:
  - {use: tiles}
  - {model: prostate-classifier-1}
  - {use: stitch}
output: heatmap
```

The value the last step gives is the pipeline's output: one item whose value
type has a data format, e.g. the map a `stitch` makes or the table a `stack`
makes. It is written in that format. The name is a fixed key of the file: it
names the artifact and is what callers and providers refer to, so it cannot be
set from a parameter.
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


PATH: YamlPath = ("output",)


@dataclass(frozen=True)
class PipelineOutput:
    """The pipeline's output, checked against the final value.

    Attributes:
        name: The output's name, also its artifact's name.
        value: The final value, one item, with every size the catalog knows.
        format: The data format of the file it is written in.
        write: Writes the final item in `format`, as its value type does.
    """

    name: str
    value: Value
    format: Format
    write: Callable[[Path, Items], None]


def check(ctx: ResolveContext, name: str, end: chain.End) -> PipelineOutput | None:
    """Check the final value can be written as a file.

    Args:
        ctx: Collects errors.
        name: The output's name, already validated.
        end: The final value and who gives it.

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
        PATH,
        f"`output: {name}` cannot be written: {end.giver} gives {value}, {why}",
        "The last step gives one item whose value type has a data format, "
        "e.g. the map of a `stitch` or the table of a `stack`",
        "end the steps with a gather such as `stitch` or `stack`",
    )
    return None
