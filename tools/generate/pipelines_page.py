"""`docs/reference/pipelines.md`: every catalog pipeline's inputs, steps and published values."""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.catalog.pipelines import Loop
from tools.generate.markdown import GENERATED, code, flow, table


if TYPE_CHECKING:
    from model_service.catalog import Catalog
    from model_service.catalog.pipelines import Pipeline, Step


def pipelines_page(catalog: Catalog) -> str:
    """Render the pipelines reference.

    Args:
        catalog: The repository's catalog.

    Returns:
        The page.
    """
    parts = [
        GENERATED,
        "# Pipelines",
        (
            "Each pipeline of `catalog/pipelines/`: what a run is given, what each "
            "step reads and the value it gives, and the values it publishes. A step "
            "without `from:` reads the value of the step above. To write one, see "
            "[Add a pipeline](../guides/adding-pipelines.md)."
        ),
    ]
    parts += [_pipeline(p) for _, p in sorted(catalog.pipelines.items())]
    return "\n\n".join(parts) + "\n"


def _pipeline(pipeline: Pipeline) -> str:
    """One pipeline's section.

    Args:
        pipeline: The resolved pipeline.

    Returns:
        The section in Markdown.
    """
    inputs = table(
        ["Input", "Type", "Required", "Description"],
        [
            [code(name), code(i.type), "yes" if i.required else "no", i.description]
            for name, i in pipeline.inputs.items()
        ],
    )
    rows: list[list[str]] = []
    for item in pipeline.steps:
        if isinstance(item, Loop):
            rows += [
                _row("foreach", item.split),
                *(_row("do", s) for s in item.do),
                _row("combine", item.combine, item),
            ]
        else:
            rows.append(_row("", item))
    steps = table(["Step", "Reads", "Gives", "Kept as", "Published as"], rows)
    return "\n\n".join(
        p for p in (f"## `{pipeline.id}`", pipeline.summary, inputs, steps) if p
    )


def _row(role: str, step: Step, loop: Loop | None = None) -> list[str]:
    """One row of a pipeline's steps table.

    Args:
        role: `foreach`, `do` or `combine` inside a loop, else empty.
        step: The step.
        loop: The loop a `combine` step ends, whose value, name and
            publication are the loop's.

    Returns:
        The cells.
    """
    owner = loop or step
    label = f"{role} {step.source.label}".strip()
    reads = flow(step.sources) if step.sources is not None else "the step above"
    return [
        label,
        code(reads) if step.sources is not None else reads,
        code(str(owner.gives)),
        code(owner.keep_as) if owner.keep_as else "",
        code(owner.publish) if owner.publish else "",
    ]
