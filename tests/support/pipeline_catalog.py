"""The pipeline test harness: write a small catalog, resolve it, run it.

`resolve()` writes models and one pipeline into a test's directory and
resolves it as the control plane does; `run()` runs the result through
`run_pipeline` with fake handles. `REGISTRY` holds this repo's components plus
the test-only ones, so pipelines can mix `tiles` with test transforms and gathers.
"""

from __future__ import annotations

import asyncio
import textwrap
from typing import TYPE_CHECKING, Any

from model_service.catalog.pipelines import resolve_run
from model_service.pipeline_runner import run_pipeline
from model_service.registry import Registry, default_registry
from tests.support.catalogs import load_catalog


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from model_service.catalog.pipelines import ResolvedPipeline
    from model_service.contracts.json_values import JsonValue
    from model_service.pipeline_runner import ModelHandle


REGISTRY = Registry(
    {
        (c.kind, c.name): c
        for c in [*default_registry(), *Registry.scan("tests.support.components")]
    }
)


def model_file(
    tile_size: int = 64,
    mpp: float = 0.5,
    output: str = "type: scores, shape: [1, 1, 1]",
    input: str | None = None,
) -> str:
    """A model file that resolves without weights on disk.

    `input` is the whole `input:` block; by default RGB tiles of `tile_size` at `mpp`.
    """
    given = input or f"type: image, shape: [3, {tile_size}, {tile_size}], mpp: {mpp}"
    return f"""
        loader: {{use: local, path: /weights/model.onnx}}
        runtime: {{use: onnx}}
        post: []
        input: {{{given}}}
        output: {{{output}}}
        batching: {{max_size: 8, wait_s: 0.01}}
        resources: {{memory_gib: 2}}
    """


def write(root: Path, name: str, text: str) -> None:
    """Write a catalog file, dedented, creating its folder."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))


def resolve(
    root: Path,
    steps: str,
    output: str,
    models: Mapping[str, str] | None = None,
) -> ResolvedPipeline:
    """Write models and one pipeline, `p1`, under `root` and resolve it.

    Args:
        root: An empty folder to use as the catalog.
        steps: The pipeline's steps, without the brackets.
        output: The pipeline's output.
        models: Model file text by model ID; `model_file()` makes it.

    Returns:
        The pipeline as the control plane resolves it for a run.
    """
    for name, text in (models or {}).items():
        write(root, f"models/{name}.yaml", text)
    write(root, "pipelines/p1.yaml", f"steps: [{steps}]\noutput: {output}\n")
    return resolve_run(load_catalog(root, registry=REGISTRY), "p1")


def run(
    resolved: ResolvedPipeline,
    inputs: Mapping[str, Path],
    output: Path,
    handles: Mapping[str, ModelHandle] | None = None,
    **options: Any,
) -> Path:
    """Run a resolved pipeline as a replica does, without the provider around it.

    Args:
        resolved: The resolved pipeline.
        inputs: Input name to local path.
        output: Where to write the output.
        handles: Handle by model ID.
        **options: `concurrency` and `report_progress` for `run_pipeline`.

    Returns:
        The written path.
    """
    return asyncio.run(
        run_pipeline(resolved.pipeline, inputs, output, handles or {}, **options)
    )


def step_option(
    document: Mapping[str, JsonValue], index: int, option: str
) -> JsonValue:
    """One option of a step in a resolved pipeline's document.

    Args:
        document: The document `resolve_run` made.
        index: The step's position in `steps`.
        option: The option's key.

    Returns:
        The option's value.
    """
    steps = document["steps"]
    assert isinstance(steps, list)
    step = steps[index]
    assert isinstance(step, dict)
    return step[option]
