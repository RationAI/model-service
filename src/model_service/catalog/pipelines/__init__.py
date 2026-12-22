"""Pipeline files (`catalog/pipelines/<id>.yaml`) and what they resolve to.

A pipeline is one job: its `inputs:`, and steps (`{model: <id>}` calls a
model, `{step: <component>}` a transform, split or gather) that bind each
argument to an input or a kept value with `from:` and `publish:` the result.
Loops (`foreach`, `do`, `combine`) are where the item count changes. Loading
checks that every binding names a value of a type the argument takes, checks a
published value can be written as a file and binds options to the file's
`parameters`. `resolve_run` turns one into the document a run executes,
and `load_resolved` reads that document back on the runner. `providers:`
holds how providers offer the pipeline, one `PipelineSection` (section.py)
per key, read with `pipeline.offer(section)`.
"""

from model_service.catalog.pipelines.declaration import Pipeline
from model_service.catalog.pipelines.document import (
    FOLDER,
    build_pipeline,
)
from model_service.catalog.pipelines.output import PipelineOutput
from model_service.catalog.pipelines.parameters import (
    InvalidParameters,
    Parameter,
)
from model_service.catalog.pipelines.resolved import (
    ResolvedPipeline,
    ResolvedPipelineInvalid,
    load_resolved,
    resolve_run,
)
from model_service.catalog.pipelines.steps import Loop, ModelStep, PipelineStep, Step


__all__ = [
    "FOLDER",
    "InvalidParameters",
    "Loop",
    "ModelStep",
    "Parameter",
    "Pipeline",
    "PipelineOutput",
    "PipelineStep",
    "ResolvedPipeline",
    "ResolvedPipelineInvalid",
    "Step",
    "build_pipeline",
    "load_resolved",
    "resolve_run",
]
