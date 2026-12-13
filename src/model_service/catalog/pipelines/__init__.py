"""Pipeline files (`catalog/pipelines/<id>.yaml`) and what they resolve to.

A pipeline is one slide-in, results-out job: steps (`{model: <id>}` calls a
model, `{use: <component>}` a transform, split or gather) and the name of the
`output:`, through which one value flows from the slide. Loading checks that
each step takes what the one before it gives, checks the final value can be written as a
file and binds options to the file's `parameters`. `resolve_run` turns one into the document a run executes,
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
    Binding,
    InvalidParameters,
    Parameter,
)
from model_service.catalog.pipelines.resolved import (
    ResolvedPipeline,
    ResolvedPipelineInvalid,
    load_resolved,
    resolve_run,
)
from model_service.catalog.pipelines.steps import ModelStep, PipelineStep


__all__ = [
    "FOLDER",
    "Binding",
    "InvalidParameters",
    "ModelStep",
    "Parameter",
    "Pipeline",
    "PipelineOutput",
    "PipelineStep",
    "ResolvedPipeline",
    "ResolvedPipelineInvalid",
    "build_pipeline",
    "load_resolved",
    "resolve_run",
]
