"""The pipeline runner: executes any resolved pipeline on one set of inputs.

`run_pipeline(pipeline, inputs, output, models)` is a plain async function,
with no Ray: it compiles the pipeline into stages at its gathers and owns
concurrency, cancellation, progress (stages done plus the current stage's
share of its keys), per-step timing, failure codes, key-order delivery to
gathers, and an all-or-nothing write of the output. Model
steps call each model's handle through the host's `infer(item)`; tests pass a
fake model with the same `infer`.
"""

from model_service.pipeline_runner.engine import Concurrency
from model_service.pipeline_runner.models import ModelHandle
from model_service.pipeline_runner.run import run_pipeline


__all__ = ["Concurrency", "ModelHandle", "run_pipeline"]
