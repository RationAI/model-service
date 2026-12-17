"""Model files (`catalog/models/<id>.yaml`) and what they resolve to.

A model is a trained model behind one generic Serve host: a loader
(`loader:`), a runtime, optional per-item `pre:`/`post:` transforms, and the
`input`, `output`, `batching`, `resources` and `serving` blocks. `input` and
`output` declare the value type, dtype, shape and resolution it takes and
gives, so it fits any pipeline giving that data and names no other model. Its
`digest` identifies what it computes; the host reports it from `describe()`.
"""

from model_service.catalog.models.declaration import Model, declared
from model_service.catalog.models.document import (
    FOLDER,
    build_model,
    resolve_model,
)
from model_service.catalog.models.fields import Batching, Resources, Serving
from model_service.catalog.models.inputs import ArrayInput, ImageInput, Input
from model_service.catalog.models.outputs import (
    EmbeddingOutput,
    Output,
    OutputMismatch,
    ScoresOutput,
)


__all__ = [
    "FOLDER",
    "ArrayInput",
    "Batching",
    "EmbeddingOutput",
    "ImageInput",
    "Input",
    "Model",
    "Output",
    "OutputMismatch",
    "Resources",
    "ScoresOutput",
    "Serving",
    "build_model",
    "declared",
    "resolve_model",
]
