"""A pipeline resolved for one run: the document the control plane admits and the runner executes.

At admission the control plane resolves the pipeline with the caller's parameters into one
JSON document. It records the value of every parameter, the inputs, every step
and loop with all of its options (defaults and the parameters' values
included, bindings replaced by values), each model it calls with its
declaration and digest, and a digest over all of it:

```json
{
  "id": "prostate-heatmap",
  "summary": "...",
  "parameters": {"stride_fraction": 0.5, "min_valid_fraction": 0.0, ...},
  "inputs": {"slide": {"type": "slide", "required": true, "description": ""}},
  "steps": [
    {"step": "tissue_otsu", "from": {"slide": "slide"}, "keep_as": "tissue"},
    {
      "foreach": {"step": "tiles", "from": {"slide": "slide", "masks": ["tissue"]}, ...},
      "do": [{"model": "prostate-classifier-1"}],
      "combine": {"step": "stitch"},
      "publish": "heatmap"
    }
  ],
  "published": ["heatmap"],
  "models": {"prostate-classifier-1": {"digest": "...", "declaration": {...}}},
  "digest": "..."
}
```

The runner reads it back with `load_resolved`, so it runs exactly what the
control plane validated even if the catalog changed in between, and compares each
model's `describe()` digest with the one recorded here. The document
doubles as the run's provenance record.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, ValidationError

from components import InvalidInvocation
from model_service.catalog.context import ResolveContext
from model_service.catalog.errors import CatalogInvalid
from model_service.catalog.models import resolve_model
from model_service.catalog.pipelines.document import FOLDER, resolve_pipeline
from model_service.catalog.pipelines.parameters import InvalidParameters
from model_service.contracts.failures import UnknownPipelineError
from model_service.registry import default_registry


if TYPE_CHECKING:
    from collections.abc import Mapping

    from model_service.catalog.catalog import Catalog
    from model_service.catalog.models import Model
    from model_service.catalog.pipelines.declaration import Pipeline
    from model_service.registry import Registry


class ServedModel(BaseModel):
    """A model the pipeline calls, as the document records it.

    Attributes:
        digest: The model's digest at admission.
        declaration: The model's file after the environment's patch.
    """

    model_config = ConfigDict(extra="forbid")

    digest: str
    declaration: dict[str, Any]


class ResolvedDocument(BaseModel):
    """The stored document: what the runner reads back and the run's provenance.

    Attributes:
        id: The pipeline ID.
        summary: The pipeline's summary.
        parameters: The value of every parameter.
        inputs: The declared inputs.
        steps: Every step and loop with all of its options.
        published: The names of the published values, in file order.
        models: The models the steps call, by ID.
        digest: SHA-256 over the canonical JSON of the other fields.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    summary: str
    parameters: dict[str, Any]
    inputs: dict[str, dict[str, Any]]
    steps: list[dict[str, Any]]
    published: list[str]
    models: dict[str, ServedModel]
    digest: str

    def body(self) -> dict[str, Any]:
        """The document without its digest, which the digest covers.

        Returns:
            The fields as JSON values.
        """
        return self.model_dump(exclude={"digest"})


class ResolvedPipelineInvalid(ValueError):
    """A resolved document that was changed after admission or doesn't resolve."""


@dataclass(frozen=True)
class ResolvedPipeline:
    """A pipeline with one run's parameter values, and its document.

    Attributes:
        pipeline: The pipeline, parameters applied, ready for `run_pipeline`.
        record: The document, digest included.
    """

    pipeline: Pipeline
    record: ResolvedDocument

    @property
    def document(self) -> dict[str, Any]:
        """The document as JSON values, as a run request carries it."""
        return self.record.model_dump()

    @property
    def digest(self) -> str:
        """The digest over the whole document."""
        return self.record.digest

    @property
    def model_digests(self) -> dict[str, str]:
        """Each model's digest as the control plane resolved it, by ID."""
        return {model_id: m.digest for model_id, m in self.record.models.items()}


def resolve_run(
    catalog: Catalog, pipeline_id: str, parameters: Mapping[str, Any] | None = None
) -> ResolvedPipeline:
    """Resolve a pipeline of the catalog with a caller's parameter values.

    Args:
        catalog: The deployed catalog.
        pipeline_id: The pipeline to run.
        parameters: Parameter values by name; None keeps the defaults.

    Returns:
        The pipeline and its document.

    Raises:
        UnknownPipelineError: If the catalog has no such pipeline.
        InvalidInvocation: For a parameter the pipeline doesn't have or an
            invalid value; the message names the parameters.
    """
    pipeline = catalog.pipelines.get(pipeline_id)
    if pipeline is None:
        raise UnknownPipelineError(pipeline_id)
    try:
        pipeline = pipeline.with_parameters(parameters or {})
    except InvalidParameters as error:
        raise InvalidInvocation(str(error)) from error
    record = ResolvedDocument(
        id=pipeline.id,
        summary=pipeline.summary,
        parameters=pipeline.parameter_values(),
        inputs={
            name: {
                "type": i.type,
                "required": i.required,
                "description": i.description,
            }
            for name, i in pipeline.inputs.items()
        },
        steps=[s.spelled_out() for s in pipeline.steps],
        published=[o.name for o in pipeline.outputs],
        models={
            model_id: ServedModel(digest=model.digest, declaration=model.declaration)
            for model_id, model in pipeline.models.items()
        },
        digest="",
    )
    return ResolvedPipeline(
        pipeline, record.model_copy(update={"digest": _digest(record.body())})
    )


def load_resolved(
    document: Mapping[str, Any], registry: Registry | None = None
) -> ResolvedPipeline:
    """Read a resolved document back into the pipeline it describes.

    Args:
        document: What `resolve_run` produced, e.g. from a run request.
        registry: The components it may name; this repo's by default.

    Returns:
        The pipeline and the document.

    Raises:
        ResolvedPipelineInvalid: If the digest doesn't match the content, a
            model's declaration doesn't give its recorded digest, or
            the document doesn't resolve.
    """
    registry = registry or default_registry()
    try:
        record = ResolvedDocument.model_validate(document)
    except ValidationError as error:
        raise ResolvedPipelineInvalid("the pipeline document is malformed") from error
    if record.digest != _digest(record.body()):
        raise ResolvedPipelineInvalid("the pipeline document does not match its digest")
    served: dict[str, Model] = {}
    try:
        for model_id, item in record.models.items():
            model = resolve_model(model_id, item.declaration, registry)
            if model.digest != item.digest:
                raise ResolvedPipelineInvalid(
                    f"model {model_id!r} resolves to another digest here"
                )
            served[model_id] = model
        pipeline = _resolve_pipeline(
            record.id,
            {"summary": record.summary, "inputs": record.inputs, "steps": record.steps},
            served,
            registry,
        )
    except CatalogInvalid as error:
        raise ResolvedPipelineInvalid(
            f"the pipeline document does not resolve: {error}"
        ) from error
    return ResolvedPipeline(pipeline, record)


def _resolve_pipeline(
    pipeline_id: str,
    document: dict[str, Any],
    served: dict[str, Model],
    registry: Registry,
) -> Pipeline:
    """Resolve a pipeline document against the given models alone.

    Args:
        pipeline_id: The pipeline ID.
        document: The inputs and the steps with every option.
        served: The models it calls, by ID.
        registry: The components it may name.

    Returns:
        The pipeline.

    Raises:
        ResolvedPipelineInvalid: If the document doesn't resolve.
    """
    ctx = ResolveContext(
        registry,
        lambda _: f"{FOLDER}/{pipeline_id}.yaml",
        pipeline_id,
        models=served,
    )
    return resolve_pipeline(document, ctx)


def _digest(body: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a document without its digest.

    Args:
        body: The document, digest left out.

    Returns:
        The hex digest.
    """
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()
