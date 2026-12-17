"""A run's result as it is sent and stored: one output per declared name."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated

from pydantic import (
    Field,
    TypeAdapter,
)

from model_service.contracts.json_values import NonEmptyString


@dataclass(frozen=True, slots=True)
class SharedArtifact:
    """A completed output file; the result carries its path, not its bytes."""

    path: NonEmptyString
    media_type: Annotated[str, Field(strict=True)] | None = None


@dataclass(frozen=True, slots=True)
class ModelRun:
    """What a model ran during a run, as its `describe()` reported it.

    Attributes:
        digest: The model's declaration digest.
        weights_revision: The weights it loaded, e.g. `<repo>@<commit>`.
        execution_providers: What the runtime actually runs on: ONNX Runtime's
            providers in priority order, or the torch device, so a fallback
            from the GPU shows.
    """

    digest: NonEmptyString
    weights_revision: NonEmptyString
    execution_providers: Annotated[list[str], Field(strict=True)]


@dataclass(frozen=True, slots=True)
class RunResult:
    """A run's result.

    Attributes:
        outputs: The pipeline's output by its name: one entry.
        models: What each model the pipeline called ran, by
            model id; empty for a model-free pipeline.
    """

    outputs: Annotated[dict[str, SharedArtifact], Field(strict=True)]
    models: Annotated[dict[str, ModelRun], Field(strict=True)] = field(
        default_factory=dict
    )


RESULT: TypeAdapter[RunResult] = TypeAdapter(RunResult)
