"""What an execution runs: a pipeline, its digest and the models it calls.

An execution stores the pipeline document resolved at admission; every
attempt sends that document to the pipeline runner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast


if TYPE_CHECKING:
    from model_service.catalog.pipelines import ResolvedPipeline
    from model_service.contracts.json_values import JsonObject


@dataclass(frozen=True, slots=True)
class ExecutionTarget:
    """An execution's identity: which pipeline runs, as admitted.

    Attributes:
        pipeline_id: The pipeline ID.
        models: The models it calls, in step order; empty for none.
        pipeline_digest: The resolved document's digest.
        pipeline: The resolved document every attempt sends to the pipeline
            runner.
    """

    pipeline_id: str
    models: tuple[str, ...]
    pipeline_digest: str
    pipeline: JsonObject

    @classmethod
    def of(cls, resolved: ResolvedPipeline) -> ExecutionTarget:
        """The target of a pipeline resolved at admission.

        Args:
            resolved: The pipeline with the run's parameters, and its document.

        Returns:
            The target carrying the document and its digest.
        """
        return cls(
            pipeline_id=resolved.pipeline.id,
            models=tuple(resolved.pipeline.models),
            pipeline_digest=resolved.digest,
            pipeline=resolved.document,
        )

    @property
    def output(self) -> str:
        """The name of the output the resolved document writes: its one published value."""
        (published,) = cast("list[str]", self.pipeline["published"])
        return published
