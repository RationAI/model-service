"""How the scheduler resolves pipelines and runs them, and how a run can fail.

HTTPPipelineDispatch implements `PipelineDispatch`; tests pass fakes. The
errors only a dispatch raises are defined here, beside the protocol, so the
worker and the synchronous route depend on the port, not on the HTTP adapter;
a failure the runner reported is contracts/failures.py's `RunFailure`. The
`Scheduler` routes call is in contracts/scheduling.py.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol


if TYPE_CHECKING:
    from datetime import timedelta

    from model_service.catalog.pipelines import ResolvedPipeline
    from model_service.contracts.json_values import JsonObject
    from model_service.contracts.pipeline_http import PipelineRunRequest
    from model_service.contracts.result import RunResult


type PipelineResolver = Callable[[str, JsonObject | None], ResolvedPipeline]
"""Resolve a deployed pipeline with parameter values (None keeps the defaults),
raising UnknownPipelineError or InvalidInvocation."""


class PipelineDispatch(Protocol):
    """How the control plane runs a resolved pipeline on the pipeline runner."""

    async def run_pipeline(self, request: PipelineRunRequest) -> RunResult:
        """Run one resolved pipeline and return its result.

        Args:
            request: The resolved document, the invocation and the attempt.

        Returns:
            The run's result.

        Raises:
            ConfirmedRejectionError: The runner refused before starting work.
            UnknownOutcomeError: It is unknown whether the pipeline ran.
            RunFailure: The runner ran it and reported a safe failure.
        """
        ...


class ConfirmedRejectionError(RuntimeError):
    """The runner rejected the request before starting work, so a retry is safe."""

    def __init__(
        self,
        retry_after: timedelta | None = None,
        reason: str = "runner rejected the request before starting it",
    ) -> None:
        """Record a rejection that happened before the runner started work.

        Args:
            retry_after: Delay the runner asked for, if it sent one.
            reason: What the logs say about the rejection.
        """
        super().__init__(reason)
        self.retry_after = retry_after


class UnknownOutcomeError(RuntimeError):
    """The pipeline may or may not have run; the request was lost in flight."""
