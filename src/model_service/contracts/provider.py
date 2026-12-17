"""What a provider gives the scheduler: `ProviderAdapter`, admitting and finishing its jobs.

The types its methods take and return are in scheduling.py. The runner side of
a provider is an `InputAccessFactory` (input_access.py).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from datetime import datetime

    from model_service.contracts.json_values import JsonValue
    from model_service.contracts.result import RunResult
    from model_service.contracts.scheduling import (
        BeforeMutation,
        PipelineScheduleRequest,
        PreparedInvocation,
        ProviderFinishOutcome,
        ProviderName,
        SubmissionIdentity,
    )


class ProviderAdapter(ABC):
    """Translate one integration's replay identity, prepared invocation, and terminal reporting behavior."""

    name: ProviderName

    @abstractmethod
    def identify(self, request: PipelineScheduleRequest) -> SubmissionIdentity:
        """Compute submission identity locally without I/O or external side effects.

        Args:
            request: Provider schedule request.

        Returns:
            The replay identity of the request.
        """
        ...

    @abstractmethod
    async def prepare(
        self,
        request: PipelineScheduleRequest,
        deadline_at: datetime,
    ) -> PreparedInvocation:
        """Resolve and validate new inputs and parameters before admission.

        Args:
            request: Provider schedule request.
            deadline_at: Execution deadline the preparation must respect.

        Returns:
            The prepared invocation with protected context and deadline limits.
        """
        ...

    @abstractmethod
    async def finish(
        self,
        protected_context: dict[str, JsonValue],
        outcome: ProviderFinishOutcome,
        *,
        before_mutation: BeforeMutation,
    ) -> RunResult | None:
        """Publish or report a stored outcome to the provider.

        Awaits before_mutation before the first external change. Scheduling and
        retries remain worker-owned.

        Args:
            protected_context: Provider context stored at admission.
            outcome: Success, failure or cancellation to report.
            before_mutation: Callback to await before the first external change.

        Returns:
            A result to store in place of the processing result, e.g. with moved
            artifact paths, or None to keep it.

        Raises:
            ProviderFinishFailureError: Publication failed; carries retry permission and whether the outcome is unknown.
        """
        ...
