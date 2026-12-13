"""The scheduler as callers and providers see it: requests, views, outcomes, errors.

`Scheduler` is what routes call; the control plane's ExecutionScheduler
implements it. `ProviderAdapter` (provider.py) admits and finishes a
provider's jobs with the types here. Lease fields and protected provider
context stay in the control plane and never appear in an ExecutionView.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING, Protocol

from model_service.contracts.invocation import Invocation
from model_service.contracts.json_values import JsonValue
from model_service.contracts.result import RunResult


if TYPE_CHECKING:
    from datetime import datetime


# The integration a scheduled execution belongs to; each provider names itself.
type ProviderName = str

# The provider of requests made through the public pipeline routes.
SHARED_STORAGE_PROVIDER: ProviderName = "shared_storage"


class ExecutionStatus(StrEnum):
    """Where an execution is in its lifecycle."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        """Whether an execution in this status is finished for good."""
        return self in TERMINAL_STATUSES


TERMINAL_STATUSES = (
    ExecutionStatus.SUCCEEDED,
    ExecutionStatus.FAILED,
    ExecutionStatus.CANCELLED,
)
"""The statuses an execution never leaves."""


@dataclass(frozen=True, slots=True)
class PipelineScheduleRequest:
    """A pipeline run; `body` is provider-specific, a `RunRequest` for the shared-storage provider.

    The provider prepares the invocation; its `parameters` are the
    caller's, which the scheduler resolves the pipeline with.

    Attributes:
        pipeline_id: The pipeline to run.
        provider: The provider admitting it.
        body: The provider's request body.
        requested_timeout_seconds: How long the execution may take.
        idempotency_key: The caller's key naming the submission.
    """

    pipeline_id: str
    provider: ProviderName
    body: dict[str, JsonValue]
    requested_timeout_seconds: int | None = None
    idempotency_key: str | None = None


@dataclass(frozen=True, slots=True)
class ExecutionError:
    """Why an execution failed, safe to show callers.

    Attributes:
        code: Machine-readable error code.
        message: Human-readable message.
    """

    # A FailureCode, an ExecutionErrorCode or a provider's own code.
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class ExecutionView:
    """An execution, as callers see it.

    Attributes:
        id: The execution's id.
        pipeline_id: The pipeline it runs.
        models: The models the pipeline calls.
        pipeline_digest: The digest of the pipeline as resolved at
            admission.
        status: Its status.
        parameters: Every parameter it runs with, fixed at admission.
        result: Its result, once succeeded.
        error: Why it failed, once failed.
        provider_pending: A failure or cancellation not yet reported to the
            provider.
    """

    id: str
    pipeline_id: str
    models: list[str]
    pipeline_digest: str
    status: ExecutionStatus
    parameters: dict[str, JsonValue] | None = None
    result: RunResult | None = None
    error: ExecutionError | None = None
    # A failure or cancellation not yet reported to the provider.
    provider_pending: bool = False


@dataclass(frozen=True, slots=True)
class ScheduleResult:
    """The outcome of scheduling.

    Attributes:
        execution: The admitted execution.
        created: False when the submission repeated an earlier one.
    """

    execution: ExecutionView
    created: bool


class InvalidScheduleRequestError(ValueError):
    """The schedule request is invalid for its pipeline or provider."""


class ScheduleConflictError(RuntimeError):
    """The submission identity was reused for a different request."""


class SchedulingUnavailableError(RuntimeError):
    """The execution repository is temporarily unavailable."""


class UnknownExecutionError(KeyError):
    """No execution has the requested id."""


type ProviderFinishOutcome = ProviderSuccess | ProviderFailure | ProviderCancellation


type BeforeMutation = Callable[[], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class SubmissionIdentity:
    """Scope a replay key to its provider and distinguish identical requests from conflicting ones."""

    provider: ProviderName
    key: str
    fingerprint: str


class Priority(IntEnum):
    """Order in which due work is claimed; higher first, as runner seats free up.

    Internal for now: providers set it, the public API does not take it.
    """

    NORMAL = 1
    HIGH = 2


@dataclass(frozen=True, slots=True)
class PreparedInvocation:
    """Carry a validated invocation, private provider state, and any provider-imposed deadline limits."""

    invocation: Invocation
    protected_context: dict[str, JsonValue]
    deadline_cap: datetime | None = None
    terminal_report_deadline_at: datetime | None = None
    priority: int = Priority.NORMAL


@dataclass(frozen=True, slots=True)
class ProviderSuccess:
    """Give provider finish the durable result to publish."""

    result: RunResult
    # The pipeline's output, by name: what the provider publishes.
    output: str


@dataclass(frozen=True, slots=True)
class ProviderFailure:
    """Give provider finish the safe terminal processing error to report."""

    error: ExecutionError


@dataclass(frozen=True, slots=True)
class ProviderCancellation:
    """Ask provider finish to report the execution's cancellation."""


class ProviderFinishFailureError(RuntimeError):
    """Carry a safe publication error, retry permission, and whether a remote mutation may have happened."""

    def __init__(
        self,
        *,
        code: str,
        safe_message: str,
        retryable: bool,
        outcome_unknown: bool = False,
    ) -> None:
        """Capture finish failure metadata without exposing the underlying provider exception to callers.

        Args:
            code: Stable error code to record.
            safe_message: Message safe to show to callers.
            retryable: Whether the worker may retry the finish.
            outcome_unknown: Whether a remote mutation may have happened before the failure.
        """
        super().__init__(safe_message)
        self.code = code
        self.safe_message = safe_message
        self.retryable = retryable
        self.outcome_unknown = outcome_unknown


class Scheduler(Protocol):
    """What routes need from the execution scheduler; tests pass fakes."""

    @property
    def alive(self) -> bool:
        """Whether the scheduler's worker is still running."""
        ...

    async def check_ready(self) -> None:
        """Check that durable storage is reachable."""
        ...

    async def schedule(self, request: PipelineScheduleRequest) -> ScheduleResult:
        """Admit a durable pipeline execution, or return the one its idempotency key names.

        Args:
            request: The schedule request.

        Returns:
            The execution and whether this request created it.
        """
        ...

    async def get(self, execution_id: str) -> ExecutionView:
        """Read one execution."""
        ...

    async def get_many(self, execution_ids: list[str]) -> list[ExecutionView]:
        """Read the listed executions that exist."""
        ...

    async def cancel(self, execution_id: str) -> ExecutionView:
        """Cancel an execution."""
        ...
