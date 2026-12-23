"""The error codes the scheduler fails an execution with; statuses are in contracts/scheduling.py."""

from __future__ import annotations

from enum import StrEnum


class ExecutionErrorCode(StrEnum):
    """Why the scheduler failed an execution, beside the runner's failures."""

    RUN_OUTCOME_UNKNOWN = "run_outcome_unknown"
    PROVIDER_FINISH_OUTCOME_UNKNOWN = "provider_finish_outcome_unknown"
    PROCESSING_ATTEMPTS_EXHAUSTED = "processing_attempts_exhausted"
    PROVIDER_FINISH_ATTEMPTS_EXHAUSTED = "provider_finish_attempts_exhausted"
    DEADLINE_EXCEEDED = "execution_deadline_exceeded"
    PROTECTED_CONTEXT_UNREADABLE = "protected_context_unreadable"
    STORED_EXECUTION_UNDECODABLE = "stored_execution_undecodable"
