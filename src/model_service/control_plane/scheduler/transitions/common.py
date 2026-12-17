"""The decisions transitions return, and the record changes every group shares."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Never

from model_service.contracts.scheduling import ExecutionStatus
from model_service.control_plane.scheduler.internal_state import (
    ExecutionRecord,
    RenewDirective,
    StaleWorkClaimError,
    WorkClaim,
    WorkKind,
)


if TYPE_CHECKING:
    from datetime import datetime

    from model_service.contracts.scheduling import ExecutionError


@dataclass(frozen=True, slots=True)
class ClaimDecision:
    """Pair the new leased record with the attempt description returned to its worker."""

    execution: ExecutionRecord
    claim: WorkClaim


@dataclass(frozen=True, slots=True)
class RenewalDecision:
    """Return an optional state update and the instruction a lease-renewing worker must follow."""

    execution: ExecutionRecord | None
    directive: RenewDirective


class SettlementRejection(StrEnum):
    """Explain why an attempt's outcome cannot be accepted into durable state."""

    STALE_CLAIM = "work claim is no longer current"
    DEADLINE_EXCEEDED = "execution deadline was exceeded"


@dataclass(frozen=True, slots=True)
class SettlementAccepted:
    """An accepted outcome and the state it leads to."""

    execution: ExecutionRecord

    def accepted_execution(self) -> ExecutionRecord:
        """Return the record after the settlement, once it is persisted."""
        return self.execution


@dataclass(frozen=True, slots=True)
class SettlementRejected:
    """A refused outcome, with any deadline change that must still be persisted."""

    rejection: SettlementRejection
    # Set when the rejection itself changes state (a passed deadline).
    execution: ExecutionRecord | None = None

    def accepted_execution(self) -> Never:
        """Refuse, once any required state update is persisted.

        Raises:
            StaleWorkClaimError: Always; the settlement was stale or past its deadline.
        """
        raise StaleWorkClaimError(self.rejection.value)


type SettlementDecision = SettlementAccepted | SettlementRejected


def require_kind(execution: ExecutionRecord, expected: WorkKind) -> None:
    """Reject settlement applied to a work kind different from the expected one.

    Args:
        execution: Current execution record.
        expected: Work kind the settlement applies to.

    Raises:
        StaleWorkClaimError: The execution's work kind differs.
    """
    if execution.work_kind is not expected:
        raise StaleWorkClaimError(f"claim is not {expected.value}")


def terminal_failure(
    execution: ExecutionRecord,
    error: ExecutionError,
    now: datetime,
    *,
    report: bool = False,
) -> ExecutionRecord:
    """Record a safe failure, release the lease, and optionally queue a failure report.

    The report is new provider work, so it gets its own finish attempts.

    Args:
        execution: Current execution record.
        error: Safe error to record.
        now: Current database time.
        report: Whether to queue a failure report to the provider.

    Returns:
        The failed record.
    """
    return replace(
        execution,
        status=ExecutionStatus.FAILED,
        work_kind=(WorkKind.PROVIDER_FAILURE_REPORT if report else None),
        next_attempt_at=now if report else None,
        finish_attempts=0 if report else execution.finish_attempts,
        finish_mutation_started=False,
        lease_owner=None,
        fencing_token=None,
        lease_expires_at=None,
        error=error,
        updated_at=now,
    )


def clear_work(execution: ExecutionRecord, now: datetime) -> ExecutionRecord:
    """Remove pending work and ownership while preserving the already established public outcome.

    Args:
        execution: Current execution record.
        now: Current database time.

    Returns:
        The record with no work or lease.
    """
    return replace(
        execution,
        work_kind=None,
        next_attempt_at=None,
        lease_owner=None,
        fencing_token=None,
        lease_expires_at=None,
        updated_at=now,
    )
