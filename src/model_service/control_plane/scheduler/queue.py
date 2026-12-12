"""Which work is due, which attempt is claimed next, and what maintenance must fix.

Pure rules over execution records; the repository applies them to what storage
holds, so every storage behaves the same.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.control_plane.scheduler.transitions.work import work_of


if TYPE_CHECKING:
    from collections.abc import Iterable
    from datetime import datetime

    from model_service.control_plane.scheduler.internal_state import ExecutionRecord
    from model_service.control_plane.scheduler.transitions.expiry import (
        ExpiryTransitions,
    )


class WorkQueue:
    """The order work is claimed in and the fixes maintenance applies."""

    def __init__(self, seats: int, expiry: ExpiryTransitions) -> None:
        """Keep the runner's seats and the expiry transitions.

        Args:
            seats: Processing attempts the pipeline runner takes at once, over
                the whole cluster.
            expiry: The deadline and lease-recovery transitions.

        Raises:
            ValueError: If seats is not positive.
        """
        if seats <= 0:
            raise ValueError("seats must be positive")
        self._seats = seats
        self._expiry = expiry

    @staticmethod
    def is_due(execution: ExecutionRecord, now: datetime) -> bool:
        """Whether an execution has unclaimed work whose time came and whose deadline did not pass.

        Args:
            execution: The record.
            now: Current storage time.

        Returns:
            True if a worker may claim it now, a runner seat permitting.
        """
        return (
            execution.work_kind is not None
            and execution.fencing_token is None
            and execution.next_attempt_at is not None
            and execution.next_attempt_at <= now
            and work_of(execution).deadline(execution) > now
        )

    def pick_claim(
        self, executions: Iterable[ExecutionRecord], now: datetime
    ) -> ExecutionRecord | None:
        """Choose the attempt to claim next.

        Work that holds no runner seat (publication and reports) comes first.
        Processing is claimed only while a seat is free, so a claimed run never
        waits on the runner and the queue keeps its order. Both go by priority,
        then due time, then age.

        Args:
            executions: Every execution with work or a lease.
            now: Current storage time.

        Returns:
            The execution to claim, or None when nothing may be claimed.
        """
        executions = list(executions)
        due = [execution for execution in executions if self.is_due(execution, now)]
        seatless = [e for e in due if not work_of(e).holds_seat]
        if seatless:
            return min(seatless, key=_attempt_order)
        if not due or _seats_in_use(executions, now) >= self._seats:
            return None
        return min(due, key=_attempt_order)

    def maintenance_change(
        self, execution: ExecutionRecord, now: datetime
    ) -> ExecutionRecord | None:
        """Apply a passed deadline, then recover an abandoned lease.

        Args:
            execution: The record.
            now: Current storage time.

        Returns:
            The changed record, or None when maintenance leaves it alone.
        """
        changed = execution
        if changed.work_kind is not None and work_of(changed).deadline(changed) <= now:
            changed = self._expiry.deadline(changed, now)
        if (
            changed.fencing_token is not None
            and changed.lease_expires_at is not None
            and not _lease_live(changed, now)
        ):
            changed = self._expiry.recover_expired(changed, now)
        return None if changed is execution else changed


def _seats_in_use(executions: Iterable[ExecutionRecord], now: datetime) -> int:
    """Count the attempts holding a live lease on work that takes a runner seat.

    Args:
        executions: Records to count over.
        now: Current storage time.

    Returns:
        Seats in use.
    """
    return sum(
        1
        for execution in executions
        if execution.work_kind is not None
        and execution.fencing_token is not None
        and _lease_live(execution, now)
        and work_of(execution).holds_seat
    )


def _lease_live(execution: ExecutionRecord, now: datetime) -> bool:
    """Whether the execution's lease runs past now."""
    return execution.lease_expires_at is not None and execution.lease_expires_at > now


def _attempt_order(execution: ExecutionRecord) -> tuple[object, ...]:
    """Higher priority first, then the earliest due, then the oldest."""
    return (-execution.priority, execution.next_attempt_at, execution.created_at)
