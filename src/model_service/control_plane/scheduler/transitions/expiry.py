"""Expired leases and passed deadlines."""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.control_plane.scheduler.transitions.common import clear_work
from model_service.control_plane.scheduler.transitions.work import work_of


if TYPE_CHECKING:
    from datetime import datetime

    from model_service.control_plane.scheduler.internal_state import (
        ExecutionRecord,
        RetryPolicy,
    )


class ExpiryTransitions:
    """Expired leases and passed deadlines."""

    def __init__(
        self,
        processing_policy: RetryPolicy,
        finish_policy: RetryPolicy,
    ) -> None:
        """Keep the retry policies.

        Args:
            processing_policy: Attempts and backoff for processing.
            finish_policy: Attempts and backoff for provider finish and reports.
        """
        self._processing_policy = processing_policy
        self._finish_policy = finish_policy

    def recover_expired(
        self,
        execution: ExecutionRecord,
        now: datetime,
    ) -> ExecutionRecord:
        """Recover abandoned work through retry or its ending, as the work defines.

        Respects attempt limits; a publication interrupted after its mark becomes
        outcome-unknown, and a report interrupted after its mark is taken as sent.

        Args:
            execution: Current execution record.
            now: Current database time.

        Returns:
            The recovered record.
        """
        if execution.work_kind is None:
            # No transition writes a lease without work, but one such row must not
            # stop maintenance for every execution: release its lease.
            return clear_work(execution, now)
        return work_of(execution).lease_expired(
            execution,
            now,
            processing=self._processing_policy,
            finish=self._finish_policy,
        )

    def deadline(self, execution: ExecutionRecord, now: datetime) -> ExecutionRecord:
        """Fail overdue active work or stop overdue terminal reporting.

        Interrupted publication becomes outcome-unknown instead.

        Args:
            execution: Current execution record.
            now: Current database time.

        Returns:
            The record after the deadline.

        Raises:
            StaleWorkClaimError: The execution has no work.
        """
        return work_of(execution).deadline_passed(execution, now)
