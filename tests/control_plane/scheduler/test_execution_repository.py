"""The execution repository: claim order, runner seats, leases, deadlines and credentials."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime, timedelta

import pytest

from model_service.contracts.invocation import InputAccessContext, Invocation
from model_service.contracts.result import ModelRun, RunResult, SharedArtifact
from model_service.contracts.scheduling import (
    Priority,
    SubmissionIdentity,
)
from model_service.control_plane.scheduler.internal_state import (
    Admission,
    ProcessingRejected,
    ProcessingSucceeded,
    ProviderFinishSucceeded,
    RenewDirective,
    RetryPolicy,
    StaleWorkClaimError,
    WorkClaim,
    WorkKind,
)
from tests.support.memory_repository import TEST_CIPHER, InMemoryExecutionRepository
from tests.support.scheduling import stored_target


class ExecutionRepositoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.now = datetime.now(UTC)
        policy = RetryPolicy(3, timedelta(0), timedelta(0))
        self.repository = InMemoryExecutionRepository(
            clock=lambda: self.now,
            processing_policy=policy,
            finish_policy=policy,
            seats=2,
        )
        self.storage = self.repository.storage

    async def _advance_time(self, duration: timedelta) -> None:
        self.now += duration

    async def _admit_execution(
        self,
        key: str,
        model_id: str = "model-a",
        pipeline_id: str = "pipeline-a",
        priority: int = Priority.NORMAL,
        *,
        deadline: timedelta = timedelta(minutes=5),
        credential: str | None = None,
    ) -> str:
        deadline_at = self.now + deadline
        admitted = await self.repository.admit(
            Admission(
                identity=SubmissionIdentity("shared_storage", key, key),
                target=stored_target(pipeline_id, (model_id,)),
                invocation=Invocation(
                    inputs={},
                    parameters=None,
                    input_access=InputAccessContext(
                        kind="shared_storage", state={"root": "/shared"}
                    ),
                    deadline_at=deadline_at,
                    output_path="outputs/requested.tiff",
                ),
                protected_context={}
                if credential is None
                else {"credential": credential},
                deadline_at=deadline_at,
                priority=priority,
            )
        )
        return admitted.execution.id

    async def test_due_provider_finish_precedes_older_processing(self) -> None:
        older_id = await self._admit_execution("older", "older-model")
        older_claim = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert older_claim is not None
        await self._advance_time(timedelta(milliseconds=10))
        newer_id = await self._admit_execution("newer", "newer-model")
        newer_claim = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert newer_claim is not None
        assert newer_claim.execution_id == newer_id
        await self.repository.settle(
            newer_id, newer_claim.fencing_token, ProcessingSucceeded(RunResult({}))
        )
        await self.repository.settle(
            older_id, older_claim.fencing_token, ProcessingRejected(timedelta(0))
        )

        selected = await self.repository.claim_due("worker", timedelta(seconds=30))

        assert selected is not None
        assert selected.execution_id == newer_id, selected
        assert selected.kind is WorkKind.PROVIDER_FINISH

    async def test_higher_priority_is_claimed_first(self) -> None:
        await self._admit_execution("older")
        await self._advance_time(timedelta(milliseconds=10))
        urgent_id = await self._admit_execution("urgent", priority=Priority.HIGH)

        selected = await self.repository.claim_due("worker", timedelta(seconds=30))

        assert selected is not None and selected.execution_id == urgent_id, selected
        assert (await self.repository.get(urgent_id)).priority == Priority.HIGH

    async def test_processing_orders_by_due_time(self) -> None:
        older_id = await self._admit_execution("older")
        older_claim = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert older_claim is not None
        await self.repository.settle(
            older_id,
            older_claim.fencing_token,
            ProcessingRejected(timedelta(milliseconds=200)),
        )
        await self._advance_time(timedelta(milliseconds=10))
        newer_id = await self._admit_execution("newer")
        await self._advance_time(timedelta(milliseconds=300))

        selected = await self.repository.claim_due("worker", timedelta(seconds=30))

        assert selected is not None
        assert selected.execution_id == newer_id, selected

    async def test_provider_finish_orders_by_due_time_before_creation(self) -> None:
        older_id = await self._admit_execution("older", "older-model")
        older = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert older is not None
        await self._advance_time(timedelta(milliseconds=10))
        newer_id = await self._admit_execution("newer", "newer-model")
        newer = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert newer is not None
        await self.repository.settle(
            newer_id, newer.fencing_token, ProcessingSucceeded(RunResult({}))
        )
        await self._advance_time(timedelta(milliseconds=10))
        await self.repository.settle(
            older_id, older.fencing_token, ProcessingSucceeded(RunResult({}))
        )

        selected = await self.repository.claim_due("worker", timedelta(seconds=30))

        assert selected is not None
        assert selected.execution_id == newer_id, selected
        assert selected.kind is WorkKind.PROVIDER_FINISH

    async def test_retry_not_yet_due_does_not_block_new_processing(self) -> None:
        older_id = await self._admit_execution("older")
        claim = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert claim is not None
        await self.repository.settle(
            older_id, claim.fencing_token, ProcessingRejected(timedelta(minutes=1))
        )
        await self._advance_time(timedelta(milliseconds=10))
        newer_id = await self._admit_execution("newer")

        selected = await self.repository.claim_due("worker", timedelta(seconds=30))

        assert selected is not None
        assert selected.execution_id == newer_id, selected

    async def test_no_processing_is_claimed_while_every_seat_is_taken(self) -> None:
        await self._admit_execution("first")
        await self._admit_execution("second", "model-b", pipeline_id="other")
        await self._admit_execution("third", "model-c", pipeline_id="third")
        first = await self.repository.claim_due("worker-1", timedelta(seconds=30))
        second = await self.repository.claim_due("worker-2", timedelta(seconds=30))

        third = await self.repository.claim_due("worker-1", timedelta(seconds=30))

        assert first is not None and second is not None
        assert third is None, third
        await self._advance_time(timedelta(seconds=31))
        assert await self.repository.claim_due("worker-1", timedelta(seconds=30))

    async def test_a_freed_seat_goes_to_higher_priority_before_older_work(
        self,
    ) -> None:
        running = [
            await self._admit_execution(k, f"model-{k}") for k in ("run-1", "run-2")
        ]
        claims = [
            await self.repository.claim_due("worker", timedelta(seconds=30))
            for _ in running
        ]
        await self._advance_time(timedelta(milliseconds=10))
        await self._admit_execution("waiting", "model-waiting")
        await self._advance_time(timedelta(milliseconds=10))
        urgent_id = await self._admit_execution(
            "urgent", "model-urgent", priority=Priority.HIGH
        )
        assert claims[0] is not None and claims[1] is not None
        assert await self.repository.claim_due("worker", timedelta(seconds=30)) is None
        await self.repository.settle(
            running[0], claims[0].fencing_token, ProcessingRejected(timedelta(hours=1))
        )

        selected = await self.repository.claim_due("worker", timedelta(seconds=30))

        assert selected is not None and selected.execution_id == urgent_id, selected

    async def test_terminal_report_precedes_older_processing(self) -> None:
        await self._admit_execution("older")
        await self._advance_time(timedelta(milliseconds=10))
        cancelled_id = await self._admit_execution("cancelled")
        await self.repository.request_cancel(cancelled_id)

        selected = await self.repository.claim_due("worker", timedelta(seconds=30))

        assert selected is not None
        assert selected.execution_id == cancelled_id, selected
        assert selected.kind is WorkKind.PROVIDER_CANCELLATION_REPORT

    async def test_cancellation_fences_late_processing_result(self) -> None:
        execution_id = await self._admit_execution("cancelled")
        claim = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert claim is not None
        await self.repository.request_cancel(execution_id)
        try:
            await self.repository.settle(
                execution_id,
                claim.fencing_token,
                ProcessingSucceeded(RunResult({})),
            )
        except StaleWorkClaimError:
            pass
        else:
            raise AssertionError("cancelled processing claim accepted a late result")
        execution = await self.repository.get(execution_id)
        assert execution.result is None
        assert execution.work_kind is WorkKind.PROVIDER_CANCELLATION_REPORT

    async def test_a_cancellation_report_survives_a_cancelled_publication(
        self,
    ) -> None:
        execution_id = await self._admit_execution("cancelled-in-finish")
        processing = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert processing is not None
        await self.repository.settle(
            execution_id,
            processing.fencing_token,
            ProcessingSucceeded(RunResult({})),
        )
        finish = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert finish is not None
        assert finish.kind is WorkKind.PROVIDER_FINISH
        await self.repository.mark_finish_mutation_started(
            execution_id, finish.fencing_token
        )
        await self.repository.request_cancel(execution_id)
        report = await self.repository.claim_due("worker", timedelta(milliseconds=30))
        assert report is not None
        assert report.kind is WorkKind.PROVIDER_CANCELLATION_REPORT

        # The report's worker dies before it writes anything.
        await self._advance_time(timedelta(milliseconds=80))
        await self.repository.maintain()
        retried = await self.repository.claim_due("worker", timedelta(seconds=30))

        assert retried is not None, "the cancellation report was dropped"
        assert retried.execution_id == execution_id
        assert retried.kind is WorkKind.PROVIDER_CANCELLATION_REPORT

    async def _lose_the_lease(self, kind: WorkKind) -> WorkClaim:
        """Claim due work with a short lease, then let the worker die."""
        claim = await self.repository.claim_due("worker", timedelta(milliseconds=30))
        assert claim is not None
        assert claim.kind is kind, claim
        await self._advance_time(timedelta(milliseconds=80))
        await self.repository.maintain()
        return claim

    async def _succeed_processing(self, execution_id: str) -> None:
        processing = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert processing is not None
        await self.repository.settle(
            execution_id, processing.fencing_token, ProcessingSucceeded(RunResult({}))
        )

    async def _failure_code(self, execution_id: str) -> tuple[str, str | None]:
        execution = await self.repository.get(execution_id)
        return execution.status, execution.error.code if execution.error else None

    async def test_processing_that_keeps_losing_its_lease_exhausts_its_attempts(
        self,
    ) -> None:
        execution_id = await self._admit_execution("lost-processing")

        for _ in range(3):
            await self._lose_the_lease(WorkKind.PROCESSING)

        assert await self._failure_code(execution_id) == (
            "failed",
            "processing_attempts_exhausted",
        )

    async def test_a_finish_that_keeps_losing_its_lease_exhausts_its_attempts(
        self,
    ) -> None:
        execution_id = await self._admit_execution("lost-finish")
        await self._succeed_processing(execution_id)

        for _ in range(3):
            await self._lose_the_lease(WorkKind.PROVIDER_FINISH)

        assert await self._failure_code(execution_id) == (
            "failed",
            "provider_finish_attempts_exhausted",
        )

    async def test_a_publication_interrupted_midway_has_an_unknown_outcome(
        self,
    ) -> None:
        execution_id = await self._admit_execution("interrupted-finish")
        await self._succeed_processing(execution_id)
        finish = await self.repository.claim_due("worker", timedelta(milliseconds=30))
        assert finish is not None
        await self.repository.mark_finish_mutation_started(
            execution_id, finish.fencing_token
        )

        await self._advance_time(timedelta(milliseconds=80))
        await self.repository.maintain()

        assert await self._failure_code(execution_id) == (
            "failed",
            "provider_finish_outcome_unknown",
        )

    async def test_what_the_models_ran_outlives_a_moved_result(self) -> None:
        execution_id = await self._admit_execution("provenance")
        ran = ModelRun(
            digest="d" * 64,
            weights_revision="paige-ai/Virchow2@abc123",
            execution_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        processing = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert processing is not None
        await self.repository.settle(
            execution_id,
            processing.fencing_token,
            ProcessingSucceeded(
                RunResult(
                    {"heatmap": SharedArtifact("/shared/.attempts/1/heatmap.npz")},
                    models={"model-a": ran},
                )
            ),
        )
        finish = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert finish is not None

        # The provider moved the output and answers with its new path only.
        moved = RunResult({"heatmap": SharedArtifact("/shared/heatmap.npz")})
        await self.repository.settle(
            execution_id, finish.fencing_token, ProviderFinishSucceeded(moved)
        )

        execution = await self.repository.get(execution_id)
        assert execution.status == "succeeded"
        assert execution.result == RunResult(
            {"heatmap": SharedArtifact("/shared/heatmap.npz")},
            models={"model-a": ran},
        )

    async def test_a_settlement_after_the_lease_expired_is_refused(self) -> None:
        execution_id = await self._admit_execution("late-result")
        claim = await self.repository.claim_due("worker-1", timedelta(milliseconds=30))
        assert claim is not None
        await self._advance_time(timedelta(milliseconds=80))

        with pytest.raises(StaleWorkClaimError):
            await self.repository.settle(
                claim.execution_id,
                claim.fencing_token,
                ProcessingSucceeded(RunResult(outputs={})),
            )
        execution = await self.repository.get(execution_id)
        assert execution.result is None
        assert execution.fencing_token == claim.fencing_token

    async def test_a_missed_deadline_is_reported_until_the_report_deadline(
        self,
    ) -> None:
        deadline = datetime.now(UTC) + timedelta(milliseconds=500)
        await self.repository.admit(
            Admission(
                identity=SubmissionIdentity("external", "job-1", "job-1"),
                target=stored_target("pipeline-a", ("model-a",)),
                invocation=Invocation(
                    inputs={},
                    parameters={},
                    input_access=InputAccessContext(kind="external", state={}),
                    deadline_at=deadline,
                ),
                protected_context={"credential": "secret"},
                deadline_at=deadline,
                terminal_report_deadline_at=deadline + timedelta(minutes=5),
            )
        )
        processing = await self.repository.claim_due("worker-1", timedelta(seconds=1))
        assert processing is not None
        await self._advance_time(timedelta(milliseconds=700))

        directive = await self.repository.renew(
            processing.execution_id, processing.fencing_token, timedelta(seconds=1)
        )
        report = await self.repository.claim_due("worker-2", timedelta(seconds=1))

        assert directive == RenewDirective.DEADLINE_EXCEEDED
        assert report is not None
        assert report.kind == WorkKind.PROVIDER_FAILURE_REPORT
        assert report.error is not None
        assert report.error.code == "execution_deadline_exceeded"
        failed = await self.repository.settle(
            report.execution_id, report.fencing_token, ProviderFinishSucceeded()
        )
        assert failed.status == "failed"
        assert failed.work_kind is None

    async def test_work_past_its_deadline_is_not_claimed_but_expired(self) -> None:
        execution_id = await self._admit_execution(
            "late", deadline=timedelta(milliseconds=500)
        )
        await self._advance_time(timedelta(milliseconds=700))

        assert await self.repository.claim_due("worker", timedelta(seconds=30)) is None
        await self.repository.maintain()

        execution = await self.repository.get(execution_id)
        assert execution.status == "failed"
        assert execution.processing_attempts == 0
        assert execution.error is not None
        assert execution.error.code == "execution_deadline_exceeded"

    async def test_a_credential_is_sealed_at_rest_and_dropped_when_work_ends(
        self,
    ) -> None:
        execution_id = await self._admit_execution("sealed", credential="job-token")
        assert b"job-token" not in self.storage.contexts[execution_id]

        processing = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert processing is not None
        assert processing.protected_context == {"credential": "job-token"}
        await self.repository.settle(
            execution_id, processing.fencing_token, ProcessingSucceeded(RunResult({}))
        )
        finish = await self.repository.claim_due("worker", timedelta(seconds=30))
        assert finish is not None
        assert finish.protected_context == {"credential": "job-token"}
        await self.repository.settle(
            execution_id, finish.fencing_token, ProviderFinishSucceeded()
        )

        assert TEST_CIPHER.decrypt(self.storage.contexts[execution_id]) == {}

    async def test_an_unreadable_credential_fails_only_its_own_execution(
        self,
    ) -> None:
        bad = await self._admit_execution("unreadable", "model-a")
        good = await self._admit_execution("readable", "model-b")
        self.storage.contexts[bad] = b"sealed with another key"

        first = await self.repository.claim_due("worker", timedelta(seconds=30))
        second = await self.repository.claim_due("worker", timedelta(seconds=30))

        assert first is None
        assert second is not None
        assert second.execution_id == good
        assert (await self.repository.get(bad)).status == "failed"
        # The bytes stay, in case the key was the problem.
        assert self.storage.contexts[bad] == b"sealed with another key"

    async def test_an_undecodable_execution_fails_without_stalling_the_queue(
        self,
    ) -> None:
        bad = await self._admit_execution("old-shape", "model-a")
        good = await self._admit_execution("current", "model-b")
        self.storage.undecodable.add(bad)

        claim = await self.repository.claim_due("worker", timedelta(seconds=30))

        assert claim is not None
        assert claim.execution_id == good
        failed = self.storage.executions[bad]
        assert failed.status == "failed"
        assert failed.error is not None
        assert failed.error.code == "stored_execution_undecodable"
