"""Run leased processing and provider attempts with independent maintenance and renewal.

Results are settled before provider finish is claimed, so a failed publication is
retried without rerunning the pipeline.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from typing import TYPE_CHECKING

from model_service.contracts.failures import RunFailure
from model_service.contracts.invocation import ExecutionContext
from model_service.contracts.log_context import logging_execution
from model_service.contracts.pipeline_http import PipelineRunRequest
from model_service.contracts.scheduling import (
    ExecutionError,
    ProviderFinishFailureError,
)
from model_service.control_plane.scheduler.internal_state import (
    ProcessingFailed,
    ProcessingRejected,
    ProcessingSucceeded,
    ProviderFinishFailed,
    ProviderFinishSucceeded,
    RenewDirective,
    StaleWorkClaimError,
    WorkClaim,
)
from model_service.control_plane.scheduler.protocols import (
    ConfirmedRejectionError,
    UnknownOutcomeError,
)
from model_service.control_plane.scheduler.status import ExecutionErrorCode
from model_service.control_plane.scheduler.store.storage import (
    ExecutionRepositoryUnavailableError,
)
from model_service.control_plane.scheduler.transitions.work import provider_work


logger = logging.getLogger(__name__)

RELEASE_TIMEOUT_SECONDS = 5


if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import timedelta

    from model_service.contracts.provider import ProviderAdapter
    from model_service.contracts.scheduling import ProviderName
    from model_service.control_plane.scheduler.internal_state import Settlement
    from model_service.control_plane.scheduler.protocols import PipelineDispatch
    from model_service.control_plane.scheduler.running_work import ActiveWorkRegistry
    from model_service.control_plane.scheduler.store.repository import (
        ExecutionRepository,
    )


class ExecutionWorker:
    """Claim due work, renew leases and settle."""

    def __init__(
        self,
        *,
        repository: ExecutionRepository,
        providers: Mapping[ProviderName, ProviderAdapter],
        dispatch: PipelineDispatch,
        owner: str,
        lease_duration: timedelta,
        active_work: ActiveWorkRegistry,
    ) -> None:
        """Store collaborators.

        Args:
            repository: Durable execution store.
            providers: Provider adapters by provider name.
            dispatch: Client that runs pipelines on the runner.
            owner: Lease owner ID of this worker.
            lease_duration: How long a claim stays valid without renewal.
            active_work: Registry of local tasks, used for prompt cancellation.
        """
        self._repository = repository
        self._providers = dict(providers)
        self._dispatch = dispatch
        self._owner = owner
        self._lease_duration = lease_duration
        self._active_work = active_work

    async def run(self, stop: asyncio.Event, *, poll_interval: float) -> None:
        """Run maintenance and the claim loop until stop is set.

        Args:
            stop: Event that ends the loop; running attempts are then cancelled.
            poll_interval: Seconds between polls when no work was claimed.

        Raises:
            ValueError: poll_interval is not positive.
        """
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        maintenance_task = asyncio.create_task(
            self._maintain(stop, poll_interval=poll_interval)
        )
        try:
            await self._run_claims(stop, poll_interval=poll_interval)
        finally:
            maintenance_task.cancel()
            await asyncio.gather(maintenance_task, return_exceptions=True)

    async def _maintain(self, stop: asyncio.Event, *, poll_interval: float) -> None:
        """Run repository maintenance every poll interval until stop is set, logging failures.

        Args:
            stop: Event that ends the loop.
            poll_interval: Seconds between maintenance runs.
        """
        while not stop.is_set():
            try:
                await self._repository.maintain()
            except Exception:
                logger.exception("execution maintenance failed")
            with suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=poll_interval)

    async def _run_claims(self, stop: asyncio.Event, *, poll_interval: float) -> None:
        """Claim due work and start a task per claim until stop is set.

        How much runs at once is the repository's to say: it hands out
        processing only while a runner seat is free.

        Claim failures are logged and the loop continues. On exit all running
        attempts are cancelled and awaited.

        Args:
            stop: Event that ends the loop.
            poll_interval: Seconds to wait when nothing was claimed.
        """
        running: set[asyncio.Task[None]] = set()
        stopping = asyncio.ensure_future(stop.wait())
        try:
            while not stop.is_set():
                claim = None
                try:
                    claim = await self._repository.claim_due(
                        self._owner, self._lease_duration
                    )
                except Exception:
                    logger.exception("execution claim failed")
                if claim is not None:
                    running.add(asyncio.create_task(self._process_logged(claim)))
                    continue
                await asyncio.wait(
                    {stopping, *running},
                    timeout=poll_interval,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                running.difference_update({task for task in running if task.done()})
        finally:
            stopping.cancel()
            pending = list(running)
            for task in pending:
                task.cancel()
            await asyncio.gather(stopping, *pending, return_exceptions=True)

    async def run_once(self) -> bool:
        """Claim and fully process one due attempt.

        Returns:
            True if an attempt was processed, False when nothing is due.

        Raises:
            ExecutionRepositoryUnavailableError: The repository is unavailable for the claim, or for the settlement during a whole lease.
        """
        claim = await self._repository.claim_due(self._owner, self._lease_duration)
        if claim is None:
            return False
        with logging_execution(claim.execution_id):
            await self._process(claim)
        return True

    async def _process_logged(self, claim: WorkClaim) -> None:
        """Process a claim, logging any exception instead of raising it.

        Args:
            claim: Leased attempt.
        """
        with logging_execution(claim.execution_id):
            try:
                await self._process(claim)
            except Exception:
                logger.exception(
                    "execution claim failed: id=%s kind=%s attempt=%s",
                    claim.execution_id,
                    claim.kind,
                    claim.attempt,
                )

    async def _process(self, claim: WorkClaim) -> None:
        """Run one claim while renewing its lease; settle only a completed outcome.

        Nothing is settled when renewal stops the attempt or the execution was cancelled.
        When the worker is cancelled, a processing claim is released at once; a
        provider finish is not released, since its mutation may have started: its
        task is cancelled and the lease expires, after which recovery fails an
        interrupted publication.

        Args:
            claim: Leased attempt.

        Raises:
            asyncio.CancelledError: The worker itself is being cancelled.
        """
        task = asyncio.create_task(self._execute(claim))
        self._active_work.register(claim.execution_id, claim.fencing_token, task)
        renewal_task = asyncio.create_task(self._renew_while_running(claim, task))
        try:
            done, _pending = await asyncio.wait(
                {task, renewal_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if renewal_task in done:
                directive = await renewal_task
                if directive is not RenewDirective.CONTINUE:
                    return
            settlement = await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                if provider_work(claim.kind) is None:
                    await self._release(claim)
                raise
            # The claim's own task was cancelled (execution cancellation): the
            # cancel transition already replaced its work, so there is nothing to settle.
            return
        finally:
            for pending_task in (task, renewal_task):
                if not pending_task.done():
                    pending_task.cancel()
            await asyncio.gather(task, renewal_task, return_exceptions=True)
            self._active_work.unregister(claim.execution_id, claim.fencing_token)
        await self._settle(claim, settlement)

    async def _release(self, claim: WorkClaim) -> None:
        """Put a processing claim back in the queue on shutdown, in one bounded attempt.

        The queue keeps the attempt and applies its backoff, as for a runner
        that was not ready. A failure leaves the claim to expire with its lease.

        Args:
            claim: Leased processing attempt.
        """
        try:
            async with asyncio.timeout(RELEASE_TIMEOUT_SECONDS):
                await self._repository.settle(
                    claim.execution_id, claim.fencing_token, ProcessingRejected(None)
                )
        except Exception:
            logger.warning(
                "releasing the claim failed, it expires with its lease: id=%s",
                claim.execution_id,
                exc_info=True,
            )

    async def _settle(self, claim: WorkClaim, settlement: Settlement) -> None:
        """Record the outcome, retrying a failed write for up to one lease.

        Losing it would rerun finished work, or exhaust its attempts. A retry is
        safe: a settlement that did land, or a lease that was given up meanwhile,
        makes the claim stale, and a stale claim ends the retries with a warning.

        Args:
            claim: Leased attempt.
            settlement: Outcome of the attempt.

        Raises:
            TimeoutError: Writes kept timing out for a whole lease.
            OSError: Writes kept failing for a whole lease.
            ExecutionRepositoryUnavailableError: The repository stayed unavailable for a whole lease.
        """
        loop = asyncio.get_running_loop()
        give_up_at = loop.time() + self._lease_duration.total_seconds()
        delay = 0.1
        while True:
            try:
                await self._repository.settle(
                    claim.execution_id, claim.fencing_token, settlement
                )
                return
            except StaleWorkClaimError:
                logger.warning(
                    "settlement refused as stale (already settled, cancelled, lease "
                    "lost or deadline passed): id=%s kind=%s attempt=%s",
                    claim.execution_id,
                    claim.kind,
                    claim.attempt,
                )
                return
            except (
                TimeoutError,
                OSError,
                ExecutionRepositoryUnavailableError,
            ):
                if loop.time() + delay >= give_up_at:
                    raise
                logger.warning(
                    "settlement failed, retrying: id=%s",
                    claim.execution_id,
                    exc_info=True,
                )
            await asyncio.sleep(delay)
            delay = min(delay * 2, 5.0)

    async def _renew_while_running(
        self, claim: WorkClaim, task: asyncio.Task[Settlement]
    ) -> RenewDirective:
        """Renew about every third of a lease while the attempt runs.

        A failed renewal is retried until the lease would have expired, so a short
        database outage does not abort long processing that still owns its lease.

        Args:
            claim: Leased attempt.
            task: Task running the attempt.

        Returns:
            CONTINUE once the task finishes, LEASE_LOST if renewals failed for a whole
            lease, or the first other directive the repository returns.
        """
        interval = max(self._lease_duration.total_seconds() / 3, 0.001)
        loop = asyncio.get_running_loop()
        renewed_at = loop.time()
        while not task.done():
            await asyncio.sleep(interval)
            if task.done():
                return RenewDirective.CONTINUE
            try:
                async with asyncio.timeout(interval):
                    directive = await self._repository.renew(
                        claim.execution_id, claim.fencing_token, self._lease_duration
                    )
            except (TimeoutError, ExecutionRepositoryUnavailableError):
                if loop.time() - renewed_at >= self._lease_duration.total_seconds():
                    return RenewDirective.LEASE_LOST
                logger.warning(
                    "lease renewal failed, retrying: id=%s",
                    claim.execution_id,
                    exc_info=True,
                )
                continue
            if directive is not RenewDirective.CONTINUE:
                return directive
            renewed_at = loop.time()
        return RenewDirective.CONTINUE

    async def _execute(self, claim: WorkClaim) -> Settlement:
        """Run the claimed work: processing, or a provider finish or report.

        Provider finish marks the mutation boundary before its first external write.

        Args:
            claim: Leased attempt.

        Returns:
            The attempt's settlement.

        Raises:
            RuntimeError: The claim lacks what its work kind needs.
        """
        work = provider_work(claim.kind)
        if work is None:
            return await self._run_processing(claim)
        outcome = work.outcome(claim)
        try:
            mutation_started = False

            async def before_mutation() -> None:
                """Persist the mutation boundary once, before the first external write."""
                nonlocal mutation_started
                if mutation_started:
                    return
                await self._repository.mark_finish_mutation_started(
                    claim.execution_id, claim.fencing_token
                )
                mutation_started = True

            result = await self._providers[claim.provider].finish(
                claim.protected_context,
                outcome,
                before_mutation=before_mutation,
            )
            return ProviderFinishSucceeded(result)
        except ProviderFinishFailureError as error:
            return ProviderFinishFailed(
                error=ExecutionError(error.code, error.safe_message),
                retryable=error.retryable,
                outcome_unknown=error.outcome_unknown,
            )

    async def _run_processing(self, claim: WorkClaim) -> Settlement:
        """Dispatch the attempt: the stored pipeline document to the runner.

        Args:
            claim: Leased attempt.

        Returns:
            Success with the result; a rejection for confirmed backpressure; or
            a failure, retryable for an unknown dispatch outcome.
        """
        context = ExecutionContext(
            processing_attempt_id=claim.fencing_token,
            execution_id=claim.execution_id,
            protected_context=claim.protected_context,
        )
        try:
            # Every attempt runs the document admitted, not the catalog as it is now.
            result = await self._dispatch.run_pipeline(
                PipelineRunRequest(claim.invocation, claim.target.pipeline, context)
            )
            return ProcessingSucceeded(result)
        except ConfirmedRejectionError as error:
            # Visible, since a runner that never becomes ready requeues to the deadline.
            logger.warning("execution requeued: %s", error)
            return ProcessingRejected(error.retry_after)
        except UnknownOutcomeError:
            return ProcessingFailed(
                error=ExecutionError(
                    code=ExecutionErrorCode.RUN_OUTCOME_UNKNOWN,
                    message="pipeline dispatch outcome is unknown",
                ),
                retryable=True,
            )
        except RunFailure as error:
            return ProcessingFailed(
                error=ExecutionError(error.code, error.safe_message),
                retryable=error.retryable,
            )
