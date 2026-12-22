"""Shared-storage provider, control-plane side: admission and finish of shared-storage jobs.

The caller's idempotency key identifies a submission. Scheduled attempts write
below `.attempts/<execution>/` in the shared-storage root; finish renames the
accepted attempt's output directory, whole, to the requested one and removes
the attempts directory, including failed and superseded attempts. Only the control plane
imports this module; the pipeline runner loads runner.py and access.py.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import os
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import ValidationError

from components import InvalidInvocation
from model_service.contracts.caller_request import RunRequest
from model_service.contracts.invocation import (
    ExecutionContext,
    SharedPathInput,
)
from model_service.contracts.provider import ProviderAdapter
from model_service.contracts.result import RunResult, SharedArtifact
from model_service.contracts.scheduling import (
    SHARED_STORAGE_PROVIDER,
    InvalidScheduleRequestError,
    PipelineScheduleRequest,
    PreparedInvocation,
    ProviderFinishFailureError,
    ProviderSuccess,
    SubmissionIdentity,
)
from model_service.directories import (
    check_free_directory,
    make_shared_directory,
    remove_directory,
)
from model_service.providers.shared_storage.access import (
    ATTEMPTS_DIR,
    SharedStorageAccess,
    SharedStorageAccessFactory,
    SharedStorageContext,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from model_service.contracts.json_values import JsonValue
    from model_service.contracts.scheduling import (
        BeforeMutation,
        ProviderFinishOutcome,
    )


class SharedStorageProviderAdapter(ProviderAdapter):
    """Scheduler adapter for runs whose inputs and outputs are on shared storage."""

    name = SHARED_STORAGE_PROVIDER

    def __init__(self, shared_storage: SharedStorageAccessFactory) -> None:
        """Keep the shared-storage access that checks requested roots.

        Args:
            shared_storage: The shared-storage access factory.
        """
        self._shared_storage = shared_storage

    def identify(self, request: PipelineScheduleRequest) -> SubmissionIdentity:
        """Identify a submission by its idempotency key and a fingerprint of the request.

        The fingerprint hashes the canonical JSON of the pipeline, body and
        requested timeout, so reusing a key for a different request is
        detected.

        Args:
            request: The schedule request.

        Returns:
            The submission identity.

        Raises:
            InvalidScheduleRequestError: If the idempotency key is missing or the
                request holds values JSON cannot encode.
        """
        if not request.idempotency_key:
            raise InvalidScheduleRequestError("scheduling requires an idempotency key")
        try:
            canonical = json.dumps(
                {
                    "pipeline_id": request.pipeline_id,
                    "body": request.body,
                    "requested_timeout_seconds": request.requested_timeout_seconds,
                },
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        except (TypeError, ValueError) as error:
            raise InvalidScheduleRequestError(
                "schedule request must contain JSON-compatible values"
            ) from error
        return SubmissionIdentity(
            provider=self.name,
            key=request.idempotency_key,
            fingerprint=hashlib.sha256(canonical).hexdigest(),
        )

    async def prepare(
        self, request: PipelineScheduleRequest, deadline_at: datetime
    ) -> PreparedInvocation:
        """Check the request's access and shared inputs.

        The invocation keeps the caller's parameters: the scheduler resolves
        the pipeline with them and checks the inputs against it.

        Args:
            request: The schedule request; its body is a `RunRequest`.
            deadline_at: When the execution must finish; validation runs as of just
                before it.

        Returns:
            The invocation, naming every setting it runs with, and the root and
            a fresh attempts directory name as protected context.

        Raises:
            InvalidScheduleRequestError: If the body is invalid, input access is
                not shared storage, a shared input is not a regular file below
                an allowed root, or the output directory is a file or has entries.
        """
        try:
            body = RunRequest.model_validate(request.body)
        except ValidationError as error:
            raise InvalidScheduleRequestError(
                "schedule request body is invalid"
            ) from error
        invocation = body.invocation(deadline_at)
        try:
            access = await self._shared_storage.create(invocation, ExecutionContext())
            for name, value in invocation.inputs.items():
                if isinstance(value, SharedPathInput):
                    access.input_path(name)
            # The run writes below the attempt's prefix; `finish` then renames
            # the directory here, so the runner's own check never sees this path.
            if invocation.output_dir is not None:
                check_free_directory(access.output_dir(invocation.output_dir))
            root = self._shared_storage.root(invocation.input_access.state)
        except InvalidInvocation as error:
            raise InvalidScheduleRequestError(str(error)) from error
        return PreparedInvocation(
            invocation=invocation,
            protected_context=SharedStorageContext(
                root=str(root), attempts=uuid4().hex
            ).model_dump(),
        )

    async def finish(
        self,
        protected_context: dict[str, JsonValue],
        outcome: ProviderFinishOutcome,
        *,
        before_mutation: BeforeMutation,
    ) -> RunResult | None:
        """Move the accepted output directory to its requested path and remove the attempts.

        A retry after the move finds the files in place.

        Args:
            protected_context: The execution's shared-storage root and attempts group.
            outcome: The processing outcome.
            before_mutation: Unused; nothing outside shared storage changes.

        Returns:
            On success, the result with the requested paths; otherwise None.

        Raises:
            ProviderFinishFailureError: The directory could not be moved: not
                retryable if the destination is a file or has entries, or the
                files are at neither place, else retryable.
        """
        del before_mutation
        stored = SharedStorageContext.model_validate(protected_context)
        root = stored.root
        attempts = Path(root, ATTEMPTS_DIR, stored.attempts)
        result = None
        if isinstance(outcome, ProviderSuccess):
            try:
                outputs = await asyncio.to_thread(
                    _move_outputs, Path(root), attempts, outcome.result.outputs
                )
            except (OSError, InvalidInvocation) as error:
                # A file or entries at the destination, or files at neither
                # place, do not change on a retry.
                final = isinstance(error, FileNotFoundError) or (
                    isinstance(error, OSError)
                    and error.errno in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR)
                )
                raise ProviderFinishFailureError(
                    code="output_unavailable",
                    safe_message=(
                        "the output path is a file or has entries, or the result is gone; "
                        "retrying will not help"
                        if final
                        else "could not move the result to its output path"
                    ),
                    retryable=not final,
                ) from error
            result = RunResult(outputs)
        await asyncio.to_thread(remove_directory, attempts)
        return result


def _move_outputs(
    root: Path, attempts: Path, outputs: Mapping[str, SharedArtifact]
) -> dict[str, SharedArtifact]:
    """Rename an attempt's output directory to its requested path under the root.

    Blocking file work, so the caller runs it in a thread.

    Args:
        root: The caller's shared storage root.
        attempts: The execution's attempts directory.
        outputs: The run's outputs, all files of one directory.

    Returns:
        The outputs, with their files in the requested directory.

    Raises:
        OSError: The directory could not be moved, or is gone from the attempt
            without its files at the destination.
        InvalidInvocation: The requested path leaves the root.
    """
    if not outputs:
        return {}
    (source,) = {Path(output.path).parent for output in outputs.values()}
    # Drop the attempt's own directory from the relative path.
    relative = source.relative_to(attempts).parts[1:]
    destination = SharedStorageAccess(root, {}).output_dir("/".join(relative))
    if source.exists():
        make_shared_directory(destination.parent)
        os.rename(source, destination)
    moved = {
        name: replace(output, path=str(destination / Path(output.path).name))
        for name, output in outputs.items()
    }
    for output in moved.values():
        if not Path(output.path).is_file():
            raise FileNotFoundError(output.path)
    return moved
