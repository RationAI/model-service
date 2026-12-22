"""Check shared-storage root allowlisting, path containment and attempt isolation."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from components import InvalidInvocation
from model_service.contracts.invocation import (
    ExecutionContext,
    InputAccessContext,
    Invocation,
    SharedPathInput,
)
from model_service.contracts.result import RunResult, SharedArtifact
from model_service.contracts.scheduling import (
    ExecutionError,
    ProviderFailure,
    ProviderFinishFailureError,
    ProviderSuccess,
)
from model_service.providers.shared_storage.access import SharedStorageAccessFactory
from model_service.providers.shared_storage.adapter import SharedStorageProviderAdapter


if TYPE_CHECKING:
    from model_service.contracts.json_values import JsonValue


def invocation(state: dict[str, JsonValue], **inputs: str) -> Invocation:
    return Invocation(
        inputs={name: SharedPathInput(path) for name, path in inputs.items()},
        parameters=None,
        input_access=InputAccessContext("shared_storage", state),
        deadline_at=datetime.now(UTC) + timedelta(minutes=1),
    )


def shared(root: str | Path, **inputs: str) -> Invocation:
    return invocation({"root": str(root)}, **inputs)


class SharedStorageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._directory = TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.allowed = Path(self._directory.name) / "allowed"
        self.outside = Path(self._directory.name) / "outside"
        (self.allowed / "project").mkdir(parents=True)
        self.outside.mkdir()
        (self.allowed / "project" / "slide.tiff").write_bytes(b"slide")
        (self.outside / "secret.tiff").write_bytes(b"secret")
        self.adapter = SharedStorageAccessFactory([self.allowed])

    async def test_allowed_root_and_its_subdirectories_are_accepted(self) -> None:
        for root, path in (
            (self.allowed, "project/slide.tiff"),
            (self.allowed / "project", "slide.tiff"),
        ):
            with self.subTest(root=root):
                access = await self.adapter.create(
                    shared(root, slide=path), ExecutionContext()
                )
                self.assertEqual(
                    access.input_path("slide"),
                    (self.allowed / "project" / "slide.tiff").resolve(),
                )

    async def test_roots_outside_the_allowlist_are_rejected(self) -> None:
        cases = {
            "outside": self.outside,
            "parent": self.allowed.parent,
            "dot-dot": self.allowed / ".." / "outside",
        }
        for name, root in cases.items():
            with (
                self.subTest(name),
                self.assertRaisesRegex(InvalidInvocation, "not allowed"),
            ):
                await self.adapter.create(shared(root), ExecutionContext())

    async def test_symlinked_root_into_a_forbidden_tree_is_rejected(self) -> None:
        link = self.allowed / "link"
        link.symlink_to(self.outside, target_is_directory=True)
        with self.assertRaisesRegex(InvalidInvocation, "not allowed"):
            await self.adapter.create(shared(link), ExecutionContext())

    async def test_empty_allowlist_rejects_every_root(self) -> None:
        with self.assertRaisesRegex(InvalidInvocation, "not allowed"):
            await SharedStorageAccessFactory([]).create(
                shared(self.allowed), ExecutionContext()
            )

    async def test_missing_or_file_roots_are_rejected(self) -> None:
        for root in (self.allowed / "missing", self.allowed / "project" / "slide.tiff"):
            with self.subTest(root=root), self.assertRaises(InvalidInvocation):
                await self.adapter.create(shared(root), ExecutionContext())

    async def test_state_must_contain_only_a_non_empty_string_root(self) -> None:
        states: list[dict[str, JsonValue]] = [
            {},
            {"root": None},
            {"root": True},
            {"root": 1},
            {"root": ""},
            {"root": str(self.allowed), "credential": "secret"},
            {"root": str(self.allowed), "processing_attempt_id": "caller-attempt"},
        ]
        for state in states:
            with self.subTest(state=state), self.assertRaises(InvalidInvocation):
                await self.adapter.create(invocation(state), ExecutionContext())

    async def test_input_paths_cannot_escape_the_root(self) -> None:
        (self.allowed / "project" / "escape.tiff").symlink_to(
            self.outside / "secret.tiff"
        )
        (self.allowed / "project" / "loop.tiff").symlink_to("loop.tiff")
        (self.allowed / "project" / "folder").mkdir()
        for path in (
            "../outside/secret.tiff",
            "/etc/passwd",
            "a/./b",
            "a//b",
            "back\\slash",
            "escape.tiff",
            "folder",
            "missing.tiff",
            "loop.tiff",
        ):
            access = await self.adapter.create(
                shared(self.allowed / "project", slide=path), ExecutionContext()
            )
            with self.subTest(path=path), self.assertRaises(InvalidInvocation):
                access.input_path("slide")

    async def test_provider_inputs_are_not_shared_paths(self) -> None:
        access = await self.adapter.create(shared(self.allowed), ExecutionContext())
        with self.assertRaisesRegex(InvalidInvocation, "not a shared path"):
            access.input_path("slide")

    async def test_attempt_outputs_are_isolated_per_attempt(
        self,
    ) -> None:
        async def access(attempt: str | None):  # type: ignore[no-untyped-def]
            return await self.adapter.create(
                shared(self.allowed),
                ExecutionContext(
                    processing_attempt_id=attempt,
                    protected_context={
                        "root": str(self.allowed),
                        "attempts": "execution",
                    },
                ),
            )

        old = (await access("old")).output_dir("outputs/run")
        new = (await access("new")).output_dir("outputs/run")
        self.assertNotEqual(old, new)
        self.assertTrue(old.is_relative_to(self.allowed.resolve()))
        self.assertTrue(new.is_relative_to(self.allowed.resolve()))
        new.mkdir(parents=True)
        (new / "heatmap.npz").write_bytes(b"accepted")
        old.mkdir(parents=True)
        (old / "heatmap.npz").write_bytes(b"late old attempt")
        self.assertEqual((new / "heatmap.npz").read_bytes(), b"accepted")
        with self.assertRaises(InvalidInvocation):
            (await access("new")).output_dir("../escape.tiff")
        self.assertEqual(
            (await access(None)).output_dir("outputs/run"),
            self.allowed.resolve() / "outputs" / "run",
        )

    async def test_finish_renames_the_accepted_directory_and_removes_every_attempt(
        self,
    ) -> None:
        context: dict[str, JsonValue] = {
            "root": str(self.allowed.resolve()),
            "attempts": "execution",
        }

        async def write(attempt: str) -> dict[str, SharedArtifact]:
            directory = (
                await self.adapter.create(
                    shared(self.allowed),
                    ExecutionContext(attempt, protected_context=context),
                )
            ).output_dir("outputs/run")
            directory.mkdir(parents=True)
            for name in ("heatmap.npz", "peak.json"):
                (directory / name).write_bytes(attempt.encode())
            return {
                "heatmap": SharedArtifact(str(directory / "heatmap.npz")),
                "peak": SharedArtifact(str(directory / "peak.json")),
            }

        await write("failed")
        success = ProviderSuccess(RunResult(await write("accepted")))
        finish = SharedStorageProviderAdapter(self.adapter).finish

        async def noop() -> None:
            return None

        moved = await finish(context, success, before_mutation=noop)
        # A retry after the move finds the files already in place.
        retried = await finish(context, success, before_mutation=noop)

        root = self.allowed.resolve()
        final = root / "outputs" / "run"
        # Only the slide and the accepted files remain; every attempt is gone.
        kept = [
            root / "project" / "slide.tiff",
            final / "heatmap.npz",
            final / "peak.json",
        ]
        self.assertEqual(
            moved,
            RunResult(
                {
                    "heatmap": SharedArtifact(str(final / "heatmap.npz")),
                    "peak": SharedArtifact(str(final / "peak.json")),
                }
            ),
        )
        self.assertEqual(retried, moved)
        self.assertEqual((final / "peak.json").read_bytes(), b"accepted")
        self.assertCountEqual([p for p in root.rglob("*") if p.is_file()], kept)

        # A run that published nothing has no directory to move.
        nothing = await finish(
            context, ProviderSuccess(RunResult({})), before_mutation=noop
        )
        self.assertEqual(nothing, RunResult({}))

        await write("failed-again")
        failure = ProviderFailure(ExecutionError("failed", "failed"))
        self.assertIsNone(await finish(context, failure, before_mutation=noop))
        self.assertCountEqual([p for p in root.rglob("*") if p.is_file()], kept)

    async def test_finish_does_not_retry_into_a_taken_destination(
        self,
    ) -> None:
        context: dict[str, JsonValue] = {
            "root": str(self.allowed.resolve()),
            "attempts": "execution",
        }
        access = await self.adapter.create(
            shared(self.allowed),
            ExecutionContext("accepted", protected_context=context),
        )
        directory = access.output_dir("outputs/run")
        directory.mkdir(parents=True)
        (directory / "heatmap.npz").write_bytes(b"accepted")
        taken = self.allowed.resolve() / "outputs" / "run"
        taken.mkdir(parents=True)
        (taken / "other.txt").write_bytes(b"someone else's")
        success = ProviderSuccess(
            RunResult({"heatmap": SharedArtifact(str(directory / "heatmap.npz"))})
        )

        async def noop() -> None:
            return None

        finish = SharedStorageProviderAdapter(self.adapter).finish
        with self.assertRaises(ProviderFinishFailureError) as raised:
            await finish(context, success, before_mutation=noop)
        self.assertFalse(raised.exception.retryable)

        (taken / "other.txt").unlink()
        taken.rmdir()
        taken.write_bytes(b"a file")
        with self.assertRaises(ProviderFinishFailureError) as raised:
            await finish(context, success, before_mutation=noop)
        self.assertFalse(raised.exception.retryable)
