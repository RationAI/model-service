"""Pipeline-runner log lines are JSON naming the execution they work for."""

from __future__ import annotations

import json
import logging
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from model_service.catalog.pipelines import resolve_run
from model_service.contracts.invocation import (
    ExecutionContext,
    InputAccessContext,
    Invocation,
    SharedPathInput,
)
from model_service.contracts.pipeline_http import PipelineRunRequest
from model_service.pipeline_runner.logs import configure_replica_logging
from model_service.pipeline_runner.replica import PipelineReplica
from model_service.pipeline_runner.settings import ReplicaSettings
from model_service.providers.shared_storage.runner import input_access
from tests.components.helpers import FakeHandle, brightness, fake_slide
from tests.support.catalogs import load_catalog
from tests.support.log_capture import capture_logs
from tests.support.pipeline_catalog import REGISTRY, model_file, write


class ReplicaLogTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_runs_log_lines_name_its_execution(self) -> None:
        stream = capture_logs(self, configure_replica_logging)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write(root / "catalog", "models/m1.yaml", model_file())
            write(
                root / "catalog",
                "pipelines/a1.yaml",
                """
                inputs: {slide: {type: slide}}
                steps:
                  - foreach: {step: tiles, from: {slide: slide}, tile_size: 64, mpp: 0.5}
                    do: [{model: m1}]
                    combine: {step: stitch}
                    publish: heatmap
                """,
            )
            resolved = resolve_run(
                load_catalog(root / "catalog", registry=REGISTRY), "a1"
            )
            fake_slide(root / "slide.tiff")

            def logged(tile: np.ndarray) -> np.ndarray:
                logging.getLogger("model_service.tests.probe").info("halfway")
                return brightness(tile)

            handle = FakeHandle(logged, resolved.model_digests["m1"])
            replica = PipelineReplica(
                ReplicaSettings(shared_storage_roots=(root,)),
                access=input_access((root,)),
                models=lambda _id, _digest: handle,
            )
            await replica.run(
                PipelineRunRequest(
                    Invocation(
                        inputs={"slide": SharedPathInput("slide.tiff")},
                        parameters=None,
                        input_access=InputAccessContext(
                            "shared_storage", {"root": str(root)}
                        ),
                        deadline_at=datetime.now(UTC) + timedelta(minutes=1),
                    ),
                    resolved.document,
                    ExecutionContext(
                        processing_attempt_id="attempt",
                        protected_context={"root": str(root), "attempts": "execution"},
                        execution_id="e-1",
                    ),
                )
            )

        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertIn(
            ("halfway", "e-1"),
            [(record["message"], record.get("execution_id")) for record in records],
        )
