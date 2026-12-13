"""`create_app` with idle fakes for the parts a test does not exercise."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from model_service.control_plane import app_factory
from model_service.control_plane.catalog_mount import CatalogState, CatalogStatus
from model_service.control_plane.health import DeploymentState, DeploymentStatus


if TYPE_CHECKING:
    from collections.abc import Callable

    from fastapi import FastAPI

    from model_service.catalog import Catalog


class IdleRunner:
    """A synchronous runner no test run reaches."""

    async def run(self, pipeline_id: str, request: object) -> None:
        raise AssertionError(pipeline_id)


class ReadyDeployments:
    """Ray Serve exposing every route."""

    async def check(self) -> DeploymentStatus:
        return DeploymentStatus(DeploymentState.READY)


def create_app(
    scheduler: object, *, catalog: Callable[[], Catalog], **overrides: Any
) -> FastAPI:
    """Build the control plane; `overrides` replace the idle fakes."""
    options: dict[str, Any] = {
        "pipeline_runner": IdleRunner(),
        "deployment_health": ReadyDeployments(),
        "catalog_status": lambda: CatalogStatus(CatalogState.LOADED),
        "catalog_watcher_stopped": lambda: False,
        **overrides,
    }
    return app_factory.create_app(scheduler, catalog=catalog, **options)  # type: ignore[arg-type]
