"""The production control plane Uvicorn imports, with every provider wired in.

Uvicorn configures logging before importing it, from `log-config.json` in
control_plane/ (`--log-config`): JSON lines on stdout, each with its request
id. Executions live in PostgreSQL; pipeline runs and route health go to Ray
Serve over one HTTP client.
"""

import httpx

from model_service.composition.catalog import SECTIONS
from model_service.control_plane.app_factory import build_control_plane
from model_service.control_plane.catalog_mount import MountedCatalog
from model_service.control_plane.scheduler.settings import SchedulerSettings
from model_service.control_plane.scheduler.store.postgres.storage import (
    PostgresStorage,
)
from model_service.http.contribution import ControlPlaneContribution
from model_service.providers.empaia import control_plane as empaia
from model_service.providers.empaia.settings import EmpaiaSettings
from model_service.providers.shared_storage import control_plane as shared_storage
from model_service.registry import default_registry


settings = SchedulerSettings()
mounted = MountedCatalog(settings.model_catalog_dir, SECTIONS)
app = build_control_plane(
    settings,
    storage=PostgresStorage(
        settings.database_url, pool_size=settings.database_pool_size
    ),
    client=httpx.AsyncClient(),
    mounted=mounted,
    contributions=[
        ControlPlaneContribution(shared_storage.adapter(settings.shared_storage_roots)),
        empaia.contribution(
            lambda: mounted.resolved,
            EmpaiaSettings(),
            default_registry(),
            poll_seconds=settings.catalog_reload_seconds,
        ),
    ],
)
