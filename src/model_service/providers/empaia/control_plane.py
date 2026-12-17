"""What EMPAIA adds to the control plane: JES's routes, the job adapter and app registration.

Apps, with their preprocessing triggers, are registered for the pipelines
with a `providers.empaia` section. Its settings come from `EMPAIA_*`
(`EmpaiaSettings`). The pipeline runner's side is runner.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.http.contribution import ControlPlaneContribution
from model_service.providers.empaia.app_service.http import http_gateway_factory
from model_service.providers.empaia.credentials import (
    ClientCredentials,
    NoCredentials,
)
from model_service.providers.empaia.ead.apps import CatalogApps
from model_service.providers.empaia.jobs.adapter import EmpaiaProviderAdapter
from model_service.providers.empaia.jobs.routes import create_router
from model_service.providers.empaia.registration import (
    Marketplace,
    register_as_apps_change,
)
from model_service.providers.empaia.triggers import PreprocessingTriggers


if TYPE_CHECKING:
    from collections.abc import Callable

    from model_service.catalog import Catalog
    from model_service.providers.empaia.credentials import OutgoingCredentials
    from model_service.providers.empaia.settings import EmpaiaSettings
    from model_service.registry import Registry


def contribution(
    catalog: Callable[[], Catalog],
    settings: EmpaiaSettings,
    registry: Registry,
    *,
    poll_seconds: float,
) -> ControlPlaneContribution:
    """Contribute the EMPAIA scheduler adapter, JES routes and app registration.

    Apps come from the deployed pipelines with `providers.empaia`, and are
    registered again whenever a catalog reload changes them; admission reads
    the catalog in use. Registration runs in the background, and only when a
    marketplace is configured, so the control plane serves while the
    marketplace is down; it aligns the preprocessing triggers too when a
    Medical Data Service is configured, then deletes the apps it owns that no
    pipeline has.

    Args:
        catalog: Gives the deployed models and pipelines.
        settings: The `EMPAIA_*` settings.
        registry: The components that publish job outputs.
        poll_seconds: Seconds between looks at the catalog for changed apps.

    Returns:
        the control plane contribution.

    Raises:
        jsonschema.ValidationError: If a generated EAD of the catalog in use
            fails the EAD v3 schema.
    """
    apps = CatalogApps(catalog)
    credentials = _credentials(settings)
    marketplace = _marketplace(settings, credentials)
    triggers = _triggers(settings, credentials)

    async def register() -> None:
        """Keep the apps registered, when a marketplace is configured.

        It runs with no apps too, so removed apps and their triggers go.
        """
        if marketplace is not None:
            await register_as_apps_change(
                marketplace, apps.current, triggers, poll_seconds=poll_seconds
            )

    return ControlPlaneContribution(
        adapter=EmpaiaProviderAdapter(
            http_gateway_factory(settings),
            allowed_api_urls=settings.api_urls,
            registry=registry,
            workspace_root=settings.workspace_root,
            catalog=catalog,
        ),
        routes=create_router,
        # In the background: the control plane serves while the marketplace is down.
        background=register,
    )


def _credentials(settings: EmpaiaSettings) -> OutgoingCredentials:
    """Build the credentials model-service registers apps and triggers with.

    Args:
        settings: The EMPAIA settings.

    Returns:
        Client credentials when an identity provider is set, otherwise none.
    """
    target = settings.marketplace
    if target is None or target.client is None:
        return NoCredentials()
    return ClientCredentials(
        target.client.idp_url,
        target.client.client_id,
        target.client.client_secret.get_secret_value(),
    )


def _marketplace(
    settings: EmpaiaSettings, credentials: OutgoingCredentials
) -> Marketplace | None:
    """Build the marketplace client the settings describe.

    Args:
        settings: The EMPAIA settings.
        credentials: Supplies the `Authorization` header.

    Returns:
        The marketplace, or None without a marketplace URL and organization ID.
    """
    target = settings.marketplace
    if target is None:
        return None
    return Marketplace(
        target.url,
        target.organization_id,
        target.jes_target,
        credentials,
        timeout=settings.app_service_timeout_seconds,
    )


def _triggers(
    settings: EmpaiaSettings, credentials: OutgoingCredentials
) -> PreprocessingTriggers | None:
    """Build the preprocessing trigger client the settings describe.

    Triggers it creates are owned by `model-service:<jes_target>`.

    Args:
        settings: The EMPAIA settings.
        credentials: Supplies the `Authorization` header.

    Returns:
        The triggers, or None without a Medical Data Service URL.
    """
    target = settings.marketplace
    if target is None or target.mds_url is None:
        return None
    return PreprocessingTriggers(
        target.mds_url,
        f"model-service:{target.jes_target}",
        credentials,
        timeout=settings.app_service_timeout_seconds,
    )
