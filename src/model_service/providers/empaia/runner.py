"""What EMPAIA gives the pipeline runner: access to a job's inputs through the App Service.

The runner loads this module, so it imports no control-plane code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.providers.empaia.app_service.gateway import INPUT_ACCESS_KIND
from model_service.providers.empaia.app_service.http import http_gateway_factory
from model_service.providers.empaia.jobs.inputs import EmpaiaInputAccessFactory


if TYPE_CHECKING:
    from collections.abc import Mapping

    from model_service.contracts.input_access import InputAccessFactory
    from model_service.contracts.invocation import InputAccessKind
    from model_service.providers.empaia.settings import EmpaiaSettings
    from model_service.registry import Registry


def input_access(
    settings: EmpaiaSettings, registry: Registry
) -> Mapping[InputAccessKind, InputAccessFactory]:
    """Give the pipeline runner access to EMPAIA job inputs through the App Service.

    Args:
        settings: The `EMPAIA_*` settings.
        registry: The components that convert job inputs.

    Returns:
        The EMPAIA input access adapter, keyed by `INPUT_ACCESS_KIND`.
    """
    return {
        INPUT_ACCESS_KIND: EmpaiaInputAccessFactory(
            http_gateway_factory(settings), settings.workspace_root, registry
        )
    }
