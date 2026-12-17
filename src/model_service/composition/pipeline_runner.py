"""The pipeline-runner Serve application the chart deploys, with every provider's input access."""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.pipeline_runner.serve import runner_app
from model_service.providers.empaia import runner as empaia
from model_service.providers.empaia.settings import EmpaiaSettings
from model_service.providers.shared_storage import runner as shared_storage
from model_service.registry import default_registry


if TYPE_CHECKING:
    from model_service.contracts.input_access import InputAccessFactory
    from model_service.contracts.invocation import InputAccessKind
    from model_service.pipeline_runner.settings import ReplicaSettings


def access(settings: ReplicaSettings) -> dict[InputAccessKind, InputAccessFactory]:
    """Every provider's input access, by the kind each serves.

    Args:
        settings: The replica's settings.

    Returns:
        Access factory by input access kind.

    Raises:
        pydantic.ValidationError: If the `EMPAIA_*` settings are invalid.
    """
    return {
        **shared_storage.input_access(settings.shared_storage_roots),
        **empaia.input_access(EmpaiaSettings(), default_registry()),
    }


app = runner_app(access)
