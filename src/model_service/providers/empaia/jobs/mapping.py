"""How an EMPAIA job maps onto what it runs: its configuration and its inputs."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Never

from components import EmpaiaGatewayError
from model_service.contracts.scheduling import (
    InvalidScheduleRequestError,
    SchedulingUnavailableError,
)
from model_service.providers.empaia.ead.vocabulary import VIEWER_CONFIG_KEY


if TYPE_CHECKING:
    from collections.abc import Collection

    from model_service.contracts.json_values import JsonValue


logger = logging.getLogger(__name__)


def configured_parameters(
    known: Collection[str],
    runs: str,
    configuration: dict[str, JsonValue],
    job_id: str,
) -> dict[str, JsonValue]:
    """Take the parameters of a job's app configuration that what it runs has.

    Installation admins may configure an app with keys meant for something
    else; unknown names are logged and ignored. The viewer's configuration is
    expected and meant for the case browser.

    Args:
        known: The parameter names of the pipeline.
        runs: What the job runs, for the log, e.g. `pipeline prostate-heatmap`.
        configuration: The app configuration EMPAIA gave the job.
        job_id: The job, for the log.

    Returns:
        The known parameters, as given.
    """
    if ignored := sorted(configuration.keys() - set(known) - {VIEWER_CONFIG_KEY}):
        logger.warning(
            "EMPAIA job %s: ignoring configuration keys the %s does not take: %s",
            job_id,
            runs,
            ", ".join(ignored),
        )
    return {k: v for k, v in configuration.items() if k in known}


def raise_preparation_error(error: EmpaiaGatewayError) -> Never:
    """Map a gateway error to the scheduler's admission errors.

    Args:
        error: The gateway error.

    Raises:
        SchedulingUnavailableError: If the error is retryable.
        InvalidScheduleRequestError: Otherwise.
    """
    if error.retryable:
        raise SchedulingUnavailableError(error.safe_message) from error
    raise InvalidScheduleRequestError(error.safe_message) from error
