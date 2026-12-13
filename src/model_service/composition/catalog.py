"""Every provider's `providers:` section of a pipeline file.

The control plane and the docs generator pass `SECTIONS` to
`model_service.catalog.load_catalog`, which alone knows no provider, so a
`providers:` key would be an error there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from model_service.providers.empaia.section import EMPAIA


if TYPE_CHECKING:
    from collections.abc import Sequence

    from model_service.catalog.pipelines.section import PipelineSection


SECTIONS: Sequence[PipelineSection[Any]] = (EMPAIA,)
"""The keys a pipeline's `providers:` may hold, one per provider that offers pipelines."""
