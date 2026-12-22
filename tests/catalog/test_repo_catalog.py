"""The repo's `catalog/` loads for the base files and every environment's patches.

This runs every load-time check the control plane runs, through the same loader and
component registry, and lists every mistake in the standard format:
`uv run pytest tests/catalog`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from model_service.catalog import (
    CatalogInvalid,
    environments,
)
from model_service.providers.empaia.ead.apps import pipeline_apps
from tests.support.catalogs import load_catalog
from tests.support.paths import CATALOG, ENVIRONMENTS


if TYPE_CHECKING:
    from pathlib import Path


every_environment = pytest.mark.parametrize(
    "environment",
    [None, *environments(ENVIRONMENTS)],
    ids=lambda e: "base" if e is None else e.name,
)


@every_environment
def test_the_catalog_loads(environment: Path | None) -> None:
    errors = ""
    try:
        load_catalog(CATALOG, environment)
    except CatalogInvalid as invalid:
        errors = str(invalid)
    if errors:
        pytest.fail(f"\n{errors}", pytrace=False)


@every_environment
def test_every_exposed_pipeline_yields_a_valid_app(environment: Path | None) -> None:
    # Building an app checks its EAD and viewer settings against their schemas.
    pipeline_apps(load_catalog(CATALOG, environment))
