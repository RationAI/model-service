"""Load a catalog as the deployment does: with every provider's `providers:` section."""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service import catalog
from model_service.composition.catalog import SECTIONS


if TYPE_CHECKING:
    from pathlib import Path

    from model_service.catalog import Catalog
    from model_service.registry import Registry


def load_catalog(
    root: Path,
    environment: Path | None = None,
    *,
    registry: Registry | None = None,
) -> Catalog:
    """`model_service.catalog.load_catalog` with every provider's section.

    Args:
        root: The catalog directory.
        environment: The folder of the environment whose patches to apply;
            None for the base files alone.
        registry: The components documents may name; this repo's by default.

    Returns:
        The resolved catalog.

    Raises:
        CatalogInvalid: With every error found, in the standard format.
    """
    return catalog.load_catalog(root, environment, registry=registry, sections=SECTIONS)
