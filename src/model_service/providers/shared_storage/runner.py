"""What the shared-storage provider gives the pipeline runner: shared-storage access below the allowed roots."""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.contracts.invocation import SHARED_STORAGE
from model_service.providers.shared_storage.access import SharedStorageAccessFactory


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from model_service.contracts.input_access import InputAccessFactory
    from model_service.contracts.invocation import InputAccessKind


def input_access(roots: Iterable[Path]) -> Mapping[InputAccessKind, InputAccessFactory]:
    """Give the pipeline runner shared-storage access below the allowed roots.

    Args:
        roots: The shared-storage roots requests may name.

    Returns:
        The shared-storage adapter, keyed by `SHARED_STORAGE`.
    """
    return {SHARED_STORAGE: SharedStorageAccessFactory(roots)}
