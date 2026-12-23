"""What the shared-storage provider adds to the control plane: its scheduler adapter.

The control plane's public pipeline routes submit these jobs, so it adds no
routes or background work.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.providers.shared_storage.access import SharedStorageAccessFactory
from model_service.providers.shared_storage.adapter import SharedStorageProviderAdapter


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


def adapter(roots: Iterable[Path]) -> SharedStorageProviderAdapter:
    """The shared-storage scheduler adapter.

    Args:
        roots: The shared-storage roots requests may name.

    Returns:
        The adapter.
    """
    return SharedStorageProviderAdapter(SharedStorageAccessFactory(roots))
