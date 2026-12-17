"""What a provider adds to the control plane: its scheduler adapter, routes and background work.

The composition root (model_service/composition/) builds one per provider and
hands them to `build_control_plane`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from fastapi import APIRouter

    from model_service.contracts.provider import ProviderAdapter
    from model_service.contracts.scheduling import Scheduler


type RouteFactory = Callable[[Scheduler], APIRouter]


@dataclass(frozen=True, slots=True)
class ControlPlaneContribution:
    """What a provider adds to the control plane.

    Attributes:
        adapter: Its scheduler adapter.
        routes: Its routes, if any.
        background: Work that runs while the control plane serves, cancelled when it
            stops.
    """

    adapter: ProviderAdapter
    routes: RouteFactory | None = None
    # Runs while the control plane serves and is cancelled when it stops.
    background: Callable[[], Coroutine[None, None, None]] | None = None
