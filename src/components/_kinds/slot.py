"""Slot: one place in catalog files where components of one kind can be named."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from components._kinds.component import Component


@dataclass(frozen=True)
class Slot[K: Component]:
    """One key of a catalog document that takes components of one kind.

    Each kind's module defines its slots beside the kind, so a slot holds the
    kind itself: a registry lookup in `PRE` checks it and gives a `Transform`.

    Attributes:
        document: The kind of document, e.g. `model` or `pipeline`.
        key: The YAML key, e.g. `runtime` or `steps`.
        kind: The kind base class whose components it takes; for a slot
            that takes several kinds, their common base.
        what: How errors name what it takes when `kind` alone does not, e.g.
            `transform, split or gather`.
    """

    document: str
    key: str
    kind: type[K]
    what: str = ""

    @property
    def noun(self) -> str:
        """What the slot takes, for messages: `what`, or the kind's name."""
        return self.what or self.kind.kind

    def __str__(self) -> str:
        """Render as the YAML key a reader would look for, e.g. `post:`."""
        return f"`{self.key}:`"
