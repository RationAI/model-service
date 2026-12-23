"""Loader: fetches weights to a local path."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar

from components._kinds.component import Component
from components._kinds.slot import Slot


if TYPE_CHECKING:
    from pathlib import Path


class Loader(Component):
    """Fetches a model's weights (an MLflow artifact, a Hugging Face repo, ...).

    Used under a model's `loader:`.
    """

    kind: ClassVar[str] = "loader"
    folder: ClassVar[str] = "loaders"

    @abstractmethod
    def fetch(self, cache_dir: Path) -> Path:
        """Make the weights available locally.

        Args:
            cache_dir: A directory the loader may download into and reuse.

        Returns:
            The local path of the weights (a file or a directory).
        """

    @abstractmethod
    def revision(self) -> str:
        """Name the exact weights this loader fetches, for `describe()`.

        After `fetch` it may also name what was fetched, e.g. a checksum of
        the downloaded file.

        Returns:
            A pinned reference: an artifact URI, a repo revision, a path.
        """


LOADER: Slot[Loader] = Slot("model", "loader", Loader)
Loader.slots = (LOADER,)
