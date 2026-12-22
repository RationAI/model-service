"""The run's value store: inputs and step values, each released after its last reader."""

from __future__ import annotations

import logging
from contextlib import ExitStack
from typing import TYPE_CHECKING, Self

from components import Others


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path
    from types import TracebackType

    from components import Items
    from model_service.catalog.pipelines.inputs import PipelineInput


logger = logging.getLogger(__name__)


class Store:
    """Values by key: an input's name, or the key of the step that gives it.

    Use it as a context manager: leaving it releases what is left, so a failed
    or cancelled run leaves no open slide and no temporary file behind. A value
    is `None` where an optional input was not given.
    """

    def __init__(self) -> None:
        """Start empty."""
        self._values: dict[str, Items | None] = {}
        self._releases: dict[str, Callable[[], None]] = {}

    def __enter__(self) -> Self:
        """Start the store's lifetime."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Release every value still held."""
        self.drop(*reversed(self._values))

    def open_input(self, name: str, declared: PipelineInput, path: Path | None) -> None:
        """Read an input into the store.

        Args:
            name: The input's name, which is its key.
            declared: The input's declaration, which says how to read it.
            path: Its local path; None if the run was not given it.

        Raises:
            InvalidInvocation: The file is not usable as its type.
        """
        if path is None:
            self._values[name] = None
            return
        opened = ExitStack()
        items = opened.enter_context(declared.read(path, name))
        self.put(name, items, opened.close)

    def put(
        self, key: str, items: Items, release: Callable[[], None] | None = None
    ) -> None:
        """Hold a value.

        Args:
            key: Where it is read.
            items: The value.
            release: Frees what backs it, called once when it is dropped.
        """
        self._values[key] = items
        if release is not None:
            self._releases[key] = release

    def read(self, key: str) -> Items | None:
        """A value held.

        Args:
            key: Where it is.

        Returns:
            The value; None for an optional input that was not given.
        """
        return self._values[key]

    def bind(
        self, reads: Mapping[str, str], read_lists: Mapping[str, tuple[str, ...]]
    ) -> Others:
        """The values of the arguments a step reads.

        Args:
            reads: Each single argument to the key of its value.
            read_lists: Each list argument to the keys of its values.

        Returns:
            Each argument's value, or list of values, to look up by kind.
        """
        return Others(
            {name: self.read(key) for name, key in reads.items()},
            {
                name: tuple(self._held(key) for key in keys)
                for name, keys in read_lists.items()
            },
        )

    def _held(self, key: str) -> Items:
        """A value a list argument reads, which cannot be a missing input.

        Args:
            key: Where it is.

        Returns:
            The value.
        """
        items = self._values[key]
        assert items is not None
        return items

    def drop(self, *keys: str) -> None:
        """Release values; one that fails to release is logged, not raised.

        Args:
            keys: The values to release; those already dropped are skipped.
        """
        for key in keys:
            self._values.pop(key, None)
            release = self._releases.pop(key, None)
            if release is not None:
                release_logged(key, release)


def release_logged(name: str, release: Callable[[], None]) -> None:
    """Release something, logging what fails instead of raising it.

    Args:
        name: What it is, for the log.
        release: Frees it.
    """
    try:
        release()
    except Exception:
        logger.exception("%s failed to release", name)
