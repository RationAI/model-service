"""The run's value store: inputs and step values, each released after its last reader."""

from __future__ import annotations

import logging
from contextlib import ExitStack
from typing import TYPE_CHECKING, Self

from components import Others
from model_service.catalog.pipelines.steps import split_reads


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from types import TracebackType

    from components import Items
    from model_service.catalog.pipelines.inputs import PipelineInput
    from model_service.catalog.pipelines.steps import Reads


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
        try:
            items = opened.enter_context(declared.read(path, name))
        except BaseException:
            opened.close()
            raise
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

    def bind(self, reads: Reads) -> Others:
        """The values of the arguments a step reads.

        Args:
            reads: Each argument to the key of its value, or the keys of a list.

        Returns:
            Each argument's value, or list of values, to look up by kind.
        """
        singles, lists = split_reads(reads)
        return Others(
            {name: self.read(key) for name, key in singles.items()},
            {
                name: tuple(
                    items for k in keys if (items := self._values[k]) is not None
                )
                for name, keys in lists.items()
            },
        )

    def drop(self, *keys: str) -> None:
        """Release values; one that fails to release is logged, not raised.

        Args:
            keys: The values to release; those already dropped are skipped.
        """
        for key in keys:
            self._values.pop(key, None)
            release = self._releases.pop(key, None)
            if release is None:
                continue
            try:
                release()
            except Exception:
                logger.exception("value %s failed to release", key)
