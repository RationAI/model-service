"""All-or-nothing output, written into a staging directory and committed.

The staging directory is hidden next to the destination, so moving the file
into place is one rename on one file system. The directory is removed on
exit, success or not.
"""

from __future__ import annotations

import os
import shutil
from typing import TYPE_CHECKING, Self
from uuid import uuid4

from components import InvalidInvocation
from model_service.directories import make_shared_directory


if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path
    from types import TracebackType


class Staging:
    """The staging directory of one run's output."""

    def __init__(self, destination: Path) -> None:
        """Plan the staging directory.

        Args:
            destination: The path the output ends up at.
        """
        self._destination = destination
        self._dir = destination.parent / _staging_name(destination)

    def __enter__(self) -> Self:
        """Create the staging directory (and missing destination folders).

        Returns:
            The staging.
        """
        # Open to all users, like every directory the control plane may have to remove.
        make_shared_directory(self._dir)
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Remove the staging directory and whatever is left in it.

        Args:
            kind: The exception type, if the block raised.
            error: The exception, if the block raised.
            traceback: Its traceback.
        """
        shutil.rmtree(self._dir, ignore_errors=True)

    def path(self, extension: str) -> Path:
        """Where the output is written before it is committed.

        Args:
            extension: The format's file extension, without the dot.

        Returns:
            A path in the staging directory.
        """
        return self._dir / f"output.{extension}"

    def commit(self, artifact: Path) -> Path:
        """Move the artifact to the destination, replacing what is there.

        Args:
            artifact: The file written at `path(...)`.

        Returns:
            The destination path.

        Raises:
            RuntimeError: If the artifact is not a regular file in the staging
                directory.
            OSError: If the move failed; the destination is as it was.
        """
        if not artifact.is_file() or artifact.parent != self._dir:
            raise RuntimeError("the output wrote no file in its work directory")
        destination = self._destination
        if destination.is_dir():
            raise IsADirectoryError(f"{destination} is a directory")
        os.replace(artifact, destination)
        return destination


# Most file systems cap a file name at 255 bytes.
_NAME_MAX = 255


def _staging_name(destination: Path) -> str:
    """A fresh name for the hidden staging directory of `destination`.

    Args:
        destination: The output's destination path.

    Returns:
        The directory name, unique per call.
    """
    return f".{destination.name}.{uuid4().hex}.partial"


def check_destination(destination: Path, inputs: Collection[Path]) -> None:
    """Refuse a destination the staging can't write next to or replace.

    Args:
        destination: The path the output is written to.
        inputs: The run's input paths.

    Raises:
        InvalidInvocation: If the path is one of the inputs, an existing
            directory, too long a name to stage, or has a file where a folder
            should be.
    """
    if destination.resolve() in {path.resolve() for path in inputs}:
        raise InvalidInvocation("output must not replace an input")
    if destination.is_dir():
        raise InvalidInvocation(
            f"output path {destination} is a directory; give a file path"
        )
    if len(os.fsencode(_staging_name(destination))) > _NAME_MAX:
        raise InvalidInvocation(f"output file name is too long: {destination.name}")
    ancestor = destination.parent
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise InvalidInvocation(
            f"output path {destination}: {ancestor} is not a directory"
        )
