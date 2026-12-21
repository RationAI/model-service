"""All-or-nothing output, written into a staging directory and committed.

The staging directory is hidden next to the destination and holds every
published value of the run, one file each. Committing is one rename of the
directory onto the destination, on one file system, so a reader sees all the
files or none. The directory is removed on exit, success or not.
"""

from __future__ import annotations

import os
import shutil
from typing import TYPE_CHECKING, Self
from uuid import uuid4

from components import InvalidInvocation
from model_service.directories import check_free_directory, make_shared_directory


if TYPE_CHECKING:
    from pathlib import Path
    from types import TracebackType


class Staging:
    """The staging directory of one run's output files."""

    def __init__(self, destination: Path) -> None:
        """Plan the staging directory.

        Args:
            destination: The directory the output files end up in.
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

    def path(self, file_name: str) -> Path:
        """Where a published value is written before it is committed.

        Args:
            file_name: The file's name.

        Returns:
            A path in the staging directory.
        """
        return self._dir / file_name

    def commit(self) -> Path:
        """Move the staging directory to the destination.

        Returns:
            The destination directory.

        Raises:
            OSError: If the move failed, e.g. the destination got a file
                meanwhile; the destination is as it was.
        """
        os.rename(self._dir, self._destination)
        return self._destination


# Most file systems cap a file name at 255 bytes.
_NAME_MAX = 255


def _staging_name(destination: Path) -> str:
    """A fresh name for the hidden staging directory of `destination`.

    Args:
        destination: The output's destination directory.

    Returns:
        The directory name, unique per call.
    """
    return f".{destination.name}.{uuid4().hex}.partial"


def check_destination(destination: Path) -> None:
    """Refuse a destination the staging can't write next to or replace.

    Args:
        destination: The directory the output is written to.

    Raises:
        InvalidInvocation: If it exists and is a file or a directory with
            entries, has too long a name to stage, or has a file where a
            folder should be.
    """
    check_free_directory(destination)
    if len(os.fsencode(_staging_name(destination))) > _NAME_MAX:
        raise InvalidInvocation(
            f"output directory name is too long: {destination.name}"
        )
    ancestor = destination.parent
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise InvalidInvocation(
            f"output directory {destination}: {ancestor} is not a directory"
        )
