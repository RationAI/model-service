"""What a value type declares, and the versioned vendor media type of its file format.

A format's media type is `application/vnd.rationai.<type name>+<container>;
version=N`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from pathlib import Path

    from components import Items, Value


class ValueTypeError(ValueError):
    """A value type that is unknown."""


class UnsupportedFormat(ValueError):
    """A stored output whose media type or version this reader does not know."""


def normalised(value: str) -> str:
    """A media type with the whitespace around its parameters removed.

    Args:
        value: E.g. `application/x; version=1`.

    Returns:
        E.g. `application/x;version=1`.
    """
    return ";".join(part.strip() for part in value.split(";"))


@dataclass(frozen=True)
class Format:
    """A data format's declaration: what callers learn without opening its module.

    Attributes:
        name: The format's name, e.g. `score_grid`.
        version: The layout version; a layout change bumps it.
        extension: The file name suffix, without the dot.
        type_name: Its name in the media type, e.g. `score-grid`.
        container: The media type's suffix, e.g. `npz` or `hdf5`.
    """

    name: str
    version: int
    extension: str
    type_name: str
    container: str

    @property
    def media_type(self) -> str:
        """The versioned vendor media type outputs of this format are stored with."""
        return (
            f"application/vnd.rationai.{self.type_name}+{self.container}; "
            f"version={self.version}"
        )

    def require(self, given: str) -> None:
        """Refuse a media type other than this format's own version.

        Args:
            given: The stored output's media type.

        Raises:
            UnsupportedFormat: If `given` is not `media_type`.
        """
        if normalised(given) != normalised(self.media_type):
            raise UnsupportedFormat(
                f"cannot read `{given}`; this reader knows {self.media_type}"
            )


@dataclass(frozen=True)
class ValueType:
    """A value type's declaration.

    Attributes:
        description: One sentence on what the data is.
        format: The data format a value of this type is stored in, or None
            if it has no file form.
        writer: Writes one item of this type in its `format`, or None if a
            pipeline never ends in it.
        input: The value a run input of this type is, or None if a run cannot
            take one: only types with a reader can be declared under a
            pipeline's `inputs:`.
        read: Opens a run input of this type, given its local path and its
            name for error messages, as the one item steps read; leaving the
            block closes it. Set with `input`.
        name: The name `Value.type` carries, e.g. `scores`: the name of the
            declaring module, filled in by the scan, so no two types share one.
        module: The module that declares it, filled in by the scan; its
            docstring is the format's reference page.
    """

    description: str
    format: Format | None = None
    writer: Callable[[Path, Items], None] | None = None
    input: Value | None = None
    read: Callable[[Path, str], AbstractContextManager[Items]] | None = None
    name: str = field(default="", compare=False)
    module: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        """Refuse an input without a reader or a reader without an input.

        Raises:
            ValueError: If only one of `input` and `read` is set.
        """
        if (self.input is None) != (self.read is None):
            raise ValueError("`input` and `read` are set together")
