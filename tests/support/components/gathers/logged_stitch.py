from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import Field

from components import Options
from components.gathers.stitch import Stitch


if TYPE_CHECKING:
    from components import Grid, Items, Producer, Value


class LoggedStitchOptions(Options):
    log: str = Field("", description="A file to append `<tag> <event>` lines to.")
    tag: str = Field("stitch", description="What the lines call this gather.")


class LoggedStitch(Stitch):
    """Test gather: `stitch` that logs when it opens, closes and is released."""

    name = "logged_stitch"
    Options = LoggedStitchOptions
    options: LoggedStitchOptions

    def _note(self, event: str) -> None:
        if self.options.log:
            with Path(self.options.log).open("a") as log:
                log.write(f"{self.options.tag} {event}\n")

    def open(self, grid: Grid, value: Value, producer: Producer | None) -> None:
        """Open the stitch and log it."""
        super().open(grid, value, producer)
        self._note("open")

    def close(self) -> Items:
        """Close the stitch and log it."""
        result = super().close()
        self._note("close")
        return result

    def release(self) -> None:
        """Release the stitch's map and log it."""
        super().release()
        self._note("release")
