from __future__ import annotations

from typing import TYPE_CHECKING, Any

from components import EmpaiaInput, InputConverter


if TYPE_CHECKING:
    from pathlib import Path


class Text(InputConverter):
    """Test converter: an EMPAIA string input, written to a file."""

    name = "text"
    ead_type = "string"

    def io_fragment(self, item: EmpaiaInput) -> dict[str, Any]:
        """Declare a string input."""
        return {"type": "string"}

    async def materialize(
        self, gateway: Any, item: EmpaiaInput, directory: Path
    ) -> Path:
        """Write the value as a string."""
        path = directory / "value.txt"
        path.write_text(str(await gateway.get_input_data(item.name)))
        return path
