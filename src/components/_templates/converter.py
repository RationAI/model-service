"""The `my_component` converter: an EMPAIA `<EAD type>` input as a run input.

Copy to `src/components/providers/empaia/converters/<name>.py` and
replace `my_component`, `MyComponent` and the placeholders in <angle brackets>.
Add example data for the EAD type to `EXAMPLE_INPUTS` in
`tests/components/helpers/empaia.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from components import EmpaiaInput, InputConverter


if TYPE_CHECKING:
    from pathlib import Path

    from components import EmpaiaJobGateway


class MyComponent(InputConverter):
    """<One sentence: which EMPAIA input it converts, into what>.

    `inputs: {<input>: {type: string}}` under `providers.empaia`.
    """

    name = "my_component"
    ead_type = "string"

    def io_fragment(self, item: EmpaiaInput) -> dict[str, Any]:
        """The EAD `io` entry of the input.

        Args:
            item: The input.

        Returns:
            The entry.
        """
        return {"type": self.ead_type}

    async def materialize(
        self, gateway: EmpaiaJobGateway, item: EmpaiaInput, directory: Path
    ) -> Path:
        """Write the job's input into a file in `directory`.

        Args:
            gateway: The job's gateway; only read through it.
            item: The input.
            directory: An empty directory for the file.

        Returns:
            The file.
        """
        path = directory / "value.txt"
        path.write_text(str(await gateway.get_input_data(item.name)))
        return path
