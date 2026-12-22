"""Publisher: carries a stored output into EMPAIA via prepare, then commit."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import Field

from components._kinds.component import Component
from components._kinds.options import Options
from components._kinds.slot import Slot


if TYPE_CHECKING:
    from pathlib import Path

    from components._kinds.empaia import EmpaiaJobGateway
    from components._kinds.problems import Problem
    from components._kinds.values import Value


type Commit = Callable[[], Awaitable[None]]
"""A prepared publication: everything is checked, only the write remains."""


class PublisherOptions(Options):
    """Options every publisher has.

    Attributes:
        type: The EAD output type, from the pipeline's `providers.empaia`.
    """

    type: str = Field(
        description="The EAD output type to publish as, one of those the publisher lists."
    )


@dataclass(frozen=True)
class EmpaiaOutput:
    """One output of an EMPAIA app, as a publisher sees it.

    Attributes:
        name: The EAD io key, the pipeline output's name.
        slide: The io key of the app's `wsi` input, which the output
            references; every app has one.
        namespace: The app's EAD namespace, which prefixes the class values
            the output names.
    """

    name: str
    slide: str
    namespace: str

    def class_value(self, key: str) -> str:
        """The class value of one of the app's EAD classes.

        Args:
            key: The class's key in the EAD's `classes`.

        Returns:
            The fully qualified class value.
        """
        return f"{self.namespace}.classes.{key}"


class Publisher(Component):
    """Publishes a stored output of one data format as an EMPAIA output type.

    The pipeline's `providers.empaia` names the EAD type of each output; the
    publisher that reads the value type the output writes and emits that type
    is picked.

    Attributes:
        reads_type: The name of the value type of the output it publishes; the
            output's file is in that type's data format.
        emits: The EAD types it can publish as.
    """

    kind: ClassVar[str] = "publisher"
    folder: ClassVar[str] = "providers/empaia/publishers"
    Options: ClassVar[type[Options]] = PublisherOptions
    reads_type: ClassVar[str]
    emits: ClassVar[frozenset[str]]
    options: PublisherOptions

    @abstractmethod
    def io_fragment(self, item: EmpaiaOutput) -> dict[str, Any]:
        """The EAD `io` entry of the output.

        Args:
            item: The output.

        Returns:
            The entry, e.g. `{"type": "continuous_pixelmap", ...}`.
        """

    def check(self, value: Value) -> Problem | None:
        """Check, at load, that what the output writes fits the EAD type.

        Args:
            value: The value the output writes, every size the catalog knows.

        Returns:
            What doesn't fit, or None.
        """
        return None

    def classes(self) -> dict[str, dict[str, str]]:
        """The EAD `classes` the output's values name, by key.

        Returns:
            Each class's EAD entry, e.g. `{"tumor": {"name": "Tumor"}}`.
        """
        return {}

    @abstractmethod
    async def prepare(
        self,
        gateway: EmpaiaJobGateway,
        item: EmpaiaOutput,
        artifact: Path,
        media_type: str,
    ) -> Commit:
        """Read and check everything, and write nothing.

        Args:
            gateway: The job's gateway; read now, written on commit.
            item: The output.
            artifact: The stored output.
            media_type: Its stored media type.

        Returns:
            The commit that writes it.

        Raises:
            EmpaiaGatewayError: With a safe message, if it cannot be published.
        """


EMPAIA_OUTPUTS: Slot[Publisher] = Slot("EMPAIA provider settings", "outputs", Publisher)
Publisher.slots = (EMPAIA_OUTPUTS,)
