"""`wsi`: the job's slide, linked from the installation's slide volume."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from components import EmpaiaGatewayError, EmpaiaInput, InputConverter


if TYPE_CHECKING:
    from pathlib import Path

    from components import EmpaiaJobGateway


class Wsi(InputConverter):
    """A slide input: the file it is stored as, linked under its own name.

    The SDK names the file on the slide volume, which model-service mounts
    where the installation's slide service does. A MIRAX `.mrxs` comes with
    its data directory. A slide without a path, or with one outside the slide
    volume, is refused: model-service does not download slides.
    """

    name = "wsi"
    ead_type = "wsi"

    def io_fragment(self, item: EmpaiaInput) -> dict[str, Any]:
        """Declare a slide.

        Args:
            item: The input.

        Returns:
            `{"type": "wsi"}`.
        """
        return {"type": "wsi"}

    async def materialize(
        self, gateway: EmpaiaJobGateway, item: EmpaiaInput, directory: Path
    ) -> Path:
        """Link the slide's file into `directory`.

        Args:
            gateway: The job's gateway.
            item: The input.
            directory: Where to link it.

        Returns:
            The link.

        Raises:
            EmpaiaGatewayError: Not retryable if the slide is not on the slide
                volume; retryable if the file is missing or linking fails.
        """
        source = await gateway.slide_path(item.name)
        if source is None:
            raise EmpaiaGatewayError.invalid(
                "EMPAIA slide is not on the slide volume model-service reads"
            )
        return link_slide(source, directory)


def link_slide(source: Path, directory: Path) -> Path:
    """Link the shared file into `directory` under its own name and return the link.

    The name is kept because slide readers pick the format by extension, and a
    MIRAX `.mrxs` file is linked together with its same-named data directory.

    Args:
        source: The shared file.
        directory: The existing directory to link into.

    Returns:
        The link to the file.

    Raises:
        EmpaiaGatewayError: Not retryable if a MIRAX data directory is a link,
            which could lead off the slide volume; retryable if the file is
            missing or linking fails.
    """
    companion = source.with_suffix("")
    is_mirax = source.suffix.lower() == ".mrxs"
    if is_mirax and companion.is_symlink():
        raise EmpaiaGatewayError.invalid(
            "EMPAIA slide's MIRAX data directory is a link"
        )
    try:
        if not source.is_file():
            raise EmpaiaGatewayError(
                "EMPAIA input is unavailable on shared storage", retryable=True
            )
        link = directory / source.name
        link.symlink_to(source)
        if is_mirax and companion.is_dir():
            (directory / companion.name).symlink_to(companion, target_is_directory=True)
        return link
    except OSError as error:
        raise EmpaiaGatewayError(
            "EMPAIA input could not be linked from shared storage", retryable=True
        ) from error
