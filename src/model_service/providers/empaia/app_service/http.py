"""The App Service over HTTP through the EMPAIA SDK, with safe failure classes.

One method per SDK call family (`EmpaiaGateway`); converters and publishers
turn inputs and outputs into these calls. Writes run a durable guard first and
mark outcomes that may have applied as unknown.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientResponseError, ContentTypeError
from rationai.empaia import Client
from rationai.empaia.typing import pixelmaps

from components import EmpaiaGatewayError
from model_service.providers.empaia.app_service.gateway import (
    EmpaiaGateway,
    EmpaiaJobContext,
    JobMode,
)


logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from rationai.empaia.typing import SlideInfo
    from rationai.empaia.utils.scalar_output import PixelmapTileSet

    from model_service.contracts.json_values import JsonValue
    from model_service.providers.empaia.app_service.gateway import (
        EmpaiaGatewayFactory,
        MutationGuard,
    )
    from model_service.providers.empaia.settings import EmpaiaSettings


async def _read_only() -> None:
    """Refuse a write on a gateway no one installed a mutation guard on."""
    raise RuntimeError("gateway opened read-only")


class HttpEmpaiaGateway(EmpaiaGateway):
    """Access one EMPAIA job through the SDK client."""

    def __init__(
        self,
        api_url: str,
        job_id: str,
        credential: str,
        *,
        timeout: float | None = None,
        slide_root: Path | None = None,
    ) -> None:
        """Require complete connection settings and build the job's clients.

        Args:
            api_url: The App Service URL of the job.
            job_id: The EMPAIA job ID.
            credential: The job's token.
            timeout: Total seconds per request; None keeps aiohttp's default.
            slide_root: Where the slide volume is mounted; None offers no
                direct access.

        Raises:
            EmpaiaGatewayError: If `api_url`, `job_id` or `credential` is empty, or
                `api_url` has a path; not retryable.
        """
        if not api_url or not job_id or not credential:
            raise EmpaiaGatewayError(
                "EMPAIA connection settings are incomplete",
                retryable=False,
            )
        # The SDK requests absolute paths, which would drop any path of the URL.
        if urlsplit(api_url).path.strip("/"):
            raise EmpaiaGatewayError(
                "EMPAIA api_url must be an origin without a path",
                retryable=False,
            )
        self._job_id = job_id
        self._slide_root = slide_root
        self._client = Client(api_url, job_id, credential, timeout=timeout)
        self._before_mutation: MutationGuard = _read_only

    @property
    def job_id(self) -> str:
        """The EMPAIA job, which creates the outputs."""
        return self._job_id

    def set_before_mutation(self, callback: MutationGuard) -> None:
        """Install the async durable-claim guard used immediately before each external mutation.

        Args:
            callback: Awaited before each external write.
        """
        self._before_mutation = callback

    async def get_configuration(self) -> dict[str, JsonValue]:
        """GET the job configuration, rejecting overlapping global/customer keys.

        Returns:
            The global and customer configuration, merged.

        Raises:
            EmpaiaGatewayError: Not retryable if the sections share a key;
                otherwise as `_call` classifies a failed request.
        """
        configuration = await self._call(self._client.get_configuration())
        if configuration.global_.keys() & configuration.customer.keys():
            raise EmpaiaGatewayError.invalid(
                "EMPAIA configuration contains ambiguous values"
            )
        return configuration.global_ | configuration.customer

    async def get_mode(self) -> JobMode:
        """Fetch how the job was started.

        Returns:
            The job's mode.

        Raises:
            EmpaiaGatewayError: Not retryable if the reply has no known mode;
                otherwise as `_call` classifies a failed request.
        """
        mode = await self._call(self._client.get_mode())
        return JobMode(mode.value)

    async def get_input_data(self, name: str) -> JsonValue:
        """GET the job's named input as the App Service gives it.

        Args:
            name: The EMPAIA input key.

        Returns:
            The decoded input data.

        Raises:
            EmpaiaGatewayError: As `_call` classifies a failed request.
        """
        return await self._call(self._client.get_input_data(name))

    async def slide_path(self, name: str) -> Path | None:
        """Ask the SDK where the slide service stores the named slide.

        Args:
            name: The EMPAIA input key.

        Returns:
            The file's real path, or None if the slide service offers no
            direct access to it or names a file outside the slide volume.

        Raises:
            EmpaiaGatewayError: As `_call` classifies a failed request.
        """
        path = await self._call(self._client.get_wsi_path(name))
        if path is None or self._slide_root is None or not path.is_absolute():
            return None
        # Links resolved first: the job may read its slide, not any file the
        # App Service names.
        real = path.resolve()
        return real if real.is_relative_to(self._slide_root.resolve()) else None

    async def post_output(self, name: str, body: Any) -> None:
        """POST the guarded output body.

        Args:
            name: The EMPAIA output key.
            body: The SDK's request model of the output.

        Raises:
            EmpaiaGatewayError: As `_call` classifies a failed request as a mutation.
        """
        await self._mutate(lambda: self._client.post_output(name, body))

    async def finalize(self) -> None:
        """PUT the guarded successful job-finalization request.

        Raises:
            EmpaiaGatewayError: As `_call` classifies a failed request as a mutation.
        """
        await self._mutate(self._client.put_finalize)

    async def report_progress(self, fraction: float) -> None:
        """PUT the job's progress.

        Args:
            fraction: Share of the work done, from 0 to 1.

        Raises:
            EmpaiaGatewayError: As `_call` classifies a failed request.
        """
        await self._call(self._client.put_progress(fraction))

    async def report_failure(self, message: str) -> None:
        """PUT a guarded failure request with the safe user message truncated to 255 characters.

        Args:
            message: The safe message to report.

        Raises:
            EmpaiaGatewayError: As `_call` classifies a failed request as a mutation.
        """
        await self._mutate(lambda: self._client.put_failure(message[:255]))

    async def close(self) -> None:
        """Close the gateway's HTTP client and release its network resources."""
        await self._client.close()

    async def slide_info(self, name: str) -> SlideInfo:
        """Fetch the slide with every level's downsample factor, as pixelmap tiles need.

        Args:
            name: The EMPAIA input key of the slide.

        Returns:
            The job's slide input.

        Raises:
            EmpaiaGatewayError: As `_call` classifies a failed request.
        """
        return await self._call(self._client.get_input(name))

    async def publish_pixelmap(
        self,
        name: str,
        slide_id: str,
        tile_sets: tuple[PixelmapTileSet, ...],
        channel_classes: tuple[str, ...],
    ) -> None:
        """Create the pixelmap and upload its levels.

        Args:
            name: The EMPAIA output key, also the pixelmap's name.
            slide_id: The slide the pixelmap belongs to.
            tile_sets: The pyramid levels to upload.
            channel_classes: The class value of each channel, in channel order;
                empty for none.

        Raises:
            EmpaiaGatewayError: Not retryable with an unknown outcome if the SDK
                gives up on a tile or cannot write its storage directly; otherwise
                as `_call` classifies a failed request as a mutation.
        """
        mapping = [
            pixelmaps.NumberClassMapping(number_value=index, class_value=value)
            for index, value in enumerate(channel_classes)
        ]

        async def upload() -> str:
            try:
                return await self._client.upload_pixelmap_pyramid(
                    key=name,
                    name=name,
                    wsi_id=slide_id,
                    tile_sets=tile_sets,
                    channel_class_mapping=mapping or None,
                )
            except (ClientError, TimeoutError):
                raise  # for _call to classify
            except (RuntimeError, OSError) as error:
                # The SDK gave up on a tile after its own retries, or could not
                # write its storage directly; the pixelmap exists.
                raise EmpaiaGatewayError(
                    "EMPAIA pixelmap upload failed",
                    retryable=False,
                    outcome_unknown=True,
                ) from error

        await self._mutate(upload)

    async def _mutate[T](self, write: Callable[[], Awaitable[T]]) -> T:
        """Await the guard, then start and await the SDK write as a mutation.

        The write is created only after the guard returns, so a refusing guard
        leaves no SDK call behind.

        Args:
            write: Starts the SDK call.

        Returns:
            The call's result.

        Raises:
            EmpaiaGatewayError: As `_call` classifies a failed request as a mutation.
        """
        await self._before_mutation()
        return await self._call(write(), mutation=True)

    async def _call[T](self, operation: Awaitable[T], *, mutation: bool = False) -> T:
        """Await an SDK call, translating failures without exposing upstream details.

        A resent PUT can misclass a landed write; see docs/architecture/empaia.md.

        Args:
            operation: The SDK call.
            mutation: Whether the call writes; a failure that may have applied it is
                marked `outcome_unknown`.

        Returns:
            The call's result.

        Raises:
            EmpaiaGatewayError: Retryable on a 429, a 5xx, a connection error or a
                timeout; not retryable on a 401 or 403 (rejected credential), another
                HTTP error, or a response that is not JSON or not the expected shape.
                A failed mutation's outcome is unknown, except after a 429 or another
                4xx.
        """
        try:
            return await operation
        except (
            ClientError,
            TimeoutError,
            ValueError,
            TypeError,
            AttributeError,
        ) as error:
            failure = _failure(error, mutation=mutation)
            logger.warning(
                "EMPAIA job %s: %s; %s: %.500s",
                self._job_id,
                failure.safe_message,
                type(error).__name__,
                error,
                exc_info=True,
            )
            raise failure from error


def _failure(error: Exception, *, mutation: bool) -> EmpaiaGatewayError:
    """Classify a failed SDK call; a rejected request names its call and status.

    Args:
        error: What the SDK call raised.
        mutation: Whether the call writes.

    Returns:
        The gateway error, with a message safe to show the job's user.
    """
    if isinstance(error, ContentTypeError | ValueError | TypeError | AttributeError):
        # Not JSON, or not the shape the SDK's models require. The SDK reads
        # the direct-access reply with `dict.get`, so a non-object reply
        # raises AttributeError.
        return EmpaiaGatewayError(
            "EMPAIA AppService returned an invalid response",
            retryable=False,
            outcome_unknown=mutation,
        )
    if not isinstance(error, ClientResponseError):
        # A connection error or a timeout.
        return EmpaiaGatewayError(
            "EMPAIA AppService is temporarily unavailable",
            retryable=True,
            outcome_unknown=mutation,
        )
    call = f"{error.status} on {error.request_info.method} {_route(error.request_info.url.path)}"
    if error.status == 429 or error.status >= 500:
        return EmpaiaGatewayError(
            f"EMPAIA AppService is temporarily unavailable ({call})",
            retryable=True,
            # A 429 refused the request; a 5xx may have applied it.
            outcome_unknown=mutation and error.status != 429,
        )
    if error.status in {401, 403}:
        return EmpaiaGatewayError.invalid(
            f"EMPAIA rejected the job credential ({call})"
        )
    return EmpaiaGatewayError.invalid(
        f"EMPAIA rejected the application request ({call})"
    )


def _route(path: str) -> str:
    """The part of an App Service path after the job ID, e.g. `outputs/heatmap`."""
    parts = path.strip("/").split("/")
    # /v3/<job>/... and /v3/rationai/<job>/...
    skip = 3 if len(parts) > 2 and parts[1] == "rationai" else 2
    return "/".join(parts[skip:]) or path


def http_gateway_factory(settings: EmpaiaSettings) -> EmpaiaGatewayFactory:
    """Build the gateway factory of a deployment, configured once from its settings.

    Args:
        settings: Supplies the App Service timeout.

    Returns:
        A factory creating one `HttpEmpaiaGateway` per job.
    """

    def create(context: EmpaiaJobContext) -> HttpEmpaiaGateway:
        """Create the SDK-backed gateway for one EMPAIA job.

        Args:
            context: The job's App Service URL, id and credential.

        Returns:
            The gateway.
        """
        return HttpEmpaiaGateway(
            context.api_url,
            context.job_id,
            context.credential,
            timeout=settings.app_service_timeout_seconds,
            slide_root=settings.slide_root,
        )

    return create
