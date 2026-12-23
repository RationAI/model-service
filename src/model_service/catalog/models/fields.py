"""The plain (non-component) blocks of a model file, besides `input:` and `output:`."""

from __future__ import annotations

from typing import Any

from pydantic import Field, model_validator

from model_service.catalog.models.block import Block
from model_service.catalog.models.inputs import Input
from model_service.catalog.models.outputs import Output


class Batching(Block):
    """How requests are batched for the runtime.

    Attributes:
        max_size: The largest batch.
        wait_s: How long a batch waits to fill.
    """

    max_size: int = Field(
        gt=0, description="The largest batch the runtime gets.", strict=True
    )
    wait_s: float = Field(ge=0, description="Seconds a batch waits to fill up.")


class Resources(Block):
    """What one replica reserves.

    Attributes:
        gpus: GPUs (fractions share one).
        cpus: CPUs.
        memory_gib: Memory in GiB.
    """

    gpus: float = Field(0, ge=0, description="GPUs per replica; 0.5 shares one.")
    cpus: float = Field(1, gt=0, description="CPUs per replica.")
    memory_gib: float = Field(gt=0, description="Memory per replica in GiB.")


class Serving(Block):
    """Scaling and queue limits; left out, they follow from `batching.max_size`.

    Attributes:
        min_replicas: Replicas kept when idle.
        max_replicas: Most replicas.
        target_ongoing_requests: Requests per replica the autoscaler aims at.
        max_ongoing_requests: Requests one replica takes at once.
        max_queued_requests: Requests queued before callers are refused.
        downscale_delay_s: Idle seconds before the autoscaler removes a replica.
    """

    min_replicas: int = Field(
        0, ge=0, description="Replicas kept when idle.", strict=True
    )
    max_replicas: int = Field(4, ge=1, description="The most replicas.", strict=True)
    target_ongoing_requests: int | None = Field(
        None,
        gt=0,
        description="Requests per replica the autoscaler aims at; half a batch.",
        strict=True,
    )
    max_ongoing_requests: int | None = Field(
        None,
        gt=0,
        description="Requests one replica takes at once; two batches.",
        strict=True,
    )
    max_queued_requests: int | None = Field(
        None,
        gt=0,
        description="Requests queued before callers are refused; sixteen batches.",
        strict=True,
    )
    downscale_delay_s: float | None = Field(
        None,
        ge=0,
        description=(
            "Seconds of low load before the autoscaler removes a replica; Ray "
            "Serve's default (600) when left out."
        ),
    )

    @model_validator(mode="after")
    def _replicas_in_order(self) -> Serving:
        """Refuse more replicas kept idle than allowed at all.

        Returns:
            The serving block.

        Raises:
            ValueError: If `min_replicas` is above `max_replicas`.
        """
        if self.min_replicas > self.max_replicas:
            raise ValueError(
                f"min_replicas ({self.min_replicas}) must not exceed "
                f"max_replicas ({self.max_replicas})"
            )
        return self


class Fields(Block):
    """Every top-level key of a model file.

    The component keys are resolved through the registry; here they are only
    listed so a misspelt key names every key that fits.

    Attributes:
        loader: The loader that fetches the weights.
        runtime: The runtime.
        pre: Transforms before the runtime, per tile.
        post: Transforms after the runtime, per tile.
        input: What the model takes: a value type, dtype, shape and resolution.
        output: What the model returns.
        batching: How requests are batched.
        resources: What a replica reserves.
        serving: Scaling and queue limits.
    """

    loader: Any = Field(description="A loader: `{use: mlflow, uri: …}`.")
    runtime: Any = Field(description="A runtime: `{use: onnx, …}`.")
    pre: Any = Field(
        None, description="Transforms run on each tile before the runtime."
    )
    post: Any = Field(
        None, description="Transforms run on each output after the runtime."
    )
    input: Input = Field(
        description=(
            "`{type: image, shape: [3, 512, 512], mpp: 0.468}`: the value type, "
            "dtype, shape and resolution the model takes."
        )
    )
    output: Output = Field(
        description=(
            "`{type: scores, shape: [1, 1, 1], …}` or "
            "`{type: embedding, summaries: […]}`."
        )
    )
    batching: Batching = Field(description="`{max_size: …, wait_s: …}`.")
    resources: Resources = Field(description="`{gpus: …, cpus: …, memory_gib: …}`.")
    serving: Serving = Field(
        default_factory=Serving, description="Scaling and queue limits."
    )
