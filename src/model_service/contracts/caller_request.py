"""A request to run a pipeline: inputs, their access, parameters and output path."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from model_service.contracts.invocation import (
    SHARED_STORAGE,
    Deadline,
    InputAccessContext,
    Invocation,
    RunInput,
)
from model_service.contracts.json_values import JsonObject


class SharedStorageAccess(BaseModel):
    """Inputs read from, and outputs written to, a shared-storage root.

    Attributes:
        kind: Always `shared_storage`, the only access a caller can ask for.
        state: The root, as `{"root": ...}`; the runner checks it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["shared_storage"]
    state: JsonObject


class RunRequest(BaseModel):
    """Inputs and their access, parameters, and an optional output directory.

    Attributes:
        inputs: The pipeline's inputs, by name.
        input_access: How the runner reaches them.
        parameters: Parameter values that differ from the pipeline's defaults;
            see its parameters for the names, types and limits.
        output_dir: The directory, relative to the root, that gets one file per
            published value, `<name>.<extension>`. It must not exist or be empty.
            Left out, `<pipeline id>-<execution id>`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    inputs: Annotated[dict[str, RunInput], Field(strict=True)]
    input_access: SharedStorageAccess
    parameters: Annotated[
        JsonObject | None,
        Field(
            description="Parameter values that differ from the pipeline's "
            "defaults, by name; GET /v1/pipelines gives each pipeline's "
            "parameters with their schemas."
        ),
    ] = None
    output_dir: Annotated[str, Field(strict=True, min_length=1)] | None = None

    def invocation(self, deadline_at: Deadline) -> Invocation:
        """Build the invocation of this request; each attempt applies its parameters.

        Args:
            deadline_at: When the execution must finish.

        Returns:
            The invocation.
        """
        return Invocation(
            inputs=self.inputs,
            parameters=self.parameters,
            input_access=InputAccessContext(
                kind=SHARED_STORAGE, state=dict(self.input_access.state)
            ),
            deadline_at=deadline_at,
            output_dir=self.output_dir,
        )
