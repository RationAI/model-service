"""Standalone parameters: pipeline parameters the user fills in per EMPAIA job.

An app lists them under `modes.standalone.parameters`. Each is declared in
the EAD as a primitive input of the parameter's type, and its value is read
from the job when the job is admitted.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from components import EmpaiaGatewayError, PrimitiveType


if TYPE_CHECKING:
    from pydantic import JsonValue

    from components import EmpaiaJobGateway


# The EMPAIA primitive of each JSON Schema type a parameter may have.
PRIMITIVES = {
    "boolean": PrimitiveType.BOOL,
    "integer": PrimitiveType.INTEGER,
    "number": PrimitiveType.FLOAT,
    "string": PrimitiveType.STRING,
}


def primitive_of(schema: dict[str, Any]) -> PrimitiveType | None:
    """The EMPAIA primitive a parameter is offered as.

    Args:
        schema: The parameter's JSON Schema.

    Returns:
        The primitive, or None for a parameter that is not one plain scalar.
    """
    return PRIMITIVES.get(schema.get("type", ""))


def parameter_fragment(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    """The EAD `io` entry of a standalone parameter: a primitive of its type.

    Args:
        name: The parameter.
        schema: The parameter's JSON Schema (its `type` and `description`).

    Returns:
        The primitive entry with the parameter's description.

    Raises:
        ValueError: If the parameter is not one plain scalar.
    """
    primitive = primitive_of(schema)
    if primitive is None:
        raise ValueError(f"parameter {name!r} is not a bool, number or string")
    return {"type": str(primitive), "description": schema["description"]}


async def read_parameter(gateway: EmpaiaJobGateway, name: str) -> JsonValue:
    """Read the value the user gave a standalone parameter.

    Args:
        gateway: The job's gateway.
        name: The parameter, its EAD io key.

    Returns:
        The primitive's value.

    Raises:
        EmpaiaGatewayError: Not retryable if the input is not a primitive.
    """
    value = await gateway.get_input_data(name)
    if not isinstance(value, dict) or value.get("type") not in PrimitiveType:
        raise EmpaiaGatewayError.invalid(f"EMPAIA input {name!r} is not a primitive")
    return value.get("value")
