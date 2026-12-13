"""The JSON schema of `providers.empaia`, narrowed to the EAD types components handle."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model
from pydantic.fields import FieldInfo

from components import slots
from model_service.providers.empaia.section import EMPAIA
from model_service.providers.empaia.section.fields import EmpaiaFields


if TYPE_CHECKING:
    from collections.abc import Callable

    from model_service.registry import Registry


def empaia_schema(registry: Registry) -> type[BaseModel]:
    """`providers.empaia` for the file schema, with the EAD types components handle.

    Args:
        registry: The components files may name.

    Returns:
        The model of `providers.empaia`.
    """
    input_types = sorted({c.ead_type for c in registry.usable_in(slots.EMPAIA_INPUTS)})
    output_types = sorted(
        {t for c in registry.usable_in(slots.EMPAIA_OUTPUTS) for t in c.emits}
    )

    def entry(name: str, types: list[str], what: str) -> type[BaseModel]:
        """A schema model of one `inputs:` or `outputs:` entry.

        Args:
            name: The model's name in the schema.
            types: The EAD types components handle; any string if none.
            what: What the type picks, for the description.

        Returns:
            The model: `type` and any other keys.
        """
        kind: Any = Literal[tuple(types)] if types else str
        return create_model(
            name,
            __config__=ConfigDict(extra="allow"),
            __doc__=f"`{{type: <EAD type>, …options}}`: {what}",
            type=(kind, Field(description="The EAD type.")),
        )

    inputs = entry("EmpaiaInputEntry", input_types, "the type picks the converter.")
    outputs = entry(
        "EmpaiaOutputEntry",
        output_types,
        "the type and the value type the output writes pick the publisher.",
    )
    return create_model(
        "EmpaiaApp",
        __base__=EmpaiaFields,
        __doc__="The EMPAIA app the pipeline becomes.",
        inputs=(dict[str, inputs], _described("inputs")),  # type: ignore[valid-type]
        outputs=(dict[str, outputs], _described("outputs")),  # type: ignore[valid-type]
    )


def _described(name: str) -> FieldInfo:
    """A copy of the `providers.empaia` field `name`, for a schema that narrows its type.

    Args:
        name: The field.

    Returns:
        The field's info, description and default kept.
    """
    return FieldInfo.merge_field_infos(EmpaiaFields.model_fields[name])


SECTION_SCHEMAS: dict[str, Callable[[Registry], type[BaseModel]]] = {
    EMPAIA.key: empaia_schema
}
