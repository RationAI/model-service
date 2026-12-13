"""How the EMPAIA converter or publisher of a declared type is picked.

The components live in `components/providers/empaia/`. An input's declared EAD type
picks its converter; an output's EAD type and the value type it writes pick its
publisher. The catalog picks them when a pipeline loads, and the EMPAIA
provider builds the same ones again from what admission recorded, the
component's name and options per input or output.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from components import Component, InputConverter, Publisher, slots


if TYPE_CHECKING:
    from components import Slot
    from model_service.providers.empaia.app_service.gateway import ComponentUse
    from model_service.registry import Registry


TYPE = "type"


def converters_for(ead_type: str, registry: Registry) -> list[type[InputConverter]]:
    """The converters of an EAD input type.

    Args:
        ead_type: The declared type, e.g. `rectangle`.
        registry: The components to look in.

    Returns:
        The matching converter classes.
    """
    found = registry.usable_in(slots.EMPAIA_INPUTS)
    return [c for c in found if c.ead_type == ead_type]


def publishers_for(
    value_type: str, ead_type: str, registry: Registry
) -> list[type[Publisher]]:
    """The publishers that read a value type and emit an EAD output type.

    Args:
        value_type: The value type the output writes, e.g. `scores`.
        ead_type: The declared type, e.g. `continuous_pixelmap`.
        registry: The components to look in.

    Returns:
        The matching publisher classes.
    """
    found = registry.usable_in(slots.EMPAIA_OUTPUTS)
    return [c for c in found if c.reads_type == value_type and ead_type in c.emits]


def rebuild[K: Component](slot: Slot[K], use: ComponentUse, registry: Registry) -> K:
    """Build the converter or publisher admission recorded.

    Args:
        slot: `EMPAIA_INPUTS` for a converter, `EMPAIA_OUTPUTS` for a publisher.
        use: The component's recorded name and options.
        registry: The components to look in.

    Returns:
        The component.

    Raises:
        LookupError: If no component of that name fits the slot.
        pydantic.ValidationError: If the options don't fit it.
    """
    found = registry.lookup(slot, use.use)
    if found is None:
        raise LookupError(f"no component {use.use!r} for the {slot.noun} slot")
    return found.from_options(use.options)
