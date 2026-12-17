from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal

from pydantic import Field

from components import ItemTransform, Options, Value


if TYPE_CHECKING:
    from components import Items, RunContext


class PassSlideOptions(Options):
    flag: bool = Field(True, description="A boolean option that changes nothing.")
    mode: Literal["a", "b"] = Field(
        "a", description="An enumeration option that changes nothing."
    )


class PassSlide(ItemTransform):
    """Test item transform: gives the slide back; its options are there to be bound to parameters."""

    name = "pass_slide"
    Options = PassSlideOptions
    takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
    gives: ClassVar[Value] = Value(type="slide", dtype="object", count="one")

    def transform(self, items: Items, run: RunContext) -> Items:
        return items
