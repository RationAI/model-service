"""`slide`: the slide itself, a lazy handle on its pyramid that is never loaded whole."""

from __future__ import annotations

from components import Value
from components.value_types.declaration import ValueType


VALUE_TYPE = ValueType(
    description="A lazy handle on the slide's pyramid, never loaded whole.",
    input=Value(type="slide", dtype="object", count="one"),
)
