"""`image`: uint8 RGB pixels, channel first."""

from __future__ import annotations

from components import Value
from components.value_types.declaration import ValueType


VALUE_TYPE = ValueType(
    description="uint8 RGB pixels, shaped (3, height, width).",
    input=Value(type="image", dtype="uint8", shape=(3, None, None), count="one"),
)
