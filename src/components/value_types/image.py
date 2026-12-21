"""`image`: uint8 RGB pixels, channel first."""

from __future__ import annotations

from components.value_types.declaration import ValueType


VALUE_TYPE = ValueType(
    description="uint8 RGB pixels, shaped (3, height, width).",
)
