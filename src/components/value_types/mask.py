"""`mask`: where a slide is valid, the value `tiles` reads to leave background out."""

from __future__ import annotations

from components.value_types.declaration import ValueType


VALUE_TYPE = ValueType(
    description="Where a slide is valid: the places a step may work on.",
)
