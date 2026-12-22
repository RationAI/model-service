"""`mask`: where on a slide something holds, as a yes/no picture.

A mask has no file form. A pipeline publishes one through the `mask_scores`
step, as a score map of 0 and 1.
"""

from __future__ import annotations

from components.value_types.declaration import ValueType


VALUE_TYPE = ValueType(
    description="Where on a slide something holds: a yes/no picture.",
)
