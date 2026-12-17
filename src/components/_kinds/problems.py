"""What a check found wrong with a component's use, and the error a run's bad input raises."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Problem:
    """One failed check on a component, before it becomes a catalog error.

    Attributes:
        code: What kind of check failed, e.g. `wrong_slot`, `unknown_option`,
            `missing_option`, `invalid_option`.
        message: What's wrong, as one sentence without a final period.
        fits: What would fit instead, as one sentence without a final period.
    """

    code: str
    message: str
    fits: str


class InvalidInvocation(ValueError):
    """Inputs, access, parameters or deadline don't fit what is run."""
