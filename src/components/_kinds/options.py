"""A component's options, the base of every `Options` class.

Options come from the catalog file. A pipeline file may bind an option to one
of its parameters (`stride_fraction: {parameter: stride}`); the loader fills
in the parameter's value before the options are validated, so an `Options`
class never sees the binding.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Options(BaseModel):
    """Base of every component's options: unknown keys, NaN and infinity are errors."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
