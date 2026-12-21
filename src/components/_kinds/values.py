"""The value a pipeline passes from step to step.

One value flows through a pipeline: it starts as the slide, each step takes
it and gives the next, and the last is the pipeline's output. A component declares what it
takes and gives as a `Value`: a value type (`image`, `scores`, `embedding`,
...), a dtype, a shape without the batch axis, a count (`one` item or `many`)
and optionally a resolution. A dimension is a fixed size, `None` for any
size, or a name: the name of one of the component's options, filled in from
its value, or else a name bound to the size of the value taken, so
`takes: float32[3,h,w]` and `gives: uint8[3,h,w]` keep the height and width.

The type is the name of a value type, which the `components.value_types`
package declares; this module only carries the name, so the kinds load
without the types' formats.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal


if TYPE_CHECKING:
    from pydantic import BaseModel


type Dim = int | str | None
type Count = Literal["one", "many"]


@dataclass(frozen=True, kw_only=True)
class Value:
    """A value's type, dtype, shape, count and resolution.

    Attributes:
        type: The name of the value type, e.g. `image`. `None` means any
            type; in what a component gives, it means the type it took.
        dtype: The NumPy dtype name, e.g. `uint8` or `float32`.
        shape: The dimensions without the batch axis; `None` means any rank.
            In what a component gives, `None` means the shape it took.
        count: `one` if the value is a single item, `many` for a set of them.
        resolution: Microns per pixel of the data, where it sits on a slide;
            `None` means not known or none. In what a component gives, `None`
            means the resolution it took, if it gives the type it took.
        optional: `X?`: the value or `None` at run time. Only an input
            declared `required: false` offers one; an argument that takes
            `X?` handles `None` itself.
        origin: Where resolved dimensions came from, for error messages.
    """

    type: str | None
    dtype: str
    shape: tuple[Dim, ...] | None = ()
    count: Count = "many"
    resolution: float | None = None
    optional: bool = False
    origin: str = field(default="", compare=False)

    def __str__(self) -> str:
        """Render as `type dtype[d0,d1,...]`, with the count and resolution if known.

        Unknown dimensions show as `?`, any rank as `...`; the type is left
        out when any is accepted, the count when it is `many`.
        """
        if self.shape is None:
            text = f"{self.dtype}[...]"
        elif self.shape:
            dims = ",".join("?" if d is None else str(d) for d in self.shape)
            text = f"{self.dtype}[{dims}]"
        else:
            text = self.dtype
        if self.type is not None:
            text = f"{self.type}{'?' if self.optional else ''} {text}"
        if self.count == "one":
            text += " (one item)"
        if self.resolution is not None:
            text += f" at {self.resolution:g} mpp"
        return text

    def fits(self, other: Value) -> bool:
        """Whether a value declared as `other` satisfies this declaration.

        Args:
            other: The value on offer.

        Returns:
            True when counts and dtypes are equal, the types and resolutions
            are equal where both are known, and ranks match with every
            dimension that is a number on both sides equal. `X` fits `X` and
            `X?`; `X?` fits only `X?`.
        """
        if other.optional and not self.optional:
            return False
        if self.count != other.count or self.dtype != other.dtype:
            return False
        if self.type is not None and other.type not in (None, self.type):
            return False
        if (
            self.resolution is not None
            and other.resolution is not None
            and not math.isclose(self.resolution, other.resolution, rel_tol=1e-6)
        ):
            return False
        if self.shape is None or other.shape is None:
            return True
        return len(self.shape) == len(other.shape) and all(
            a == b or not (isinstance(a, int) and isinstance(b, int))
            for a, b in zip(self.shape, other.shape, strict=True)
        )

    def resolve(self, options: BaseModel) -> Value:
        """Fill in the dimensions named after options.

        Args:
            options: The component's validated options.

        Returns:
            The value with each option-named dimension replaced by its value
            (`None` while the option is unset).
        """
        if self.shape is None:
            return self
        dims: list[Dim] = []
        origins: list[str] = []
        for dim in self.shape:
            if isinstance(dim, str) and dim in type(options).model_fields:
                size = getattr(options, dim)
                if size is not None:
                    origins.append(f"{dim}: {size}")
                dim = size
            dims.append(dim)
        return replace(
            self, shape=tuple(dims), origin=", ".join(dict.fromkeys(origins))
        )

    def given(self, takes: Value, value: Value) -> Value:
        """What a component declaring `takes` and this `gives` gives for `value`.

        Named dimensions take the size `value` has where `takes` names them;
        a `gives` of any rank keeps `value`'s shape, one without a type its
        type. One without a resolution keeps `value`'s if it gives the same
        type: a value of another type, such as the embedding an encoder
        gives for a tile, has no pixels at the tile's resolution.

        Args:
            takes: The component's resolved `takes`, which `value` fits.
            value: The value the component takes.

        Returns:
            The value the component gives, with every size it can know.
        """
        kind = self.type if self.type is not None else value.type
        carried = replace(
            self,
            type=kind,
            resolution=(
                value.resolution
                if self.resolution is None and kind == value.type
                else self.resolution
            ),
        )
        if self.shape is None:
            return replace(carried, shape=value.shape, origin=value.origin)
        bound: dict[str, Dim] = {}
        if takes.shape is not None and value.shape is not None:
            bound = {
                name: size
                for name, size in zip(takes.shape, value.shape, strict=True)
                if isinstance(name, str)
            }
        dims = tuple(bound.get(d) if isinstance(d, str) else d for d in self.shape)
        origin = value.origin if bound else self.origin
        return replace(carried, shape=dims, origin=origin)


MASK = Value(type="mask", dtype="object", count="one")
"""Where on a slide something holds, as a picture: a `Mask`, which `tiles` and
the steps that read masks take."""


NUMBER = Value(type="value", dtype="float64", shape=(), count="one")
"""One number about a slide, what the statistics steps give and a publisher posts."""


SLIDE = Value(type="slide", dtype="object", count="one")
"""A whole-slide image, which the steps that read pixels or find tissue take."""


REGIONS = Value(type="regions", dtype="object", count="one")
"""Regions drawn on a slide, in level-0 pixels."""


SCORE_MAP = Value(type="scores", dtype="float32", shape=(1, None, None), count="one")
"""One channel of scores over a grid: what the steps that threshold or sum scores take."""
