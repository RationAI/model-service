"""The base every component kind shares: name, options and values.

A component is a small class with a `name`, a nested `Options` model and the
method set of its kind. Its module imports only light dependencies (pydantic,
NumPy typing) at top level and heavy ones inside methods, so the control plane can load
and check every component without Ray, ONNX Runtime, torch or OpenSlide.
"""

from __future__ import annotations

import re
from abc import ABC
from typing import TYPE_CHECKING, Any, ClassVar, Self

from components._kinds.options import Options as BaseOptions
from components._kinds.values import Value


if TYPE_CHECKING:
    from components._kinds.slots import Slot


NAME = re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")


class Component(ABC):
    """A reusable piece of code that catalog files name by `use: <name>`.

    Subclasses are kind bases (`Loader`, `Transform`, ...) and, below them, concrete
    components that set `name`. A concrete component's declaration, and that
    it defines every method its kind leaves abstract, is checked when its class
    is created, so a bad one fails at import.

    Attributes:
        kind: The kind's name, set by each kind base.
        slots: Where components of this kind may be named, set by each kind base.
        folder: The folder under `components/` that holds this kind's
            components, set by each kind base; the registry scans it and
            refuses a component of another kind found there.
        name: The snake_case name catalog files use.
        Options: The pydantic model of the options a catalog file may give.
        example_options: Valid options used by the conformance suite and by
            `tools.generate` for the example in the components reference.
        declares: The `Value` attributes a concrete component of the kind
            must set, e.g. a transform's `takes` and `gives`; set by each kind base.
        options: The validated options of this instance.
    """

    kind: ClassVar[str]
    slots: ClassVar[tuple[Slot[Any], ...]]
    folder: ClassVar[str]
    name: ClassVar[str]
    Options: ClassVar[type[BaseOptions]] = BaseOptions
    example_options: ClassVar[dict[str, Any]] = {}
    declares: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Check a concrete component's declaration when its class is created.

        Raises:
            TypeError: If the name is not snake_case, `Options` does not
                derive from the kind's options base, or a value the kind
                declares is not a `Value`, or a method the kind leaves
                abstract is not defined.
        """
        super().__init_subclass__(**kwargs)
        if "name" not in cls.__dict__:
            return
        if not isinstance(cls.name, str) or not NAME.fullmatch(cls.name):
            raise TypeError(
                f"{cls.__qualname__}.name {cls.name!r} must be snake_case, "
                "e.g. 'cls_mean_pool'"
            )
        base = next(
            b.__dict__.get("Options", BaseOptions)
            for b in cls.__mro__[1:]
            if "kind" in b.__dict__
        )
        if not (isinstance(cls.Options, type) and issubclass(cls.Options, base)):
            raise TypeError(
                f"{cls.__qualname__}.Options must derive from "
                f"{base.__module__}.{base.__qualname__}"
            )
        for attr in cls.declares:
            if not isinstance(getattr(cls, attr, None), Value):
                raise TypeError(
                    f"{cls.__qualname__}.{attr} must be a Value, e.g. "
                    f'{attr} = Value(type="scores", dtype="float32", shape=(1, 1, 1))'
                )
        missing = [
            name
            for name in sorted(dir(cls))
            if getattr(getattr(cls, name, None), "__isabstractmethod__", False)
        ]
        if missing:
            methods = ", ".join(f"`{name}`" for name in missing)
            raise TypeError(
                f"{cls.__qualname__} must define {methods}; the {cls.noun()} base "
                "leaves it to each component"
            )

    def __init__(self, options: BaseOptions) -> None:
        """Hold validated options.

        Args:
            options: An instance of the component's `Options`.
        """
        self.options = options

    @classmethod
    def noun(cls) -> str:
        """What messages and docs call a component of this class, e.g. `loader`.

        Returns:
            The kind's name; a kind whose classes differ in where they may be
            used names each.
        """
        return cls.kind

    @property
    def label(self) -> str:
        """The name in backticks, how errors and docs refer to the component."""
        return f"`{self.name}`"

    def fresh(self) -> Self:
        """A new instance with the same options.

        A run owns the components it uses, because a gather keeps state while
        it runs; a resolved pipeline hands each run new ones.

        Returns:
            An instance that shares no state with this one.
        """
        return type(self)(self.options)

    @classmethod
    def from_options(cls, values: dict[str, Any]) -> Self:
        """Validate raw option values and build the component.

        Args:
            values: Option values, e.g. from a catalog file.

        Returns:
            The component.

        Raises:
            pydantic.ValidationError: If the values do not fit `Options`.
        """
        return cls(cls.Options.model_validate(values))

    def spelled_out(self) -> dict[str, Any]:
        """The component as a catalog value with every option written out.

        Returns:
            `use` and every option, defaults included, as JSON values.
        """
        return {"use": self.name, **self.options.model_dump(mode="json")}
