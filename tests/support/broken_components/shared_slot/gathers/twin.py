from typing import Any, ClassVar

from components import Gather, Items, Value


class Twin(Gather):
    """Test gather whose name a transform also uses."""

    name = "twin"
    takes: ClassVar[Value] = Value(type="scores", dtype="float32", shape=None)
    gives: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=None, count="one"
    )

    def open(self, grid: Any, value: Value, producer: Any) -> None:
        """Do nothing."""

    def add(self, items: Items) -> None:
        """Do nothing."""

    def close(self) -> Items:
        """Return no real item."""
        raise NotImplementedError
