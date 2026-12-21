"""What a component author subclasses and uses: the kinds and their parts.

- One base class per kind, one module each: `Loader` (loader.py), `Runtime`
  (runtime.py), `ItemTransform` and its subclass `Transform` (transform.py), `Split`
  (split.py), `Gather` (gather.py), `InputConverter` (converter.py),
  `Publisher` (publisher.py). They share `Component` (component.py); the three
  that sit in a pipeline's chain also share `Chained` (chained.py), which
  says what each takes and gives.
- items.py: `Items`, `Placement` and `Grid`, what flows through a chain and
  where it sits on the slide, and `Producer`, the model whose outputs a
  gather collects.
- validity.py: `Validity`, the band of places where an item's value means
  anything (rasters in raster_layer.py).
- run_context.py: `RunContext`, the run's slide and the inputs the caller gave.
- options.py: `Options`, the base of a component's options.
- values.py: `Value` and `Dim`, what a component takes and gives.
- problems.py: `Problem`, a failed check on a component's use, and
  `InvalidInvocation`, the caller's error a run's unusable input raises.
- empaia.py: `EmpaiaJobGateway`, the EMPAIA job's calls converters and
  publishers make, and the types and error those calls use.
- slot.py: `Slot`, a catalog key that takes components of one kind; each
  kind's module defines its own slots, and slots.py gathers them.

Nothing here imports `model_service` at run time, so a component module can
import its kind without loading the service.
"""

from components._kinds.chained import RESERVED, Argument, Chained, Contract
from components._kinds.component import NAME, Component
from components._kinds.converter import EmpaiaInput, InputConverter
from components._kinds.empaia import (
    EmpaiaGatewayError,
    EmpaiaJobGateway,
    PrimitiveType,
    SlideLevel,
)
from components._kinds.gather import Gather
from components._kinds.items import (
    Grid,
    Items,
    Key,
    Placement,
    Producer,
)
from components._kinds.loader import Loader
from components._kinds.options import Options
from components._kinds.problems import InvalidInvocation, Problem
from components._kinds.publisher import (
    Commit,
    EmpaiaOutput,
    Publisher,
    PublisherOptions,
)
from components._kinds.run_context import REGION_OF_INTEREST, TISSUE_MASK, RunContext
from components._kinds.runtime import (
    BatchFunction,
    Runtime,
    RuntimeContext,
)
from components._kinds.slots import Slot
from components._kinds.split import Cut, Split
from components._kinds.transform import ItemTransform, Transform
from components._kinds.validity import Validity
from components._kinds.values import MASK, Dim, Value


KINDS = (
    Loader,
    Runtime,
    ItemTransform,
    Split,
    Gather,
    InputConverter,
    Publisher,
)

__all__ = [
    "KINDS",
    "MASK",
    "NAME",
    "REGION_OF_INTEREST",
    "RESERVED",
    "TISSUE_MASK",
    "Argument",
    "BatchFunction",
    "Chained",
    "Commit",
    "Component",
    "Contract",
    "Cut",
    "Dim",
    "EmpaiaGatewayError",
    "EmpaiaInput",
    "EmpaiaJobGateway",
    "EmpaiaOutput",
    "Gather",
    "Grid",
    "InputConverter",
    "InvalidInvocation",
    "ItemTransform",
    "Items",
    "Key",
    "Loader",
    "Options",
    "Placement",
    "PrimitiveType",
    "Problem",
    "Producer",
    "Publisher",
    "PublisherOptions",
    "RunContext",
    "Runtime",
    "RuntimeContext",
    "SlideLevel",
    "Slot",
    "Split",
    "Transform",
    "Validity",
    "Value",
]
