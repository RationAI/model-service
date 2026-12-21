"""Components: the small pieces of code that catalog files name by `use:`.

This package is what you write; `model_service` is the plumbing that runs it.
A component is a class deriving from its kind, imported from here
(`from components import Transform, Options, Value`), with a `name`, in the
folder that says where it may be used:

- `transforms/`: a pipeline's `steps:`, and for a `Transform` a model's
  `pre:`/`post:` too;
- `splits/`, `gathers/`: a pipeline's `steps:`;
- `loaders/`: a model's `loader:`;
- `runtimes/`: inside a model only;
- `providers/empaia/converters/`, `providers/empaia/publishers/`: a
  pipeline's EMPAIA settings under `providers.empaia`.

`value_types/` declares the value types a `Value` names, one module each with
its data format; it is scanned on import and holds no components. `slides/`
reads slides, tissue and mask files for the components that need them; it
holds no components either.

Also here: `_kinds/`, the kind base classes and the types they use (import
them from this package, not from there); `_templates/`, one file per kind (two for
transforms) to copy into its folder. The helpers for testing a component without a cluster
are test code, in `tests/components/helpers/`.

`model_service.registry` scans the folders above and nothing else lists
components. Importing this package scans nothing.

Nothing here imports `model_service` at run time. The EMPAIA converters and
publishers reach the provider through `EmpaiaJobGateway`, which the
provider's gateway satisfies.
"""

from components._kinds import (
    KINDS,
    MASK,
    NAME,
    NUMBER,
    REGIONS,
    RESERVED,
    SCORE_MAP,
    SLIDE,
    UNPLACED,
    Argument,
    BatchFunction,
    Chained,
    Commit,
    Component,
    Contract,
    Cut,
    Dim,
    Drawn,
    EmpaiaGatewayError,
    EmpaiaInput,
    EmpaiaJobGateway,
    EmpaiaOutput,
    Gather,
    Grid,
    InputConverter,
    InvalidInvocation,
    Items,
    ItemTransform,
    Key,
    Loader,
    Mask,
    Options,
    Others,
    Placement,
    PrimitiveType,
    Problem,
    Producer,
    Publisher,
    PublisherOptions,
    Runtime,
    RuntimeContext,
    SlideLevel,
    Slot,
    Split,
    Transform,
    Value,
    slots,
)


__all__ = [
    "KINDS",
    "MASK",
    "NAME",
    "NUMBER",
    "REGIONS",
    "RESERVED",
    "SCORE_MAP",
    "SLIDE",
    "UNPLACED",
    "Argument",
    "BatchFunction",
    "Chained",
    "Commit",
    "Component",
    "Contract",
    "Cut",
    "Dim",
    "Drawn",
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
    "Mask",
    "Options",
    "Others",
    "Placement",
    "PrimitiveType",
    "Problem",
    "Producer",
    "Publisher",
    "PublisherOptions",
    "Runtime",
    "RuntimeContext",
    "SlideLevel",
    "Slot",
    "Split",
    "Transform",
    "Value",
    "slots",
]
