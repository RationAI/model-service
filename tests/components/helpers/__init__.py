"""Helpers for testing a component in isolation, without a cluster.

- `fake_slide(path)`: a small tiled TIFF that OpenSlide and pyvips open;
- `mask_file(path, pixels)`: a yes/no mask as a tiled TIFF, for the `tissue_mask` input;
- `positional_slide(path)`: a pyramidal slide, several non-integer levels,
  whose pixels spell their own position at every level;
- `FakeHandle(compute, …)`: a model handle that can fail, stall or answer
  out of order; `handles_for(resolved)` gives one per model of a resolved
  pipeline, shaped like the catalog's models;
- `run_component(component, data)`: run a transform once;
- `splitting.run_split(split, inputs)`: cut an item with a split and
  load every position;
- `conformance.check(component, work_dir)`: the suite of the component's kind;
- `offline.LOADERS`, `offline.RUNTIMES`: what the suite needs, by component
  name, to run a loader or runtime without a network.

Heavy libraries (pyvips, onnx, timm) are imported only when a helper needs them.
"""

from tests.components.helpers import conformance, offline
from tests.components.helpers.handles import FakeHandle, brightness, handles_for
from tests.components.helpers.running import run_component
from tests.components.helpers.slides import (
    GLASS,
    corner,
    fake_slide,
    mask_file,
    position_of,
    positional_pixels,
    positional_slide,
)


__all__ = [
    "GLASS",
    "FakeHandle",
    "brightness",
    "conformance",
    "corner",
    "fake_slide",
    "handles_for",
    "mask_file",
    "offline",
    "position_of",
    "positional_pixels",
    "positional_slide",
    "run_component",
]
