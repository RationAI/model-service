# Writing Components

This guide covers adding a component: the code that model and pipeline files name with `{use: <name>, …options}` or `{step: <name>, …}`. Check [Components](../reference/components.md) first. When a piece is missing, you write it as one class in one file under `src/components/`, with one test, and touch nothing in `src/model_service/`.

You need a working checkout first, see [Development Setup](development.md). Once the component is ready, name it in a catalog file as [Adding New Models](adding-models.md) or [Adding New Pipelines](adding-pipelines.md) describes.

## Pick the Kind and the Folder

A component's kind decides where a catalog file may name it, and its folder must match the kind.

| You need | Kind (base class) | Folder in `src/components/` | Where a catalog file names it |
| --- | --- | --- | --- |
| Weights from a new source | loader (`Loader`) | `loaders/` | a model's `loader:` |
| A new way to run weights | runtime (`Runtime`) | `runtimes/` | a model's `runtime:` |
| A change to each item's value | transform (`Transform`) | `transforms/` | a model's `pre:` and `post:`, a pipeline's steps |
| A step that needs tile positions or other arguments than the main one | item transform (`ItemTransform`) | `transforms/` | a pipeline's steps only |
| A new way to cut one item into many | split (`Split`) | `splits/` | a pipeline's steps |
| A new way to collect many items into one | gather (`Gather`) | `gathers/` | a pipeline's steps |
| A new output file format | value type (not a component) | a module in `value_types/` | a `Value`'s `type` |
| A new EMPAIA input type | converter (`InputConverter`) | `providers/empaia/converters/` | `providers.empaia.inputs` |
| A new EMPAIA output type | publisher (`Publisher`) | `providers/empaia/publishers/` | `providers.empaia.outputs` |

Each base class in `src/components/_kinds/` documents the methods you write. Import from the package itself: `from components import Transform, Options, Value`.

## Start From the Template

`src/components/_templates/` holds one file per kind: `loader.py`, `runtime.py`, `transform.py`, `item_transform.py`, `split.py`, `gather.py`, `converter.py`, `publisher.py`. Copy the one for your kind into its folder, rename the file, then replace `my_component`, `MyComponent` and the `<placeholders>`.

## Anatomy of a Component

The smallest real component is `src/components/transforms/sigmoid.py`:

```python
"""The `sigmoid` transform: logits into independent probabilities."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from components import Transform, Value


class Sigmoid(Transform):
    """Maps each logit to a probability on its own.

    `post: [{use: sigmoid}]` for a binary or multi-label classifier exported without
    its sigmoid.
    """

    name = "sigmoid"
    takes: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)
    gives: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Replace each logit with its sigmoid.

        Args:
            values: Logits of any shape per item.

        Returns:
            Probabilities, in the same shape.
        """
        return (1 / (1 + np.exp(-values))).astype(np.float32)
```

A component with options adds a pydantic model. From `src/components/transforms/center_crop.py`:

```python
class CenterCropOptions(Options):
    size: int = Field(
        gt=0, description="The edge of the centre square kept, in pixels.", strict=True
    )


class CenterCrop(Transform):
    name = "center_crop"
    Options = CenterCropOptions
    example_options: ClassVar[dict[str, Any]] = {"size": 224}
    takes: ClassVar[Value] = Value(type="image", dtype="uint8", shape=(3, None, None))
    gives: ClassVar[Value] = Value(
        type="image", dtype="uint8", shape=(3, "size", "size")
    )
    options: CenterCropOptions
```

- **`name`** is what catalog files write after `use:`. It is snake_case and unique among components usable in the same place.
- **`Options`** derives from `components.Options`, a pydantic model that refuses unknown keys, NaN and infinity. Every field needs `Field(description=…)`, which becomes the option's row in the reference. Constraints are checked when a catalog file loads. `self.options` is the validated instance.
- **`example_options`** must validate against `Options`. The conformance suite builds the component from them and the reference shows them.
- **`takes` and `gives`** declare the value as `Value(type, dtype, shape, count, resolution)`.
    - `type` names a value type. `None` in `takes` accepts any; `None` in `gives` keeps the type taken.
    - `shape` leaves out the batch axis. A dimension is a number, `None` for any size, the name of one of the component's options (`"size"` above), or a name that `takes` binds and `gives` reuses. A `shape` of `None` is any rank; in `gives` it keeps the shape taken.
    - `count` is `"many"` (the default) or `"one"`. A `Transform` follows whatever count comes before it.
    - `resolution` is microns per pixel where known. `None` in `gives` keeps the resolution taken when the type is kept.
- **The class docstring** is the component's entry in the reference. Show the YAML that uses it.
- **Heavy imports** (torch, ONNX Runtime, OpenSlide, pyvips) go inside methods. The control plane imports every component and runs without those libraries; Ruff enforces the list (`banned-module-level-imports` in `.ruff.toml`). A new heavy library goes in three places: the matching extra in `pyproject.toml` (`models` for loaders and runtimes, `pipeline-runner` for steps), `banned-module-level-imports`, and the library list of `test_every_component_and_the_catalog_load_without_libraries_the_control_plane_does_not_install` in `tests/test_process_boundaries.py`.
- **Unusable run inputs** raise `InvalidInvocation(message)` (from `components`). Its message reaches the caller; any other exception becomes an internal error whose message the caller does not see, retried only for an `OSError`.

A wrong name or folder fails at import; the rest of a declaration (option descriptions, value types, `example_options`) is checked by `tests/components/test_conformance.py`, so run it. An option needs nothing extra to be bound to a pipeline parameter.

## `Transform` or `ItemTransform`

A `Transform` implements `__call__(values)` on a bare array, one value per item stacked on the first axis, and returns one value per item in order. A model's `pre:` and `post:` can name it as well as a pipeline's steps.

An `ItemTransform` implements `transform(items, others)` and gets the items bound to its main argument with their keys and placements, and in `others` what the step bound to its other arguments, by name: an `Items`, `None` for an optional left out, or a list of `Items` for a list argument. It is a pipeline step only. Its `takes` and `gives` must state the same `count`. `read_level` and `threshold` are examples.

## Splits and Gathers

What flows is `Items`: `keys`, `values` (`(items, *shape)`), and one `Placement` per item. A `Placement` is a window of a slide level in that level's pixels. The slide is one item whose data is the open slide; `Placement.of_level(slide, level)` is a whole level. A run reads each input into the store before its first step, as its value type's `read` says, and passes it to the steps that bind it as an argument.

**A split** implements `cut(item, others)` as a context manager that yields a `Cut`:

- `grid`: a `Grid` describing how the item was cut. `grid.tile(key)` is the placement of one tile.
- `keys`: every position in run order, `(y, x)` tile corners.
- `load(key)`: reads the items at one key. It returns no item for a position it leaves out, as `tiles` does for a tile a mask rules out.

**A gather** keeps state for one run:

- `open(grid, value, producer)` once, `add(items)` per batch in key order, and `close()`, which returns one item keyed `()`.
- `release()` removes what backs the result.

A component whose declaration depends on what it follows overrides `link(incoming)` or `check(incoming, producer)`. The base classes in `src/components/_kinds/` document the full lifecycle.

## Arguments, Options and Values

A pipeline step binds what a component reads with `from:`, and sets how it works with options.

- **`main`** names the main argument, the one that takes the step above when `from:` leaves it out. It defaults to `value`; `tiles` sets `main = "slide"` and `stitch` sets `main = "scores"`.
- **`others`** maps each further argument's name to an `Argument(value, many=False)`. `value` is the `Value` it takes; `many=True` takes a list of names that may be empty, as `masks` of `tiles` does. `region_mask` reads `regions` as `Value(type="regions", …, optional=True)`.
- **Options** are the `Options` fields and nothing else. An option or argument named `step`, `model`, `from`, `keep_as`, `publish`, `foreach`, `do` or `combine` is refused when the class is defined.
- **`X?`**: `Value(optional=True)` is a value a run may leave out. A value `X` fits an argument that takes `X` or `X?`; a value `X?` fits only an argument that takes `X?`.

`arguments(incoming)` returns the arguments of a component in order, with the main one taking `incoming`.

The real implementations are `src/components/splits/tiles.py`, `src/components/gathers/stitch.py` and `src/components/gathers/stack.py`.

## Masks

A mask is a value of its own: one item whose data is a `Mask`, either a `PictureMask` (a boolean raster and the part of a slide level it spans) or a `PolygonMask` (regions in level-0 pixels). Each answers for itself, in `src/components/_kinds/mask.py`, so a component does no index maths:

- `mask.passes(window, min_fraction)`: whether a tile window is inside the mask enough. A picture needs at least `min_fraction` of the window (any pixel at 0); regions only need to share some area.
- `mask.covers(grid, rows, columns)`: which cells of a grid the mask holds, by each cell's centre, as a `(rows, columns)` boolean array. A statistic that reads a mask over score cells asks this.
- `intersect(first, second)`: one mask of what both hold, on the finer picture grid, or the picture's grid for regions, or as regions for two sets of regions.

A step that makes a mask is an item transform from the slide (or a map) that gives a `mask` value, as `region_mask` does:

```python
def transform(self, items: Items, others: Others) -> Items:
    (slide,), (placement,) = items.values, items.placements
    regions = others["regions"]
    if regions is None:
        width, height = slide.level_dimensions[0]
        mask = PolygonMask.rectangle(width, height)
    else:
        mask = PolygonMask(tuple(r.geometry for r in regions.values[0]))
    return Items.one(mask, placement, items.keys[0])
```

A `tiles` loop lists the masks it cuts with under `masks`, and cuts a tile only if every one lets it through. A picture can be published: the `mask` value type has a data format, `mask_grid`, written from `PictureMask`; `as_picture()` refuses regions.

## Loaders and Runtimes

A **loader** implements:

- `fetch(cache_dir) -> Path`: make the weights available locally and return the file or directory. `cache_dir` is a fresh temporary directory, removed once the runtime has loaded the weights.
- `revision() -> str`: name the exact weights, for the model's `describe()` reply.
- `fetch` must refuse weights that don't match their pin, such as an MLflow `sha256` or a Hugging Face commit.

A **runtime** implements `load(path, context) -> BatchFunction`: load the weights at `path` and return a function from a batch array to a batch array of the same length. `context` is a `RuntimeContext`:

- `cache_dir`: a directory for compiled artifacts such as TensorRT engines, one per model digest. It may not exist yet.
- `shape`: one item's input shape without the batch axis.
- `max_batch_size`: the largest batch the function will be given.

Override `active_providers()` when the runtime can fall back silently (TensorRT to CUDA to CPU), so `describe()` shows what it got.

The model host owns batching and the input and output guards, so a runtime does not batch, pad or validate.

## Value Types and Data Formats

A value type is a module in `src/components/value_types/`, not a component. The module's name is the type's name, and it sets `VALUE_TYPE = ValueType(description="…")`, as `image.py` does. A type a pipeline can end in also declares a `Format` and a writer. From `scores.py`:

```python
FORMAT = Format(
    name="score_grid",
    version=1,
    extension="npz",
    type_name="score-grid",
    container="npz",
)

VALUE_TYPE = ValueType(
    description="…",
    format=FORMAT,
    writer=write_item,
)
```

- The media type is `application/vnd.rationai.<type_name>+<container>; version=<version>`.
- `writer(path, item)` writes one item of the type.
- Put a `read(path, media_type)` beside it that starts with `FORMAT.require(media_type)`, so a reader refuses a version it does not know.
- A layout change bumps `version`.
- The module docstring is the format's page in [Data Formats](../reference/formats.md).

To produce a new kind of file, add the value type and a gather whose `gives` names it. Transforms and gathers can use a new value type with no edit to `src/model_service/`, but a model's `input:` and `output:` cannot: a new model output kind is a core edit, see [Adding New Models](adding-models.md#input-and-output).

## EMPAIA Converters and Publishers

These two kinds are named by `type:` under a pipeline's `providers.empaia`, not by `use:`.

- A **converter** (`InputConverter`) sets `ead_type` and implements `io_fragment(item)`, the input's entry in the app description, and `materialize(gateway, item, directory)`, which fetches the job's input into a file in `directory`.
- A **publisher** (`Publisher`) sets `reads_type` (the value type whose file it reads) and `emits` (the EAD types it can publish as), and implements `io_fragment(item)` and `prepare(gateway, item, artifact, media_type)`. `prepare` reads and checks everything, writes nothing, and returns the commit that performs the write. An optional `check(value)` refuses an output at load time.

Both reach the job only through `EmpaiaJobGateway` and raise `EmpaiaGatewayError` with a message that is safe to show the job's user. Components never import `model_service`. See [EMPAIA Integration](../architecture/empaia.md).

## Test the Component

The conformance suite runs on every registered component, so yours is covered as soon as the file is in its folder:

```bash
uv run pytest tests/components/test_conformance.py
```

Some kinds need a table entry first:

- A loader or runtime needs an entry under its name in `tests/components/helpers/offline.py` (`LOADERS`: options that fetch a given local file; `RUNTIMES`: a function that writes tiny weights and a batch for them). Without one, only the declaration is checked and the test is skipped.
- A converter for a new EAD type adds example data to `EXAMPLE_INPUTS`, and a publisher of a new data format adds a sample writer to `SAMPLES`, both in `tests/components/helpers/empaia.py`.

Then add a test of what your component computes, as `tests/components/test_transforms.py` does:

```python
out = run_component(Softmax, logits)
```

`run_component(Component, data, options={…})` builds the transform from the options (or its `example_options`) and calls it. The other helpers in `tests/components/helpers/`:

- `fake_slide(path)`: a small tiled TIFF that OpenSlide and pyvips open.
- `positional_slide(path)`: a pyramidal slide whose pixels spell their own position.
- `mask_file(path, pixels)`: a yes/no mask file for the `tissue_mask` input.
- `splitting.run_split(split, {"slide": path})`: cut the slide and load every position.
- `FakeHandle(compute)`: a stand-in for a served model whose output is `compute(tile)`.

Then regenerate `docs/reference/`, which shows your component's docstring and options, and run the whole suite, as [Development Setup](development.md#check-your-change) describes.

## Next Step

A component is code, so deploying it needs new images. Continue with the [Deployment Guide](deployment-guide.md).

## Related Guides

- [Development Setup](development.md)
- [Adding New Models](adding-models.md)
- [Adding New Pipelines](adding-pipelines.md)
- [Deployment Guide](deployment-guide.md)
- [Architecture Overview](../architecture/overview.md)
