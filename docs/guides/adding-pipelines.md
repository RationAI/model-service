# Adding New Pipelines

This guide covers the path from a model in the catalog to a pipeline that runs it over whole slides: write the pipeline file, check it, and optionally offer it as an EMPAIA app.

You need the model in the catalog first, see [Adding New Models](adding-models.md). Once the pipeline file is ready, continue with the [Deployment Guide](deployment-guide.md).

## What a Pipeline Does

A pipeline is one YAML file in `catalog/pipelines/`. It declares the `inputs` a run takes and the `steps` that make values from them. A step reads values by name and gives one value; each value you mark `publish` is written as an output file:

```mermaid
flowchart LR
    S[slide] --> MK["tissue_otsu<br/>(limit where tiles are cut)"]
    S --> T["tiles<br/>(split)"]
    MK -->|mask| T
    T -->|many tiles| MO["model<br/>(model step)"]
    MO -->|many scores| ST["stitch<br/>(gather)"]
    ST --> O[one score map]
```

## Start With an Existing Implementation

Do not start from an empty file. Copy the closest pipeline file in `catalog/pipelines/` and adapt it.

- **Score map**: `episeg-heatmap.yaml`.
- **Score map inside a given mask**: `prostate-heatmap-mask.yaml`.
- **Several published values** (tissue mask, score map, statistics, offered as an EMPAIA app): `prostate-cancer.yaml`.
- **EMPAIA app with a drawn region**: `prostate-carcinoma-heatmap.yaml`.
- **Table of embeddings**: `virchow2-embeddings.yaml` and `prov-gigapath-embeddings.yaml`.

## Pipeline File

Create a new file in `catalog/pipelines/` (for example `catalog/pipelines/my-heatmap.yaml`). The file name is the pipeline ID: lowercase letters, digits and single hyphens. You write no Python for the file.

`catalog/pipelines/prostate-cancer.yaml` without its comments and its `providers` block:

```yaml
summary: Prostate cancer probability map, tissue mask and slide statistics.
inputs:
  slide: {type: slide}
parameters:
  stride_fraction: {default: 0.5}
  min_valid_fraction: {default: 0.5}
steps:
  - {step: saturation_tissue, from: {slide: slide}, keep_as: tissue}
  - {step: mask_scores, from: {mask: tissue}, publish: background_mask}
  - foreach:
      step: tiles
      from: {slide: slide, masks: [tissue]}
      tile_size: 512
      mpp: 0.468
      stride_fraction: {parameter: stride_fraction}
      min_valid_fraction: {parameter: min_valid_fraction}
      edge_tiles: drop
    do:
      - {model: prostate-classifier-1}
    combine: {step: stitch}
    keep_as: probability
    publish: probability_mask
  - {step: threshold, from: {scores: probability}, at_least: 0.5, keep_as: positive}
  - {step: max, from: {scores: probability}, publish: maximum_prediction}
  - {step: mean, from: {scores: probability, masks: [positive]}, publish: average_prediction}
  - {step: fraction, from: {mask: positive}, keep_as: positive_share}
  - {step: fraction, from: {mask: tissue}, keep_as: tissue_share}
  - {step: divide, from: {numerator: positive_share, denominator: tissue_share}, publish: positivity_coverage}
```

| Key | Required | What it says |
| --- | --- | --- |
| `summary` | no | One line saying what the pipeline does. |
| `inputs` | yes | The values a run brings, by name. |
| `parameters` | no | What a caller may change per run. |
| `steps` | yes | The steps and loops, in order. |
| `providers` | no | How the pipeline is offered outside the HTTP API: an EMPAIA app. |

Any other key is an error.

### `inputs`

Each input has a `type` and, optionally, `required` (default `true`) and `description`. The types are `slide`, `regions` (a GeoJSON file in the `regions` data format) and `image_file` (a pyramidal image file over the whole slide, in which any non-zero pixel means keep; only a step such as `mask_image` can read it, no model takes it). An input with `required: false` may be missing from a run; its value is written `regions?`, and only an argument that takes `regions?` accepts it. A required value fits an argument that takes the optional kind, but not the other way round.

A run reads each input it is given before the first step, under the name the file declares. A name is free to choose; `slide` is not special.

### `steps`

A step has one of three forms:

- A **component step** is `{step: <name>, from: {…}, <option>: <value>, …}`. `step` names a transform from [Components](../reference/components.md); splits and gathers go in a loop.
- A **model step** is `{model: <model id>, from: {…}}`. It takes no options.
- A **loop** is `{foreach: <split step>, do: [<steps>], combine: <gather step>}`. See [Loops](#loops).

Keys beside `step` or `model` that are not `from`, `keep_as` or `publish` are the component's options.

`from` binds the step's arguments to names: `from: {slide: slide, regions: region_of_interest}`. The first step needs `from`. A later top-level step or `foreach` without `from` takes the value of the step above as its **main argument** (the first one listed; after a loop, the combined value), and no other argument. Leave a value without `keep_as` only when the step directly below is its one reader; once a value has a name, read it by that name, so moving a step cannot quietly change what another step reads. With `from`, the step gets exactly what is listed, and it binds the main argument to exactly one name. An argument that takes a list is written `masks: [tissue, positive]`. A list or an optional argument (`regions` of `tiles`) may be left out; every other argument must be bound. [Components](../reference/components.md) lists each component's arguments and what it gives.

`keep_as: <name>` makes the step's value readable by later steps under that name. Inputs, parameters and kept values share one namespace, so a name appears once. `publish: <name>` writes the value as an output file. A published name differs from every other published name, input and parameter; it may equal the same step's `keep_as`. A pipeline publishes any number of values, none included.

A run runs the top-level steps in order and holds the inputs and every value a step gives until the last step that reads it is done, then releases it: a score map kept for a later step stays on disk only until that step has read it. Each published value is written as its step ends.

The loader follows each value from its input through every step and reports the first step that takes something other than it is given: value type, dtype, shape, resolution, and one item or many. In practice that means the `tile_size` and `mpp` of `tiles` must equal the height and width in the model's `input.shape` and its `input.mpp`. Cut tiles at the encoder's input size rather than adding a [`resize`](../reference/components.md#resize-transform) step: `resize` changes the magnification, and the `mpp` check does not see it.

### Loops

A loop makes many values from one and turns them back into one. `foreach` is a split such as `tiles`, `do` holds the steps and models that run on each item, and `combine` is the gather that collects the results, such as `stitch` or `stack`. A top-level step cannot give many items. Inside a loop, steps have no `from`, `keep_as` or `publish`: each takes what the one before gives. `from` goes on the `foreach` step, and `keep_as` and `publish` on the loop. A loop does not contain another loop.

Steps can continue after a loop: `threshold` on its map, then another loop that cuts the slide again only where the first model scored high.

### Where Tiles Are Cut

A pipeline with only `tiles` sends every grid tile of the slide to the model, glass included. These steps make masks, which limit where tiles are cut:

- `tissue_otsu`: tissue it detects on a coarse level of the slide.
- `saturation_tissue`: tissue by colour saturation on the level of a given index (`level`, default 6), as the prostate cancer app finds it.
- `mask_image`: a picture of an `image_file` the caller sends as the run input `tissue_mask`.
- `threshold`: cells of a stitched score map at or above `at_least`.

Put them before the loop they should affect, keep each one with `keep_as`, and list the ones that loop should cut with in the `masks` of `tiles`; a mask made from a score map, such as `threshold`, reads only that map, so list the earlier masks again. A tile must pass every listed mask. `min_valid_fraction` of `tiles` sets how much of a tile each mask must mark as in, at least that share; at the default `0.0` any pixel is enough.

Regions a user drew are not a mask but their own value, `regions`. Bind the run input to `regions` of `tiles`, as `from: {slide: slide, masks: [tissue], regions: region_of_interest}`. A tile only needs to share some area with the regions, whatever the fraction, and a run that gives none cuts the whole slide. Regions have no grid, so they cannot be published or counted by `fraction`; the loader refuses a pipeline that tries.

`edge_tiles` of `tiles` is `keep` (the default) to cut tiles that overhang the slide level's right and bottom edges, padded with white, or `drop` to leave them out. A mask file whose width-to-height ratio differs from the slide's by more than 2% is refused. A run refuses a slide with no level within 1.5x of the `mpp` it reads at, instead of reading another resolution. A level up to 1.5x off is read as it is, without resizing, so tiles can be that far from the model's resolution. A slide whose levels step by 4, such as a 40x Aperio SVS, has no level in range for the catalog models and is refused.

A mask is published through `mask_scores`, which makes a score map of it, 1 where the mask says yes and 0 elsewhere: `{step: mask_scores, from: {mask: tissue}, publish: tissue_mask}`. A `providers.empaia` output of type `continuous_pixelmap` shows that map over the whole level. A mask from `mask_image` can be published only if its cells are square, that is, if the file keeps the slide's aspect ratio exactly.

### Numbers About a Slide

These steps give one number, which a step can `publish` (an EMPAIA output of type `float`) or `keep_as` for `divide`. A map with nothing to count gives 0.0, and cells no tile scored are ignored where a score is read.

- `max`: the highest score of a stitched map.
- `mean`: the average score, `from: {scores: <name>, masks: [<name>, ...]}`; with `masks` only the cells every mask holds count, each asked by the cell's centre.
- `fraction`: the share of a mask's own grid that is in, those no tile scored included.
- `divide`: `from: {numerator: <name>, denominator: <name>}`; a zero denominator gives 0.0.

### `parameters`

Declare a parameter with a default, then bind an option to it with `{parameter: <name>}`, as `stride_fraction` in the file above.

- Every parameter needs a `default`, and that is its only key.
- Every declared parameter is bound to at least one option, and every binding names a declared parameter.
- A parameter gets its type and limits from the option it is bound to: `stride_fraction` takes a number from 0.0625 to 1 because the option of `tiles` does.

A caller sends values by name in a run request's `parameters`, see [HTTP API](http-api.md#step-5-change-a-parameter).

### Published value

Each value you `publish` must have a value type with a data format: the output of a gather, a step after it, or a mask's scores. A run writes it to `<name>.<extension>`, for example `heatmap.npz`, and all the files of a run go into one directory, the request's `output_dir`. Callers find each file in the run's result under the name, and `GET /v1/pipelines` lists the file name of each published value. The extension is the data format's. The files appear together at the end of the run or not at all.

- `stitch`, or `mask_scores` on a mask, gives `scores`, written as a `score_grid` `.npz` file.
- `stitch` and then `score_pyramid` give `score_pyramid`, written as a pyramidal 8-bit BigTIFF `.tif` that opens lazily in any TIFF viewer, such as QuPath or xOpat. `episeg-heatmap` ends this way, because its map has a score per pixel of the slide level.
- `stack` gives `table`, written as an `embedding_table` `.h5` file.
- `max`, `mean`, `fraction` and `divide` give a `value`, written as a `.json` file.

[Data Formats](../reference/formats.md) describes each file and how to read it.

## Check the File

A new file needs the `# yaml-language-server: $schema=…` first line that `uv run -m tools.generate` writes, so run it first:

```bash
uv run -m tools.generate
uv run pytest tests/catalog
```

Without that line, `test_every_catalog_file_fits_the_schema_it_names` fails with a hint.

A `tiles` step with `tile_size: 256` in front of `virchow2`, which takes 224 px tiles, fails like this:

```text
catalog/pipelines/my-embeddings.yaml:steps[0].do[0]: model `virchow2` takes image uint8[3,224,224] at 0.5 mpp (model virchow2), but `tiles` at steps[0].foreach gives image uint8[3,256,256] at 0.5 mpp (tile_size: 256). ...
```

When it passes, regenerate the schemas and `docs/reference/` and commit them with your file, as [Development Setup](development.md#check-your-change) describes.

## Offer It in EMPAIA

A `providers.empaia` block turns the pipeline into an EMPAIA app, which the control plane registers when it starts and after it reloads a changed catalog. The block from `catalog/pipelines/prostate-cancer.yaml`:

```yaml
providers:
  empaia:
    name: Prostate cancer
    name_short: ProstCa
    description: Classifies prostate tissue, and shows the tissue, the cancer probability and slide statistics.
    modes:
      standalone:
      preprocessing:
        triggers:
          - {tissue: PROSTATE, stain: H_AND_E}
    outputs:
      background_mask: {type: continuous_pixelmap}
      probability_mask: {type: continuous_pixelmap}
      maximum_prediction: {type: float}
      average_prediction: {type: float}
      positivity_coverage: {type: float}
    viewer:
      order: [probability_mask, background_mask]
      outputs:
        probability_mask:
          render: shader
          label: Prostate Heatmap
          visible: true
          shader:
            type: heatmap
            params: {threshold: 65, opacity: 0.5, color: "#ffff00"}
        background_mask:
          render: shader
          label: Tissue mask
          visible: true
          shader:
            type: heatmap
            params: {threshold: 50, use_mode: clip, use_blend: mask}
```

| Key | Required | What it says |
| --- | --- | --- |
| `name` | yes | The app's name, 3 to 30 characters. Letters, digits, spaces, `-` and `_`. |
| `name_short` | yes | A short name, 3 to 10 characters from the same set. |
| `description` | yes | What the app finds, 3 to 900 characters. |
| `modes` | yes | `standalone`, `preprocessing` or both. A key with no value turns the mode on. |
| `inputs` | no | The EAD type of each pipeline input. |
| `outputs` | yes | The EAD type each published value is sent as. The app publishes them in the order listed. |
| `viewer` | no | Display settings of the case browser, per input and output. |

- **Modes.** In `standalone` mode a user starts the app on a slide; `standalone: {parameters: [stride_fraction]}` lists the parameters the user may set. In `preprocessing` mode EMPAIA runs the app on new slides whose tags match one of the `triggers`, with the slide alone, so a pipeline that requires another input can only be standalone. An input with `required: false` such as `region_of_interest` is fine: preprocessing runs without it, over the whole slide. A trigger's `tissue` and `stain` are EMPAIA tag IDs from `src/model_service/providers/empaia/tags.csv`, or `ANY`.
- **Inputs.** Each input's `type` picks a [converter](../reference/components.md#converters). Without an entry, an input of type `slide` is a `wsi` and one of type `regions` is a `rectangle`. For one or more drawn polygons, write `region_of_interest: {type: collection, items: polygon}`.
- **Outputs.** Each key is the name of a published value and `type` picks a [publisher](../reference/components.md#publishers). The app description keeps published values, inputs and parameters in one dictionary, hence the rule on published names. `continuous_pixelmap` publishes a `score_grid`; scores with several channels, such as one probability per class, need `channels` naming the class of each in channel order (`{type: continuous_pixelmap, channels: [Tumor, Stroma, Other]}`); each name, 3 to 30 letters, digits or `_`, is the key and the name of an EAD class the app declares. No publisher takes an `embedding_table` yet, so an embeddings pipeline can't be an app.
- **Viewer.** An output takes `render` (`shader`, `background`, `metric` or `none`), `visible` and `shader`. Which keys fit which EAD type is the case browser's schema, `src/model_service/providers/empaia/ead/aigopath-viewer.schema.json`, checked when the control plane builds the app.
- **Layer order.** `viewer.order` lists keys of `viewer.outputs`, the bottom layer first; outputs it leaves out come after. Write it when an app shows more than one map: the chart sorts mapping keys by name, so the order `outputs` is written in does not reach a deployment. An output with `use_mode: clip` and `use_blend: mask` in its shader's `params` is not drawn itself. It hides the layer below it wherever its own value is under its `threshold`, so it goes right after the layer it clips. The case browser has to follow the configured order; one that doesn't may leave the layer unclipped.
- **Several layers from one output.** A `group` shader draws the same output as several layers, for example one per threshold or one per channel. Every layer reads the output's data, so nothing is published twice:

  ```yaml
  shader:
    type: group
    order: [suspicious, confident]
    shaders:
      suspicious: {type: heatmap, name: Score over 50, params: {threshold: 50, color: "#ffff00"}}
      confident: {type: heatmap, name: Score over 95, params: {threshold: 95, color: "#ff0000"}}
  ```

  `order` is the drawing order; a layer it leaves out is not drawn, and without it the layers draw as written. A layer also takes `visible`. For one layer per channel, set `use_channel0` in its `params`: `r`, `g`, `b` and `a` are channels 0 to 3, and `use_channel_base0` is added for higher ones (`{use_channel0: r, use_channel_base0: 4}` reads channel 4). Groups need a case browser with the xOpat 3 viewer and group support.

[EMPAIA Integration](../architecture/empaia.md) explains registration and how a job flows.

## Next Step

After the pipeline file is ready, continue with the [Deployment Guide](deployment-guide.md). A new pipeline file needs a `helm upgrade` and no new image. Check that `pipelines` in your environment's `values.yaml` includes it, and that the models it calls deploy too: the chart refuses to render a pipeline whose model the release leaves out. To run it, see [HTTP API](http-api.md).

If a step you need is missing from [Components](../reference/components.md), continue with [Writing Components](writing-components.md).

## Related Guides

- [Adding New Models](adding-models.md)
- [Writing Components](writing-components.md)
- [Deployment Guide](deployment-guide.md)
- [HTTP API](http-api.md)
- [Troubleshooting](troubleshooting.md)
- [Architecture Overview](../architecture/overview.md)
