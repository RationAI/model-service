# Glossary

## Catalog

- **binding**: `{parameter: <name>}` as an option's value, which then takes the parameter's value.
- **catalog**: `catalog/models/<id>.yaml` and `catalog/pipelines/<id>.yaml`. The file name is the ID.
- **argument**: A value a component reads, bound with `from:`. The main argument takes the step above by default.
- **component**: A class in `src/components/` that a catalog file names with `use:` (models) or `step:` (pipelines). Listed in [Components](reference/components.md).
- **digest**: SHA-256 of what decides a model's outputs: `loader`, `runtime`, `pre`, `post`, `input`, `output` and `batching.max_size`.
- **environment**: One deployment target, with Helm values and patches in `deploy/helm/environments/<environment>/`.
- **model**: A file in `catalog/models/`. See [Adding New Models](guides/adding-models.md).
- **input**: A value a run brings, declared under a pipeline's `inputs` with a type and whether it is required. An optional one has the value `X?`.
- **keep_as**: Names a step's value so later steps can read it.
- **loop**: `foreach` a split, `do` per-item steps, `combine` a gather.
- **option**: A literal or `{parameter: …}` on a step that sets how its component works.
- **output**: The file a run writes for one published value: `<published name>.<extension>` in the run's output directory (`output_dir`).
- **parameter**: An entry of a pipeline's `parameters`, with a `default`, that a caller may set per run.
- **patch**: `<environment>/models/<id>.yaml` or `<environment>/pipelines/<id>.yaml`: only the keys that differ there, deep-merged over the base file.
- **pipeline**: A file in `catalog/pipelines/`. See [Adding New Pipelines](guides/adding-pipelines.md).
- **published value**: A value a step marks `publish: <name>`. A pipeline publishes any number of them; the name is unique and differs from every input and parameter.
- **step**: An entry of a pipeline's `steps`: `{step: <name>, …}`, `{model: <id>}` or a loop.

## Data

- **data format**: A versioned file layout: `score_grid`, `mask_grid`, `score_pyramid`, `embedding_table`, `regions`, `value`. See [Data Formats](reference/formats.md).
- **gather**: Collects many items into one: `stitch`, `stack`.
- **grid**: Tile size and stride of a split. A gather uses it to put the results back.
- **item**: One element of a value, such as a tile, with key, data and placement.
- **item transform**: A transform that needs placements or other arguments than the main one, so only a pipeline can name it.
- **mask**: Where on a slide something holds, given by `tissue_otsu`, `saturation_tissue`, `mask_image`, `threshold` and `intersect`. It is always a picture, a yes/no raster on a slide level, so it can be published as a `mask_grid`, counted and intersected. `tiles` lists masks under `masks` and skips the tiles any of them rules out. Drawn **regions** (polygons at level 0) are a value of their own, bound to `regions` of `tiles`.
- **placement**: An item's position, size and level scale on the slide.
- **split**: Turns one item into many: `tiles`.
- **transform**: Maps each item to one item. One that works on bare arrays also fits `pre` and `post`.
- **value**: What flows from step to step: value type, dtype, shape, resolution, and whether it is one item or many.
- **value store**: What a run holds while it runs: its inputs and each step's value, each released after the last step that reads it.
- **value type**: `slide`, `image`, `image_file`, `mask`, `scores`, `score_pyramid`, `embedding`, `table`, `value` or `regions`.

## Running

- **control plane**: The FastAPI service outside Ray: HTTP API, scheduler, catalog loader.
- **execution**: A scheduled run stored in PostgreSQL. Status: `queued`, `running`, `succeeded`, `failed` or `cancelled`.
- **model host**: The Ray Serve deployment class behind every model, one Serve application each at `/<model-id>`.
- **pipeline runner**: The Serve application `pipeline-runner` that executes pipelines.
- **provider**: Where a run's inputs come from and its output directory goes: `shared_storage` for HTTP callers, the EMPAIA provider for EMPAIA jobs.
- **raw inference**: One tile sent straight to a model with `POST /<model-id>/` on Ray Serve.
- **shared storage**: A file system that callers and the pipeline runner both reach.
- **synchronous run**: `POST /v1/pipelines/<id>/run`. It waits for the result and stores nothing.

## EMPAIA

How these fit together is in [EMPAIA Integration](architecture/empaia.md).

- **app**: What a pipeline with a `providers.empaia` block becomes in EMPAIA.
- **App Service**: The EMPAIA API a job reads inputs from and writes results to.
- **converter**: Turns an EMPAIA input, such as a `wsi` or a `polygon`, into the file a pipeline reads.
- **EAD**: EMPAIA App Description: an app's inputs, outputs and modes, generated from the pipeline file.
- **JES**: Job Execution Service. It posts jobs to `POST /v1/empaia/pipelines/<id>`.
- **mode**: How an app's jobs start: `standalone` by a user, `preprocessing` by EMPAIA for new slides.
- **publisher**: Sends one of a pipeline's output files to EMPAIA as an EAD type, such as `continuous_pixelmap`.
- **trigger**: A tissue and stain tag pair. EMPAIA preprocesses slides that carry it with the app.

## Ray

- **deployment**: A scalable unit inside a Serve application. Not a Kubernetes Deployment.
- **RayService**: The KubeRay resource that manages a Ray cluster and its Serve applications.
- **replica**: One running instance of a deployment. A model's replica holds its weights in memory.
- **Serve application**: What Ray Serve deploys under one route: each model, and the pipeline runner.
- **worker group**: Ray worker pods with one resource profile.
