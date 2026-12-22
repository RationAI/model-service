# HTTP API

This document describes the control plane's API: how to list what is deployed, start a pipeline run, follow it and read its output. Terms are in the [Glossary](../glossary.md). Raw inference on one tile goes to the model's own route instead, see [Available Models & Endpoints](../available-models.md). From Python, the [RationAI SDK](https://github.com/RationAI/rationai-sdk-python) wraps these routes: `client.pipelines.run` or `schedule`, `client.executions.wait`, and `rationai.formats.read` for the output.

## Overview of Endpoints

All endpoints take and return JSON.

| Route | What it does |
| --- | --- |
| `GET /v1/models` | List the deployed models. |
| `GET /v1/models/{model_id}` | One model. |
| `GET /v1/pipelines` | List the deployed pipelines. |
| `POST /v1/pipelines/{pipeline_id}/schedule` | Store a run as an execution and return at once. |
| `POST /v1/pipelines/{pipeline_id}/run` | Run a pipeline and wait for the result. |
| `GET /v1/executions/{execution_id}` | One execution. |
| `POST /v1/executions/lookup` | Many executions in one call. |
| `POST /v1/executions/{execution_id}/cancel` | Cancel an execution. |
| `GET /healthz`, `/readyz`, `/healthz/deployments`, `/healthz/catalog` | Health, see [Troubleshooting](troubleshooting.md#quick-triage-checklist). |

The control plane also serves `/v1/empaia/...` routes, which EMPAIA's Job Execution Service calls. See [EMPAIA Integration](../architecture/empaia.md).

## Base URL and Authentication

If you were given the service's URL, set `API` to it and skip the port forward. Otherwise, the control plane is the Service `<release>-control-plane` on port 8080. From your machine, forward the port:

```bash
kubectl port-forward -n <namespace> svc/<release>-control-plane 8080:8080
export API=http://localhost:8080
```

**Authentication is off by default.** Every request is accepted, so the network is the only guard. `src/model_service/http/auth.py` has two hooks for a deployment that needs more: an `Authenticator` that refuses with `401` `unauthenticated`, and an `Authorizer` that refuses with `403` `forbidden`. Each route is tagged with one action (`read_catalog`, `run`, `schedule`, `read_execution`, `cancel_execution`) the authorizer decides on. No chart value turns them on: enforcing them is a code change that passes an `Access` with your `Authenticator` and `Authorizer` to `create_app` in `build_control_plane` (`src/model_service/control_plane/app_factory.py`). They guard the routes on this page. The `/v1/empaia/*` routes are for the EMPAIA Job Execution Service, which sends no credentials: keep them on the internal network, out of reach of callers.

Every response carries an `X-Request-ID` header, the one you sent or a new one. It is in each of the request's log lines.

---

## Step 1: See What Is Deployed

```bash
curl "$API/v1/pipelines"
```

One entry of the reply, shortened:

```json
{
  "id": "prostate-cancer",
  "summary": "Prostate cancer probability map, tissue mask and slide statistics.",
  "inputs": {
    "slide": {"type": "slide", "required": true},
    "region_of_interest": {"type": "regions", "required": false}
  },
  "outputs": {
    "probability_mask": {
      "file_name": "probability_mask.npz",
      "format": "score_grid",
      "media_type": "application/vnd.rationai.score-grid+npz; version=1"
    },
    "maximum_prediction": {
      "file_name": "maximum_prediction.json",
      "format": "value",
      "media_type": "application/vnd.rationai.value+json; version=1"
    }
  },
  "parameters": {
    "stride_fraction": {
      "schema": {"type": "number", "minimum": 0.0625, "maximum": 1, "multipleOf": 0.0625},
      "default": 0.5
    }
  },
  "models": ["prostate-classifier-1"],
  "providers": {"empaia": {}}
}
```

`inputs` are the files a run names, with their type and whether the run must give them, `outputs` each value it publishes with the name of the file it is written to (a pipeline may publish several, or none), `parameters` what a run may change, `models` the models it calls, and `providers` the file's `providers` block.

`GET /v1/models` lists the models. Each has its `id`, its `declaration` (the model file after the environment's patch), its `digest` and the deployed `pipelines` that call it. `GET /v1/models/{model_id}` returns one; an ID that is not deployed is `404` `unknown_model`.

---

## Step 2: Schedule a Run

A whole slide takes minutes. Scheduling stores the run as an execution and returns at once; the scheduler runs it and retries it after a retryable failure.

```bash
curl -X POST "$API/v1/pipelines/prostate-cancer/schedule" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: $(uuidgen)" \
  -d '{
        "inputs": {"slide": {"kind": "shared_path", "path": "slides/a.mrxs"}},
        "input_access": {"kind": "shared_storage", "state": {"root": "/mnt/data"}},
        "output_dir": "out/a"
      }'
```

| Field | Required | Meaning |
| --- | --- | --- |
| `inputs` | yes | One entry per input the pipeline reads: `{"kind": "shared_path", "path": <relative path>}`. Every required input, and no other name. |
| `input_access` | yes | Always `{"kind": "shared_storage", "state": {"root": <directory>}}`. |
| `parameters` | no | Parameters that differ from the defaults, see [Step 5](#step-5-change-a-parameter). |
| `output_dir` | no | The directory, relative to the root, that gets the run's files: one per published value, named `<published name>.<suffix>` (`heatmap.npz` for a `score_grid`, `.tif` for a `score_pyramid`, `.h5` for an `embedding_table`, `.json` for a value). It must not exist or be empty, or the request is refused with `422`. Left out, it is `<pipeline id>-<execution id>` at the root, for example `prostate-cancer-3f2a...`; a synchronous run has no execution id, so a random one stands in. A pipeline that publishes nothing creates no directory. |
| `requested_timeout_seconds` | no | A positive integer. The deadline is admission time plus this, six hours by default. A longer value is cut to 24 hours. |

Any other key is refused. Rules for the paths:

- `root` must be an existing directory within an allowed root (chart value `sharedStorageRoots`).
- `path` and `output_dir` are relative to `root`. An absolute path, a backslash, an empty, `.` or `..` segment, or a symlink out of the root is refused.
- An input must be an existing regular file. `output_dir` must not exist or be an empty directory; missing folders above it are created. The files appear together: the run writes them into a hidden directory next to it, which is renamed to `output_dir` when the run ends.

`root` is a directory on the shared storage as the deployment mounts it (`/mnt/data` here), not a path on your machine. Ask whoever runs the deployment which root you may use and how to put slides there.

**The `Idempotency-Key` header is required** and must be a UUID. The first request with a key creates an execution and answers `202`. The same request with the same key answers `200` with the same execution and `"created": false`. The same key with a different pipeline, body or timeout answers `409` `schedule_conflict`.

```json
{
  "execution": {
    "id": "d91a79b3-4c14-49e7-8131-d31304e96543",
    "pipeline_id": "prostate-cancer",
    "models": ["prostate-classifier-1"],
    "pipeline_digest": "96e557d023f45c14f217bbf3f36a5f9496e95ca52f889b791522e686eae13fb4",
    "status": "queued",
    "parameters": {"stride_fraction": 0.5, "min_valid_fraction": 0.5},
    "result": null,
    "error": null,
    "provider_pending": false
  },
  "created": true
}
```

| Status | Code | When |
| --- | --- | --- |
| `404` | `unknown_pipeline` | No deployed pipeline has this ID. |
| `422` | `invalid_request` | The header is missing or not a UUID, or the body, a parameter, the inputs, the root or a path is not acceptable. The `message` says which. |
| `503` | `scheduling_unavailable` | The database does not answer. Retryable, and safe to repeat with the same key. |

The execution keeps the pipeline as resolved at admission, so a later catalog change does not change what it computes.

---

## Step 3: Poll Until It Finishes

```bash
curl "$API/v1/executions/d91a79b3-4c14-49e7-8131-d31304e96543"
```

`status` moves from `queued` to `running` and ends as `succeeded`, `failed` or `cancelled`. It can return to `queued` before a retry and while it waits for a model replica. Once it has succeeded, `result` names the file of each published value, by its published name:

```json
{
  "status": "succeeded",
  "result": {
    "outputs": {
      "background_mask": {
        "path": "/mnt/data/out/a/background_mask.npz",
        "media_type": "application/vnd.rationai.score-grid+npz; version=1"
      },
      "probability_mask": {
        "path": "/mnt/data/out/a/probability_mask.npz",
        "media_type": "application/vnd.rationai.score-grid+npz; version=1"
      },
      "maximum_prediction": {
        "path": "/mnt/data/out/a/maximum_prediction.json",
        "media_type": "application/vnd.rationai.value+json; version=1"
      },
      "average_prediction": {
        "path": "/mnt/data/out/a/average_prediction.json",
        "media_type": "application/vnd.rationai.value+json; version=1"
      },
      "positivity_coverage": {
        "path": "/mnt/data/out/a/positivity_coverage.json",
        "media_type": "application/vnd.rationai.value+json; version=1"
      }
    },
    "models": {
      "prostate-classifier-1": {
        "digest": "d79f2f99e5c0085e06b0cfcccc0d63a27ef323764ad030e1461420048f6ce001",
        "weights_revision": "<what the loader fetched>",
        "execution_providers": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
      }
    }
  }
}
```

- `outputs`: the file's absolute path on the server's mount and its versioned media type. The result carries the path, not the bytes.
- `models`: what each model reported when the run started. `execution_providers` lists what the runtime runs on, so a fallback from the GPU to the CPU shows.
- `error`: on a failed execution, `{"code": …, "message": …}` instead. The codes are listed in [Troubleshooting](troubleshooting.md#a-run-or-execution-failed).
- `provider_pending`: `true` while a failure or cancellation still has to be cleaned up or reported.

`POST /v1/executions/lookup` with `{"ids": [...]}` returns up to 1000 executions in the order asked, leaving out unknown IDs. An unknown ID on `GET` is `404` `unknown_execution`.

To run several slides, schedule one execution per slide, each with its own `output_dir`, and follow them with one lookup:

```python
import time, uuid
import requests

API = "http://localhost:8080"
ids = []
for name in ["a", "b", "c"]:
    body = {
        "inputs": {"slide": {"kind": "shared_path", "path": f"slides/{name}.mrxs"}},
        "input_access": {"kind": "shared_storage", "state": {"root": "/mnt/data"}},
        "output_dir": f"out/{name}",
    }
    reply = requests.post(
        f"{API}/v1/pipelines/prostate-cancer/schedule",
        json=body,
        headers={"Idempotency-Key": str(uuid.uuid4())},
    )
    ids.append(reply.json()["execution"]["id"])
while True:
    executions = requests.post(f"{API}/v1/executions/lookup", json={"ids": ids}).json()
    if all(e["status"] in ("succeeded", "failed", "cancelled") for e in executions):
        break
    time.sleep(30)
for e in executions:
    print(e["id"], e["status"], e["result"] or e["error"])
```

To stop a run:

```bash
curl -X POST "$API/v1/executions/d91a79b3-4c14-49e7-8131-d31304e96543/cancel"
```

It returns the execution as `cancelled`; one that already ended is returned unchanged. If the run was already delivering its output, the directory can still appear at `output_dir`.

The execution routes answer `503` `scheduling_unavailable` when the database does not answer.

---

## Step 4: Read the Output

The files appear in `output_dir` once the run has succeeded. The paths in `result` are on the same shared storage, so read them from wherever you mount that storage. `prostate-cancer` writes its maps as `score_grid`s, NumPy `.npz` archives, and its statistics as `value` JSON files:

```python
import numpy as np

grid = np.load("/mnt/data/out/a/probability_mask.npz")
scores = grid["values"]  # float32, (channels, rows, columns), 0..1
scored = ~np.isnan(scores[0])  # bool, (rows, columns): False where no tile was analysed
print(scores.shape, float(scores[0][scored].mean()))
```

`episeg-heatmap` writes a `score_pyramid`, a pyramidal BigTIFF that opens lazily in any TIFF viewer (QuPath, xOpat, OpenSlide, pyvips). The embedding pipelines write an `embedding_table`, an HDF5 file. [Data Formats](../reference/formats.md) describes each format.

---

## Step 5: Change a Parameter

Put the parameters you want to change in `parameters`. With `stride_fraction` at 1 the tiles sit side by side instead of overlapping by half: about a quarter of the time, and a coarser heatmap.

```bash
curl -X POST "$API/v1/pipelines/prostate-cancer/schedule" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: $(uuidgen)" \
  -d '{
        "inputs": {"slide": {"kind": "shared_path", "path": "slides/a.mrxs"}},
        "input_access": {"kind": "shared_storage", "state": {"root": "/mnt/data"}},
        "parameters": {"stride_fraction": 1.0},
        "output_dir": "out/a-coarse"
      }'
```

A value the schema refuses, or a name the pipeline does not declare, is a `422`. The execution's `parameters` shows every value the run uses, defaults included.

---

## Step 6: Run and Wait Instead

`POST /v1/pipelines/{pipeline_id}/run` takes the same body with `deadline_at` (ISO 8601 with a time zone, in the future) instead of `requested_timeout_seconds`. It holds the connection open and answers `200` with the `result`. It stores nothing, retries nothing, and abandons the run if you disconnect.

```bash
curl -X POST "$API/v1/pipelines/prostate-cancer/run" \
  -H "Content-Type: application/json" \
  -d '{
        "inputs": {"slide": {"kind": "shared_path", "path": "slides/a.mrxs"}},
        "input_access": {"kind": "shared_storage", "state": {"root": "/mnt/data"}},
        "output_dir": "out/a",
        "deadline_at": "'"$(date -u -d '+30 minutes' +%Y-%m-%dT%H:%M:%SZ)"'"
      }'
```

The `date` call is GNU `date`.

| Status | Code | When |
| --- | --- | --- |
| `404` | `unknown_pipeline` | No deployed pipeline has this ID. |
| `422` | `invalid_request` | The body, a parameter, the inputs, the root, a path or the deadline is not acceptable. A request the runner refuses carries the same code, and a scheduled execution it refuses fails with it. |
| `429` | `pipeline_runner_backpressure` | The runner has no capacity or is still starting, or a model has no replica ready yet. Retryable, with a `Retry-After` header when the runner gave one. |
| `503` | `pipeline_runner_unavailable` | The connection to the runner failed, so the run may have happened. Retryable. |
| `503`, `504`, `502`, `500` | a [run failure code](troubleshooting.md#a-run-or-execution-failed) | The run started and failed. `503` when `retryable` is true. |

---

## Errors

Every error the `/v1` routes raise has one shape; an unknown route or a wrong method answers FastAPI's default `{"detail": "Not Found"}` or `{"detail": "Method Not Allowed"}`, and an unexpected failure answers a plain `500` without this envelope:

```json
{
  "detail": {
    "code": "invalid_request",
    "message": "missing inputs: slide",
    "retryable": false
  }
}
```

`code` is stable and meant for programs. `message` is for people and safe to show. `retryable` says whether the same request may succeed later. A scheduled execution is retried after a retryable failure until its attempts are used up, then fails with the last attempt's code, see [Request Lifecycle](../architecture/request-lifecycle.md).

## Related Guides

- [Available Models & Endpoints](../available-models.md)
- [Troubleshooting](troubleshooting.md)
- [Request Lifecycle](../architecture/request-lifecycle.md)
- [Data Formats](../reference/formats.md)
