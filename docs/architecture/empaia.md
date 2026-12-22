# EMPAIA Integration

EMPAIA is a platform that runs pathology apps on slides and shows their results in a viewer. This page explains how a pipeline becomes an EMPAIA app, how the app is registered, and how one job runs. Terms are in the [Glossary](../glossary.md#empaia).

## What the Provider Is

EMPAIA is a [provider](overview.md#core-concepts-hierarchy): it decides where a run's inputs come from and where its result goes. Otherwise an EMPAIA job is a scheduled execution like any other, on the same runner and models and under the same capacity limits.

No container runs per job: Model Service talks to the App Service with the job's own token.

## From `providers.empaia` to an App

A pipeline is offered in EMPAIA when its file has a `providers.empaia` block. [Adding New Pipelines](../guides/adding-pipelines.md#offer-it-in-empaia) describes the keys. This is the block of `catalog/pipelines/prostate-cancer.yaml`, without its `viewer` settings:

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
    inputs:
      region_of_interest: {type: collection, items: polygon}
    outputs:
      background_mask: {type: continuous_pixelmap}
      probability_mask: {type: continuous_pixelmap}
      maximum_prediction: {type: float}
      average_prediction: {type: float}
      positivity_coverage: {type: float}
```

One pipeline becomes one app. Its description, the EAD, is generated from the block and the pipeline and validated against the EAD v3 schema. Registering the same pipeline again replaces its app, and renaming a pipeline makes a new app.

**Image.** Instead of a container image the app names `http::<target>/pipelines/<pipeline id>`, where `<target>` is this deployment's name among JES's HTTP targets (`empaia.marketplace.jesTarget`). The target's URL in JES (its `JES_HTTP_TARGETS` setting) must be `http://<release>-control-plane.<namespace>.svc.cluster.local:8080/v1/empaia`. That entry is part of the EMPAIA installation, not of this chart.

**Installation requirements.** The EMPAIA installation needs an App Service with RationAI's direct-access route (see [Slides](#slides)) and a JES with HTTP targets. Writing pixelmap tiles straight into pixelmapd's store (`empaia.pixelmapDirectWrite`) is optional.

## Registration

With a marketplace configured (`empaia.marketplace.url`), the control plane registers the apps itself, in the background. One pass does three things:

1. **Register** every app of the deployed catalog with its EAD, image and global configuration. The portal app's ID comes from the EAD namespace, so it stays the same. The app's ID also comes from the whole EAD, because a workbench scope keeps the EAD of the app ID it was opened with. A changed EAD therefore registers as a new app under the same portal app. Examinations opened before the change keep the old EAD, so start a new one to see the change.
2. **Align the preprocessing triggers**, when a Medical Data Service is configured (`empaia.marketplace.mdsUrl`). The control plane creates a trigger for each `{tissue, stain}` an app lists, marked with the creator ID `model-service:<jesTarget>`, and deletes those it created that no app lists any more.
3. **Retire** the apps it owns that no deployed pipeline has any more: those whose namespace starts with `org.empaia.rationai.` and whose image starts with `http::<jesTarget>/`.

A pass runs at control-plane start and whenever the set of apps changes, so a change to `providers.empaia` takes effect with a `helm upgrade` alone. A failed pass is retried every 60 seconds.

Two deployments that share one EMPAIA installation need different `jesTarget` values, or each retires the other's apps.

!!! note
    Registration posts to the routes of the marketplace mock that EMPAIA test installations run (`/v1/custom-mock/portal-apps`). A production marketplace lists apps through its portal's review instead.

## One Job

```mermaid
sequenceDiagram
    participant U as User (viewer) or EMPAIA (trigger)
    participant JES as Job Execution Service (JES)
    participant CP as Control Plane (/v1/empaia)
    participant AS as App Service
    participant PR as Pipeline Runner
    U->>JES: start a job of the app
    JES->>CP: POST /v1/empaia/pipelines/{id}<br/>(app_api, job_id, access_token)
    Note over CP: Submission (admit the execution)
    CP->>AS: read configuration, mode, parameters, inputs
    CP-->>JES: 202, Location /v1/empaia/executions/{execution}
    JES->>CP: polls GET .../executions/{execution}
    Note over CP: Scheduler Worker
    CP->>PR: run the resolved pipeline
    PR->>AS: locate the slide, read drawn shapes, report progress
    Note over PR: write the outputs in the job's workspace
    PR-->>CP: result
    CP->>AS: publish the outputs, then finalize the job
```

### Submission

JES posts three fields:

```json
{"app_api": "<App Service URL>", "job_id": "<job>", "access_token": "<job token>"}
```

Before anything is stored, the adapter:

1. refuses an `app_api` that is not an origin (no path) listed in `empaia.apiUrls`;
2. refuses a pipeline that is not deployed or has no `providers.empaia`.

A parameter value the pipeline does not accept refuses the job with 422.

### Modes and Priority

- `standalone`: started by a user in the viewer, who draws the region and fills in the listed parameters. The job has every input. High priority.
- `preprocessing`: started by EMPAIA for a new slide that matches a trigger. The job has the slide only. Normal priority.

The scheduler claims high-priority executions first. An optional input is taken when the job has it, so one pipeline with an optional `region_of_interest` serves both modes.

### Parameters

A job's value of a pipeline parameter is, later entries winning:

1. the pipeline's `default`;
2. the app's configuration in the installation (global and customer sections), for keys that are parameters of the pipeline. The app's description declares no such keys, so this applies only where the installation accepts undeclared ones;
3. in standalone mode, the value the user entered, for the parameters listed under `modes.standalone.parameters`.

Other configuration keys are ignored and logged.

### Inputs

Shapes are in level-0 pixels of the slide.

### Slides

Model Service does not download slides. The `wsi` converter links the slide service's file into the workspace. It finds the file through the route `GET /v3/rationai/{job}/slides/{key}/direct-access`, which RationAI's extension of the App Service adds; on an App Service without it every job fails. The converter links the file instead of copying it, so the deployment mounts the installation's slide volume read-only at the path the slide service uses (`empaia.slideVolume`), in the control plane and in the workers.

These are refused:

- a slide for which the slide service gives no path, or whose App Service has no direct-access route;
- a path that, with links resolved, lies outside the slide volume's mount path;
- a MIRAX slide whose data directory is a symbolic link.

A path that does not exist in the runner's pod is a retryable failure.

### Outputs

When the run has succeeded, the control plane publishes each output file listed under `providers.empaia.outputs`, in that order, through the publisher recorded at admission. Every listed output must be in the run's result. A published value left out of the list stays a file of the run and is never sent. The control plane prepares every output (reads and checks its file) before the first write, so a bad file fails the job before EMPAIA has changed:

- `continuous_pixelmap` publishes a score grid as a pixelmap on the slide. A grid of several channels needs `channels`, which names the class of each: the EAD declares them in `classes` and the output's `channel_classes`, and the pixelmap maps each channel index to its class. The pixelmap's range is [0, 1] and the publisher refuses a grid with scores outside it, so the grid must hold probabilities, not logits.
- `primitive` publishes a `value` file as one `bool`, `integer`, `float` or `string` on the slide.

Other value types have no publisher, so a pipeline whose listed output is an embedding table or regions cannot be offered in EMPAIA. Publishing a new EAD type means writing a publisher ([Writing Components](../guides/writing-components.md#empaia-converters-and-publishers)).

## Failure Behaviour

**A job that cannot be admitted** is refused at submission: 422 for a request that will never work, and 503 `scheduling_unavailable` with the message "EMPAIA AppService is temporarily unavailable" when the App Service does not answer or answers 429 or 5xx, so JES can try again.

**A run that fails** is retried like any execution. When it fails for good or is cancelled, the control plane removes the job's workspace and reports the failure to the App Service.

**A publication that fails** is retried while nothing may have been written: a refused 429, or a failed read before the first write. Once a write may have landed, the execution fails with `empaia_finish_failed` or `provider_finish_outcome_unknown`, see [Troubleshooting](../guides/troubleshooting.md#empaia-jobs).

A resent write can misreport one that already landed, so a failure after the first write, even between two outputs, is never retried.

**Deadlines.** The execution's deadline never lies beyond the job token's expiry, since reporting a failure needs the token.

## Enabling EMPAIA

Turning EMPAIA on is a step of the [Deployment Guide](../guides/deployment-guide.md#enable-empaia-optional), every key is in the [Configuration Reference](../guides/configuration-reference.md#7-empaia-settings), and symptoms and fixes are in [Troubleshooting](../guides/troubleshooting.md#empaia-jobs).

## Related Guides

- [Adding New Pipelines](../guides/adding-pipelines.md#offer-it-in-empaia)
- [Writing Components](../guides/writing-components.md#empaia-converters-and-publishers)
- [Request Lifecycle](request-lifecycle.md)
- [Deployment Guide](../guides/deployment-guide.md)
