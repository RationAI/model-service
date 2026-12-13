# Review fixes on rationai-test, 2026-12-13

Image `unit-b1b65182`, release `model-service` revision 67 in
`rationai-infra-test-ns`. The branch holds the fixes from the pre-submission
review: one failure-code set, model versions checked per tile, a typed
`describe()`, shutdown that hands claims back, a busy model retried per tile,
EMPAIA converters and publishers stored by component name, and guards on slide
level, mask shape and pixelmap range.

## Local results

`uv run pytest`: 753 passed, 1 skipped. Ruff, mypy and
`uv run -m tools.generate --check` clean.

## Live results

**Deploy.** No execution was queued or running beforehand. Only the image tags
changed in the release. The RayService moved to cluster `model-service-l48v4`.

**Normal run.** A scheduled `prostate-heatmap` job on a cold runner was turned
away twice while the runner started (`processing_rejections` 2) and kept its
attempt each time, then succeeded on attempt 1. Its model handle was verified
through the typed `describe()`.

**Control plane stopped mid-run.** Both control-plane pods were deleted 4 s
into a scheduled run (execution `a7e8ecd8`):

| Time (UTC) | Event |
|---|---|
| 18:46:45 | claimed, attempt 1 |
| 18:46:50 | both pods deleted |
| 18:46:51 | back in the queue: attempts 0, rejections 1, no lease |
| 18:47:00 | claimed by a new pod, attempt 1 |
| 18:47:18 | succeeded |

The runner log shows Ray Serve cancelling the first attempt at 18:46:50, after
547 of 1883 model calls, so the two attempts did not run side by side. Before
this change the job would have waited out the 300 s lease and lost the attempt.

A rolling restart (`oc rollout restart`) did not reach a running job: on a warm
GPU the job finished on the old pod before that pod was stopped.

**EMPAIA preprocessing job.** An MDS preprocessing request on prostate slide
`7a072fd9-0967-4c0a-a8fc-b57aaf408321` became execution `377bb03b`. Admission
stored the slide converter as `"use": "wsi"`. The job succeeded and finished at
EMPAIA on the first attempt.

**EMPAIA standalone job.** A job started from the case browser with polygon
ROIs became execution `2f4bbbc2`. Admission stored `"use": "wsi"` and
`"use": "collection"`. One requeue while the GPU worker scaled up from zero
(`pipeline runner not ready`), at no attempt cost; then it succeeded and
finished at EMPAIA on the first attempt.

**Not exercised live.** The busy-model retry needs a full model queue; only its
unit test covers it.

The control plane logged the known SDK `Unclosed connection` warning on the
EMPAIA runs, as before.
