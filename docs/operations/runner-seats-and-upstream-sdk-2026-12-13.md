# Runner seats and the upstream EMPAIA SDK on rationai-test, 2026-12-13

Two deploys:

- `unit-aeaf64ae` (revision 64): the scheduler claims processing only while the
  pipeline runner has a free seat. The seats are counted across both
  control-plane pods.
- `unit-6b4a90e8` (revision 65): the EMPAIA SDK comes from upstream
  `feat/development` (`cac731d8`) instead of the fork. Upstream now vendors
  EMPAIA-Models in place of the GitHub submodule, and returns the job
  configuration and mode already typed.

## Local results

`uv run pytest`: 752 passed, 1 skipped at `aeaf64ae` and at `6b4a90e8`. Ruff,
format and mypy are clean.

## Live results (rationai-infra-test-ns, release `model-service`)

**Seat round, revision 64: inconclusive.** A script scheduled five
`prostate-heatmap` jobs at once and set the last to priority HIGH directly in
the database, because the public API takes no priority. The claims came out
as expected:

- claim order: job1, job2, job5 (HIGH), job3, job4;
- at most 2 processing leases at once;
- both control-plane pods held leases.

No job ran, though. No GPU on the cluster was free for the whole night ("0/51
nodes are available ... cannot allocate all claims"), so every claim was
requeued from the readiness check, about 20 times per job. The five jobs were
cancelled.

**Seat round, revision 65: passed.** The same script ran again once a GPU was
free (12:26 to 12:30 UTC). A warm-up job brought `prostate-classifier-1` up,
then five jobs were scheduled at once:

| Time (UTC) | Claimed | Priority | Leases held |
|---|---|---|---|
| 12:28:37 | job2, job1 | NORMAL | 2 |
| 12:29:22 | job5 | HIGH | 2 |
| 12:29:25 | job3 | NORMAL | 2 |
| 12:30:09 | job4 | NORMAL | 1 |

- job5, raised to HIGH after the others, took the first seat that freed up,
  ahead of the older job3 and job4.
- There were never more than 2 processing leases, the runner's seat count.
- Both control-plane pods held leases.
- All five succeeded on their first attempt with no requeue: the claims that
  found no seat stayed queued instead of bouncing off the runner.

**Deploy, revision 65.** No execution was queued or running beforehand. The
RayService moved to cluster `model-service-xlzc9`. The control plane and the
Ray images report `rationai-empaia` at `cac731d8`.

**EMPAIA preprocessing job.** An MDS preprocessing request on prostate slide
`7a072fd9-0967-4c0a-a8fc-b57aaf408321` started our app's job `cb438cac`, and
also the other team's app `bc636862`. In model-service the job became execution
`b9d7b4ea`, at priority NORMAL:

| Time (UTC) | Event |
|---|---|
| 12:05:44 | admitted, 202 |
| 12:06:44 | requeued: the pipeline runner was still starting on a cold CPU worker |
| 12:08:00, 12:09:11 | requeued: no `prostate-classifier-1` replica yet, because the GPU worker was pulling the image |
| 12:11:13 | heatmap pixelmap written directly to HDF5 storage, 18 tiles on levels 6 to 8 |
| 12:11:24 | succeeded, finished at EMPAIA on the first attempt |

The new SDK calls all ran in this job: configuration, mode, inputs, slide path
and the finish report. The control plane logged one asyncio `Unclosed
connection` to `test-jobs-app-api`. It is the known SDK warning, seen on EMPAIA
runs since 2026-10-29, not a change from this SDK.

**Cleanup.** The GPU worker scaled to zero once the run was over.

## Standalone jobs from the case browser

**Two failed jobs, revision 65.** Standalone ProstHM jobs `236f384f` and
`632088d3` failed with "EMPAIA rejected the application request". The App
Service answered 404 to `GET inputs/region_of_interest` and to
`POST outputs/heatmap`. Its input validation said "region_of_interest of type
collection not available on MDS". Each job's input was a single `rectangle`
annotation, though the registered EAD declares a collection of polygons. The
examination's workbench scope, opened on 2026-11-25, held a copy of the EAD
from that day, which declared a rectangle. The app ID came from the namespace
alone, so the 2026-12-05 change to polygons kept the ID. The panel drew from
the scope's old EAD, while the App Service checked jobs against the current
one.

Admission had also probed the region of interest with a GET and read the 404
as "not given", so the first job ran over the whole slide before it failed.

**Fixes.**

- `aa58b49b`: a job takes the inputs its mode declares in the EAD. A failed
  App Service call is logged, and its message names the call and status.
- `db7b666b`: the app ID also hashes the EAD, so a changed EAD registers as a
  new app under the same portal app.

**Revision 66** (`unit-db7b666b`). The prostate app registered as app
`2a23f53a` under portal app `8e76c21e`, with the polygon-collection EAD. A
new examination offered polygon drawing. Standalone job `3556d526` with two
drawn polygons became execution `23555193`:

| Time (UTC) | Event |
|---|---|
| 14:32:44 | admitted at priority HIGH |
| 14:34:33 | requeued once: no `prostate-classifier-1` replica yet |
| 14:34:49 | heatmap written directly to HDF5 storage, 3 tiles on levels 6 to 8 |
| 14:34:50 | succeeded; region of interest read (200), output posted (200), finalized |
