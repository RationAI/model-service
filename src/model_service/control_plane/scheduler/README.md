# Execution scheduler

Durable executions of pipelines. Raw model requests are not executions: they
go straight to the model's Ray Serve ingress. An execution's target
(`targets.py`) is its pipeline ID, the models it calls, and the
resolved document with its digest; every attempt sends that document to the
pipeline runner.
`ExecutionScheduler` admits, reads and cancels; its worker claims due work and
moves it through processing and provider finish.

| Module | Owns |
| --- | --- |
| `execution_scheduler.py` | Admission (resolves the pipeline, validates the provider), views, cancellation, worker lifetime |
| `worker.py`, `running_work.py` | Claim loop, lease renewal, dispatch, settlement |
| `dispatch.py` | Calling the pipeline runner over HTTP |
| `transitions/` | Every state change: admit, claim, renew, settle, cancel, lease recovery, deadlines. `ExecutionTransitions` holds one object per concern (`admission`, `leases`, `outcomes`, `expiry`); leases and outcomes get the expiry object for deadline checks |
| `transitions/work.py` | What each work kind means: `WORK` maps every stored `WorkKind` to a `Work` (`Processing`, `Publication`, `Report`) that gives its attempt counter, retry policy, deadline, whether it holds a runner seat, leased and waiting status and endings; `ProviderWork` adds the mutation mark, the outcome for the provider and the status after it. Transitions, queue, worker and views ask the object instead of comparing kinds |
| `internal_state.py`, `status.py` | Internal records, the scheduler's error codes |
| `protocols.py` | `PipelineResolver` and `PipelineDispatch`, what the scheduler resolves and runs pipelines through, and the errors a dispatch raises |
| `queue.py` | Which work is due, which attempt is claimed next (work holding no runner seat, publication and reports, first; then processing while a seat is free; each by priority, then due time, then age), what maintenance fixes |
| `store/repository.py` | `ExecutionRepository`: every operation (admit, claim, renew, settle, cancel, maintain) as one transaction over a storage, applying `queue.py` and `transitions/`; encrypts provider contexts and drops them once work ends |
| `store/storage.py` | What a storage must do: read and write records in transactions, and serialize claims |
| `targets.py` | What an execution runs |
| `store/postgres/` | `PostgresStorage`: rows over a pooled connection; row locks guard each record's changes and one transaction-scoped advisory lock serializes claims |
| `store/migrations/` | Yoyo migrations, applied at startup ([guide](store/migrations/README.md)) |
| `store/protected_context.py` | AES-GCM encryption of provider secrets at rest |

Request and view types, statuses and the `Scheduler` interface routes use are
in `contracts/scheduling.py`; the provider interface (identify, prepare,
finish) is `contracts/provider.py`.

## Lifecycle

```text
queued ──claim──► running (processing) ──result──► running (provider finish) ──► succeeded
   ▲                  │ retryable failure / lost lease                │ failure
   └──── backoff ─────┘                                               ▼
                      │ permanent failure, attempts exhausted    failed ──► failure report
cancel ─────────────────────────────────────────────────────► cancelled ──► cancellation report
```

- An attempt sends the document stored at admission, whatever the catalog
  holds now.
- A processing attempt is claimed only while the pipeline runner has a free
  seat: fewer live processing leases, over the whole cluster, than
  `RUNNER_SEATS` (the chart's runner `max_ongoing_requests` x `max_replicas`).
  A claimed run so never bounces off a full runner, and the next free seat
  goes to the highest-priority due job. How runs share a model is Ray Serve's.
- A runner that isn't ready (`GET /pipelines/ready` within
  `RUNNER_READY_SECONDS`) or rejects with 429, e.g. a model without a replica
  yet, is retried without spending an attempt.
- When the worker is cancelled at shutdown, a claim still in processing goes back to
  the queue at once, within 5 s, with its attempt kept and the usual backoff. A
  provider finish is cancelled but not released, since its mutation may have
  started; once its lease expires, recovery fails a publication that had begun
  writing (`provider_finish_outcome_unknown`).
- A publication whose failure is final or whose outcome is unknown is not
  retried; the execution fails and the provider gets a failure report. A
  retryable failure with a known outcome is retried, up to
  `PROVIDER_FINISH_ATTEMPTS`.
- Leases are renewed every third of their duration. Renewal errors are retried
  until the lease would have expired; then the attempt stops and the next
  maintenance pass (every poll interval) recovers it. Every write checks the
  fencing token, so a stale worker cannot overwrite a newer attempt.

Tests: `tests/control_plane/scheduler/test_execution_scheduler.py` (scheduler and worker behaviour)
and `tests/control_plane/scheduler/test_execution_repository.py` (claim order, capacity, leases,
deadlines, credentials), both on `ExecutionRepository` over the in-memory storage in
`tests/support/memory_repository.py`. No test runs `PostgresStorage` or the migrations.
