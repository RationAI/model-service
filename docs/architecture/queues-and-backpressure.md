# Queues and Backpressure

To maintain stability and prevent overload, Ray Serve implements queueing mechanisms at multiple levels, and the control plane and the pipeline runner add their own on top. Understanding these queues is critical for tuning latency and handling load spikes.

## Simplified Queue Model

There are two main places a model request can wait:

1.  **Proxy Handle Queue**: Waiting to be assigned to a replica.
2.  **Replica Execution Queue**: Assigned to a replica, waiting for execution (or batching).

A scheduled pipeline run waits in three more places before its tiles reach those two, from the outside in:

```mermaid
flowchart LR
    SQ["Scheduler queue<br/>(executions in PostgreSQL)"]
    RQ["Pipeline runner queue<br/>(runs)"]
    TF["Tiles in flight<br/>(inside one run)"]
    MQ["Model's handle queue + replica<br/>(sections 1, 2)"]
    SQ --> RQ --> TF --> MQ
```

A synchronous run skips the scheduler queue. A raw inference request enters at the model's handle queue.

## 1. Proxy-Side Queue (`max_queued_requests`)

When a request arrives at the HTTP Proxy (or via a Deployment Handle), it is routed to a logical deployment. If all specific replicas are busy, the request waits in a queue managed by the proxy/handle.

- **Config**: `serving.max_queued_requests` in the model file (16 × `batching.max_size` by default)
- **Behavior**:
  - Controls the maximum number of requests allowed to wait for assignment.
  - If the queue is full, new requests are immediately rejected with a **503 Service Unavailable** error (or a `BackPressureError` in Python).
  - Inside a pipeline run a refused call stops the run, and the execution goes back to `queued` without counting the attempt, as in [Cold Starts of Scheduled Runs](#cold-starts-of-scheduled-runs). The run starts over on the next try.

### Why limit this?

Without a limit, a system under heavy load might accept requests until it runs out of memory or latency becomes unacceptable. Fail-fast behavior is often preferred over unbounded waiting.

## 2. Replica-Side Queue (`max_ongoing_requests`)

Once a request is assigned to a specific replica, it counts as "ongoing" for that replica.

- **Config**: `serving.max_ongoing_requests` in the model file (2 × `batching.max_size` by default)
- **Behavior**:
  - Limits how many concurrent requests a single replica can process _or_ have buffered.
  - If a replica is at its limit, the proxy considers it "busy" and will not assign new requests to it (they will wait in the Proxy Queue instead).

### Usage with Batching

Requests sitting in the model host's [batching buffer](batching.md) count towards `max_ongoing_requests`.

- **Warning**: If `max_ongoing_requests` is set too low (e.g., lower than `batching.max_size`), you might throttle your own batching mechanism because the replica will never accept enough requests to fill a batch.

## 3. Scheduler Capacity (the pipeline runner's seats)

Scheduled runs wait in PostgreSQL, not in Ray, so they wait in priority order.

- **Config**: none of its own. The chart passes the control plane `RUNNER_SEATS`, the runner's `max_ongoing_requests` times its `autoscaling_config.max_replicas`.
- **Behavior**:
  - A processing attempt is claimed only while fewer than `RUNNER_SEATS` attempts hold a live lease, counted over every control-plane pod. A claimed run so finds a seat and never bounces off a full runner.
  - The next free seat goes to the due attempt with the highest priority, then the earliest due, then the oldest. A `standalone` EMPAIA job is claimed before queued `preprocessing` jobs; one already running is not interrupted.
  - Publication and reports hold no seat and are claimed first.
  - Synchronous runs take a runner seat the scheduler does not count; a scheduled run claimed meanwhile waits in the runner's queue.
  - Runs that share a model share its batches; how they share it is Ray Serve's.
  - The queue itself is unbounded: an execution stays `queued` until a seat is free or its deadline passes.

## 4. Pipeline Runner Queue (`pipelineRunner.deployment`)

- **Config**: `max_ongoing_requests`, `max_queued_requests`, `autoscaling_config` and `backpressure_config` under `pipelineRunner.deployment` in the chart values.
- **Behavior**:
  - One runner replica executes up to `max_ongoing_requests` runs at once, and `max_queued_requests` more wait. The chart refuses a `max_queued_requests` below the seats, so runs claimed while the runner scales up wait for it.
  - A full queue refuses the run with `429` and `Retry-After` (`backpressure_config`). A refused run never started.
  - The runner scales to zero when idle.

## 5. Tiles in Flight per Run (`max_concurrent_tasks`)

- **Config**: `num_threads` and `max_concurrent_tasks` under `pipelineRunner.userConfig` in the chart values.
- **Behavior**:
  - A run keeps at most `max_concurrent_tasks` tiles in flight, or the stage's largest `batching.max_size` if that is larger. This also bounds the run's memory.
  - `num_threads` threads read tiles and run component steps, per run.

## Backpressure flow

1.  **Client** sends a request.
2.  **HTTP Proxy** receives it.
3.  **Check Replica capacity**: Are there replicas with `ongoing_requests < max_ongoing_requests`?
    - **Yes**: Forward request to one of them.
    - **No**: Enqueue request in the Proxy Queue.
4.  **Check Proxy Queue capacity**: Is `current_queue_size < max_queued_requests`?
    - **Yes**: Request waits.
    - **No**: Reject request immediately (Fail).

### Cold Starts of Scheduled Runs

With `min_replicas: 0` the runner and every model start from nothing, and a GPU worker may need minutes. A scheduled run waits for that in the scheduler queue.

Before each attempt the control plane asks the pipeline runner whether it is ready, and the runner asks each model `describe()` (waiting up to `model_wait_seconds`). When no replica answers in time or the runner's queue is full, the execution goes back to `queued` without counting the attempt and frees its slot. The next try comes after a backoff that doubles from `controlPlane.initialBackoffSeconds` up to `controlPlane.maximumBackoffSeconds`, or after the refusal's `Retry-After` if longer.

This repeats until a replica answers or the deadline passes. Each round is logged as `execution requeued` with the reason.

A control plane that shuts down gracefully puts its processing runs back in the queue the same way, within five seconds, so a rolling update does not wait out `controlPlane.leaseSeconds`; the attempt is not counted. A provider finish it held is cancelled but not released, since its write may have started; it waits for the lease to expire, and recovery then fails a publication that had begun writing. A pod that dies waits for the lease the same way.

Keep `controlPlane.maximumBackoffSeconds` at most half of every deployment's `downscale_delay_s`, or a replica that came up for the run can be removed as idle before the run returns.

A synchronous caller gets these refusals as a retryable `429` `pipeline_runner_backpressure`, often on the first call after an idle period. Retry after a pause or schedule the run.

## Tuning Guidelines

| Scenario                       | Recommendation                                                                                                   |
| :----------------------------- | :--------------------------------------------------------------------------------------------------------------- |
| **High Throughput / Batching** | Increase `serving.max_ongoing_requests` to ensure replicas can buffer enough work to form full batches.          |
| **Latency Sensitive**          | Decrease `serving.max_queued_requests` to fail fast rather than returning stale responses after a long wait.     |
| **Memory Constrained**         | Lower both values to prevent OOM errors by limiting the number of incomplete requests in system memory.          |
| **Several slides at once**     | Raise `serving.max_replicas` of the model, and the runner's seats.                                               |
| **More scheduled runs**        | Raise the runner's `max_ongoing_requests` or `max_replicas`, and its `max_queued_requests` to match.              |
| **Fewer cold starts**          | Set `serving.min_replicas: 1` for the model, at the cost of a GPU held while idle.                               |
| **`model_failed` under load**  | If the runner's log shows Serve refused the calls, raise `serving.max_queued_requests` or lower the runner's seats. |
