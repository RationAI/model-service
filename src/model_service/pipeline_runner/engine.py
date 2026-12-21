"""The stage engine: runs a compiled plan on one set of inputs.

Stages run one after the other, in the order the file lists them. A step is
one map of its item. A loop maps its starting item, cuts it with its split,
and streams the pieces through the rest of its maps: at most the in-flight
count of keys at once, results delivered in key order, and a key the split
drops still counts toward progress. Its gather collects them into the one item
the next stage reads.

The run holds its values in a store: each input, read once at the start, and
each stage's value, under the key the plan gives it. A stage reads its
arguments from the store and passes them to its components. Each value is
released once the last stage that reads it is done, so the system temp
folder holds only the gather results still needed, and on any failure or
cancellation. A gather's result may be a temporary file, so at most two exist
at once: the one being read and the one being made.

Each published value is written in its format, as `<name>.<extension>`, into a
staging directory as its stage ends. The directory is committed to its
destination at the end of the run by one rename, or not at all; a run that
publishes nothing creates no destination.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from components import Others
from model_service.pipeline_runner.plan import Fan
from model_service.pipeline_runner.staging import Staging, check_destination
from model_service.pipeline_runner.store import Store
from model_service.pipeline_runner.threads import in_thread
from model_service.pipeline_runner.timing import Timings


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Iterable, Mapping
    from concurrent.futures import Executor, Future

    from components import Cut, Items, Key
    from model_service.pipeline_runner.plan import Mapper, Plan, Stage


logger = logging.getLogger(__name__)
PROGRESS_LOG_SECONDS = 60


@dataclass(frozen=True)
class Concurrency:
    """How much of one run happens at once; the defaults are the replica settings'.

    Attributes:
        read_threads: Threads for slide reads and component steps.
        in_flight: Keys being processed at once, at least; a stage raises it
            to its largest model batch.
    """

    read_threads: int = 2
    in_flight: int = 4

    def __post_init__(self) -> None:
        """Refuse limits below one.

        Raises:
            ValueError: If a limit is below one.
        """
        if self.read_threads < 1 or self.in_flight < 1:
            raise ValueError("read_threads and in_flight must be at least 1")


def ignore_progress(_: float) -> None:
    """Drop a progress report.

    Args:
        _: The share of the run done.
    """


@dataclass(frozen=True)
class _Run:
    """What every stage of one run shares.

    Attributes:
        pool: The read pool, for splits' loads and component steps.
        timings: Where each call is timed.
        in_flight: Keys in flight at least; a stage raises it to its largest
            model batch.
        name: What logs call the run.
    """

    pool: Executor
    timings: Timings
    in_flight: int
    name: str


async def run_plan(
    plan: Plan,
    inputs: Mapping[str, Path],
    output_dir: Path,
    *,
    concurrency: Concurrency = Concurrency(),
    report_progress: Callable[[float], None] = ignore_progress,
) -> dict[str, Path]:
    """Run a plan and write its published values into a directory, or nothing.

    Cancelling the calling task stops the run; like any failure, it leaves no
    output, no staging file and no temporary map behind, and the destination
    as it was.

    Args:
        plan: The plan, built for this run.
        inputs: Input name to local path; one the pipeline declares optional
            may be left out.
        output_dir: The directory to write the published values to; it must
            not exist or be empty.
        concurrency: Read threads and keys in flight.
        report_progress: Takes the share of the run done, 0 to 1: the loops
            completed plus the current loop's share of its keys (skipped
            keys included), over the number of loops. A plan of one loop
            reports exactly its keys' share. Called once per key, so it must
            be cheap.

    Returns:
        The path of each published value by its name; empty if the plan
        publishes nothing.

    Raises:
        InvalidInvocation: For an output directory that is a file, has
            entries or cannot be made, or from a component that finds the
            inputs unusable.
        RunFailure: From a model or a component that fails.
    """
    check_destination(output_dir)
    started = time.monotonic()
    timings = Timings()
    files: dict[str, str] = {}
    loops_done = 0
    with ExitStack() as stack:
        staging = stack.enter_context(Staging(output_dir))
        store = stack.enter_context(Store())
        try:
            for name, declared in plan.inputs.items():
                store.open_input(name, declared, inputs.get(name))
            # The pool joins its reads before the store releases the values
            # they read, and the slide closes with them.
            with ThreadPoolExecutor(max_workers=concurrency.read_threads) as pool:
                run = _Run(pool, timings, concurrency.in_flight, plan.name)
                for stage in plan.stages:
                    share = partial(
                        _loop_share, report_progress, loops_done, plan.loops
                    )
                    items, release = await _run_stage(
                        run,
                        stage,
                        store.read(stage.main),
                        store.bind(stage.others),
                        share,
                    )
                    store.put(stage.key, items, release)
                    loops_done += stage.work.loops
                    if (output := stage.output) is not None:
                        await in_thread(
                            None,
                            timings.time,
                            f"output {output.name}",
                            output.write,
                            staging.path(output.file_name),
                            items,
                        )
                        files[output.name] = output.file_name
                    store.drop(*stage.done)
            if plan.loops == 0:
                report_progress(1.0)
            directory = staging.commit() if files else None
        finally:
            logger.info(
                "pipeline %s: %d stages in %.1f s; per stage: %s",
                plan.name,
                len(plan.stages),
                time.monotonic() - started,
                timings,
            )
    return {name: directory / file for name, file in files.items()} if directory else {}


def _loop_share(
    report: Callable[[float], None], before: int, loops: int, done: float
) -> None:
    """Report a loop's share of the run: completed loops plus its own share.

    Args:
        report: Takes the share of the whole run done, 0 to 1.
        before: How many loops are done before this one.
        loops: The number of loops in the run.
        done: The share of the loop's keys done, 0 to 1; skipped keys count.
    """
    report((before + done) / loops)


async def _run_stage(
    run: _Run,
    stage: Stage,
    start: Items | None,
    others: Others,
    progress: Callable[[float], None],
) -> tuple[Items, Callable[[], None] | None]:
    """Run a stage from the item its main argument takes to its value.

    If anything fails after the gather opened, it releases the gather.

    Args:
        run: What the run's stages share.
        stage: The stage.
        start: The one item bound to its main argument.
        others: What it bound to its other arguments.
        progress: Takes the share of a loop's keys done.

    Returns:
        The step's items, or the gather's one item, and what frees it, if
        anything backs it.
    """
    assert start is not None, "a main argument is never an optional input"
    work = stage.work
    if not isinstance(work, Fan):
        return await _map(run, work, start, others), None
    fan = work
    opened = False
    try:
        with fan.split.cut(start, others) as cut:
            fan.gather.open(cut.grid, fan.collects, fan.producer)
            opened = True
            await _stream(run, fan, cut, progress)
        items = await in_thread(
            run.pool, run.timings.time, fan.gather.name, fan.gather.close
        )
        return items, fan.gather.release
    except BaseException:
        if opened:
            _release_gather(fan)
        raise


def _release_gather(fan: Fan) -> None:
    """Release a gather's result, logging what fails.

    Args:
        fan: The loop whose gather failed after it opened.
    """
    try:
        fan.gather.release()
    except Exception:
        logger.exception("gather %s failed to release its result", fan.gather.name)


async def _map(run: _Run, mapper: Mapper, items: Items, others: Others) -> Items:
    """Apply a map to some items and record how long it took.

    Args:
        run: What the run's stages share.
        mapper: The map.
        items: The items.
        others: What the step bound to its other arguments.

    Returns:
        What it gives.
    """
    began = time.perf_counter()
    try:
        return await mapper.apply(items, others, run.pool)
    finally:
        run.timings.add(mapper.label, time.perf_counter() - began)


async def _stream(
    run: _Run, fan: Fan, cut: Cut, progress: Callable[[float], None]
) -> None:
    """Stream the pieces of a cut through the fan's maps into its gather.

    Args:
        run: What the run's stages share.
        fan: The stage's fan.
        cut: The open split.
        progress: Takes the share of keys done.
    """
    reads: set[Future[Items]] = set()
    keys = list(cut.keys)
    total = len(keys)
    done = 0
    last_log = time.monotonic()

    def deliver(items: Items) -> None:
        """Hand a finished key's items to the gather and report progress.

        Args:
            items: The items, possibly none.
        """
        nonlocal done, last_log
        if len(items):
            run.timings.time(fan.gather.name, fan.gather.add, items)
        done += 1
        progress(done / total)
        if time.monotonic() - last_log >= PROGRESS_LOG_SECONDS:
            last_log = time.monotonic()
            logger.info(
                "pipeline %s: %d of %d keys; per stage: %s",
                run.name,
                done,
                total,
                run.timings,
            )

    async def process(key: Key) -> Items:
        """Load one key's pieces and map them.

        Args:
            key: The split's key.

        Returns:
            The items that reached the end of the stage.
        """
        read = run.pool.submit(
            contextvars.copy_context().run,
            run.timings.time,
            fan.split.name,
            cut.load,
            key,
        )
        reads.add(read)
        read.add_done_callback(reads.discard)
        items = await asyncio.wrap_future(read)
        for mapper in fan.after_split:
            if not len(items):
                break
            items = await _map(run, mapper, items, Others())
        return items

    if not keys:
        progress(1.0)
    try:
        await _stream_keys(
            keys,
            process,
            deliver,
            in_flight=max(run.in_flight, fan.batch_size),
        )
    finally:
        # Cancelling a key leaves its thread reading; the cut must not close under it.
        await _join(reads)


async def _join(reads: set[Future[Items]]) -> None:
    """Wait for the read threads to finish, however often the task is cancelled.

    Args:
        reads: The reads still running.

    Raises:
        CancelledError: Once the reads are done, if the task was cancelled
            while it waited.
    """
    if reads:
        await in_thread(None, wait, list(reads))


async def _stream_keys[K, R](
    keys: Iterable[K],
    process: Callable[[K], Coroutine[Any, Any, R]],
    deliver: Callable[[R], None],
    *,
    in_flight: int,
) -> None:
    """Process every key with at most `in_flight` keys at once.

    Results reach `deliver` in key order, so a gather sees the same order on
    every run. A failure or a cancellation cancels the keys still running and
    waits for them before it propagates.

    Args:
        keys: The keys, in run order.
        process: Turns one key into its result.
        deliver: Takes one finished key's result; it runs on the event loop.
        in_flight: Keys processed at once.
    """
    pending: deque[asyncio.Task[R]] = deque()

    async def settle_one() -> None:
        """Wait for the oldest task and deliver its result."""
        # The head stays registered until it is done, so cancelling the run
        # reaches it.
        result = await pending[0]
        pending.popleft()
        deliver(result)

    try:
        for key in keys:
            if len(pending) >= in_flight:
                await settle_one()
            pending.append(asyncio.create_task(process(key)))
        while pending:
            await settle_one()
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
