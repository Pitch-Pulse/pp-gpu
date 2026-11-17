"""One priority queue in front of inference, one inference at a time.

- ``qa`` runs before ``live``, ``live`` before ``batch``; FIFO within the same priority.
- A request whose deadline passes while waiting gets 504. If it is still in the queue, the
  worker drops it when popped.
- ``batch`` requests are rejected with 429 + Retry-After once ``batch_limit`` are waiting.
  ``qa`` and ``live`` are never rejected.
- Inference functions are blocking (GPU) and run in a worker thread so the event loop stays free.
"""

import asyncio
import contextlib
import itertools
import logging
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pp_gpu.common.context import Priority, RequestContext
from pp_gpu.common.errors import deadline_exceeded, queue_full

log = logging.getLogger(__name__)

T = TypeVar("T")

_END = object()


def _ms(seconds: float) -> int:
    return max(0, round(seconds * 1000))


@dataclass
class Timing:
    queue_ms: int
    infer_ms: int

    def as_dict(self) -> dict[str, int]:
        return {"queue_ms": self.queue_ms, "infer_ms": self.infer_ms}


@dataclass(order=True)
class _Job:
    priority: int
    seq: int
    ctx: RequestContext = field(compare=False)
    future: asyncio.Future = field(compare=False)
    enqueued: float = field(compare=False)
    execute: Callable[[int], Awaitable[None]] | None = field(default=None, compare=False)
    abandoned: bool = field(default=False, compare=False)


class Scheduler:
    def __init__(self, batch_limit: int = 32, retry_after_s: int = 5) -> None:
        self.batch_limit = batch_limit
        self.retry_after_s = retry_after_s
        self._seq = itertools.count()
        self._batch_waiting = 0
        self._queue: asyncio.PriorityQueue[_Job] | None = None
        self._task: asyncio.Task | None = None

    # lifecycle -----------------------------------------------------------------------------

    def start(self) -> None:
        self._queue = asyncio.PriorityQueue()
        self._task = asyncio.create_task(self._worker(), name="pp-gpu-scheduler")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    # public API ----------------------------------------------------------------------------

    def batch_full(self) -> bool:
        return self._batch_waiting >= self.batch_limit

    async def submit(self, ctx: RequestContext, fn: Callable[[], T]) -> tuple[T, Timing]:
        """Run ``fn`` when its turn comes. Returns the result and queue/inference timing."""
        job = self._enqueue(ctx)

        async def execute(queue_ms: int) -> None:
            started = time.monotonic()
            try:
                result = await asyncio.to_thread(fn)
            except Exception as exc:
                if not job.future.done():
                    job.future.set_exception(exc)
                return
            if not job.future.done():
                job.future.set_result((result, Timing(queue_ms, _ms(time.monotonic() - started))))

        job.execute = execute
        return await self._wait(job)

    async def submit_stream(
        self, ctx: RequestContext, make_iter: Callable[[], Iterator[bytes]]
    ) -> tuple[AsyncIterator[bytes], int]:
        """Stream chunks from a blocking generator. Returns (chunks, queue_ms) once it starts.

        The worker stays busy until the generator ends, so streams also run one at a time.
        """
        job = self._enqueue(ctx)
        loop = asyncio.get_running_loop()
        chunks: asyncio.Queue[Any] = asyncio.Queue()
        cancel = threading.Event()

        def pump() -> None:
            try:
                for chunk in make_iter():
                    if cancel.is_set():
                        break
                    loop.call_soon_threadsafe(chunks.put_nowait, chunk)
                loop.call_soon_threadsafe(chunks.put_nowait, _END)
            except Exception as exc:
                loop.call_soon_threadsafe(chunks.put_nowait, exc)

        async def execute(queue_ms: int) -> None:
            if job.future.done():
                return
            job.future.set_result(queue_ms)
            await asyncio.to_thread(pump)

        job.execute = execute
        queue_ms = await self._wait(job)

        async def stream() -> AsyncIterator[bytes]:
            try:
                while True:
                    item = await chunks.get()
                    if item is _END:
                        return
                    if isinstance(item, BaseException):
                        raise item
                    yield item
            finally:
                cancel.set()

        return stream(), queue_ms

    # internals -----------------------------------------------------------------------------

    def _enqueue(self, ctx: RequestContext) -> _Job:
        if self._queue is None:
            raise RuntimeError("scheduler is not started")
        if ctx.priority == Priority.batch:
            if self.batch_full():
                raise queue_full(self.retry_after_s)
            self._batch_waiting += 1
        job = _Job(
            priority=int(ctx.priority),
            seq=next(self._seq),
            ctx=ctx,
            future=asyncio.get_running_loop().create_future(),
            enqueued=time.monotonic(),
        )
        self._queue.put_nowait(job)
        return job

    async def _wait(self, job: _Job) -> Any:
        remaining = job.ctx.remaining_s()
        try:
            if remaining is None:
                return await job.future
            return await asyncio.wait_for(asyncio.shield(job.future), timeout=max(remaining, 0))
        except TimeoutError:
            job.abandoned = True
            raise deadline_exceeded() from None

    async def _worker(self) -> None:
        assert self._queue is not None
        while True:
            job = await self._queue.get()
            if job.priority == Priority.batch:
                self._batch_waiting -= 1
            if job.abandoned or job.future.done():
                continue
            if job.ctx.expired():
                job.future.set_exception(deadline_exceeded())
                continue
            assert job.execute is not None
            try:
                await job.execute(_ms(time.monotonic() - job.enqueued))
            except Exception:
                log.exception("job %s failed outside inference", job.ctx.request_id)
