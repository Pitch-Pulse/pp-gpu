import asyncio
import threading
import time

import pytest

from pp_gpu.common.context import Priority, RequestContext
from pp_gpu.common.errors import ApiError
from pp_gpu.common.scheduler import Scheduler


def _ctx(priority: Priority, deadline_s: float | None = None) -> RequestContext:
    deadline = time.monotonic() + deadline_s if deadline_s is not None else None
    return RequestContext(request_id=priority.name, priority=priority, deadline=deadline)


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


def run(coro):
    return asyncio.run(coro)


def test_priority_order_while_busy():
    async def scenario():
        s = Scheduler()
        s.start()
        release = threading.Event()
        order: list[str] = []

        def block():
            release.wait(5)
            order.append("first")

        def record(name):
            return lambda: order.append(name)

        first = asyncio.create_task(s.submit(_ctx(Priority.live), block))
        await _settle()
        tasks = [
            asyncio.create_task(s.submit(_ctx(Priority.batch), record("batch"))),
            asyncio.create_task(s.submit(_ctx(Priority.live), record("live"))),
            asyncio.create_task(s.submit(_ctx(Priority.qa), record("qa"))),
        ]
        await _settle()
        release.set()
        await asyncio.gather(first, *tasks)
        await s.stop()
        return order

    assert run(scenario()) == ["first", "qa", "live", "batch"]


def test_result_and_timing():
    async def scenario():
        s = Scheduler()
        s.start()
        result, timing = await s.submit(_ctx(Priority.qa), lambda: 42)
        await s.stop()
        return result, timing

    result, timing = run(scenario())
    assert result == 42
    assert timing.queue_ms >= 0 and timing.infer_ms >= 0


def test_deadline_passes_in_queue_gives_504_and_job_is_dropped():
    async def scenario():
        s = Scheduler()
        s.start()
        release = threading.Event()
        ran: list[str] = []
        busy = asyncio.create_task(s.submit(_ctx(Priority.qa), lambda: release.wait(5)))
        await _settle()
        with pytest.raises(ApiError) as err:
            await s.submit(_ctx(Priority.live, deadline_s=0.05), lambda: ran.append("late"))
        release.set()
        await busy
        await s.submit(_ctx(Priority.live), lambda: None)  # worker moved past the dropped job
        await s.stop()
        return err.value, ran

    error, ran = run(scenario())
    assert error.status == 504 and error.code == "deadline_exceeded"
    assert ran == []


def test_batch_limit_gives_429_but_qa_is_accepted():
    async def scenario():
        s = Scheduler(batch_limit=1, retry_after_s=7)
        s.start()
        release = threading.Event()
        busy = asyncio.create_task(s.submit(_ctx(Priority.qa), lambda: release.wait(5)))
        await _settle()
        waiting = asyncio.create_task(s.submit(_ctx(Priority.batch), lambda: "b1"))
        await _settle()
        with pytest.raises(ApiError) as err:
            await s.submit(_ctx(Priority.batch), lambda: "b2")
        qa = asyncio.create_task(s.submit(_ctx(Priority.qa), lambda: "qa"))
        await _settle()
        release.set()
        results = await asyncio.gather(busy, waiting, qa)
        await s.stop()
        return err.value, [r[0] for r in results]

    error, results = run(scenario())
    assert error.status == 429 and error.headers["Retry-After"] == "7"
    assert results[1:] == ["b1", "qa"]


def test_exception_propagates():
    async def scenario():
        s = Scheduler()
        s.start()

        def boom():
            raise ValueError("bad")

        with pytest.raises(ValueError):
            await s.submit(_ctx(Priority.live), boom)
        result, _ = await s.submit(_ctx(Priority.live), lambda: "still works")
        await s.stop()
        return result

    assert run(scenario()) == "still works"


def test_stream_yields_all_chunks_and_blocks_worker():
    async def scenario():
        s = Scheduler()
        s.start()
        order: list[str] = []

        def chunks():
            for i in range(3):
                time.sleep(0.01)
                yield bytes([i])
            order.append("stream-end")

        stream, queue_ms = await s.submit_stream(_ctx(Priority.qa), chunks)
        after = asyncio.create_task(s.submit(_ctx(Priority.qa), lambda: order.append("next")))
        received = b"".join([c async for c in stream])
        await after
        await s.stop()
        return received, queue_ms, order

    received, queue_ms, order = run(scenario())
    assert received == b"\x00\x01\x02"
    assert queue_ms >= 0
    assert order == ["stream-end", "next"]
