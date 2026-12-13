"""Phase 3 contract tests: StreamBus sequencing/replay/closure."""
from __future__ import annotations

import asyncio

import pytest

from app.services.agent.runtime.stream_bus import StreamBus


@pytest.mark.anyio
async def test_publish_fails_fast_when_subscriber_queue_is_full():
    """Backpressure: a wedged consumer surfaces as RuntimeError instead of
    unbounded memory growth (Phase 4 review)."""
    bus = StreamBus(run_id="run-overflow", max_subscriber_queue=2)

    async def collect():
        return [event async for event in bus.subscribe(from_seq=0)]

    consumer = asyncio.create_task(collect())
    await asyncio.sleep(0.01)  # let the subscriber register its queue

    bus.publish("e1", {})
    bus.publish("e2", {})
    with pytest.raises(RuntimeError, match="consumer too slow"):
        bus.publish("e3", {})

    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer


@pytest.mark.anyio
async def test_seq_is_monotonic_and_payloads_roundtrip():
    bus = StreamBus(run_id="run-1")
    first = bus.publish("agent.plan", {"status": "started"})
    second = bus.publish("agent.code", {"status": "completed", "code": "x=1"})
    assert (first.seq, second.seq) == (1, 2)
    assert first.run_id == "run-1"
    assert second.payload["code"] == "x=1"
    bus.mark_closed()

    seen = [event async for event in bus.subscribe(from_seq=0)]
    assert [event.seq for event in seen] == [1, 2]
    assert [event.type for event in seen] == ["agent.plan", "agent.code"]


@pytest.mark.anyio
async def test_subscribe_from_seq_replays_only_newer_events():
    bus = StreamBus(run_id="run-2")
    bus.publish("a", {})
    bus.publish("b", {})
    bus.publish("c", {})
    bus.mark_closed()

    seen = [event async for event in bus.subscribe(from_seq=1)]
    assert [event.type for event in seen] == ["b", "c"]


@pytest.mark.anyio
async def test_multiple_consumers_each_receive_all_events():
    bus = StreamBus(run_id="run-3")

    async def collect(bus: StreamBus) -> list[str]:
        return [event.type async for event in bus.subscribe(from_seq=0)]

    consumer_a = asyncio.create_task(collect(bus))
    consumer_b = asyncio.create_task(collect(bus))
    await asyncio.sleep(0.01)  # let subscribers register
    bus.publish("first", {})
    bus.publish("second", {})
    bus.mark_closed()

    assert await asyncio.wait_for(consumer_a, 2) == ["first", "second"]
    assert await asyncio.wait_for(consumer_b, 2) == ["first", "second"]


@pytest.mark.anyio
async def test_live_events_arrive_after_replay_without_gaps():
    bus = StreamBus(run_id="run-4")
    bus.publish("before", {})

    collected: list[int] = []

    async def consume():
        async for event in bus.subscribe(from_seq=0):
            collected.append(event.seq)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.01)
    bus.publish("during", {})
    bus.mark_closed()
    await asyncio.wait_for(task, 2)
    assert collected == [1, 2]


@pytest.mark.anyio
async def test_bounded_history_drops_oldest_events():
    bus = StreamBus(run_id="run-5", max_history=3)
    for index in range(6):
        bus.publish(f"e{index}", {})
    bus.mark_closed()

    seen = [event async for event in bus.subscribe(from_seq=0)]
    assert [event.seq for event in seen] == [4, 5, 6]


@pytest.mark.anyio
async def test_mark_closed_is_idempotent_and_ends_subscribers():
    bus = StreamBus(run_id="run-6")
    bus.publish("only", {})
    bus.mark_closed()
    bus.mark_closed()  # second call is a no-op, not an error
    assert bus.closed is True

    seen = [event async for event in bus.subscribe(from_seq=0)]
    assert [event.type for event in seen] == ["only"]


@pytest.mark.anyio
async def test_subscribe_from_future_seq_after_close_ends_empty():
    bus = StreamBus(run_id="run-future")
    bus.publish("only", {})
    bus.mark_closed()
    seen = [event async for event in bus.subscribe(from_seq=99)]
    assert seen == []


def test_publish_after_close_raises():
    bus = StreamBus(run_id="run-7")
    bus.mark_closed()
    with pytest.raises(RuntimeError, match="closed"):
        bus.publish("late", {})
