"""In-process StreamBus for native agent events (Phase 3).

Publishers (the native loop) push ``AgentEvent``s with monotonically
increasing ``seq``; consumers subscribe from a sequence number and receive a
replay of the bounded in-memory history followed by live events. Replay is
**in-process only** — same-process SSE reconnect resumes from this history
via the chat stream registry, but it does not promise resume across
processes (that would need durable storage, Phase 4).

The bus is bound to the event loop of its subscribers: ``publish`` and
``subscribe`` must be called from that loop's tasks (the native runner and
the SSE consumer live on the same loop).

Backpressure: subscriber queues are bounded. The loop emits a finite,
small number of events per run (bounded by max_turns × steps plus the
synthesis attempts), so a full queue means the consumer is wedged; the
bus fails fast with ``RuntimeError`` instead of growing memory without
limit while a slow consumer stalls.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

_CLOSED = object()


@dataclass(frozen=True)
class AgentEvent:
    seq: int
    run_id: str
    type: str
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


class StreamBus:
    """No ``@service_boundary`` by design: high-frequency in-process plumbing
    whose owning boundary is ``AgentLoopRunner.run``/``stream_events``."""

    def __init__(
        self,
        run_id: str,
        *,
        max_history: int = 1000,
        max_subscriber_queue: int = 4096,
    ) -> None:
        self.run_id = str(run_id)
        self._history: deque[AgentEvent] = deque(maxlen=max(1, int(max_history)))
        self._max_subscriber_queue = max(1, int(max_subscriber_queue))
        self._seq = 0
        self._subscribers: set[asyncio.Queue] = set()
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def last_seq(self) -> int:
        return self._seq

    def publish(self, event_type: str, payload: dict[str, Any] | None = None) -> AgentEvent:
        """Append one event and fan it out to live subscribers."""
        if self._closed:
            raise RuntimeError("StreamBus is closed")
        self._seq += 1
        event = AgentEvent(
            seq=self._seq,
            run_id=self.run_id,
            type=str(event_type),
            payload=dict(payload or {}),
        )
        self._history.append(event)
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                raise RuntimeError(
                    "StreamBus consumer too slow: subscriber queue full "
                    f"at seq={self._seq}"
                ) from None
        return event

    async def subscribe(
        self, from_seq: int = 0
    ) -> AsyncIterator[AgentEvent]:
        """Yield events with ``seq > from_seq``: history replay, then live.

        Ends when the bus is closed and the queue is drained.
        """
        queue: asyncio.Queue = asyncio.Queue(maxsize=self._max_subscriber_queue)
        # Register before snapshotting history so no live event can slip
        # between the replay and the live stream (single-loop, no awaits
        # between these two steps).
        self._subscribers.add(queue)
        replay = [event for event in self._history if event.seq > from_seq]
        already_closed = self._closed
        try:
            for event in replay:
                yield event
            if already_closed:
                # Closed before we subscribed: the sentinel was already sent
                # (to nobody), so return after the replay instead of hanging.
                return
            while True:
                item = await queue.get()
                if item is _CLOSED:
                    return
                if item.seq <= from_seq:
                    continue
                yield item
        finally:
            self._subscribers.discard(queue)

    def mark_closed(self) -> None:
        """Close the bus (idempotent): subscribers drain then stop."""
        if self._closed:
            return
        self._closed = True
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(_CLOSED)
            except asyncio.QueueFull:
                # Wedged consumer: drop the oldest queued event so the
                # close sentinel still lands and the subscriber can drain
                # and terminate instead of hanging forever.
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                try:
                    queue.put_nowait(_CLOSED)
                except asyncio.QueueFull:
                    pass


__all__ = ["AgentEvent", "StreamBus"]
