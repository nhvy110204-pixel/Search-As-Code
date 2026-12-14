"""In-process registry of resumable chat-stream attachments.

A public ``stream_events`` call pumps the inner generator into this
attachment's bounded SSE buffer in a background task. The HTTP consumer
reads from the buffer; if it disconnects, the producer keeps running
(detached) until it finishes or a grace watchdog cancels it when nobody
reattaches. A reconnect with the same ``client_request_id`` looks the
attachment up by run id and replays from its event cursor.

Scope limit: this registry is the same-process fast path only. Every
pumped event is also journaled durably (``chat_stream_events``), so a
resume landing on another worker — or after a restart — falls back to
journal replay/polling in ``ChatStreamService`` instead of failing.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field


@dataclass
class StreamAttachment:
    """One pumped chat stream: buffered SSE events plus producer state."""

    run_id: str
    assistant_message_id: str
    user_id: str
    client_request_id: str | None
    events: list[dict[str, str]] = field(default_factory=list)
    base_id: int | None = None
    updated: asyncio.Event = field(default_factory=asyncio.Event)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    producer_task: asyncio.Task | None = None
    watchdog_task: asyncio.Task | None = None
    consumers: int = 0
    last_active_at: float = field(default_factory=time.monotonic)


class StreamRegistry:
    """Run-id keyed attachment store for same-process SSE resume.

    No ``@service_boundary`` by design: in-process plumbing whose owning
    boundaries are ``ChatStreamService.prepare_stream``/``stream_events``
    (mirrors ``StreamBus``).
    """

    def __init__(self) -> None:
        self._by_run_id: dict[str, StreamAttachment] = {}

    def register(self, attachment: StreamAttachment) -> None:
        self._by_run_id[attachment.run_id] = attachment

    def get(self, run_id: str) -> StreamAttachment | None:
        return self._by_run_id.get(run_id)

    def remove(self, run_id: str, attachment: StreamAttachment | None = None) -> None:
        current = self._by_run_id.get(run_id)
        if attachment is None or current is attachment:
            self._by_run_id.pop(run_id, None)


_default_registry: StreamRegistry | None = None


def get_stream_registry() -> StreamRegistry:
    global _default_registry
    if _default_registry is None:
        _default_registry = StreamRegistry()
    return _default_registry


async def never_disconnected() -> bool:
    """Producer-side disconnect probe: detachment is handled by the pump,
    never by cancelling the underlying run."""
    return False


__all__ = [
    "StreamAttachment",
    "StreamRegistry",
    "get_stream_registry",
    "never_disconnected",
]
