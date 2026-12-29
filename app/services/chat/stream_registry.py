from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field


@dataclass
class StreamAttachment:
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
    return False


__all__ = [
    "StreamAttachment",
    "StreamRegistry",
    "get_stream_registry",
    "never_disconnected",
]
