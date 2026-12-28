"""Runtime helpers for ChatStreamService (budget, runner factory, rate limits, deltas)."""
from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from app.config.settings import settings
from app.services.agent.runtime.cancellation import CancellationController
from app.services.agent.runtime.loop import AgentLoopRunner, NodeHost
from app.services.agent.runtime.stream_bus import StreamBus
from app.services.agent.tools.host import ToolHost
from app.services.core.redis_service import redis_cache_service


def _is_recoverable_fallback_error(exc: Exception) -> bool:
    if isinstance(exc, HTTPException):
        return False
    if isinstance(exc, (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError, TimeoutError)):
        return True
    if isinstance(exc, RuntimeError) and str(exc).strip().lower() == "graph unavailable":
        return True
    return type(exc).__name__ in {"ConnectTimeout", "ReadTimeout", "ConnectError", "RemoteProtocolError"}


class TaskBudgetExceeded(RuntimeError):
    def __init__(self, message: str, reason: str = "task_budget"):
        super().__init__(message)
        self.reason = reason


_ANONYMOUS_RUN_KEY_PREFIX = "__anonymous_llm_run_"
_PENDING_BUDGET_FLUSH_TASKS: set[asyncio.Task] = set()


def _schedule_budget_flush(coro) -> asyncio.Task:
    """Run a budget flush as a background task and keep a strong reference."""
    task = asyncio.ensure_future(coro)
    _PENDING_BUDGET_FLUSH_TASKS.add(task)
    task.add_done_callback(_PENDING_BUDGET_FLUSH_TASKS.discard)
    return task


def _create_native_runner(bus: StreamBus, cancellation: CancellationController) -> AgentLoopRunner:
    """Build the native runner (Phase 3). Patchable seam for tests."""
    from app.services.admin.runtime_config_service import get_runtime_bool

    host = (
        ToolHost(cancellation=cancellation, bus=bus)
        if get_runtime_bool("AGENT_TOOLS_ENABLED", True)
        else NodeHost()
    )
    return AgentLoopRunner(host=host, bus=bus, cancellation=cancellation)


class _StepUsageAccumulator:
    """Collects the token usage of the LLM steps of a single stream."""

    def __init__(self) -> None:
        self._usage_by_run: dict[str, tuple[int, int]] = {}
        self._pending_steps: set[str] = set()
        self.input_tokens = 0
        self.output_tokens = 0
        self.write_in_flight = False
        self._anonymous_runs = 0

    @property
    def has_pending_step(self) -> bool:
        """True when the pending usage belongs to at least one LLM step."""
        return bool(self._pending_steps)

    def record(
        self, run_key: str, input_tokens: int, output_tokens: int
    ) -> tuple[int, int]:
        """Register the usage of an LLM run and return the newly seen tokens."""
        if run_key:
            key = run_key
        else:
            self._anonymous_runs += 1
            key = f"{_ANONYMOUS_RUN_KEY_PREFIX}{self._anonymous_runs}__"
        previous_input, previous_output = self._usage_by_run.get(key, (0, 0))
        delta_input = max(0, input_tokens - previous_input)
        delta_output = max(0, output_tokens - previous_output)
        self._usage_by_run[key] = (
            max(previous_input, input_tokens),
            max(previous_output, output_tokens),
        )
        self.input_tokens += delta_input
        self.output_tokens += delta_output
        if delta_input or delta_output:
            self._pending_steps.add(key)
        return delta_input, delta_output

    def take(self) -> tuple[int, int]:
        """Return the pending usage and reset the accumulator."""
        pending = (self.input_tokens, self.output_tokens)
        self.input_tokens = 0
        self.output_tokens = 0
        return pending

    def clear_pending_steps(self) -> None:
        """Forget the steps that have just been written to the budget."""
        self._pending_steps.clear()


def _register_run_in_rate_limits(
    user_id: uuid.UUID,
    run_id: uuid.UUID,
    *,
    include_active: bool,
) -> None:
    """Register a chat run in the Redis rate limiter windows (blocking)."""
    r = redis_cache_service.redis
    if r is None:
        return
    now_ts = datetime.now(timezone.utc).timestamp()
    run_id_str = str(run_id)

    if include_active:
        active_key = f"chat:active:{user_id}"
        r.zadd(active_key, {run_id_str: now_ts + settings.CHAT_STREAM_TOTAL_TIMEOUT_SECONDS})
        r.expire(active_key, settings.CHAT_STREAM_TOTAL_TIMEOUT_SECONDS)

    minute_key = f"chat:minute:{user_id}"
    r.zadd(minute_key, {run_id_str: now_ts})
    r.expire(minute_key, 60)

    daily_key = f"chat:daily:{user_id}"
    r.zadd(daily_key, {run_id_str: now_ts})
    r.expire(daily_key, 86400)


def _delta_text_from_event(event: Any) -> str:
    """Extract streamed text from an SSE event dict (for memory extraction)."""
    if not isinstance(event, Mapping):
        return ""
    if event.get("event") not in (None, "message.delta"):
        return ""
    data = event.get("data")
    if isinstance(data, Mapping):
        content = data.get("content")
        return content if isinstance(content, str) else ""
    if isinstance(data, str):
        try:
            parsed = json.loads(data)
        except (TypeError, ValueError):
            return ""
        if isinstance(parsed, Mapping):
            content = parsed.get("content")
            return content if isinstance(content, str) else ""
    return ""
