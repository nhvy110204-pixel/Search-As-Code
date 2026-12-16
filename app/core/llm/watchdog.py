"""Idle watchdog for LLM streams (Phase 1).

Three timers protect a stream:

* **idle timeout** — no chunk for ``idle_timeout_s`` seconds before the
  stream finished => :class:`LLMError` with code ``timeout`` (retryable by
  the gateway only if nothing was emitted yet);
* **total timeout** — optional whole-attempt deadline
  (``total_timeout_s``) so a provider dripping chunks just under the idle
  limit cannot stretch one attempt without bound;
* **usage-trailer grace** — after a chunk carrying ``finish_reason``, wait at
  most ``grace_after_finish_s`` (default 1.0s) for a trailing usage chunk;
  if none arrives the stream simply ends instead of hanging until the idle
  timeout.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from app.core.llm.types import LLMError, LLMFailureCode

logger = logging.getLogger(__name__)


async def _closeIterator(iterator: Any) -> None:
    aclose = getattr(iterator, "aclose", None)
    if callable(aclose):
        try:
            result = aclose()
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            logger.debug("Failed to close watched LLM stream iterator", exc_info=True)
        return
    close = getattr(iterator, "close", None)
    if callable(close):
        try:
            result = close()
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            logger.debug("Failed to close watched LLM stream iterator", exc_info=True)


async def watch_stream(
    stream: Any,
    *,
    idle_timeout_s: float | None,
    grace_after_finish_s: float = 1.0,
    provider: str = "",
    model: str = "",
    total_timeout_s: float | None = None,
) -> AsyncIterator[Any]:
    """Yield chunks from ``stream`` (async iterable or iterator) with timers.

    The idle timer bounds silence between chunks; ``total_timeout_s`` (when
    positive) additionally bounds the whole attempt, so a provider dripping
    a chunk just under the idle limit still cannot stretch one attempt
    without limit. The usage-trailer grace after ``finish_reason`` is exempt
    from the total deadline, matching its end-of-stream semantics.
    """
    iterator = stream.__aiter__() if hasattr(stream, "__aiter__") else stream
    finished = False
    deadline = (
        time.monotonic() + total_timeout_s
        if total_timeout_s is not None and total_timeout_s > 0
        else None
    )
    try:
        while True:
            deadline_capped = False
            if finished:
                timeout: float | None = grace_after_finish_s
            else:
                timeout = idle_timeout_s
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise LLMError(
                            LLMFailureCode.TIMEOUT,
                            f"LLM stream exceeded total timeout {total_timeout_s}s for this attempt",
                            provider=provider,
                            model=model,
                        )
                    if timeout is None or timeout <= 0 or remaining < timeout:
                        # The attempt deadline is the binding constraint for
                        # this wait: remember it so a timeout that fires a
                        # hair early is still reported as the total timeout.
                        timeout = remaining
                        deadline_capped = True
            try:
                if timeout is None or timeout <= 0:
                    chunk = await iterator.__anext__()
                else:
                    chunk = await asyncio.wait_for(iterator.__anext__(), timeout=timeout)
            except StopAsyncIteration:
                return
            except (asyncio.TimeoutError, TimeoutError):
                if finished:
                    # No usage trailer within the grace window: end cleanly.
                    logger.debug(
                        "LLM stream ended after finish_reason without a usage "
                        "trailer provider=%s model=%s",
                        provider,
                        model,
                    )
                    return
                if deadline_capped or (
                    deadline is not None and time.monotonic() >= deadline
                ):
                    raise LLMError(
                        LLMFailureCode.TIMEOUT,
                        f"LLM stream exceeded total timeout {total_timeout_s}s for this attempt",
                        provider=provider,
                        model=model,
                    )
                raise LLMError(
                    LLMFailureCode.TIMEOUT,
                    f"LLM stream idle for {idle_timeout_s}s without a chunk",
                    provider=provider,
                    model=model,
                )
            yield chunk
            if getattr(chunk, "finish_reason", None):
                finished = True
    finally:
        await _closeIterator(iterator)


__all__ = ["watch_stream"]
