"""Idle watchdog for LLM streams (Phase 1).

Two timers protect a stream:

* **idle timeout** — no chunk for ``idle_timeout_s`` seconds before the
  stream finished => :class:`LLMError` with code ``timeout`` (retryable by
  the gateway only if nothing was emitted yet);
* **usage-trailer grace** — after a chunk carrying ``finish_reason``, wait at
  most ``grace_after_finish_s`` (default 1.0s) for a trailing usage chunk;
  if none arrives the stream simply ends instead of hanging until the idle
  timeout.
"""
from __future__ import annotations

import asyncio
import logging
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
) -> AsyncIterator[Any]:
    """Yield chunks from ``stream`` (async iterable or iterator) with timers."""
    iterator = stream.__aiter__() if hasattr(stream, "__aiter__") else stream
    finished = False
    try:
        while True:
            if finished:
                timeout: float | None = grace_after_finish_s
            else:
                timeout = idle_timeout_s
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
