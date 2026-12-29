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
