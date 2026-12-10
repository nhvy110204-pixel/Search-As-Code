"""Event-loop-local LRU pool of ``AsyncOpenAI`` clients (Phase 1).

An ``AsyncOpenAI`` client is bound to the event loop that created it, so the
pool key is ``(loop_id, provider, base_url, key_fingerprint, timeout_profile)``
and buckets are kept per loop object: a client created on one loop is never
handed out on another. Evicted clients (and every client on shutdown) are
closed with ``aclose()``.

The SDK-level retry is disabled (``max_retries=0``): retry/backoff/rotation
policy lives in the gateway (``retry.py``), which needs to observe each
failure itself.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from collections import OrderedDict
from typing import Any, Callable

import httpx
from openai import AsyncOpenAI

from app.config.settings import settings
from app.core.llm.types import LLMRouteConfig, key_fingerprint

logger = logging.getLogger(__name__)

_TIMEOUT_PROFILES: dict[str, float] = {
    "default": 120.0,
    "short": 10.0,
    "long": 300.0,
    "stream": 120.0,
}


def timeout_for_profile(profile: str) -> float:
    return _TIMEOUT_PROFILES.get(str(profile or "default"), 120.0)


def pool_key_for(route: LLMRouteConfig) -> tuple[Any, ...]:
    """The documented LRU key for a route on the running loop."""
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    return (
        loop_id,
        route.provider,
        route.base_url or "",
        key_fingerprint(route.api_key),
        route.timeout_profile,
    )


async def _aclose_client(client: Any) -> None:
    if client is None:
        return
    try:
        aclose = getattr(client, "aclose", None)
        if callable(aclose):
            result = aclose()
            if asyncio.iscoroutine(result):
                await result
            return
        close = getattr(client, "close", None)
        if callable(close):
            result = close()
            if asyncio.iscoroutine(result):
                await result
    except Exception:
        logger.debug("Failed to close pooled LLM client", exc_info=True)


class AsyncClientPool:
    """LRU pool, partitioned by event loop object."""

    def __init__(
        self,
        maxsize: int | None = None,
        *,
        client_factory: Callable[[LLMRouteConfig], Any] | None = None,
    ) -> None:
        self._maxsize = (
            int(getattr(settings, "LLM_CLIENT_POOL_MAXSIZE", 64) or 64)
            if maxsize is None
            else max(1, int(maxsize))
        )
        self._factory = client_factory
        self._by_loop: dict[Any, "OrderedDict[tuple[Any, ...], Any]"] = {}
        self._lock = threading.Lock()

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def _create(self, route: LLMRouteConfig) -> Any:
        if self._factory is not None:
            return self._factory(route)
        return AsyncOpenAI(
            api_key=route.api_key,
            base_url=route.base_url or None,
            max_retries=0,
            timeout=httpx.Timeout(timeout_for_profile(route.timeout_profile), connect=10.0),
        )

    async def get(self, route: LLMRouteConfig) -> Any:
        """Return the pooled client for ``route`` on the running loop."""
        loop = asyncio.get_running_loop()
        key = pool_key_for(route)
        evicted: list[Any] = []
        with self._lock:
            bucket = self._by_loop.get(loop)
            if bucket is None:
                bucket = OrderedDict()
                self._by_loop[loop] = bucket
            client = bucket.get(key)
            if client is not None:
                bucket.move_to_end(key)
                return client
            client = self._create(route)
            bucket[key] = client
            while len(bucket) > self._maxsize:
                _, stale = bucket.popitem(last=False)
                evicted.append(stale)
        for stale in evicted:
            await _aclose_client(stale)
        return client

    def peek(self, route: LLMRouteConfig) -> Any | None:
        """Return the pooled client without creating one (tests/introspection)."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        with self._lock:
            bucket = self._by_loop.get(loop)
            if not bucket:
                return None
            return bucket.get(pool_key_for(route))

    def __len__(self) -> int:
        with self._lock:
            return sum(len(bucket) for bucket in self._by_loop.values())

    async def close_all(self, loop: Any | None = None) -> None:
        """Close every pooled client (optionally only one loop's bucket)."""
        with self._lock:
            if loop is not None:
                buckets = [self._by_loop.pop(loop, OrderedDict())]
            else:
                buckets = list(self._by_loop.values())
                self._by_loop.clear()
        clients = [client for bucket in buckets for client in bucket.values()]
        for client in clients:
            await _aclose_client(client)

    async def aclose(self) -> None:
        await self.close_all()


_default_pool: AsyncClientPool | None = None
_default_pool_lock = threading.Lock()


def get_default_client_pool() -> AsyncClientPool:
    global _default_pool
    if _default_pool is None:
        with _default_pool_lock:
            if _default_pool is None:
                _default_pool = AsyncClientPool()
    return _default_pool


async def close_default_client_pool() -> None:
    """FastAPI shutdown hook: close every pooled client on every loop."""
    pool = _default_pool
    if pool is not None:
        await pool.close_all()


__all__ = [
    "AsyncClientPool",
    "close_default_client_pool",
    "get_default_client_pool",
    "pool_key_for",
    "timeout_for_profile",
]
