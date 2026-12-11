"""API-key pools: round-robin rotation with a 2-strike cooldown (Phase 1).

``RedisKeyPool`` stores strikes/cooldowns in Redis so rotation and cooldowns
are shared between the API process and Celery workers. When Redis is
unavailable (or inside the test suite) it transparently falls back to
``InMemoryKeyPool`` with identical semantics.

Security: keys are only ever referenced by their fingerprint
(``sha256(api_key)[:8]``); a raw key is never written to Redis or logged.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
import time
from typing import Any

import redis as redis_lib

from app.config.settings import settings
from app.core.llm.types import key_fingerprint

logger = logging.getLogger(__name__)


def _cooldown_seconds() -> float:
    return float(getattr(settings, "LLM_KEY_POOL_COOLDOWN_SECONDS", 60) or 60)


def _max_strikes() -> int:
    return int(getattr(settings, "LLM_KEY_POOL_MAX_STRIKES", 2) or 2)


def primary_api_key(value: str | list[str] | tuple[str, ...] | None) -> str | None:
    """Reduce a credential to the single key a non-rotating consumer needs.

    Adopted from DeepTutor's ``primary_api_key``: a configured credential can
    be ``str | list[str]`` once rotation lands, but boundaries that cannot
    rotate (an SDK client built once, an auth header, provider adapters)
    must pick one key in one agreed place — passing the list through would
    render as ``"['sk-a', 'sk-b']"`` and surface as an invisible 401. An
    empty key is not a key in either shape: ``""``, ``[]`` and ``[""]`` all
    answer ``None``.
    """
    first: Any = value[0] if isinstance(value, (list, tuple)) and value else value
    if not isinstance(first, str):
        return None
    stripped = first.strip()
    return stripped or None


def _in_test_env() -> bool:
    return (
        "pytest" in sys.modules
        or getattr(settings, "APP_ENV", "") == "test"
        or os.environ.get("APP_ENV") == "test"
    )


class _KeyState:
    __slots__ = ("strikes", "cooldown_until")

    def __init__(self) -> None:
        self.strikes = 0
        self.cooldown_until = 0.0


class InMemoryKeyPool:
    """Process-local round-robin pool (fallback backend, same semantics)."""

    def __init__(
        self,
        *,
        cooldown_seconds: float | None = None,
        max_strikes: int | None = None,
    ) -> None:
        self._cooldown = _cooldown_seconds() if cooldown_seconds is None else cooldown_seconds
        self._max_strikes = _max_strikes() if max_strikes is None else max_strikes
        self._lock = threading.Lock()
        self._cursors: dict[str, int] = {}
        self._states: dict[tuple[str, str], _KeyState] = {}

    # -- sync core ---------------------------------------------------------
    def acquire(
        self, pool_id: str, keys: tuple[str, ...] | list[str]
    ) -> str | None:
        candidates = [k for k in keys if k]
        if not candidates:
            return None
        now = time.time()
        with self._lock:
            cursor = self._cursors.get(pool_id, 0)
            self._cursors[pool_id] = cursor + 1
            start = cursor % len(candidates)
            ordered = candidates[start:] + candidates[:start]
            earliest: tuple[float, str] | None = None
            for key in ordered:
                state = self._states.get((pool_id, key_fingerprint(key)))
                cooldown_until = state.cooldown_until if state else 0.0
                if cooldown_until <= now:
                    # DeepTutor parity: an expired cooldown clears its
                    # strikes lazily the first time the key is handed out.
                    if state is not None and state.cooldown_until:
                        state.cooldown_until = 0.0
                        state.strikes = 0
                    return key
                if earliest is None or cooldown_until < earliest[0]:
                    earliest = (cooldown_until, key)
            # Every key is cooling down: hand back the one that recovers soonest
            # so callers make progress instead of failing locally.
            return earliest[1] if earliest else None

    async def acquire_async(
        self, pool_id: str, keys: tuple[str, ...] | list[str]
    ) -> str | None:
        return self.acquire(pool_id, keys)

    def record_failure(
        self,
        pool_id: str,
        api_key: str,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        """Register one 429-style failure; 2 strikes trigger the cooldown."""
        if not api_key:
            return
        with self._lock:
            state = self._states.setdefault(
                (pool_id, key_fingerprint(api_key)), _KeyState()
            )
            state.strikes += 1
            if state.strikes >= self._max_strikes:
                cooldown = (
                    float(retry_after_seconds)
                    if retry_after_seconds
                    else self._cooldown
                )
                state.cooldown_until = time.time() + max(0.0, cooldown)
                state.strikes = 0
                logger.warning(
                    "LLM key pool: key %s in pool=%s cooling down %.0fs",
                    key_fingerprint(api_key),
                    pool_id,
                    cooldown,
                )

    async def record_failure_async(
        self,
        pool_id: str,
        api_key: str,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        self.record_failure(pool_id, api_key, retry_after_seconds=retry_after_seconds)

    def mark_429(
        self,
        pool_id: str,
        api_key: str,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        """DeepTutor-named alias: record one HTTP 429 against a key."""
        self.record_failure(
            pool_id, api_key, retry_after_seconds=retry_after_seconds
        )

    async def mark_429_async(
        self,
        pool_id: str,
        api_key: str,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        self.record_failure(
            pool_id, api_key, retry_after_seconds=retry_after_seconds
        )

    def record_success(self, pool_id: str, api_key: str) -> None:
        if not api_key:
            return
        with self._lock:
            state = self._states.get((pool_id, key_fingerprint(api_key)))
            if state is not None:
                state.strikes = 0
                state.cooldown_until = 0.0

    async def record_success_async(self, pool_id: str, api_key: str) -> None:
        self.record_success(pool_id, api_key)

    def state_for(self, pool_id: str, api_key: str) -> tuple[int, float]:
        with self._lock:
            state = self._states.get((pool_id, key_fingerprint(api_key)))
            if state is None:
                return 0, 0.0
            return state.strikes, state.cooldown_until


class RedisKeyPool:
    """Redis-backed pool (shared api/worker state) with in-memory fallback."""

    def __init__(
        self,
        redis_client: Any | None = None,
        *,
        prefix: str = "llm:keypool",
        cooldown_seconds: float | None = None,
        max_strikes: int | None = None,
    ) -> None:
        self._prefix = prefix
        self._memory = InMemoryKeyPool(
            cooldown_seconds=cooldown_seconds, max_strikes=max_strikes
        )
        self._cooldown = _cooldown_seconds() if cooldown_seconds is None else cooldown_seconds
        self._max_strikes = _max_strikes() if max_strikes is None else max_strikes
        self._explicit_client = redis_client is not None
        self._redis = redis_client
        self._resolved = self._explicit_client

    # -- backend plumbing --------------------------------------------------
    def _client(self):
        if self._resolved:
            return self._redis
        self._resolved = True
        if _in_test_env():
            self._redis = None
            return None
        try:
            # Core tier builds its own client from settings (no service-tier
            # dependency); construction is lazy and performs no I/O.
            self._redis = redis_lib.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                db=settings.REDIS_DB,
                password=settings.REDIS_PASSWORD,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
                retry_on_timeout=True,
            )
        except Exception:
            self._redis = None
        return self._redis

    def _cursor_key(self, pool_id: str) -> str:
        return f"{self._prefix}:{pool_id}:cursor"

    def _state_key(self, pool_id: str, api_key: str) -> str:
        return f"{self._prefix}:{pool_id}:{key_fingerprint(api_key)}"

    def _degrade(self, exc: Exception) -> None:
        logger.warning(
            "RedisKeyPool unavailable (%s); falling back to in-memory pool",
            type(exc).__name__,
        )
        self._redis = None

    # -- sync core ---------------------------------------------------------
    def acquire(
        self, pool_id: str, keys: tuple[str, ...] | list[str]
    ) -> str | None:
        candidates = [k for k in keys if k]
        if not candidates:
            return None
        client = self._client()
        if client is None:
            return self._memory.acquire(pool_id, tuple(candidates))
        try:
            now = time.time()
            cursor = int(client.incr(self._cursor_key(pool_id)) or 1) - 1
            start = cursor % len(candidates)
            ordered = candidates[start:] + candidates[:start]
            earliest: tuple[float, str] | None = None
            for key in ordered:
                raw = client.hgetall(self._state_key(pool_id, key)) or {}
                if isinstance(raw, dict):
                    cooldown_until = float(raw.get("cooldown_until") or 0)
                else:  # defensive: unexpected client shape
                    cooldown_until = 0.0
                if cooldown_until <= now:
                    return key
                if earliest is None or cooldown_until < earliest[0]:
                    earliest = (cooldown_until, key)
            return earliest[1] if earliest else None
        except Exception as exc:
            self._degrade(exc)
            return self._memory.acquire(pool_id, tuple(candidates))

    async def acquire_async(
        self, pool_id: str, keys: tuple[str, ...] | list[str]
    ) -> str | None:
        # The Redis client is synchronous: never block the event loop on it.
        return await asyncio.to_thread(self.acquire, pool_id, keys)

    def record_failure(
        self,
        pool_id: str,
        api_key: str,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        if not api_key:
            return
        client = self._client()
        if client is None:
            self._memory.record_failure(
                pool_id, api_key, retry_after_seconds=retry_after_seconds
            )
            return
        try:
            state_key = self._state_key(pool_id, api_key)
            strikes = int(client.hincrby(state_key, "strikes", 1) or 0)
            if strikes == 1:
                # A lone strike must not live forever: expire it so a 429 in
                # January plus another in June cannot combine into a cooldown.
                client.expire(state_key, 86400)
            if strikes >= self._max_strikes:
                cooldown = (
                    float(retry_after_seconds)
                    if retry_after_seconds
                    else self._cooldown
                )
                cooldown_until = time.time() + max(0.0, cooldown)
                client.hset(
                    state_key,
                    mapping={
                        "strikes": 0,
                        "cooldown_until": cooldown_until,
                    },
                )
                client.expire(state_key, int(cooldown) + 3600)
                logger.warning(
                    "LLM key pool: key %s in pool=%s cooling down %.0fs",
                    key_fingerprint(api_key),
                    pool_id,
                    cooldown,
                )
        except Exception as exc:
            self._degrade(exc)
            self._memory.record_failure(
                pool_id, api_key, retry_after_seconds=retry_after_seconds
            )

    async def record_failure_async(
        self,
        pool_id: str,
        api_key: str,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        await asyncio.to_thread(
            self.record_failure,
            pool_id,
            api_key,
            retry_after_seconds=retry_after_seconds,
        )

    def mark_429(
        self,
        pool_id: str,
        api_key: str,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        """DeepTutor-named alias: record one HTTP 429 against a key."""
        self.record_failure(
            pool_id, api_key, retry_after_seconds=retry_after_seconds
        )

    async def mark_429_async(
        self,
        pool_id: str,
        api_key: str,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        await self.record_failure_async(
            pool_id, api_key, retry_after_seconds=retry_after_seconds
        )

    def record_success(self, pool_id: str, api_key: str) -> None:
        if not api_key:
            return
        client = self._client()
        if client is None:
            self._memory.record_success(pool_id, api_key)
            return
        try:
            client.hset(
                self._state_key(pool_id, api_key),
                mapping={"strikes": 0, "cooldown_until": 0},
            )
        except Exception as exc:
            self._degrade(exc)
            self._memory.record_success(pool_id, api_key)

    async def record_success_async(self, pool_id: str, api_key: str) -> None:
        await asyncio.to_thread(self.record_success, pool_id, api_key)


_default_pool: RedisKeyPool | None = None
_default_pool_lock = threading.Lock()


def get_default_key_pool() -> RedisKeyPool:
    """Process-wide pool shared by the gateway and ``llm_factory``."""
    global _default_pool
    if _default_pool is None:
        with _default_pool_lock:
            if _default_pool is None:
                _default_pool = RedisKeyPool()
    return _default_pool


__all__ = [
    "InMemoryKeyPool",
    "RedisKeyPool",
    "get_default_key_pool",
    "key_fingerprint",
    "primary_api_key",
]
