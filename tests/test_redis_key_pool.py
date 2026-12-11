"""Phase 1 contract tests: RedisKeyPool rotation + 2-strike cooldown.

Semantics under lock:
* round-robin over the configured keys,
* two 429 failures put a key into cooldown (60s by default, or the
  ``Retry-After`` value when the provider supplied one),
* strikes/cooldowns are shared through Redis between processes,
* any Redis failure degrades to the identical in-memory pool,
* raw keys never appear in Redis keys; only fingerprints do.
"""
from __future__ import annotations

import asyncio
import hashlib
import time

import pytest

from app.services.llm.key_pool import InMemoryKeyPool, RedisKeyPool, key_fingerprint, primary_api_key


def _fp(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:8]


class FakeRedis:
    """Minimal in-memory stand-in for the sync redis client API used here."""

    def __init__(self) -> None:
        self.ints: dict[str, int] = {}
        self.hashes: dict[str, dict] = {}
        self.expiries: dict[str, int] = {}

    def incr(self, key):
        self.ints[key] = self.ints.get(key, 0) + 1
        return self.ints[key]

    def hincrby(self, key, field, amount):
        bucket = self.hashes.setdefault(key, {})
        bucket[field] = int(bucket.get(field, 0)) + amount
        return bucket[field]

    def hset(self, key, mapping=None):
        self.hashes.setdefault(key, {}).update(mapping or {})
        return len(mapping or {})

    def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    def expire(self, key, ttl):
        self.expiries[key] = ttl
        return True


class FailingRedis(FakeRedis):
    def incr(self, key):
        raise ConnectionError("redis is down")


# -- in-memory pool ------------------------------------------------------------

def test_in_memory_round_robin():
    pool = InMemoryKeyPool()
    keys = ("key-a", "key-b", "key-c")
    seen = [pool.acquire("platform:openai", keys) for _ in range(6)]
    assert seen == ["key-a", "key-b", "key-c", "key-a", "key-b", "key-c"]


def test_two_strikes_trigger_cooldown_then_recover():
    pool = InMemoryKeyPool(cooldown_seconds=0.05, max_strikes=2)
    keys = ("key-a", "key-b")

    pool.record_failure("p", "key-a")
    strikes, cooldown_until = pool.state_for("p", "key-a")
    assert strikes == 1 and cooldown_until == 0.0

    pool.record_failure("p", "key-a")
    strikes, cooldown_until = pool.state_for("p", "key-a")
    assert strikes == 0 and cooldown_until > time.time()

    # While key-a cools down only key-b is handed out.
    handed_out = {pool.acquire("p", keys) for _ in range(4)}
    assert handed_out == {"key-b"}

    time.sleep(0.06)
    assert pool.acquire("p", keys) in keys


def test_retry_after_overrides_the_default_cooldown():
    pool = InMemoryKeyPool(cooldown_seconds=5, max_strikes=2)
    pool.record_failure("p", "key-a", retry_after_seconds=120)
    pool.record_failure("p", "key-a", retry_after_seconds=120)
    _, cooldown_until = pool.state_for("p", "key-a")
    assert cooldown_until - time.time() > 100


def test_success_resets_strikes():
    pool = InMemoryKeyPool(max_strikes=2)
    pool.record_failure("p", "key-a")
    pool.record_success("p", "key-a")
    assert pool.state_for("p", "key-a") == (0, 0.0)
    pool.record_failure("p", "key-a")
    strikes, _ = pool.state_for("p", "key-a")
    assert strikes == 1  # one new strike, not a cooldown


def test_pool_is_keyed_by_fingerprint_not_raw_key():
    assert key_fingerprint("key-a") == _fp("key-a")
    assert key_fingerprint(None) == "none"


# -- redis pool ------------------------------------------------------------------

def test_redis_round_robin_is_shared_between_instances():
    redis = FakeRedis()
    api_pool = RedisKeyPool(redis)
    worker_pool = RedisKeyPool(redis)
    keys = ("key-a", "key-b", "key-c")

    assert api_pool.acquire("platform:openai", keys) == "key-a"
    # The worker continues where the API process left off (shared cursor).
    assert worker_pool.acquire("platform:openai", keys) == "key-b"
    assert api_pool.acquire("platform:openai", keys) == "key-c"


def test_redis_cooldown_is_shared_and_triggered_by_two_429s():
    redis = FakeRedis()
    api_pool = RedisKeyPool(redis, cooldown_seconds=60, max_strikes=2)
    worker_pool = RedisKeyPool(redis, cooldown_seconds=60, max_strikes=2)
    keys = ("key-a", "key-b")

    api_pool.record_failure("platform:openai", "key-a")
    api_pool.record_failure("platform:openai", "key-a")

    # The worker sees the same cooldown (state lives in Redis).
    handed_out = {worker_pool.acquire("platform:openai", keys) for _ in range(4)}
    assert handed_out == {"key-b"}

    state = redis.hgetall(f"llm:keypool:platform:openai:{_fp('key-a')}")
    assert float(state["cooldown_until"]) > time.time()
    assert int(state["strikes"]) == 0


def test_redis_pool_never_stores_raw_keys():
    redis = FakeRedis()
    pool = RedisKeyPool(redis)
    pool.acquire("platform:openai", ("raw-secret-key-a", "raw-secret-key-b"))
    pool.record_failure("platform:openai", "raw-secret-key-a")
    for store in (redis.ints, redis.hashes):
        for redis_key in store:
            assert "raw-secret-key" not in redis_key
    assert any(_fp("raw-secret-key-a") in k for k in redis.hashes)


def test_redis_failure_falls_back_to_in_memory_pool():
    pool = RedisKeyPool(FailingRedis())
    keys = ("key-a", "key-b")
    # Must not raise; behaves like the in-memory pool.
    assert pool.acquire("p", keys) == "key-a"
    pool.record_failure("p", "key-a")
    pool.record_failure("p", "key-a")
    assert pool.acquire("p", keys) == "key-b"
    pool.record_success("p", "key-b")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("sk-a", "sk-a"),
        ("  sk-a  ", "sk-a"),
        (["sk-a"], "sk-a"),
        (["sk-a", "sk-b"], "sk-a"),
        (("sk-a", "sk-b"), "sk-a"),
        (["", "sk-b"], None),  # first slot empty -> no key (DeepTutor parity)
        ("", None),
        (None, None),
        ([], None),
        ([""], None),
        ((), None),
    ],
)
def test_primary_api_key_reduces_every_credential_shape(value, expected):
    """DeepTutor boundary rule: one agreed reduction to a single key."""
    assert primary_api_key(value) == expected


def test_mark_429_alias_and_expiry_reset():
    pool = InMemoryKeyPool(cooldown_seconds=0.05, max_strikes=2)
    pool.mark_429("p", "key-a")
    pool.mark_429("p", "key-a")
    strikes, cooldown_until = pool.state_for("p", "key-a")
    assert strikes == 0 and cooldown_until > time.time()

    time.sleep(0.06)
    # First acquire after expiry lazily clears strikes/cooldown (DeepTutor).
    assert pool.acquire("p", ("key-a",)) == "key-a"
    strikes, cooldown_until = pool.state_for("p", "key-a")
    assert strikes == 0 and cooldown_until == 0.0


@pytest.mark.anyio
async def test_async_pool_api_round_robin_and_cooldown():
    pool = RedisKeyPool(FakeRedis(), cooldown_seconds=60, max_strikes=2)
    keys = ("key-a", "key-b")
    assert await pool.acquire_async("p", keys) == "key-a"
    assert await pool.acquire_async("p", keys) == "key-b"
    await pool.record_failure_async("p", "key-a")
    await pool.record_failure_async("p", "key-a")
    for _ in range(3):
        assert await pool.acquire_async("p", keys) == "key-b"
    await pool.record_success_async("p", "key-a")
    assert {await pool.acquire_async("p", keys) for _ in range(2)} == {"key-a", "key-b"}


@pytest.mark.anyio
async def test_async_acquire_runs_off_the_event_loop():
    """The sync redis client must not be touched on the event-loop thread."""
    import threading

    threads: list[int] = []

    class RecordingRedis(FakeRedis):
        def incr(self, key):
            threads.append(threading.get_ident())
            return super().incr(key)

    pool = RedisKeyPool(RecordingRedis())
    await pool.acquire_async("p", ("key-a", "key-b"))
    assert threads, "redis should have been called"
    assert threads[0] != threading.get_ident()  # ran in a worker thread
