from __future__ import annotations

import time
import uuid

from app.config.settings import settings
from app.services.core.redis_service import redis_cache_service

_ACQUIRE_SCRIPT = """
local now = tonumber(ARGV[1])
local cutoff = tonumber(ARGV[2])
local member = ARGV[3]
local global_limit = tonumber(ARGV[4])
local user_limit = tonumber(ARGV[5])
local ttl_ms = tonumber(ARGV[6])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', cutoff)
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', cutoff)
if redis.call('ZCARD', KEYS[1]) >= global_limit or redis.call('ZCARD', KEYS[2]) >= user_limit then
  return 0
end
redis.call('ZADD', KEYS[1], now, member)
redis.call('ZADD', KEYS[2], now, member)
redis.call('PEXPIRE', KEYS[1], ttl_ms)
redis.call('PEXPIRE', KEYS[2], ttl_ms)
return 1
"""

_RELEASE_SCRIPT = """
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('ZREM', KEYS[2], ARGV[1])
return 1
"""


class SandboxSlotLimiter:
    def __init__(self, redis_client=None):
        self.redis = redis_client if redis_client is not None else redis_cache_service.redis

    def acquire(self, user_id: str, task_id: str) -> str | None:
        if self.redis is None:
            return None
        slot_id = f"{task_id}:{uuid.uuid4()}"
        now = int(time.time() * 1000)
        ttl_ms = max(30, settings.SANDBOX_SLOT_TTL_SECONDS) * 1000
        result = self.redis.eval(
            _ACQUIRE_SCRIPT,
            2,
            "sandbox:slots:global",
            f"sandbox:slots:user:{user_id}",
            now,
            now - ttl_ms,
            slot_id,
            settings.SANDBOX_GLOBAL_CONCURRENCY_LIMIT,
            settings.SANDBOX_USER_CONCURRENCY_LIMIT,
            ttl_ms,
        )
        return slot_id if result == 1 else None

    def release(self, user_id: str, slot_id: str) -> None:
        if self.redis is None:
            return
        self.redis.eval(
            _RELEASE_SCRIPT, 2, "sandbox:slots:global",
            f"sandbox:slots:user:{user_id}", slot_id,
        )
