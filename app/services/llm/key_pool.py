"""Compatibility shim — real implementation lives in ``app.core.llm.key_pool``."""
from __future__ import annotations

from app.core.llm.key_pool import (
    InMemoryKeyPool,
    RedisKeyPool,
    get_default_key_pool,
    key_fingerprint,
    primary_api_key,
)

__all__ = [
    "InMemoryKeyPool",
    "RedisKeyPool",
    "get_default_key_pool",
    "key_fingerprint",
    "primary_api_key",
]
