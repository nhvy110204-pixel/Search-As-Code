"""Compatibility shim — real implementation lives in ``app.core.llm.client_pool``."""
from __future__ import annotations

from app.core.llm.client_pool import (
    AsyncClientPool,
    close_default_client_pool,
    get_default_client_pool,
    pool_key_for,
    timeout_for_profile,
)

__all__ = [
    "AsyncClientPool",
    "close_default_client_pool",
    "get_default_client_pool",
    "pool_key_for",
    "timeout_for_profile",
]
