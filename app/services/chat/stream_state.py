"""Compatibility shim — real implementation lives in
``app.services.agent.runtime.stream_state`` (Phase 2 review fix: the cancel
flag store is runtime infrastructure, not a chat-feature module). The
singleton instance is shared, so patches against either path apply.
"""
from __future__ import annotations

from app.services.agent.runtime.stream_state import (
    RedisStreamStateManager,
    stream_state_manager,
)

__all__ = ["RedisStreamStateManager", "stream_state_manager"]
