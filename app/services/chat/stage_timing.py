"""Backward-compatible re-export shim.

The implementation lives in ``app.observability.stage_timing`` (Phase 4
review: timing collection is observability infrastructure, not chat
presentation). Existing imports keep working.
"""
from __future__ import annotations

from app.observability.metrics import record_chat_pipeline_stage  # noqa: F401
from app.observability.stage_timing import (  # noqa: F401
    ChatStageTimings,
    observe_async_stage,
    observe_chat_stage,
)

__all__ = [
    "ChatStageTimings",
    "observe_async_stage",
    "observe_chat_stage",
    "record_chat_pipeline_stage",
]
