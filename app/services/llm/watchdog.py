"""Compatibility shim — real implementation lives in ``app.core.llm.watchdog``."""
from __future__ import annotations

from app.core.llm.watchdog import watch_stream

__all__ = ["watch_stream"]
