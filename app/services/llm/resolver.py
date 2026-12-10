"""Compatibility shim — real implementation lives in ``app.core.llm.resolver``."""
from __future__ import annotations

from app.core.llm.resolver import resolve_llm_route

__all__ = ["resolve_llm_route"]
