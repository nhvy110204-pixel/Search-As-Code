"""Compatibility shim — real implementation lives in ``app.core.llm.adapters``."""
from __future__ import annotations

from app.core.llm.adapters.anthropic import AnthropicAdapter

__all__ = ["AnthropicAdapter"]
