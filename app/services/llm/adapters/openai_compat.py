"""Compatibility shim — real implementation lives in ``app.core.llm.adapters``."""
from __future__ import annotations

from app.core.llm.adapters.openai_compat import (
    OpenAICompatAdapter,
    normalize_messages,
)

__all__ = ["OpenAICompatAdapter", "normalize_messages"]
