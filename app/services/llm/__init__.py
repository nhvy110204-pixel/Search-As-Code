"""LLMGateway service tier (Phase 1).

Tier-5 orchestration: ``gateway.LLMGateway`` ties the core-tier primitives
in ``app.core.llm`` (resolver, key pool, client pool, watchdog, retry,
OpenAI-compatible adapter) into the single entry point every LLM caller
uses. ``app.services.llm.*`` submodules for those primitives are thin
compatibility shims re-exporting the core implementations.
"""
from __future__ import annotations

from app.core.llm.resolver import resolve_llm_route
from app.core.llm.types import (
    LLMError,
    LLMFailureCode,
    LLMResult,
    LLMRouteConfig,
    LLMStreamChunk,
    PreparedLLMCall,
)
from app.services.llm.gateway import LLMGateway, get_llm_gateway

__all__ = [
    "LLMError",
    "LLMFailureCode",
    "LLMGateway",
    "LLMResult",
    "LLMRouteConfig",
    "LLMStreamChunk",
    "PreparedLLMCall",
    "get_llm_gateway",
    "resolve_llm_route",
]
