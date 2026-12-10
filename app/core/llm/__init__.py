"""Core LLM infrastructure (below Tier 5).

Low-level, dependency-light building blocks shared by every LLM caller:
route types + resolver, the Redis/in-memory key pool, the loop-local client
pool, the stream watchdog, the retry taxonomy and the native
OpenAI-compatible adapter. Business orchestration lives one tier up in
``app.services.llm.gateway.LLMGateway``; ``app.core.llm_factory`` builds the
standard LangChain models from these primitives without depending on the
service tier (which previously forced lazy imports to break a cycle).
"""
from __future__ import annotations

__all__ = []
