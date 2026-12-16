"""Default agent tool catalog (plan §4) and registry factory."""

from __future__ import annotations

from typing import Any, Callable

from app.services.agent.tools.catalog.ask_user import register_ask_user_tools
from app.services.agent.tools.catalog.document import register_document_tools
from app.services.agent.tools.catalog.document_read import register_document_read_tools
from app.services.agent.tools.catalog.facets import register_facets_tools
from app.services.agent.tools.catalog.memory import register_memory_tools
from app.services.agent.tools.catalog.plan import register_plan_tools
from app.services.agent.tools.catalog.retrieval import register_retrieval_tools
from app.services.agent.tools.catalog.sandbox import register_sandbox_tools
from app.services.agent.tools.catalog.skills_memory_todo import register_skills_memory_todo_tools
from app.services.agent.tools.catalog.spill import register_spill_tools
from app.services.agent.tools.catalog.web import register_web_tools
from app.services.agent.tools.contract import ToolDefinition
from app.services.agent.tools.registry import AgentToolRegistry


def build_default_registry(
    *,
    recall_fn: Callable[..., Any] | None = None,
    preferences_fn: Callable[..., Any] | None = None,
    register_llm_tools: bool = True,
) -> AgentToolRegistry:
    """Registry with the full first-wave catalog registered."""
    registry = AgentToolRegistry()
    register_memory_tools(registry.register, recall_fn=recall_fn, preferences_fn=preferences_fn)
    register_ask_user_tools(registry.register)
    register_retrieval_tools(registry.register)
    register_document_tools(registry.register)
    register_document_read_tools(registry.register)
    register_facets_tools(registry.register)
    register_spill_tools(registry.register)
    register_sandbox_tools(registry.register)
    register_skills_memory_todo_tools(registry.register)
    register_web_tools(registry.register)
    if register_llm_tools:
        from app.services.agent.tools.catalog.compose import register_compose_tools
        from app.services.agent.tools.catalog.verify import register_verify_tools

        register_plan_tools(registry.register)
        register_compose_tools(registry.register)
        register_verify_tools(registry.register)
    _ = ToolDefinition  # re-export convenience for callers building custom registries
    return registry


__all__ = ["build_default_registry"]
