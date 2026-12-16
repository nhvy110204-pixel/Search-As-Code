"""ToolHost: NodeHost-equivalent step host backed by the tool registry.

Every step delegates to the existing node functions unless its feature flag
routes it through the registry (memory recall happens inside planner_node;
the facet pipeline and tool-calling reasoner live here). With
``AGENT_TOOLS_ENABLED=False`` the chat service constructs the plain
``NodeHost`` instead, which remains the documented rollback path.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config.settings import settings
from app.services.agent.steps.citation_validator import citation_validator_node
from app.services.agent.steps.execution_validator import execution_validator_node
from app.services.agent.steps.executor import executor_node
from app.services.agent.steps.finalizer import finalizer_node
from app.services.agent.steps.memory_extractor import memory_extractor_node
from app.services.agent.steps.observer import observer_node
from app.services.agent.steps.planner import planner_node
from app.services.agent.steps.reasoner import reasoner_node
from app.services.agent.tools.catalog import build_default_registry
from app.services.agent.tools.facet_pipeline import FacetPipeline
from app.services.agent.tools.registry import AgentToolRegistry
from app.services.agent.tools.tool_calling import run_tool_calling_turn

logger = logging.getLogger(__name__)


class ToolHost:
    """Step host whose optional paths run through ``AgentToolRegistry``."""

    def __init__(
        self,
        *,
        cancellation: Any = None,
        registry: AgentToolRegistry | None = None,
        bus: Any = None,
    ) -> None:
        self._cancellation = cancellation
        self._registry = registry or build_default_registry()
        # Lát J: the run's event bus, so a model-callable tool can open a
        # public event (ask.user pauses the turn for a user question).
        # None keeps every existing host (and its tests) unchanged.
        self._bus = bus

    @property
    def registry(self) -> AgentToolRegistry:
        return self._registry

    async def planner(self, state, config=None):
        return await planner_node(state)

    async def reasoner(self, state, config=None):
        if getattr(settings, "AGENT_TOOL_CALLING_ENABLED", False):
            return await run_tool_calling_turn(
                state,
                config,
                registry=self._registry,
                cancellation=self._cancellation,
                emit=(self._bus.publish if self._bus is not None else None),
            )
        return await reasoner_node(state, config)

    async def executor(self, state, config=None):
        return await executor_node(state)

    async def execution_validator(self, state, config=None):
        return await execution_validator_node(state)

    async def observer(self, state, config=None):
        return await observer_node(state)

    async def finalizer(self, state, config=None):
        return await finalizer_node(state, config)

    async def finalize_facets(self, state, config=None):
        pipeline = FacetPipeline(self._registry, cancellation=self._cancellation)
        return await pipeline.run(state, config)

    async def citation_validator(self, state, config=None):
        return await citation_validator_node(state, config)

    async def memory_extractor(self, state, config=None):
        return await memory_extractor_node(state, config)


__all__ = ["ToolHost"]
