"""ModeRegistry: lazy registration of built-in modes, fail-closed lookup."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import replace

from app.services.agent.modes.contract import (
    AgentMode,
    BudgetProfile,
    LoopStrategy,
    ModeDefinition,
)

logger = logging.getLogger(__name__)


def _legacy_normal_definition() -> ModeDefinition:
    return ModeDefinition(
        id=AgentMode.NORMAL,
        display_name="Tài liệu",
        description="Grounded document QA (search-as-code / facet pipeline) with citations.",
        stages=(
            "planner",
            "reasoner",
            "executor",
            "execution_validator",
            "observer",
            "finalizer",
            "citation_validator",
            "memory_extractor",
        ),
        tools_used=(
            "memory.recall_context",
            "facet.plan",
            "retrieval.query",
            "retrieval.fanout",
            "document.outline",
            "document.summaries",
            "facets.check",
            "spill.read",
            "answer.compose_facet",
            "citation.verify_facet",
            "sandbox.exec",
        ),
        loop_strategy=LoopStrategy.AGENT_LOOP,
        budget_profile=BudgetProfile(),
        approval_gates=(),
        memory_profile="default",
    )


def _sac_definition() -> ModeDefinition:
    legacy = _legacy_normal_definition()
    return replace(
        legacy,
        id=AgentMode.SAC,
        display_name="SaC",
        description=(
            "Deep search-as-code mode: the reasoner writes Python/sdk code "
            "and runs it in the sandbox."
        ),
        approval_gates=("sandbox_exec",),
        fallback_route="direct_rag_fallback",
    )


def _normal_definition() -> ModeDefinition:
    return ModeDefinition(
        id=AgentMode.NORMAL,
        display_name="Tài liệu",
        description="Grounded document QA pipeline (facet pipeline; answers cite project documents; no code execution).",
        stages=(
            "planner",
            "finalizer",
            "citation_validator",
            "memory_extractor",
        ),
        tools_used=(
            "memory.recall_context",
            "facet.plan",
            "retrieval.query",
            "retrieval.fanout",
            "document.outline",
            "document.summaries",
            "facets.check",
            "spill.read",
            "answer.compose_facet",
            "citation.verify_facet",
        ),
        loop_strategy=LoopStrategy.SIMPLE_PIPELINE,
        budget_profile=BudgetProfile(),
        approval_gates=(),
        memory_profile="default",
        fallback_route="direct_rag_fallback",
    )


def _chat_definition() -> ModeDefinition:
    """Thường mode (free loop): one append-only conversation, no planner
    or facet/citation stages. The model itself decides tool use per round
    (a round without tool calls finishes the turn); mounted tools are
    derived from the mount policy at run start and frozen for the turn
    (ToolStep), so ``tools_used`` stays empty here by design — see
    ``docs/normal-free-loop-pattern.md`` §3.
    """
    return ModeDefinition(
        id=AgentMode.CHAT,
        display_name="Thường",
        description="Trò chuyện thường: vòng lặp tự do, model tự quyết gọi công cụ hay trả lời.",
        stages=("model_loop",),
        tools_used=(),
        loop_strategy=LoopStrategy.FREE_LOOP,
        budget_profile=BudgetProfile(
            max_turns=8,
            tool_call_budget_per_run=10,
        ),
        approval_gates=("ask_user",),
        memory_profile="default",
        fallback_route="direct_rag_fallback",
    )


def _plan_definition() -> ModeDefinition:
    """Plan mode: plan first, wait for the user's approval, then execute.

    Same agent loop as NORMAL plus two things: the plan guidance in the
    planner/reasoner prompt, and a pre-execution approval gate
    (``approval_gates``) that holds the turn until the user reviews the
    plan (Lát J of ``docs/plans/SPEED_ACCURACY_PLAN.md``).
    """
    return ModeDefinition(
        id=AgentMode.PLAN,
        display_name="Plan",
        description="Lập kế hoạch trước, chờ bạn duyệt rồi mới thực thi.",
        stages=(
            "planner",
            "plan_gate",
            "reasoner",
            "executor",
            "execution_validator",
            "observer",
            "finalizer",
            "citation_validator",
            "memory_extractor",
        ),
        tools_used=(
            "memory.recall_context",
            "facet.plan",
            "retrieval.query",
            "retrieval.fanout",
            "document.outline",
            "document.summaries",
            "facets.check",
            "spill.read",
            "answer.compose_facet",
            "citation.verify_facet",
            "sandbox.exec",
        ),
        loop_strategy=LoopStrategy.PLAN_GATED_LOOP,
        budget_profile=BudgetProfile(
            max_turns=12,
            tool_call_budget_per_run=16,
            max_parallel_calls=8,
            calls_per_step_max=12,
        ),
        approval_gates=("plan_review",),
        memory_profile="default",
    )


class ModeRegistry:
    """Registry of mode factories; unknown ids fail closed to NORMAL."""

    def __init__(self, enabled_modes: Iterable[str] | None = None) -> None:
        self._factories: dict[str, Callable[[], ModeDefinition]] = {}
        self._enabled: set[str] | None = (
            None if enabled_modes is None else {str(m).strip().lower() for m in enabled_modes}
        )

    def register(self, mode_id: str, factory: Callable[[], ModeDefinition]) -> None:
        key = str(mode_id).strip().lower()
        if self._enabled is not None and key not in self._enabled and key != "normal":
            logger.info("Mode %s not in AGENT_MODES_ENABLED; not registered", key)
            return
        self._factories[key] = factory

    def get(self, mode_id: str | None) -> ModeDefinition:
        """Resolve a mode; unknown/disabled ids fail closed to NORMAL."""
        key = str(mode_id or "normal").strip().lower()
        factory = self._factories.get(key)
        if factory is None:
            if key != "normal":
                logger.warning("Unknown agent mode %r; failing closed to NORMAL", key)
            factory = self._factories.get("normal") or _normal_definition
        return factory()

    def enabled_ids(self) -> list[str]:
        return sorted(self._factories)

    def __contains__(self, mode_id: str) -> bool:
        return str(mode_id).strip().lower() in self._factories


def build_default_mode_registry(enabled_modes: Iterable[str] | None = None) -> ModeRegistry:
    registry = ModeRegistry(enabled_modes)
    registry.register("normal", _normal_definition)
    registry.register("chat", _chat_definition)
    registry.register("plan", _plan_definition)
    registry.register("sac", _sac_definition)
    return registry


__all__ = ["ModeRegistry", "build_default_mode_registry"]
