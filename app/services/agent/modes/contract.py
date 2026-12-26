"""Mode contract: frozen mode definitions and per-run snapshots (§3.6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class AgentMode(StrEnum):
    NORMAL = "normal"
    CHAT = "chat"
    PLAN = "plan"
    SAC = "sac"
    DEEP_RESEARCH = "deep_research"


class LoopStrategy(StrEnum):
    AGENT_LOOP = "agent_loop"
    SIMPLE_PIPELINE = "simple_pipeline"
    PLAN_GATED_LOOP = "plan_gated_loop"
    FREE_LOOP = "free_loop"


@dataclass(frozen=True)
class BudgetProfile:
    max_turns: int = 10
    tool_call_budget_per_run: int = 12
    max_parallel_calls: int = 8
    calls_per_step_max: int = 12
    total_timeout_s: float | None = None


@dataclass(frozen=True)
class ModeDefinition:
    """Declarative mode manifest; adding a mode = adding one definition."""

    id: AgentMode
    display_name: str
    description: str
    stages: tuple[str, ...] = ()
    tools_used: tuple[str, ...] = ()
    loop_strategy: LoopStrategy = LoopStrategy.AGENT_LOOP
    budget_profile: BudgetProfile = field(default_factory=BudgetProfile)
    approval_gates: tuple[str, ...] = ()
    memory_profile: str = "default"
    fallback_route: str | None = None


@dataclass(frozen=True)
class ModeSnapshot:
    """Frozen per-run mode snapshot; never mutated after creation."""

    mode_id: str
    loop_strategy: str
    stages: tuple[str, ...] = ()
    tools_used: tuple[str, ...] = ()
    budget_profile: BudgetProfile = field(default_factory=BudgetProfile)
    approval_gates: tuple[str, ...] = ()
    memory_profile: str = "default"
    fallback_route: str | None = None
    source: str = "settings"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_id": self.mode_id,
            "loop_strategy": self.loop_strategy,
            "stages": list(self.stages),
            "tools_used": list(self.tools_used),
            "approval_gates": list(self.approval_gates),
            "memory_profile": self.memory_profile,
            "fallback_route": self.fallback_route,
            "source": self.source,
            "budget_profile": {
                "max_turns": self.budget_profile.max_turns,
                "tool_call_budget_per_run": self.budget_profile.tool_call_budget_per_run,
                "max_parallel_calls": self.budget_profile.max_parallel_calls,
                "calls_per_step_max": self.budget_profile.calls_per_step_max,
                "total_timeout_s": self.budget_profile.total_timeout_s,
            },
        }

    @classmethod
    def from_definition(cls, definition: ModeDefinition, *, source: str) -> "ModeSnapshot":
        return cls(
            mode_id=str(definition.id.value if isinstance(definition.id, AgentMode) else definition.id),
            loop_strategy=str(
                definition.loop_strategy.value
                if isinstance(definition.loop_strategy, LoopStrategy)
                else definition.loop_strategy
            ),
            stages=tuple(definition.stages),
            tools_used=tuple(definition.tools_used),
            budget_profile=definition.budget_profile,
            approval_gates=tuple(definition.approval_gates),
            memory_profile=definition.memory_profile,
            fallback_route=definition.fallback_route,
            source=source,
        )


__all__ = [
    "AgentMode",
    "BudgetProfile",
    "LoopStrategy",
    "ModeDefinition",
    "ModeSnapshot",
]
