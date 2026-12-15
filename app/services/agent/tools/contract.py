"""Tool contract for the agent-tools refactor (plan §3.1, T0).

A tool is a named, typed operation with a declared timeout and an explicit
invocation mode. Server-side identity/scope values travel in ``ToolContext``
(built by host code from the prepared run), never in the model-supplied args
model, so a model cannot declare its own user/project/run.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ToolMode(StrEnum):
    PIPELINE = "pipeline"
    MODEL_CALLABLE = "model_callable"


#: Synchronous handlers run off-loop; async handlers are awaited directly.
ToolHandler = Callable[..., Any]


@dataclass(frozen=True)
class ToolDefinition:
    """Declared contract of one tool (schema, timeout, concurrency, budget)."""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: ToolHandler
    timeout_s: float = 30.0
    mode: ToolMode = ToolMode.PIPELINE
    read_only: bool = True
    # bool or callable(args_model_instance) -> bool. Fail-closed default:
    # anything not explicitly declared concurrency-safe is a barrier call.
    concurrency_safe: bool | Callable[[Any], bool] = False
    budget_cost: int = 1
    max_output_tokens: int | None = None
    # Prompt hints (DeepTutor ToolPromptHints shape, inline where DeepTutor
    # keeps per-tool YAML): rendered into model-facing tool lists so the
    # model decides *whether* to call a tool, not just what it is. The
    # ``description`` above stays the one-sentence schema description
    # (harness style: what it does + what it returns); hints carry the
    # when-to-use, concrete input format, usage guideline, and caveats.
    when_to_use: str = ""
    input_format: str = ""
    guideline: str = ""
    note: str = ""
    phase: str = "other"

    def is_concurrency_safe(self, args: Any) -> bool:
        if callable(self.concurrency_safe):
            try:
                return bool(self.concurrency_safe(args))
            except Exception:
                logger.warning("concurrency_safe predicate failed tool=%s", self.name, exc_info=True)
                return False
        return bool(self.concurrency_safe)

    @property
    def wire_name(self) -> str:
        """Provider-safe function name (dots in canonical names are rejected
        by OpenAI/Anthropic/Google tool-name patterns)."""
        return re.sub(r"[^A-Za-z0-9_-]", "_", self.name)

    def openai_schema(self) -> dict[str, Any]:
        """OpenAI function-calling schema derived from the args model."""
        return {
            "type": "function",
            "function": {
                "name": self.wire_name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


@dataclass
class ToolContext:
    """Server-built invocation context (never from model args)."""

    user_id: uuid.UUID | None = None
    project_id: uuid.UUID | None = None
    run_id: uuid.UUID | None = None
    task_id: uuid.UUID | None = None
    session_id: uuid.UUID | None = None
    state_dir: str = ""
    evidence_dir: str = ""
    turn_number: int = 0
    # Callable returning (gateway, prepared_call) for the *current* run route
    # (BYOK/platform per session choice), or a pre-prepared pair factory.
    prepared_call_factory: Callable[..., Any] | None = None
    gateway_config: Any = None
    cancellation: Any = None
    mounted_tools: frozenset[str] | None = None
    #: Shared run budget counters (mutated by the registry on each call).
    budget_used: int = 0
    budget_limit: int | None = None
    #: Optional EvidenceRegistry / FacetTracker objects for this run.
    evidence_registry: Any = None
    facet_tracker: Any = None
    mode_snapshot: Any = None
    extras: dict[str, Any] = field(default_factory=dict)

    def is_cancelled(self) -> bool:
        controller = self.cancellation
        if controller is None:
            return False
        checker = getattr(controller, "is_cancelled", None)
        if callable(checker):
            try:
                return bool(checker())
            except Exception:
                return False
        event = getattr(controller, "_cancel_event", None)
        return bool(event is not None and event.is_set())

    def throw_if_cancelled(self) -> None:
        checker = getattr(self.cancellation, "throw_if_cancelled", None)
        if callable(checker):
            checker()

    @classmethod
    def from_state(
        cls,
        state: dict[str, Any],
        *,
        config: Any = None,
        cancellation: Any = None,
        prepared_call_factory: Callable[..., Any] | None = None,
        mounted_tools: frozenset[str] | None = None,
        budget_limit: int | None = None,
        evidence_registry: Any = None,
        facet_tracker: Any = None,
        mode_snapshot: Any = None,
    ) -> "ToolContext":
        """Build a context from loop run-state values (host-side only)."""

        def _uuid(value: Any) -> uuid.UUID | None:
            if value is None:
                return None
            if isinstance(value, uuid.UUID):
                return value
            try:
                return uuid.UUID(str(value))
            except (TypeError, ValueError):
                return None

        return cls(
            user_id=_uuid(state.get("user_id")),
            project_id=_uuid(state.get("project_id")),
            run_id=_uuid(state.get("run_id") or state.get("task_id")),
            task_id=_uuid(state.get("task_id") or state.get("run_id")),
            session_id=_uuid(state.get("session_id")),
            state_dir=str(state.get("state_dir") or ""),
            evidence_dir=str(state.get("evidence_dir") or state.get("state_dir") or ""),
            turn_number=int(state.get("current_turn", 0) or 0),
            prepared_call_factory=prepared_call_factory,
            gateway_config=config,
            cancellation=cancellation,
            mounted_tools=mounted_tools,
            budget_limit=budget_limit,
            evidence_registry=evidence_registry,
            facet_tracker=facet_tracker,
            mode_snapshot=mode_snapshot,
        )


@dataclass
class ToolResult:
    """Normalized tool outcome (DeepTutor ``ToolResult`` shape)."""

    content: Any = ""
    sources: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    success: bool = True
    #: LLM token usage spent by this handler (0 when the handler did not
    #: call an LLM or the gateway reported no usage). Forwarded by the
    #: registry to the tool-call audit row; defaults keep every existing
    #: handler that never ran an LLM compatible.
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "sources": self.sources,
            "metadata": self.metadata,
            "success": self.success,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
        }


class ToolError(RuntimeError):
    """Business-level tool failure convertible to a failed ``ToolResult``."""

    def __init__(self, message: str, *, error_type: str = "ToolError") -> None:
        super().__init__(message)
        self.message = message
        self.error_type = error_type


__all__ = [
    "ToolContext",
    "ToolDefinition",
    "ToolError",
    "ToolHandler",
    "ToolMode",
    "ToolResult",
]
