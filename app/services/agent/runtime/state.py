"""Native agent-loop state (Phase 3).

``AgentRunState`` is a structured view over the working state dict the step
services operate on. The components mirror plan §3.2.B.1; ``values`` keeps
the plain working dict so existing step functions can run unchanged
against it, while the structured fields give the native loop (and Phase 4)
a typed surface that does not depend on LangChain message reducers.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunIdentity:
    run_id: uuid.UUID
    task_id: uuid.UUID
    session_id: uuid.UUID | None = None
    user_id: uuid.UUID | None = None
    project_id: uuid.UUID | None = None
    assistant_message_id: uuid.UUID | None = None
    response_language: str = "en"
    directive: str = ""


@dataclass
class ConversationSlice:
    conversation_history: list[dict[str, Any]] = field(default_factory=list)
    history_evidence: list[Any] = field(default_factory=list)
    history_reuse_approved: bool = False
    recalled_memories: list[str] = field(default_factory=list)


@dataclass
class TurnRecord:
    turn_number: int = 0
    generated_code: str = ""
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    sdk_calls: int = 0
    state_files: list[str] = field(default_factory=list)
    action_summary: str = ""
    outcome_summary: str = ""

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "TurnRecord":
        return cls(
            turn_number=int(data.get("turn_number", 0) or 0),
            generated_code=str(data.get("generated_code", "") or ""),
            stdout=str(data.get("stdout", "") or ""),
            stderr=str(data.get("stderr", "") or ""),
            returncode=int(data.get("returncode", 0) or 0),
            sdk_calls=int(data.get("sdk_calls", 0) or 0),
            state_files=list(data.get("state_files") or []),
            action_summary=str(data.get("action_summary", "") or ""),
            outcome_summary=str(data.get("outcome_summary", "") or ""),
        )


@dataclass
class TurnSummary:
    turn: int = 0
    action: str = ""
    outcome: str = ""

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "TurnSummary":
        return cls(
            turn=int(data.get("turn", 0) or 0),
            action=str(data.get("action", "") or ""),
            outcome=str(data.get("outcome", "") or ""),
        )


@dataclass
class SearchProgress:
    turns: list[TurnRecord] = field(default_factory=list)
    turn_summaries: list[TurnSummary] = field(default_factory=list)
    current_turn: int = 0
    max_turns: int = 10
    state_dir: str = ""
    evidence_dir: str = ""
    state_files: list[str] = field(default_factory=list)
    selected_evidence: list[Any] = field(default_factory=list)
    selected_evidence_run_id: str | None = None
    selected_evidence_turn: int | None = None
    retrieval_artifact_status: str | None = None
    retrieval_artifact_error: str | None = None
    artifact_recovery_count: int = 0
    artifact_recovery_required: bool = False
    artifact_recovery_attempted: bool = False
    last_failed_code: str | None = None
    evidence_reuse_approved: bool = False
    coverage_score: float = 0.0
    confidence_score: float = 0.0
    stagnation_counter: int = 0
    low_retrieval_counter: int = 0
    degraded: bool = False


@dataclass
class SynthesisState:
    final_answer: str | None = None
    draft_answer: str | None = None
    evidence: list[Any] = field(default_factory=list)
    evidence_issues: list[dict[str, Any]] = field(default_factory=list)
    validated_evidence: list[Any] = field(default_factory=list)
    citation_validation_results: list[Any] = field(default_factory=list)
    citation_overall_status: str | None = None
    unverified_claims: list[str] | None = None
    citation_retry_counter: int = 0
    stop_reason: Any = None
    validated_final_answer: str | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class MetricsAccumulator:
    total_sdk_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    stage_timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class StepResult:
    """Outcome of one host step invocation inside the native loop."""

    step: str
    status: str = "ok"  # ok | degraded | error
    detail: str = ""


@dataclass
class AgentRunState:
    identity: RunIdentity
    conversation: ConversationSlice = field(default_factory=ConversationSlice)
    search: SearchProgress = field(default_factory=SearchProgress)
    synthesis: SynthesisState = field(default_factory=SynthesisState)
    metrics: MetricsAccumulator = field(default_factory=MetricsAccumulator)
    # Agent-tools framework (T0/T3): frozen ModeSnapshot for this run, plus
    # the run-scoped EvidenceRegistry / FacetTracker objects when the tool
    # host created them. Typed as Any to avoid a runtime/state import cycle;
    # the authoritative snapshot also lives in ``values`` as plain data.
    mode_snapshot: Any = None
    evidence_registry: Any = None
    facet_tracker: Any = None
    # Working state dict the step services read/write. Structured
    # components above are refreshed from it after every merge.
    values: dict[str, Any] = field(default_factory=dict)
    is_complete: bool = False

    @classmethod
    def from_initial_values(
        cls,
        identity: RunIdentity,
        values: dict[str, Any],
    ) -> "AgentRunState":
        run_state = cls(identity=identity, values=dict(values))
        run_state.sync_from_values()
        return run_state

    def merge(self, partial: dict[str, Any] | None) -> None:
        """Merge one step's returned partial state into ``values``.

        Reducer semantics defined by the loop: ``messages`` extends,
        ``turns``/``turn_summaries`` replace when the step returned the full
        prefix-extended list (executor style) otherwise extend, everything
        else is assigned.
        """
        if not partial:
            return
        for key, value in partial.items():
            if key == "messages" and isinstance(value, list):
                self.values.setdefault("messages", []).extend(value)
            elif key in {"turns", "turn_summaries"} and isinstance(value, list):
                current = self.values.get(key) or []
                if len(value) >= len(current) and value[: len(current)] == current:
                    self.values[key] = list(value)
                else:
                    self.values[key] = [*current, *value]
            else:
                self.values[key] = value
        self.sync_from_values()

    def sync_from_values(self) -> None:
        values = self.values
        self.conversation.conversation_history = list(
            values.get("conversation_history") or []
        )
        self.conversation.history_evidence = list(values.get("history_evidence") or [])
        self.conversation.history_reuse_approved = bool(
            values.get("history_reuse_approved")
        )
        self.conversation.recalled_memories = list(
            values.get("recalled_memories") or []
        )

        search = self.search
        search.turns = [
            turn if isinstance(turn, TurnRecord) else TurnRecord.from_mapping(turn)
            for turn in (values.get("turns") or [])
            if isinstance(turn, (dict, TurnRecord))
        ]
        search.turn_summaries = [
            item
            if isinstance(item, TurnSummary)
            else TurnSummary.from_mapping(item)
            for item in (values.get("turn_summaries") or [])
            if isinstance(item, (dict, TurnSummary))
        ]
        search.current_turn = int(values.get("current_turn", 0) or 0)
        search.max_turns = int(values.get("max_turns", 10) or 10)
        search.state_dir = str(values.get("state_dir") or "")
        search.evidence_dir = str(values.get("evidence_dir") or "")
        search.state_files = list(values.get("state_files") or [])
        search.selected_evidence = list(values.get("selected_evidence") or [])
        search.selected_evidence_run_id = values.get("selected_evidence_run_id")
        search.selected_evidence_turn = values.get("selected_evidence_turn")
        search.retrieval_artifact_status = values.get("retrieval_artifact_status")
        search.retrieval_artifact_error = values.get("retrieval_artifact_error")
        search.artifact_recovery_count = int(
            values.get("artifact_recovery_count", 0) or 0
        )
        search.artifact_recovery_required = bool(
            values.get("artifact_recovery_required")
        )
        search.artifact_recovery_attempted = bool(
            values.get("artifact_recovery_attempted")
        )
        search.last_failed_code = values.get("last_failed_code")
        search.evidence_reuse_approved = bool(values.get("evidence_reuse_approved"))
        search.coverage_score = float(values.get("coverage_score", 0.0) or 0.0)
        search.confidence_score = float(values.get("confidence_score", 0.0) or 0.0)
        search.stagnation_counter = int(values.get("stagnation_counter", 0) or 0)
        search.low_retrieval_counter = int(
            values.get("low_retrieval_counter", 0) or 0
        )

        synthesis = self.synthesis
        synthesis.final_answer = values.get("final_answer")
        synthesis.evidence = list(values.get("evidence") or [])
        synthesis.evidence_issues = list(values.get("evidence_issues") or [])
        synthesis.validated_evidence = list(values.get("validated_evidence") or [])
        synthesis.citation_validation_results = list(
            values.get("citation_validation_results") or []
        )
        synthesis.citation_overall_status = values.get("citation_overall_status")
        synthesis.unverified_claims = values.get("unverified_claims")
        synthesis.citation_retry_counter = int(
            values.get("citation_retry_counter", 0) or 0
        )
        synthesis.stop_reason = values.get("stop_reason")

        if values.get("mode_snapshot") is not None and self.mode_snapshot is None:
            self.mode_snapshot = values.get("mode_snapshot")
        if values.get("evidence_registry") is not None and self.evidence_registry is None:
            self.evidence_registry = values.get("evidence_registry")
        if values.get("facet_tracker") is not None and self.facet_tracker is None:
            self.facet_tracker = values.get("facet_tracker")

        self.metrics.total_sdk_calls = int(values.get("total_sdk_calls", 0) or 0)
        self.metrics.cost_usd = float(values.get("cost_usd", 0.0) or 0.0)
        total_tokens = int(values.get("total_tokens", 0) or 0)
        if total_tokens and not (
            self.metrics.prompt_tokens or self.metrics.completion_tokens
        ):
            self.metrics.prompt_tokens = total_tokens
        self.is_complete = bool(values.get("is_complete"))


__all__ = [
    "AgentRunState",
    "ConversationSlice",
    "MetricsAccumulator",
    "RunIdentity",
    "SearchProgress",
    "StepResult",
    "SynthesisState",
    "TurnRecord",
    "TurnSummary",
]
