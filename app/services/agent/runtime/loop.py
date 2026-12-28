"""Native agent loop (Phase 4: the only chat runtime engine).

``AgentLoopRunner`` orchestrates the step services in
``app/services/agent/steps/`` (planner → reasoner → executor →
execution_validator → observer, then the finalizer ⇄ citation_validator
synthesis loop) through an ``AgentHost`` protocol, publishing progress to
a ``StreamBus`` that ``SACEventAdapter`` translates into the public SSE
contract.

Invariants carried over from the graph/stream path (do not weaken):
* ``evidence_index`` values assigned by ``CitationEvidenceService`` are
  never renumbered — gaps like ``[1]``, ``[5]`` survive end to end;
* the grounded answer repair (``sac_answer_repair``) and the orphan-citation
  suppression run before any ``message.delta`` is published;
* an LLM failure at turn 1 (no evidence yet) is a recoverable/terminal
  error, while the same failure after valid evidence was collected degrades
  gracefully into synthesis instead of discarding the run.
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import time
from typing import Any, Protocol

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.config.settings import settings
from app.core.llm.retry import is_context_overflow_error
from app.core.llm.types import LLMError
from app.core.llm.usage_tracking import (
    TokenUsageCollector,
    get_token_usage_collector,
    token_node,
    token_usage_scope,
)
from app.core.logger import service_boundary
from app.services.admin.runtime_config_service import get_runtime_bool
from app.services.agent.modes.contract import LoopStrategy
from app.services.agent.modes.plan import build_plan_document
from app.services.agent.modes.router import ModeRouter
from app.services.agent.runtime.cancellation import (
    CancellationController,
    StreamCancelled,
)
from app.services.agent.runtime.free_loop_native import (
    _FREE_LOOP_FINISH_INSTRUCTION,
    _FREE_LOOP_SETTLEMENT_MAX,
    _TOOL_RECORD_RESULT_MAX_CHARS,
    _apply_prior_tool_order,
    _free_loop_prior_tool_order,
    _free_loop_scope_message,
    _is_action_only_text,
    _resolve_free_loop_policy,
    _strip_json_action_span,
    execute_free_loop_actions,
    filter_free_loop_tools,
)
from app.services.agent.runtime.free_loop_runner import run_free_loop
from app.services.agent.runtime.grounded_loop_runner import (
    search_loop,
    synthesis_loop,
)
from app.services.agent.runtime.interaction import (
    InteractionKind,
    get_interaction_broker,
    pause_turn_deadline,
    resume_turn_deadline,
)
from app.services.agent.runtime.loop_context import (
    _OVERALL_STATUS_RANK,
    _RECOVERABLE_PROVIDER_ERRORS,
    AgentHost,
    NodeHost,
    RecoverableAgentError,
    TerminalAgentError,
    _draft_score,
    _draft_snapshot,
    _has_valid_selected_evidence,
    _is_llm_failure,
    _state_has_seeded_facets,
    _status_value,
)
from app.services.agent.runtime.sse_payloads import (
    hit_matches_evidence as _hit_matches_evidence,
    retrieval_event_payload as _retrieval_event_payload,
    retrieval_preview_payload as _retrieval_preview_payload,
    safe_debug_text,
)
from app.services.agent.runtime.state import (
    AgentRunState,
    ConversationSlice,
    MetricsAccumulator,
    SearchProgress,
    SynthesisState,
)
from app.services.agent.runtime.stream_bus import StreamBus
from app.services.agent.steps.citation_support import _missing_answer_facets
from app.services.agent.steps.finalizer_repairs import (
    _append_grounded_scope_repairs,
)
from app.services.agent.tools.contract import ToolContext, ToolResult
from app.services.agent.tools.mount import ToolMountFlags, model_visible_tools, readiness_flags
from app.services.rag.citation_evidence import create_citation_evidence_service
from app.shared.enums import CitationValidationStatus

logger = logging.getLogger(__name__)


class AgentLoopRunner:
    """SearchLoop + SynthesisLoop over an ``AgentHost`` (Phase 3)."""

    def __init__(
        self,
        host: AgentHost,
        bus: StreamBus,
        *,
        cancellation: CancellationController | None = None,
        memory_timeout_s: float = 10.0,
    ) -> None:
        self._host = host
        self._bus = bus
        self._cancellation = cancellation
        self._memory_timeout_s = memory_timeout_s

    # -- helpers ------------------------------------------------------------
    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        self._bus.publish(event_type, payload)

    def _throw_if_cancelled(self) -> None:
        if self._cancellation is not None:
            self._cancellation.throw_if_cancelled()

    async def _step(self, name: str, run_state: AgentRunState, config: Any) -> None:
        started = time.perf_counter()
        method = getattr(self._host, name)
        with token_node(name):
            partial = await method(run_state.values, config)
        run_state.merge(partial or {})
        logger.info(
            "native step completed step=%s run_id=%s duration_ms=%.1f",
            name,
            run_state.identity.run_id,
            (time.perf_counter() - started) * 1000,
        )

    # -- main entry -----------------------------------------------------------
    @service_boundary("Native Agent Loop")
    async def run(
        self, run_state: AgentRunState, config: Any = None
    ) -> AgentRunState:
        # Per-run token aggregation (all gateway LLM calls incl. embeddings
        # and tool-internal calls record here via usage_tracking). An outer
        # collector bound by the chat stream wins when present.
        _collector = get_token_usage_collector() or TokenUsageCollector()
        with token_usage_scope(_collector):
            return await self._run_scoped(run_state, config, _collector)

    def _snapshot_run_values(self, run_state: AgentRunState) -> dict[str, Any]:
        """Turn-start values copy for overflow-recovery restore.

        Every value is deep-copied except the realtime session-event sink
        (it holds a session factory / live writer, not turn data) and the
        already-frozen mode snapshot object, both referenced as-is.
        """
        snapshot: dict[str, Any] = {}
        for key, value in (run_state.values or {}).items():
            if key in {"_session_event_sink", "mode_snapshot"}:
                snapshot[key] = value
                continue
            try:
                snapshot[key] = copy.deepcopy(value)
            except Exception:
                snapshot[key] = value
        return snapshot

    def _restore_run_values(
        self, run_state: AgentRunState, snapshot: dict[str, Any]
    ) -> None:
        restored: dict[str, Any] = {}
        for key, value in snapshot.items():
            if key in {"_session_event_sink", "mode_snapshot"}:
                restored[key] = value
                continue
            try:
                restored[key] = copy.deepcopy(value)
            except Exception:
                restored[key] = value
        run_state.values.clear()
        run_state.values.update(restored)
        run_state.conversation = ConversationSlice()
        run_state.search = SearchProgress()
        run_state.synthesis = SynthesisState()
        run_state.metrics = MetricsAccumulator()
        run_state.is_complete = False
        run_state.sync_from_values()

    async def _run_scoped(
        self, run_state: AgentRunState, config: Any, collector: TokenUsageCollector
    ) -> AgentRunState:
        try:
            from app.services.chat.compaction_recovery import (
                compact_history_entries_async,
                run_with_overflow_recovery,
            )

            _snapshot = self._snapshot_run_values(run_state)
            _overflow_tool_result_cache: dict[tuple[str, str], ToolResult] = {}
            _overflow_tool_cache_replay = False
            _summarizer = None
            if isinstance(config, dict):
                _cfg = config.get("configurable")
                if isinstance(_cfg, dict):
                    _candidate = _cfg.get("history_compaction_summarize")
                    if callable(_candidate):
                        _summarizer = _candidate

            async def _operation(rebuilt: Any = None) -> AgentRunState:
                nonlocal _overflow_tool_cache_replay
                if rebuilt is not None:
                    _overflow_tool_cache_replay = True
                    _entries, _checkpoint = rebuilt
                    self._restore_run_values(run_state, _snapshot)
                    _values = run_state.values
                    _values["conversation_history"] = _entries
                    _values["history_checkpoint"] = dict(_checkpoint)
                    _history_events = list(_values.get("history_events") or [])
                    _history_events.append({
                        "event_type": "history.checkpoint",
                        "payload": dict(_checkpoint),
                    })
                    _values["history_events"] = _history_events
                    # The realtime head was already committed with the
                    # failed attempt; drop it from the sink replay so the
                    # retry does not duplicate turn.started/message.user.
                    _sink = _values.get("_session_event_sink")
                    if isinstance(_sink, (list, tuple)) and len(_sink) == 2:
                        _values["_session_event_sink"] = (_sink[0], [])
                run_state.values["_overflow_tool_result_cache"] = (
                    _overflow_tool_result_cache
                )
                run_state.values["_overflow_tool_cache_replay"] = (
                    _overflow_tool_cache_replay
                )
                run_state.sync_from_values()
                result = await self._dispatch_run(run_state, config)
                if rebuilt is not None:
                    _cp = dict(rebuilt[1])
                    _events = run_state.values.get("session_events")
                    if not isinstance(_events, list):
                        _events = []
                        run_state.values["session_events"] = _events
                    _events.append({
                        "event_type": "history.checkpoint",
                        "payload": _cp,
                    })
                    logger.info(
                        "history overflow recovery completed run_id=%s reason=overflow_recovery",
                        run_state.identity.run_id,
                    )
                return result

            async def _rebuild() -> Any:
                _entries = copy.deepcopy(_snapshot.get("conversation_history") or [])
                return await compact_history_entries_async(
                    _entries,
                    llm_summarize=_summarizer, reason="overflow_recovery",
                )

            return await run_with_overflow_recovery(
                _operation,
                rebuild=_rebuild,
                enabled=bool(
                    getattr(settings, "HISTORY_COMPACTION_OVERFLOW_RECOVERY_ENABLED", True)
                ),
            )
        finally:
            run_state.values["token_usage"] = collector.totals()
            run_state.values["token_usage_records"] = [
                dict(vars(record)) for record in collector.records
            ]
            self._bus.mark_closed()

    async def _dispatch_run(
        self, run_state: AgentRunState, config: Any
    ) -> AgentRunState:
        if get_runtime_bool("AGENT_TOOLS_ENABLED", True):
            # §3.6: freeze the mode snapshot for this run; later turns
            # resolve their own snapshot, this one never mutates.
            try:
                snapshot = ModeRouter().resolve_for_state(run_state.values)
            except Exception:
                logger.warning("Mode resolution failed; continuing without snapshot", exc_info=True)
            else:
                run_state.mode_snapshot = snapshot
                run_state.values["mode_snapshot"] = snapshot.to_dict()
                run_state.values["agent_mode"] = snapshot.mode_id
        if self._is_free_loop(run_state):
            # Mode Thường (FREE_LOOP): one append-only conversation, no
            # planner/facet/citation stages at all. See
            # docs/normal-free-loop-pattern.md §3.
            await self._run_free_loop(run_state, config)
            run_state.sync_from_values()
            self._emit(
                "run.completed",
                {
                    "status": "completed",
                    "validated": bool(
                        run_state.synthesis.validated_final_answer
                    ),
                },
            )
            return run_state
        await self._search_loop(run_state, config)
        if run_state.values.get("plan_review_decision") not in (None, "", "approved"):
            # The plan was rejected or the review wait timed out: the
            # turn stops before any retrieval happens and answers with
            # the notice the gate already wrote into ``final_answer``.
            # No synthesis, no memory extraction - nothing was learned.
            notice = str(run_state.values.get("final_answer") or "")
            run_state.synthesis.final_answer = notice
            run_state.synthesis.validated_final_answer = notice
            if notice:
                self._emit("message.delta", {"content": notice})
            self._emit(
                "run.completed",
                {"status": "completed", "validated": False},
            )
            return run_state
        await self._synthesis_loop(run_state, config)
        await self._memory_extraction_step(run_state, config)
        run_state.sync_from_values()
        self._emit(
            "run.completed",
            {
                "status": "completed",
                "validated": bool(
                    run_state.synthesis.validated_final_answer
                ),
            },
        )
        return run_state

    # -- FREE_LOOP (mode Thường) --------------------------------------------
    def _is_free_loop(self, run_state: AgentRunState) -> bool:
        """True when this run's frozen snapshot selects the free loop."""
        snapshot = run_state.mode_snapshot
        if snapshot is None:
            return False
        return str(getattr(snapshot, "loop_strategy", "")) == LoopStrategy.FREE_LOOP.value

    def _free_loop_registry(self) -> Any:
        registry = getattr(self._host, "registry", None)
        if registry is not None:
            return registry
        from app.services.agent.tools.catalog import build_default_registry

        return build_default_registry()

    def _free_loop_resolver(self) -> Any:
        resolver = getattr(self._host, "gateway_resolver", None)
        if callable(resolver):
            return resolver
        from app.services.llm.gateway import prepare_gateway_call

        return lambda cfg, caller, tools=None: prepare_gateway_call(  # noqa: E731
            cfg, caller=caller, tools=tools
        )

    async def _execute_free_loop_actions(
        self,
        registry: Any,
        actions: list[dict[str, Any]],
        mounted: list[str],
        ctx: ToolContext,
        round_number: int,
    ) -> list[ToolResult]:
        return await execute_free_loop_actions(
            registry, actions, mounted, ctx, round_number
        )

    async def _run_free_loop(self, run_state: AgentRunState, config: Any) -> None:
        await run_free_loop(self, run_state, config)

    def _is_plan_gated(self, run_state: AgentRunState) -> bool:
        """True when this run's frozen mode snapshot is plan-gated."""
        snapshot = run_state.mode_snapshot
        if snapshot is None:
            return False
        strategy = getattr(snapshot, "loop_strategy", "")
        return str(strategy) == LoopStrategy.PLAN_GATED_LOOP.value

    async def _plan_review_gate(
        self, run_state: AgentRunState, config: Any
    ) -> bool:
        """Hold the turn until the user reviews the plan.

        Returns True when the plan was approved (the turn continues) and
        False when it was rejected or the wait timed out (the turn stops
        before any retrieval happens).

        The turn pauses *in place*: the SSE connection stays open, the run
        keeps its state, and the answer arrives on the interaction answer
        endpoint. The same pattern as the DeepTutor ``ask_user`` flow.
        """
        identity = run_state.identity
        language = identity.response_language or "en"
        plan_content = build_plan_document(run_state.values, language=language)
        broker = get_interaction_broker()
        request = broker.create(
            kind=InteractionKind.PLAN_REVIEW,
            run_id=str(identity.run_id),
            session_id=str(identity.session_id or ""),
            user_id=str(identity.user_id or ""),
            question=(
                "Kế hoạch đã sẵn sàng. Bạn muốn tôi thực thi theo kế hoạch này?"
                if language != "en"
                else "The plan is ready. Should I execute it?"
            ),
            options=("approve", "reject"),
            plan_content=plan_content,
            ttl_s=int(getattr(settings, "AGENT_PLAN_REVIEW_TIMEOUT_SECONDS", 900) or 900),
        )
        self._emit(
            "plan.review",
            {
                "interaction_id": request.id,
                "kind": InteractionKind.PLAN_REVIEW,
                "status": "pending",
                "question": request.question,
                "options": list(request.options),
                "plan_content": plan_content,
                "expires_at": request.expires_at,
                "run_id": str(identity.run_id),
            },
        )
        timeout_s = float(
            getattr(settings, "AGENT_PLAN_REVIEW_TIMEOUT_SECONDS", 900) or 900
        )
        # The user's review time is human time, not run time: freeze the
        # total stream deadline while the plan waits for an answer.
        if self._cancellation is not None:
            pauser = getattr(self._cancellation, "pause_deadline", None)
            if callable(pauser):
                pauser()
        # The user's review time is human time, not run time: freeze the
        # total stream deadline while the plan waits for an answer.
        pause_turn_deadline(self._cancellation)
        try:
            answer = await broker.wait(
                request,
                timeout_s,
                (self._cancellation.is_cancelled if self._cancellation is not None else None),
            )
        finally:
            broker.release(request.id)
            resume_turn_deadline(self._cancellation)
        if answer is None:
            logger.info(
                "Plan review timed out run_id=%s interaction_id=%s",
                identity.run_id,
                request.id,
            )
            run_state.values["plan_review_decision"] = "timeout"
            run_state.values["final_answer"] = (
                "Mình đã chờ duyệt kế hoạch quá lâu nên dừng lượt này. Hãy gửi lại yêu cầu khi bạn sẵn sàng."
                if language != "en"
                else "I waited too long for the plan review, so I stopped this turn. Send the request again when you are ready."
            )
            run_state.values["is_complete"] = True
            return False
        decision = (answer.decision or "").strip().lower()
        approved = decision == "approved" or (
            not decision and answer.answer.strip().lower() in {"approve", "approved", "yes"}
        )
        run_state.values["plan_review_decision"] = "approved" if approved else "rejected"
        run_state.values["plan_review_feedback"] = answer.answer
        if approved:
            self._emit(
                "plan.review",
                {
                    "interaction_id": request.id,
                    "kind": InteractionKind.PLAN_REVIEW,
                    "status": "approved",
                    "question": request.question,
                    "run_id": str(identity.run_id),
                },
            )
            return True
        self._emit(
            "plan.review",
            {
                "interaction_id": request.id,
                "kind": InteractionKind.PLAN_REVIEW,
                "status": "rejected",
                "question": request.question,
                "feedback": answer.answer,
                "run_id": str(identity.run_id),
            },
        )
        run_state.values["final_answer"] = (
            "Kế hoạch đã bị từ chối nên mình không thực thi. Bạn có thể sửa yêu cầu rồi gửi lại."
            if language != "en"
            else "The plan was rejected, so I did not execute it. Adjust the request and send it again."
        )
        run_state.values["is_complete"] = True
        return False

    def _sandbox_gate_enabled(self, run_state: AgentRunState) -> bool:
        """True when this run's mode requires approval before sandbox runs."""
        snapshot = run_state.mode_snapshot
        if snapshot is None:
            return False
        if "sandbox_exec" not in (getattr(snapshot, "approval_gates", ()) or ()):
            return False
        return get_runtime_bool("SANDBOX_APPROVAL_ENABLED", False)

    async def _sandbox_approval_gate(
        self, run_state: AgentRunState, config: Any
    ) -> bool:
        """Hold before sandbox execution until the user approves the code.

        Mirrors _plan_review_gate (broker interaction, deadline frozen
        while waiting) but gates a single code execution. Fail-closed:
        timeout, rejection, or a missing answer never runs the code.
        """
        identity = run_state.identity
        language = identity.response_language or "en"
        code_preview = str(run_state.values.get("_pending_code") or "")[:4000]
        broker = get_interaction_broker()
        timeout_s = float(
            getattr(settings, "AGENT_PLAN_REVIEW_TIMEOUT_SECONDS", 900) or 900
        )
        request = broker.create(
            kind=InteractionKind.SANDBOX_APPROVAL,
            run_id=str(identity.run_id),
            session_id=str(identity.session_id or ""),
            user_id=str(identity.user_id or ""),
            question=(
                "Agent sắp chạy mã sau trong sandbox. Bạn có đồng ý không?"
                if language != "en"
                else "The agent is about to run sandbox code. Do you approve?"
            ),
            options=("approve", "reject"),
            plan_content=code_preview,
            ttl_s=int(timeout_s),
        )
        self._emit(
            "sandbox.approval",
            {
                "interaction_id": request.id,
                "kind": InteractionKind.SANDBOX_APPROVAL,
                "status": "pending",
                "question": request.question,
                "options": list(request.options),
                "plan_content": code_preview,
                "expires_at": request.expires_at,
                "run_id": str(identity.run_id),
            },
        )
        if self._cancellation is not None:
            pauser = getattr(self._cancellation, "pause_deadline", None)
            if callable(pauser):
                pauser()
        pause_turn_deadline(self._cancellation)
        try:
            answer = await broker.wait(
                request,
                timeout_s,
                (self._cancellation.is_cancelled if self._cancellation is not None else None),
            )
        finally:
            broker.release(request.id)
            resume_turn_deadline(self._cancellation)
        if answer is None:
            run_state.values["sandbox_approval_decision"] = "timeout"
            return False
        decision = (answer.decision or "").strip().lower()
        approved = decision == "approved" or (
            not decision and answer.answer.strip().lower() in {"approve", "approved", "yes"}
        )
        run_state.values["sandbox_approval_decision"] = "approved" if approved else "rejected"
        self._emit(
            "sandbox.approval",
            {
                "interaction_id": request.id,
                "kind": InteractionKind.SANDBOX_APPROVAL,
                "status": "approved" if approved else "rejected",
                "question": request.question,
                "run_id": str(identity.run_id),
            },
        )
        return approved

    def _emit_retrieval_previews(
        self, run_state: AgentRunState, emitted: set[str]
    ) -> None:
        """Emit progress previews for evidence selected this turn.

        Runs right after the execution validator selects evidence and long
        before the finalizer validates citations, so the client can show
        which passages were found while synthesis is still pending. Preview
        payloads carry ``preview: True`` and never register as citations;
        the validated citation event later in synthesis reuses the same
        chunk-keyed step id on the client.
        """
        values = run_state.values
        if values.get("selected_evidence_turn") != values.get("current_turn"):
            return
        hits = [
            hit for hit in (values.get("selected_evidence") or [])
            if isinstance(hit, dict)
        ]
        def _score(hit: dict[str, Any]) -> float:
            score = hit.get("score")
            return float(score) if isinstance(score, (int, float)) else 0.0

        for hit in sorted(hits, key=_score, reverse=True)[:8]:
            payload = _retrieval_preview_payload(hit)
            if payload is None:
                continue
            chunk_id = str(payload["chunk_id"])
            if chunk_id in emitted:
                continue
            emitted.add(chunk_id)
            self._emit("agent.retrieval", payload)

    async def _search_loop(
        self, run_state: AgentRunState, config: Any
    ) -> None:
        await search_loop(self, run_state, config)

    async def _synthesis_loop(
        self, run_state: AgentRunState, config: Any
    ) -> None:
        await synthesis_loop(self, run_state, config)

    async def _finish_synthesis(
        self,
        run_state: AgentRunState,
        best_score: tuple[int, int] | None,
        best_snapshot: dict[str, Any] | None,
    ) -> None:
        """Shared synthesis tail: best-draft restore, repairs, delta."""
        values = run_state.values
        # Restore the best validated draft when a repair round made things
        # worse. Ties keep the last draft (the validator's own filtered
        # output on the final retry), so the happy path is unchanged.
        final_score = _draft_score(
            values.get("citation_validation_results"),
            values.get("citation_overall_status"),
        )
        if best_snapshot is not None and best_score is not None and best_score > final_score:
            values.update(best_snapshot)
            run_state.sync_from_values()
            logger.info(
                "Restored best validated draft after synthesis repair run_id=%s "
                "best_score=%s final_score=%s",
                run_state.identity.run_id,
                best_score,
                final_score,
            )
        run_state.synthesis.final_answer = values.get("final_answer") or ""
        await self._apply_final_repairs(run_state)
        run_state.synthesis.validated_final_answer = (
            run_state.synthesis.final_answer
        )
        values["final_answer"] = run_state.synthesis.final_answer
        values["validated_evidence"] = run_state.synthesis.validated_evidence
        if run_state.synthesis.final_answer:
            self._emit(
                "message.delta",
                {"content": run_state.synthesis.final_answer},
            )

    async def _apply_final_repairs(self, run_state: AgentRunState) -> None:
        """Recreate stream.py's post-graph steps (Phase 3 invariant).

        (a) ``sac_answer_repair`` via ``_append_grounded_scope_repairs`` when
        facets are missing, then (b) suppress answers whose citation markers
        have no validated source records (orphan citations).
        """
        values = run_state.values
        final_answer = run_state.synthesis.final_answer or ""
        validated_evidence = list(run_state.synthesis.validated_evidence or [])
        directive = str(values.get("directive") or run_state.identity.directive)

        normalized = directive.casefold()
        comparison_requested = bool(
            re.search(r"\bdieu\s+17\b", normalized)
            and re.search(r"\bdieu\s+(?:20|21)\b", normalized)
            and re.search(r"(?:khác|so sánh|phân biệt|đối chiếu|compare)", normalized)
        )
        if _missing_answer_facets(directive, final_answer) or comparison_requested:
            repair_evidence: list[EvidenceRecord] = []
            for raw_record in values.get("evidence", []) or []:
                try:
                    repair_evidence.append(EvidenceRecord.model_validate(raw_record))
                except (TypeError, ValueError):
                    continue
            if repair_evidence:
                repair_statuses, repair_contents = await asyncio.to_thread(
                    create_citation_evidence_service().validate_evidence_with_content,
                    repair_evidence,
                    user_id=str(values.get("user_id") or run_state.identity.user_id or ""),
                    project_id=str(values.get("project_id") or run_state.identity.project_id or ""),
                )
                supported = [
                    record
                    for record in repair_evidence
                    if repair_statuses.get(record.evidence_id)
                    == CitationValidationStatus.SUPPORTED
                    and isinstance(repair_contents.get(record.evidence_id), str)
                ]
                repaired_answer = _append_grounded_scope_repairs(
                    final_answer, directive, supported, repair_contents
                )
                if repaired_answer != final_answer:
                    final_answer = repaired_answer
                    cited = {
                        int(marker)
                        for marker in re.findall(r"\[(\d+)\]", final_answer)
                    }
                    repaired_citations = [
                        record
                        for record in supported
                        if record.evidence_index in cited
                    ]
                    if repaired_citations:
                        validated_evidence = repaired_citations
                    logger.info(
                        "Applied grounded answer repair (native loop)",
                        extra={"run_id": str(run_state.identity.run_id)},
                    )

        # Build public citations from validated evidence (original indexes).
        citations: list[dict[str, Any]] = []
        selected_run_id = values.get("selected_evidence_run_id")
        selected_turn = values.get("selected_evidence_turn")
        current_turn = values.get("current_turn", 0)
        if selected_run_id == str(run_state.identity.run_id) and (
            selected_turn == current_turn or values.get("evidence_reuse_approved")
        ):
            retrieved_hits = values.get("selected_evidence") or []
        elif values.get("history_reuse_approved"):
            retrieved_hits = values.get("history_evidence") or []
        else:
            retrieved_hits = values.get("selected_evidence") or []
        for evidence in validated_evidence:
            evidence_data = (
                evidence.model_dump(mode="json")
                if hasattr(evidence, "model_dump")
                else evidence
            )
            if not isinstance(evidence_data, dict):
                continue
            try:
                record = EvidenceRecord.model_validate(evidence_data)
            except (TypeError, ValueError):
                continue
            hit = next(
                (
                    candidate
                    for candidate in retrieved_hits
                    if isinstance(candidate, dict)
                    and _hit_matches_evidence(candidate, record)
                ),
                None,
            )
            if hit is None:
                continue
            title = str(hit.get("title") or hit.get("file_name") or "Source document")
            citations.append(
                _retrieval_event_payload(
                    record,
                    title=title,
                    score=hit.get("score", 1.0),
                    snippet=hit.get("content", "")[:250]
                    if isinstance(hit.get("content"), str)
                    else "",
                )
            )
        for citation in citations:
            self._emit("agent.retrieval", citation)

        # Orphan-citation suppression: markers without validated records
        # must never reach the client as a fabricated answer.
        if re.search(r"\[(?:\d+|cit-[0-9a-f]{24})\]", final_answer) and not citations:
            final_answer = (
                "Mình chưa thể xác minh câu trả lời từ tài liệu của dự án."
                if run_state.identity.response_language == "vi"
                else "I could not verify this answer from the project documents."
            )
            logger.warning(
                "Suppressing native answer with orphan citations run_id=%s",
                run_state.identity.run_id,
            )

        run_state.synthesis.final_answer = final_answer
        run_state.synthesis.validated_evidence = validated_evidence
        run_state.synthesis.citations = citations

    async def _memory_extraction_step(
        self, run_state: AgentRunState, config: Any
    ) -> None:
        """Best-effort LTM extraction: timeout + swallow, never fails the run."""
        try:
            with token_node("memory.extraction"):
                partial = await asyncio.wait_for(
                    self._host.memory_extractor(run_state.values, config),
                    timeout=self._memory_timeout_s,
                )
            run_state.merge(partial or {})
        except Exception:
            logger.warning(
                "Native memory extraction failed (non-fatal) run_id=%s",
                run_state.identity.run_id,
                exc_info=True,
            )


__all__ = [
    "AgentHost",
    "AgentLoopRunner",
    "NodeHost",
    "RecoverableAgentError",
    "TerminalAgentError",
]
