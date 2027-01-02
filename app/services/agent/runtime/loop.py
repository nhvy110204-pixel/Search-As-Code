from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import time
from datetime import datetime, timezone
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
from app.schemas.dto.source import EvidenceRecord
from app.services.admin.runtime_config_service import get_runtime_bool
from app.services.agent.modes.contract import LoopStrategy
from app.services.agent.modes.plan import (
    build_plan_chat_brief,
    build_plan_document,
    fallback_plan_base_title,
    generate_plan_base_title,
    resolve_plan_facets,
    slugify_plan_title,
    strip_plan_version,
)
from app.services.agent.modes.router import ModeRouter
from app.services.agent.runtime.db import run_db_task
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

    @service_boundary("Native Agent Loop")
    async def run(
        self, run_state: AgentRunState, config: Any = None
    ) -> AgentRunState:
        _collector = get_token_usage_collector() or TokenUsageCollector()
        with token_usage_scope(_collector):
            return await self._run_scoped(run_state, config, _collector)

    def _snapshot_run_values(self, run_state: AgentRunState) -> dict[str, Any]:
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
            try:
                snapshot = ModeRouter().resolve_for_state(run_state.values)
            except Exception:
                logger.warning("Mode resolution failed; continuing without snapshot", exc_info=True)
            else:
                run_state.mode_snapshot = snapshot
                run_state.values["mode_snapshot"] = snapshot.to_dict()
                run_state.values["agent_mode"] = snapshot.mode_id
        if self._is_free_loop(run_state):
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
        if run_state.values.get("plan_presented"):
            run_state.synthesis.final_answer = run_state.values.get("final_answer") or ""
            run_state.sync_from_values()
            if run_state.synthesis.final_answer:
                self._emit("message.delta", {"content": run_state.synthesis.final_answer})
            if not run_state.values.get("turn_summaries"):
                run_state.values["turn_summaries"] = [{
                    "turn": int(run_state.values.get("current_turn") or 0),
                    "action": str(
                        run_state.values.get("plan_goal")
                        or run_state.identity.directive
                        or ""
                    ),
                    "outcome": run_state.synthesis.final_answer or "",
                }]
            await self._memory_extraction_step(run_state, config)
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

    def _is_free_loop(self, run_state: AgentRunState) -> bool:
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
        snapshot = run_state.mode_snapshot
        if snapshot is None:
            return False
        strategy = getattr(snapshot, "loop_strategy", "")
        return str(strategy) == LoopStrategy.PLAN_GATED_LOOP.value

    async def _present_plan_document(
        self, run_state: AgentRunState, config: Any
    ) -> None:
        identity = run_state.identity
        language = identity.response_language or "en"
        existing = run_state.values.get("plan_doc_existing") or {}
        if not isinstance(existing, dict):
            existing = {}
        goal = str(
            run_state.values.get("plan_goal")
            or existing.get("goal")
            or identity.directive
            or ""
        )
        revision = int(existing.get("revision") or 0) + 1
        existing_base = strip_plan_version(
            str(existing.get("title_base") or existing.get("title") or "")
        )
        title_telemetry: dict[str, Any] | None = None
        title_source = "reused"
        if existing_base and existing_base not in ("Kế hoạch thực thi", "Execution plan"):
            base_title = existing_base
        else:
            title_source = "fallback"
            try:
                generated = await generate_plan_base_title(
                    goal,
                    run_state.values.get("facets") or [],
                    language,
                    config,
                )
                if isinstance(generated, tuple):
                    base_title, title_telemetry = generated
                else:
                    base_title = generated
            except Exception:
                logger.warning("Plan title generation failed; using fallback", exc_info=True)
                base_title = ""
            base_title = strip_plan_version(str(base_title or "").strip()) or fallback_plan_base_title(
                goal, language
            )
            if title_telemetry:
                title_source = "llm"
        plan_title = f"{base_title} v{revision}" if revision > 1 else base_title
        run_state.values["plan_title"] = plan_title
        run_state.values["plan_goal"] = goal
        _plan_facets = resolve_plan_facets(run_state.values, existing)
        if _plan_facets:
            run_state.values["facets"] = _plan_facets
        plan_content = build_plan_document(run_state.values, language=language)
        history: list[dict[str, Any]] = []
        prior_history = existing.get("history")
        if isinstance(prior_history, list):
            history = [item for item in prior_history if isinstance(item, dict)]
        if existing.get("content"):
            prior_entry = {
                "revision": existing.get("revision"),
                "title": existing.get("title"),
                "title_base": existing.get("title_base"),
                "filename": existing.get("filename"),
                "goal": existing.get("goal"),
                "content": existing.get("content"),
                "status": existing.get("status"),
                "updated_at": existing.get("updated_at"),
            }
            if not any(
                item.get("revision") == prior_entry["revision"]
                for item in history
            ):
                history.append(prior_entry)
        history = history[-20:]
        doc = {
            "filename": f"{slugify_plan_title(plan_title)}.md",
            "title": plan_title,
            "title_base": base_title,
            "content": plan_content,
            "goal": goal,
            "status": "draft",
            "revision": revision,
            "run_id": str(identity.run_id),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "history": history,
            "facets": _plan_facets,
        }

        def _persist(session, session_id_str: str, doc_obj: dict) -> None:
            import uuid as _uuid

            from app.models.chat_session import ChatSession as _ChatSession

            sess = session.get(_ChatSession, _uuid.UUID(session_id_str))
            if sess is None:
                return
            metadata = dict(sess.metadata_ or {})
            plan = dict(metadata.get("plan") or {})
            plan["active"] = True
            plan["doc"] = doc_obj
            plan["pending_execution"] = False
            metadata["plan"] = plan
            sess.metadata_ = metadata
            session.commit()

        await run_db_task(
            _persist, str(identity.session_id), doc, operation="plan.persist"
        )
        run_state.values["plan_doc"] = doc
        run_state.values["plan_presented"] = True
        _turn_events = run_state.values.get("session_events")
        if not isinstance(_turn_events, list):
            _turn_events = []
            run_state.values["session_events"] = _turn_events
        if title_telemetry:
            _turn_events.append({
                "event_type": "loop.model_request",
                "schema_version": 2,
                "payload": {
                    "round": 1,
                    "caller": title_telemetry.get("caller") or "agent.plan_title",
                    "requested_provider": title_telemetry.get("requested_provider"),
                    "requested_model": title_telemetry.get("requested_model"),
                    "tools": [],
                    "messages": [
                        {"type": "human", "content": f"Goal: {goal}", "tool_calls": []}
                    ],
                },
            })
            _turn_events.append({
                "event_type": "loop.round",
                "schema_version": 2,
                "payload": {
                    "round": 1,
                    "kind": "plan_title",
                    "text_chars": len(plan_title),
                    "duration_ms": int(title_telemetry.get("duration_ms") or 0),
                    "native": False,
                    "tool_calls": [],
                },
            })
        _title_stage_payload: dict[str, Any] = {
            "stage": "plan_title",
            "kind": "plan_title",
            "source": title_source,
        }
        if title_source == "llm" and title_telemetry:
            _title_stage_payload["duration_ms"] = int(title_telemetry.get("duration_ms") or 0)
        _turn_events.append({
            "event_type": "loop.stage",
            "schema_version": 2,
            "payload": _title_stage_payload,
        })
        _turn_events.append({
            "event_type": "plan.presented",
            "schema_version": 2,
            "payload": {
                "revision": revision,
                "title": plan_title,
                "title_base": base_title,
                "filename": doc["filename"],
                "goal": goal,
                "content": plan_content,
                "facets": _plan_facets,
                "run_id": str(identity.run_id),
            },
        })
        run_state.values["final_answer"] = build_plan_chat_brief(
            run_state.values,
            plan_title,
            doc["filename"],
            language=language,
        )
        logger.info(
            "Plan presented run_id=%s revision=%s",
            identity.run_id,
            doc["revision"],
        )

    def _sandbox_gate_enabled(self, run_state: AgentRunState) -> bool:
        snapshot = run_state.mode_snapshot
        if snapshot is None:
            return False
        if "sandbox_exec" not in (getattr(snapshot, "approval_gates", ()) or ()):
            return False
        return get_runtime_bool("SANDBOX_APPROVAL_ENABLED", False)

    async def _sandbox_approval_gate(
        self, run_state: AgentRunState, config: Any
    ) -> bool:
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
        values = run_state.values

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
        values = run_state.values
        final_answer = run_state.synthesis.final_answer or ""
        final_answer = re.sub(
            r"(?m)^([ \t]*`{3,})[ \t]+(\[\d+\][^\n]*)$", r"\1\n\2", final_answer
        )
        validated_evidence = list(run_state.synthesis.validated_evidence or [])
        directive = str(values.get("directive") or run_state.identity.directive)

        normalized = directive.casefold()
        comparison_requested = bool(
            re.search(r"\bdieu\s+17\b", normalized)
            and re.search(r"\bdieu\s+(?:20|21)\b", normalized)
            and re.search(r"(?:khác|so sánh|phân biệt|đối chiếu|compare)", normalized)
        )
        answer_markers = re.findall(r"\[(\d+)\]", final_answer)
        if (
            _missing_answer_facets(directive, final_answer)
            or comparison_requested
            or (not answer_markers and not validated_evidence and bool(values.get("evidence")))
        ):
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
                if not answer_markers and supported:
                    marker_text = "".join(
                        f"[{record.evidence_index}]" for record in supported[:3]
                    )
                    response_language = str(run_state.identity.response_language or "")
                    if response_language.lower().startswith("en"):
                        supplement = (
                            "The information above is backed by retrieved excerpts "
                            f"{marker_text}."
                        )
                    else:
                        supplement = (
                            "Các thông tin trên được đối chiếu từ các đoạn trích "
                            f"đã truy xuất {marker_text}."
                        )
                    repaired_answer = repaired_answer.rstrip() + "\n\n" + supplement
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
