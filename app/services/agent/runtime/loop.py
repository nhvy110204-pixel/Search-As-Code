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
import logging
import re
import time
from typing import Any, Protocol

from app.config.settings import settings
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
from app.services.agent.steps.citation_validator import citation_validator_node
from app.services.agent.steps.execution_validator import execution_validator_node
from app.services.agent.steps.executor import executor_node
from app.services.agent.steps.finalizer import finalizer_node
from app.services.agent.steps.memory_extractor import memory_extractor_node
from app.services.agent.steps.observer import observer_node
from app.services.agent.steps.planner import planner_node
from app.services.agent.steps.reasoner import reasoner_node
from app.schemas.dto.source import EvidenceRecord
from app.services.agent.runtime.cancellation import (
    CancellationController,
    StreamCancelled,
)
from app.services.agent.runtime.interaction import (
    InteractionKind,
    get_interaction_broker,
    pause_turn_deadline,
    resume_turn_deadline,
)
from app.services.agent.runtime.sse_payloads import (
    hit_matches_evidence as _hit_matches_evidence,
    retrieval_event_payload as _retrieval_event_payload,
    retrieval_preview_payload as _retrieval_preview_payload,
    safe_debug_text,
)
from app.services.agent.runtime.state import AgentRunState
from app.services.agent.runtime.stream_bus import StreamBus
from app.services.agent.steps.citation_support import _missing_answer_facets
from app.services.agent.steps.finalizer_repairs import (
    _append_grounded_scope_repairs,
)
from app.services.rag.citation_evidence import create_citation_evidence_service
from app.shared.enums import CitationValidationStatus

logger = logging.getLogger(__name__)

_RECOVERABLE_PROVIDER_ERRORS = {
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
    "RateLimitError",
    "ConnectTimeout",
    "ReadTimeout",
    "ConnectError",
    "RemoteProtocolError",
    "TimeoutError",
}


class RecoverableAgentError(RuntimeError):
    """LLM failed retryably before any evidence exists (turn 1).

    The chat service maps this to its recoverable-failure handling
    (direct-RAG fallback when enabled, otherwise a terminal SSE error).
    """


class TerminalAgentError(RuntimeError):
    """LLM/step failed with no evidence to fall back on."""


class AgentHost(Protocol):
    """Step implementations the native loop drives (nodes or test doubles)."""

    async def planner(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]: ...
    async def reasoner(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]: ...
    async def executor(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]: ...
    async def execution_validator(
        self, state: dict[str, Any], config: Any = None
    ) -> dict[str, Any]: ...
    async def observer(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]: ...
    async def finalizer(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]: ...
    async def citation_validator(
        self, state: dict[str, Any], config: Any = None
    ) -> dict[str, Any]: ...
    async def memory_extractor(
        self, state: dict[str, Any], config: Any = None
    ) -> dict[str, Any]: ...


class NodeHost:
    """Default host: the step services, unchanged."""

    async def planner(self, state, config=None):
        return await planner_node(state)

    async def reasoner(self, state, config=None):
        return await reasoner_node(state, config)

    async def executor(self, state, config=None):
        return await executor_node(state)

    async def execution_validator(self, state, config=None):
        return await execution_validator_node(state)

    async def observer(self, state, config=None):
        return await observer_node(state)

    async def finalizer(self, state, config=None):
        return await finalizer_node(state, config)

    async def citation_validator(self, state, config=None):
        return await citation_validator_node(state, config)

    async def memory_extractor(self, state, config=None):
        return await memory_extractor_node(state, config)


def _is_llm_failure(exc: BaseException) -> bool:
    if isinstance(exc, LLMError):
        return True
    if type(exc).__name__ in _RECOVERABLE_PROVIDER_ERRORS:
        return True
    return isinstance(getattr(exc, "status_code", None), int)


_OVERALL_STATUS_RANK = {
    "SUPPORTED": 3,
    "PARTIALLY_SUPPORTED": 2,
    "SOURCE_CHANGED": 1,
    "AMBIGUOUS_REFERENCE": 1,
    "INVALID_REFERENCE": 1,
    "UNSUPPORTED": 0,
}


def _status_value(raw: Any) -> str:
    value = getattr(raw, "value", raw)
    return str(value or "").rsplit(".", 1)[-1].upper()


def _draft_score(results: Any, overall_status: Any) -> tuple[int, int]:
    """Rank a validated draft: SUPPORTED results first, overall status second."""
    supported_count = 0
    for item in results or []:
        status = item.get("status") if isinstance(item, dict) else getattr(item, "status", None)
        if _status_value(status) == "SUPPORTED":
            supported_count += 1
    return supported_count, _OVERALL_STATUS_RANK.get(_status_value(overall_status), 0)


def _draft_snapshot(values: dict[str, Any]) -> dict[str, Any]:
    """Copy everything needed to re-emit a validator-passed draft."""
    snapshot: dict[str, Any] = {}
    for key in (
        "final_answer",
        "validated_evidence",
        "citation_validation_results",
        "citation_overall_status",
        "unverified_claims",
        "citation_retry_counter",
        "stop_reason",
        "evidence",
        "evidence_issues",
    ):
        value = values.get(key)
        snapshot[key] = list(value) if isinstance(value, list) else value
    return snapshot


def _state_has_seeded_facets(values: dict[str, Any]) -> bool:
    """True when the tracker/facets seeded by the planner are non-empty.

    Mirrors ``resolve_facet_tracker`` precedence (live tracker object,
    tracker snapshot dict, plain ``facets`` list) so the fast-path gate
    sees exactly what the facet pipeline would restore.
    """
    tracker = values.get("facet_tracker")
    tracker_facets = getattr(tracker, "facets", None)
    if isinstance(tracker_facets, list) and tracker_facets:
        return True
    snapshot = values.get("facet_tracker_state") or values.get("facet_tracker")
    if isinstance(snapshot, dict):
        for row in snapshot.get("facets") or []:
            text = row.get("text") if isinstance(row, dict) else row
            if str(text or "").strip():
                return True
    facets = values.get("facets")
    return isinstance(facets, list) and any(str(f or "").strip() for f in facets)


def _has_valid_selected_evidence(run_state: AgentRunState) -> bool:
    values = run_state.values
    selected = values.get("selected_evidence") or []
    if not selected:
        return False
    if values.get("selected_evidence_run_id") not in (
        None,
        str(run_state.identity.run_id),
        str(run_state.identity.task_id),
    ):
        return False
    return any(isinstance(item, dict) and item for item in selected)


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

    async def _run_scoped(
        self, run_state: AgentRunState, config: Any, collector: TokenUsageCollector
    ) -> AgentRunState:
        try:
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
        finally:
            run_state.values["token_usage"] = collector.totals()
            run_state.values["token_usage_records"] = [
                dict(vars(record)) for record in collector.records
            ]
            self._bus.mark_closed()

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
        values = run_state.values
        self._emit("agent.plan", {"status": "started"})
        plan_started = time.perf_counter()
        await self._step("planner", run_state, config)

        # Lát J: in Plan mode the turn waits for the user to approve the
        # plan before anything is retrieved or executed. The gate sits
        # between the planner and the search phase, so the "searching"
        # progress text is only sent once the plan was approved.
        if self._is_plan_gated(run_state):
            approved = await self._plan_review_gate(run_state, config)
            if not approved:
                self._emit(
                    "agent.plan",
                    {
                        "status": "completed",
                        "content": "Kế hoạch đã dừng ở bước duyệt của bạn.",
                        "duration_ms": int((time.perf_counter() - plan_started) * 1000),
                    },
                )
                return

        self._emit(
            "agent.plan",
            {
                "status": "completed",
                "content": "Đang tìm và đối chiếu tài liệu...",
                "duration_ms": int((time.perf_counter() - plan_started) * 1000),
            },
        )

        # Capability routing (Đợt 1): SIMPLE_PIPELINE modes (NORMAL) skip
        # the reasoner loop entirely — the facet pipeline retrieves and
        # synthesizes on its own. Flag-gated: off keeps the legacy loop.
        _snapshot = run_state.mode_snapshot
        if (
            get_runtime_bool("AGENT_CAPABILITY_ROUTING_ENABLED", False)
            and _snapshot is not None
            and str(getattr(_snapshot, "loop_strategy", "")) == LoopStrategy.SIMPLE_PIPELINE.value
            and get_runtime_bool("AGENT_TOOLS_ENABLED", True)
            and get_runtime_bool("AGENT_FACET_PIPELINE_ENABLED", False)
            and callable(getattr(self._host, "finalize_facets", None))
        ):
            logger.info(
                "Simple-pipeline mode: skipping reasoner loop run_id=%s facets=%s",
                run_state.identity.run_id,
                len(values.get("facets") or []),
            )
            return

        # Lát E fast-path: when enabled (default off), the facet pipeline
        # is on (same composite gate as the finalize_facets call site in
        # _synthesis_loop) and the planner already seeded facets, the
        # pipeline can retrieve/supplement on its own — skip the whole
        # reasoner loop and go straight to synthesis. Flag off (or no
        # seeded facets) keeps the legacy search loop byte-identical.
        if (
            get_runtime_bool("AGENT_FAST_PATH_ENABLED", False)
            and get_runtime_bool("AGENT_TOOLS_ENABLED", True)
            and get_runtime_bool("AGENT_FACET_PIPELINE_ENABLED", False)
            and callable(getattr(self._host, "finalize_facets", None))
            and _state_has_seeded_facets(values)
        ):
            logger.info(
                "Native fast-path: skipping reasoner loop, facets already "
                "seeded run_id=%s facets=%s",
                run_state.identity.run_id,
                len(values.get("facets") or []),
            )
            return

        emitted_preview_ids: set[str] = set()
        native_tool_calls = 0
        last_native_sig: tuple[str, ...] | None = None
        native_stuck = 0
        while not run_state.is_complete:
            self._throw_if_cancelled()
            turn = int(values.get("current_turn", 0) or 0)
            if turn >= int(values.get("max_turns", 10) or 10):
                break

            self._emit("agent.code", {"status": "started"})
            code_started = time.perf_counter()
            tool_results_before = values.get("_tool_results")
            try:
                await self._step("reasoner", run_state, config)
            except StreamCancelled:
                raise
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if _is_llm_failure(exc):
                    if _has_valid_selected_evidence(run_state):
                        # Graceful degradation: answer from collected evidence.
                        run_state.search.degraded = True
                        self._emit(
                            "agent.debugging",
                            {
                                "status": "retrying",
                                "retry_count": turn + 1,
                                "error": type(exc).__name__,
                            },
                        )
                        logger.warning(
                            "Native reasoner LLM failed after evidence collected; "
                            "degrading to synthesis run_id=%s error=%s",
                            run_state.identity.run_id,
                            type(exc).__name__,
                        )
                        break
                    if turn == 0:
                        raise RecoverableAgentError(
                            f"Reasoner LLM failed before any evidence: {type(exc).__name__}"
                        ) from exc
                    raise TerminalAgentError(
                        f"Reasoner LLM failed with no usable evidence: {type(exc).__name__}"
                    ) from exc
                raise
            self._emit(
                "agent.code",
                {
                    "status": "completed",
                    "code": values.get("_pending_code") or "",
                    "duration_ms": int((time.perf_counter() - code_started) * 1000),
                },
            )
            if not values.get("_pending_code"):
                # Lát E native continuation: a tool-calling turn that ran
                # tools (fresh _tool_results this turn) hands the results
                # back to the model for another native turn instead of
                # completing here. The sandbox steps below never run on
                # this branch. Ceilings stay hard: the run completes
                # instead at max_turns, at the per-run tool-call budget,
                # or on any pre-existing stop condition (is_complete /
                # stop_reason, checked again at the top of the loop).
                tool_results = values.get("_tool_results") or []
                if (
                    tool_results
                    and values.get("_tool_results") is not tool_results_before
                    and not values.get("is_complete")
                    and not values.get("stop_reason")
                ):
                    native_tool_calls += len(tool_results)
                    # Stuck guard (Đợt 2): identical tool-result batches in
                    # a row mean the model is looping without progress.
                    _sig = tuple(sorted(
                        str((r or {}).get("content") if isinstance(r, dict) else getattr(r, "content", ""))[:200]
                        for r in tool_results
                    ))
                    if _sig == last_native_sig:
                        native_stuck += 1
                    else:
                        last_native_sig = _sig
                        native_stuck = 0
                    if (
                        get_runtime_bool("AGENT_CAPABILITY_ROUTING_ENABLED", False)
                        and native_stuck >= max(1, int(getattr(settings, "TOOL_STUCK_MAX_TURNS", 3) or 3))
                    ):
                        logger.info(
                            "Native loop stuck guard: identical tool results "
                            "run_id=%s stuck_turns=%s",
                            run_state.identity.run_id,
                            native_stuck,
                        )
                        values["is_complete"] = True
                        run_state.is_complete = True
                        break
                    budget_limit = int(
                        getattr(settings, "TOOL_CALL_BUDGET_PER_RUN", 0) or 0
                    )
                    if turn + 1 < int(values.get("max_turns", 10) or 10) and (
                        budget_limit <= 0 or native_tool_calls < budget_limit
                    ):
                        values["current_turn"] = turn + 1
                        run_state.sync_from_values()
                        continue
                # Protocol repair (Đợt 2): an empty turn (no code, no fresh
                # tool results) gets a bounded repair retry with feedback
                # via last_error (rendered into working memory on both
                # reasoner paths) instead of completing silently.
                _repair_used = int(values.get("_protocol_repairs_used") or 0)
                _repair_budget = int(getattr(settings, "TOOL_REPAIR_MAX_TURNS", 1) or 0)
                if (
                    get_runtime_bool("AGENT_CAPABILITY_ROUTING_ENABLED", False)
                    and _repair_used < _repair_budget
                    and not values.get("stop_reason")
                    and turn + 1 < int(values.get("max_turns", 10) or 10)
                ):
                    values["_protocol_repairs_used"] = _repair_used + 1
                    # Wording modeled on DeepTutor's finish_empty_nudge
                    # (agents/chat/prompts/en/agentic_chat.yaml): name the
                    # empty round, then force a concrete next action.
                    values["last_error"] = (
                        "Your previous round produced only internal "
                        "reasoning — no code block, no tool call, and no "
                        "user-facing answer, so nothing ran. Continue now: "
                        "either call a mounted tool or emit exactly one "
                        "python code block using sdk calls. If an earlier "
                        "call failed, diagnose its output or root cause and "
                        "change strategy; never resubmit an identical "
                        "failing call."
                    )
                    logger.info(
                        "Protocol repair turn run_id=%s repairs_used=%s",
                        run_state.identity.run_id,
                        _repair_used + 1,
                    )
                    values["current_turn"] = turn + 1
                    run_state.sync_from_values()
                    continue
                # Model answered without code/tools: normal completion.
                values["is_complete"] = True
                run_state.is_complete = True
                break

            if self._sandbox_gate_enabled(run_state):
                _approved = await self._sandbox_approval_gate(run_state, config)
                if not _approved:
                    logger.info(
                        "Sandbox execution skipped: approval not granted "
                        "run_id=%s decision=%s",
                        run_state.identity.run_id,
                        values.get("sandbox_approval_decision"),
                    )
                    values["_pending_code"] = None
                    values["is_complete"] = True
                    run_state.is_complete = True
                    break

            self._emit("agent.executing", {"status": "started"})
            exec_started = time.perf_counter()
            await self._step("executor", run_state, config)
            turns = values.get("turns") or []
            last_turn = turns[-1] if turns else {}
            if isinstance(last_turn, dict):
                self._emit(
                    "agent.sandbox_output",
                    {
                        "stdout": safe_debug_text(last_turn.get("stdout", "")),
                        "stderr": safe_debug_text(last_turn.get("stderr", "")),
                        "exit_code": last_turn.get("returncode", 0),
                        "duration_ms": int((time.perf_counter() - exec_started) * 1000),
                    },
                )

            await self._step("execution_validator", run_state, config)
            self._emit_retrieval_previews(run_state, emitted_preview_ids)
            turns = values.get("turns") or []
            if turns and isinstance(turns[-1], dict) and turns[-1].get("returncode", 0) != 0:
                self._emit(
                    "agent.debugging",
                    {"status": "retrying", "retry_count": len(turns)},
                )

            await self._step("observer", run_state, config)
            run_state.sync_from_values()
            if run_state.is_complete or values.get("stop_reason"):
                break

    async def _synthesis_loop(
        self, run_state: AgentRunState, config: Any
    ) -> None:
        values = run_state.values
        # T3 facet pipeline: only when the flag is on AND the host provides
        # finalize_facets (ToolHost). Any pipeline failure falls back to the
        # legacy finalizer loop below, unchanged.
        finalize_facets = getattr(self._host, "finalize_facets", None)
        if (
            get_runtime_bool("AGENT_TOOLS_ENABLED", True)
            and get_runtime_bool("AGENT_FACET_PIPELINE_ENABLED", False)
            and callable(finalize_facets)
        ):
            self._throw_if_cancelled()
            self._emit(
                "agent.thinking",
                {
                    "status": "started",
                    "content": "Đang soạn câu trả lời từ tài liệu truy xuất...",
                },
            )
            try:
                with token_node("synthesis.facets"):
                    partial = await finalize_facets(run_state.values, config)
            except (StreamCancelled, asyncio.CancelledError):
                raise
            except Exception:
                logger.warning(
                    "Facet pipeline failed; falling back to legacy finalizer run_id=%s",
                    run_state.identity.run_id,
                    exc_info=True,
                )
            else:
                run_state.merge(partial or {})
                run_state.synthesis.draft_answer = values.get("final_answer")
                self._emit("agent.validating_citations", {"status": "started"})
                self._emit("agent.validating_citations", {"status": "completed"})
                facet_score = _draft_score(
                    values.get("citation_validation_results"),
                    values.get("citation_overall_status"),
                )
                await self._finish_synthesis(
                    run_state, facet_score, _draft_snapshot(values)
                )
                return
        validated = False
        best_score: tuple[int, int] | None = None
        best_snapshot: dict[str, Any] | None = None
        # Slice F: only an explicit "off" skips the citation validator;
        # a missing key (every non-stream caller) keeps legacy behaviour.
        citation_off = values.get("citation_mode") == "off"
        for attempt in (1, 2):
            self._throw_if_cancelled()
            self._emit(
                "agent.thinking",
                {
                    "status": "started",
                    "content": "Đang soạn câu trả lời từ tài liệu truy xuất...",
                },
            )
            await self._step("finalizer", run_state, config)
            run_state.synthesis.draft_answer = values.get("final_answer")
            self._emit("agent.validating_citations", {"status": "started"})
            if citation_off:
                # Slice F off mode: finalizer ran once; skip the LLM
                # citation_validator step entirely. Keep markers/panel by
                # deterministically mapping cited markers onto the
                # finalizer's (DB-validated) evidence records, then score
                # + snapshot exactly like the validated path so best-draft
                # restore in _finish_synthesis stays intact.
                evidence_items = list(values.get("evidence") or [])
                if evidence_items:
                    markers = {
                        int(marker)
                        for marker in re.findall(
                            r"\[(\d+)\]", str(values.get("final_answer") or "")
                        )
                    }
                    values["validated_evidence"] = [
                        item
                        for item in evidence_items
                        if (
                            item.get("evidence_index")
                            if isinstance(item, dict)
                            else getattr(item, "evidence_index", None)
                        )
                        in markers
                    ]
                values["unverified_claims"] = None
                run_state.sync_from_values()
                score = _draft_score(
                    values.get("citation_validation_results"),
                    values.get("citation_overall_status"),
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_snapshot = _draft_snapshot(values)
                validated = True
                self._emit(
                    "agent.validating_citations", {"status": "completed"}
                )
                break
            await self._step("citation_validator", run_state, config)
            run_state.sync_from_values()
            # Best-draft retention: only drafts that already passed through
            # the citation validator are snapshot candidates, so a restore
            # can never emit content this loop did not validate.
            score = _draft_score(
                values.get("citation_validation_results"),
                values.get("citation_overall_status"),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_snapshot = _draft_snapshot(values)
            if not values.get("unverified_claims"):
                validated = True
                self._emit(
                    "agent.validating_citations", {"status": "completed"}
                )
                break
            self._emit(
                "agent.debugging",
                {
                    "status": "retrying",
                    "retry_count": int(values.get("citation_retry_counter") or attempt),
                },
            )
            if attempt == 2:
                # Second failure: keep the node's partial grounded answer
                # (or safe refusal it produced) instead of looping forever.
                self._emit(
                    "agent.validating_citations", {"status": "completed"}
                )
                break
        await self._finish_synthesis(run_state, best_score, best_snapshot)
        _ = validated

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
