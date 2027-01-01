from __future__ import annotations

import asyncio
import logging
import re
import sys
import time
from typing import Any

from app.config.settings import settings
from app.core.llm.retry import is_context_overflow_error
from app.core.llm.usage_tracking import token_node
from app.services.admin.runtime_config_service import get_runtime_bool
from app.services.agent.modes.contract import LoopStrategy
from app.services.agent.runtime.cancellation import StreamCancelled
from app.services.agent.runtime.loop_context import (
    RecoverableAgentError,
    TerminalAgentError,
    _draft_score,
    _draft_snapshot,
    _has_valid_selected_evidence,
    _is_llm_failure,
    _state_has_seeded_facets,
)
from app.services.agent.runtime.sse_payloads import safe_debug_text
from app.services.agent.runtime.state import AgentRunState

logger = logging.getLogger(__name__)


def _loop_facade():
    return sys.modules.get("app.services.agent.runtime.loop")


async def search_loop(runner: Any, run_state: AgentRunState, config: Any) -> None:
    facade = _loop_facade()
    runtime_bool = getattr(facade, "get_runtime_bool", get_runtime_bool) if facade else get_runtime_bool
    loop_settings = getattr(facade, "settings", settings) if facade else settings

    values = run_state.values
    runner._emit("agent.plan", {"status": "started"})
    plan_started = time.perf_counter()
    if runner._is_plan_gated(run_state):
        existing_doc = values.get("plan_doc_existing") or {}
        if isinstance(existing_doc, dict) and existing_doc.get("content"):
            goal = str(existing_doc.get("goal") or values.get("directive") or "")
            values["plan_goal"] = goal
            feedback = str(values.get("directive") or "")
            lang = str(getattr(run_state.identity, "response_language", "") or "")
            if lang.lower().startswith("en"):
                values["directive"] = (
                    f"{goal}\n\n[User revision request: {feedback}]"
                    f"\n\n[Current plan:\n{existing_doc.get('content')}]"
                )
            else:
                values["directive"] = (
                    f"{goal}\n\n[Người dùng góp ý sửa kế hoạch: {feedback}]"
                    f"\n\n[Bản kế hoạch hiện tại:\n{existing_doc.get('content')}]"
                )
    _had_seeded_facets = _state_has_seeded_facets(values)
    _planner_started = time.perf_counter()
    await runner._step("planner", run_state, config)
    _raw_facets = values.get("facets")
    _facet_count = 0
    if isinstance(_raw_facets, list):
        _facet_count = sum(
            1
            for _item in _raw_facets
            if str((_item.get("text") if isinstance(_item, dict) else _item) or "").strip()
        )
    if not _facet_count:
        _tracker_state = values.get("facet_tracker_state")
        if isinstance(_tracker_state, dict):
            _facet_count = sum(
                1
                for _row in _tracker_state.get("facets") or []
                if str((_row.get("text") if isinstance(_row, dict) else _row) or "").strip()
            )
    if not _facet_count:
        _planner_source = "none"
    elif _had_seeded_facets:
        _planner_source = "seeded"
    elif values.get("facet_tracker_state") or values.get("facet_groups"):
        _planner_source = "deterministic"
    else:
        _planner_source = "seeded"
    _session_events = values.get("session_events")
    if not isinstance(_session_events, list):
        _session_events = []
        values["session_events"] = _session_events
    _session_events.append({
        "event_type": "loop.stage",
        "schema_version": 2,
        "payload": {
            "stage": "planner",
            "kind": "planner",
            "facets": _facet_count,
            "source": _planner_source,
            "duration_ms": int((time.perf_counter() - _planner_started) * 1000),
        },
    })

    if runner._is_plan_gated(run_state):
        await runner._present_plan_document(run_state, config)

    runner._emit(
        "agent.plan",
        {
            "status": "completed",
            "content": (
                "Kế hoạch đã sẵn sàng để xem xét."
                if values.get("plan_presented")
                else "Đang tìm và đối chiếu tài liệu..."
            ),
            "duration_ms": int((time.perf_counter() - plan_started) * 1000),
        },
    )
    if values.get("plan_presented"):
        return

    _snapshot = run_state.mode_snapshot
    if (
        runtime_bool("AGENT_CAPABILITY_ROUTING_ENABLED", False)
        and _snapshot is not None
        and str(getattr(_snapshot, "loop_strategy", "")) == LoopStrategy.SIMPLE_PIPELINE.value
        and runtime_bool("AGENT_TOOLS_ENABLED", True)
        and runtime_bool("AGENT_FACET_PIPELINE_ENABLED", False)
        and callable(getattr(runner._host, "finalize_facets", None))
    ):
        logger.info(
            "Simple-pipeline mode: skipping reasoner loop run_id=%s facets=%s",
            run_state.identity.run_id,
            len(values.get("facets") or []),
        )
        return

    if (
        runtime_bool("AGENT_FAST_PATH_ENABLED", False)
        and runtime_bool("AGENT_TOOLS_ENABLED", True)
        and runtime_bool("AGENT_FACET_PIPELINE_ENABLED", False)
        and callable(getattr(runner._host, "finalize_facets", None))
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
        runner._throw_if_cancelled()
        turn = int(values.get("current_turn", 0) or 0)
        if turn >= int(values.get("max_turns", 10) or 10):
            break

        runner._emit("agent.code", {"status": "started"})
        code_started = time.perf_counter()
        tool_results_before = values.get("_tool_results")
        try:
            await runner._step("reasoner", run_state, config)
        except StreamCancelled:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if is_context_overflow_error(exc):
                raise
            if _is_llm_failure(exc):
                if _has_valid_selected_evidence(run_state):
                    run_state.search.degraded = True
                    runner._emit(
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
        runner._emit(
            "agent.code",
            {
                "status": "completed",
                "code": values.get("_pending_code") or "",
                "duration_ms": int((time.perf_counter() - code_started) * 1000),
            },
        )
        if not values.get("_pending_code"):
            tool_results = values.get("_tool_results") or []
            if (
                tool_results
                and values.get("_tool_results") is not tool_results_before
                and not values.get("is_complete")
                and not values.get("stop_reason")
            ):
                native_tool_calls += len(tool_results)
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
                    runtime_bool("AGENT_CAPABILITY_ROUTING_ENABLED", False)
                    and native_stuck >= max(1, int(getattr(loop_settings, "TOOL_STUCK_MAX_TURNS", 3) or 3))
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
                    getattr(loop_settings, "TOOL_CALL_BUDGET_PER_RUN", 0) or 0
                )
                if turn + 1 < int(values.get("max_turns", 10) or 10) and (
                    budget_limit <= 0 or native_tool_calls < budget_limit
                ):
                    values["current_turn"] = turn + 1
                    run_state.sync_from_values()
                    continue
            _repair_used = int(values.get("_protocol_repairs_used") or 0)
            _repair_budget = int(getattr(loop_settings, "TOOL_REPAIR_MAX_TURNS", 1) or 0)
            if (
                runtime_bool("AGENT_CAPABILITY_ROUTING_ENABLED", False)
                and _repair_used < _repair_budget
                and not values.get("stop_reason")
                and turn + 1 < int(values.get("max_turns", 10) or 10)
            ):
                values["_protocol_repairs_used"] = _repair_used + 1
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
            values["is_complete"] = True
            run_state.is_complete = True
            break

        if runner._sandbox_gate_enabled(run_state):
            _approved = await runner._sandbox_approval_gate(run_state, config)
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

        runner._emit("agent.executing", {"status": "started"})
        exec_started = time.perf_counter()
        await runner._step("executor", run_state, config)
        turns = values.get("turns") or []
        last_turn = turns[-1] if turns else {}
        if isinstance(last_turn, dict):
            runner._emit(
                "agent.sandbox_output",
                {
                    "stdout": safe_debug_text(last_turn.get("stdout", "")),
                    "stderr": safe_debug_text(last_turn.get("stderr", "")),
                    "exit_code": last_turn.get("returncode", 0),
                    "duration_ms": int((time.perf_counter() - exec_started) * 1000),
                },
            )

        await runner._step("execution_validator", run_state, config)
        runner._emit_retrieval_previews(run_state, emitted_preview_ids)
        turns = values.get("turns") or []
        if turns and isinstance(turns[-1], dict) and turns[-1].get("returncode", 0) != 0:
            runner._emit(
                "agent.debugging",
                {"status": "retrying", "retry_count": len(turns)},
            )

        await runner._step("observer", run_state, config)
        run_state.sync_from_values()
        if run_state.is_complete or values.get("stop_reason"):
            break


async def synthesis_loop(runner: Any, run_state: AgentRunState, config: Any) -> None:
    facade = _loop_facade()
    runtime_bool = getattr(facade, "get_runtime_bool", get_runtime_bool) if facade else get_runtime_bool

    values = run_state.values
    finalize_facets = getattr(runner._host, "finalize_facets", None)
    if (
        runtime_bool("AGENT_TOOLS_ENABLED", True)
        and runtime_bool("AGENT_FACET_PIPELINE_ENABLED", False)
        and callable(finalize_facets)
    ):
        runner._throw_if_cancelled()
        runner._emit(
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
        except Exception as exc:
            if is_context_overflow_error(exc):
                raise
            logger.warning(
                "Facet pipeline failed; falling back to legacy finalizer run_id=%s",
                run_state.identity.run_id,
                exc_info=True,
            )
        else:
            run_state.merge(partial or {})
            run_state.synthesis.draft_answer = values.get("final_answer")
            runner._emit("agent.validating_citations", {"status": "started"})
            runner._emit("agent.validating_citations", {"status": "completed"})
            facet_score = _draft_score(
                values.get("citation_validation_results"),
                values.get("citation_overall_status"),
            )
            await runner._finish_synthesis(
                run_state, facet_score, _draft_snapshot(values)
            )
            return
    validated = False
    best_score: tuple[int, int] | None = None
    best_snapshot: dict[str, Any] | None = None
    citation_off = values.get("citation_mode") == "off"
    for attempt in (1, 2):
        runner._throw_if_cancelled()
        runner._emit(
            "agent.thinking",
            {
                "status": "started",
                "content": "Đang soạn câu trả lời từ tài liệu truy xuất...",
            },
        )
        await runner._step("finalizer", run_state, config)
        run_state.synthesis.draft_answer = values.get("final_answer")
        runner._emit("agent.validating_citations", {"status": "started"})
        if citation_off:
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
            runner._emit("agent.validating_citations", {"status": "completed"})
            break
        await runner._step("citation_validator", run_state, config)
        run_state.sync_from_values()
        score = _draft_score(
            values.get("citation_validation_results"),
            values.get("citation_overall_status"),
        )
        if best_score is None or score > best_score:
            best_score = score
            best_snapshot = _draft_snapshot(values)
        if not values.get("unverified_claims"):
            validated = True
            runner._emit("agent.validating_citations", {"status": "completed"})
            break
        runner._emit(
            "agent.debugging",
            {
                "status": "retrying",
                "retry_count": int(values.get("citation_retry_counter") or attempt),
            },
        )
        if attempt == 2:
            runner._emit("agent.validating_citations", {"status": "completed"})
            break
    await runner._finish_synthesis(run_state, best_score, best_snapshot)
    _ = validated
