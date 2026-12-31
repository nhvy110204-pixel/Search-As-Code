from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.config.settings import settings
from app.core.llm.retry import is_context_overflow_error
from app.core.llm.usage_tracking import token_node
from app.services.admin.runtime_config_service import get_runtime_bool
from app.services.agent.runtime.cancellation import StreamCancelled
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
    filter_free_loop_tools,
)
from app.services.agent.runtime.loop_context import (
    RecoverableAgentError,
    TerminalAgentError,
    _is_llm_failure,
)
from app.services.agent.runtime.state import AgentRunState
from app.services.agent.tools.contract import ToolContext
from app.services.agent.tools.mount import ToolMountFlags, model_visible_tools, readiness_flags
from app.services.agent.tools.registry import _args_summary, _strip_private_keys
from app.services.agent.tools.tool_calling import (
    _canonical_tool_name,
    _make_tool_message,
    _native_actions,
    _resolve_with_tools,
    _wire_name,
    gateway_supports_native_tool_calling,
    parse_json_action,
    project_tool_history,
)

logger = logging.getLogger(__name__)


def _loop_facade():
    return sys.modules.get("app.services.agent.runtime.loop")


async def run_free_loop(runner: Any, run_state: AgentRunState, config: Any) -> None:
    facade = _loop_facade()
    runtime_bool = getattr(facade, "get_runtime_bool", get_runtime_bool) if facade else get_runtime_bool
    readiness_fn = getattr(facade, "readiness_flags", readiness_flags) if facade else readiness_flags
    loop_settings = getattr(facade, "settings", settings) if facade else settings

    values = run_state.values
    snapshot = run_state.mode_snapshot
    profile = getattr(snapshot, "budget_profile", None)
    max_turns = int(
        getattr(profile, "max_turns", 0) or values.get("max_turns") or 8
    )
    tool_budget = int(
        getattr(profile, "tool_call_budget_per_run", 0)
        or getattr(loop_settings, "TOOL_CALL_BUDGET_PER_RUN", 10)
        or 10
    )

    registry = runner._free_loop_registry()
    resolver = runner._free_loop_resolver()

    routing_on = runtime_bool("AGENT_CAPABILITY_ROUTING_ENABLED", False)
    mode_id = str(getattr(snapshot, "mode_id", "chat") or "chat").lower()
    allow_sandbox = (not routing_on) or mode_id in {"sac", "plan"}
    approval_gates = tuple(getattr(snapshot, "approval_gates", ()) or ())
    flags = ToolMountFlags(
        has_documents=bool(values.get("project_id")),
        memory_enabled=bool(getattr(loop_settings, "MEMORY_RECALL_ENABLED", False)),
        has_spill=bool(values.get("spill_locators")),
        tool_calling_enabled=True,
        sandbox_enabled=True,
        allow_sandbox=allow_sandbox,
        facet_pipeline_enabled=runtime_bool(
            "AGENT_FACET_PIPELINE_ENABLED", False
        ),
        agent_tools_enabled=True,
        interaction_enabled=bool(
            getattr(loop_settings, "AGENT_ASK_USER_ENABLED", True)
        )
        and ("ask_user" in approval_gates or not approval_gates),
        disabled_tools=frozenset(
            str(n) for n in (values.get("disabled_tools") or [])
        ),
        **readiness_fn(),
    )

    _chat_policy = _resolve_free_loop_policy(values)
    mounted = filter_free_loop_tools(model_visible_tools(flags), _chat_policy)
    _schema_pairs = [
        (name, registry.get(name).openai_schema())
        for name in mounted
        if registry.get(name) is not None
    ]
    if _chat_policy != "open":
        from app.services.chat.scope_gate import POLICY_EXCLUDED_TOOLS

        _excluded_wire = {
            name.replace(".", "_")
            for name in (POLICY_EXCLUDED_TOOLS.get(_chat_policy) or ())
        }
        _schema_pairs = [
            pair
            for pair in _schema_pairs
            if str((pair[1].get("function") or {}).get("name") or "")
            not in _excluded_wire
        ]

    def _schema_wire(pair: tuple[str, Any]) -> str:
        return str((pair[1].get("function") or {}).get("name") or "")

    _prior_order = _free_loop_prior_tool_order(
        values.get("conversation_history")
    )
    if _prior_order:
        mounted = _apply_prior_tool_order(
            mounted, lambda n: _wire_name(registry, n), _prior_order
        )
        _schema_pairs = _apply_prior_tool_order(
            _schema_pairs, _schema_wire, _prior_order
        )
    frozen_schemas = tuple(schema for _name, schema in _schema_pairs)
    values["tool_order"] = [_schema_wire(pair) for pair in _schema_pairs]

    gateway, prepared = _resolve_with_tools(
        resolver, config, "agent.free_loop", list(frozen_schemas)
    )
    native_supported = gateway_supports_native_tool_calling(gateway, prepared)

    from app.services.chat.session_events import LoopEventBuffer

    event_sink = values.get("_session_event_sink")
    session_events: list[dict[str, Any]] = (
        LoopEventBuffer(*event_sink) if event_sink else []
    )
    values["session_events"] = session_events
    from app.services.chat.scope_gate import POLICY_EXCLUDED_TOOLS

    session_events.append(
        {
            "event_type": "loop.tool_step_frozen",
            "payload": {
                "mounted": [_wire_name(registry, name) for name in mounted],
                "excluded_by_policy": sorted(
                    POLICY_EXCLUDED_TOOLS.get(_chat_policy) or ()
                ),
                "native_supported": bool(native_supported),
                "chat_mode_policy": _chat_policy,
                "tool_order": list(values.get("tool_order") or []),
            },
        }
    )

    hints_text = registry.prompt_hints_text(mounted)
    if native_supported:
        instruction = (
            "\n\nFree-loop mode: you may call the mounted tools through the "
            "native tool-calling channel when they help. Text written before "
            "a tool call is shown to the user as narration and kept. A reply "
            "without tool calls ends the answer.\n"
            f"Tool guidance:\n{hints_text}\n"
            "Note: native tool calls use the schema names (underscores, e.g. retrieval_query).\n"
            f"Mounted tool names: {mounted}"
        )
    else:
        instruction = (
            "\n\nFree-loop mode: answer in plain text when no tool is needed "
            "(that ends the turn). To call exactly one mounted tool, reply "
            'with ONLY one JSON object {"tool": "<name>", "args": {...}} and '
            "nothing else; the tool result comes back as the next message.\n"
            f"Tool guidance:\n{hints_text}\n"
            f"Mounted tools (schemas): {json.dumps(list(frozen_schemas), ensure_ascii=False)[:6000]}\n"
            f"Mounted tool names: {mounted}"
        )

    system_base = ""
    for msg in values.get("messages") or []:
        if isinstance(msg, SystemMessage):
            system_base = str(msg.content or "")
            break
    if not system_base:
        from app.services.chat.constants import SYSTEM_PROMPT

        system_base = SYSTEM_PROMPT

    messages: list[Any] = [SystemMessage(content=system_base + instruction)]
    if _chat_policy != "open":
        messages.append(
            SystemMessage(content=_free_loop_scope_message(_chat_policy))
        )
    _legacy_projected = project_tool_history(
        list(values.get("conversation_history") or []),
        registry=registry,
        native_supported=native_supported,
    )
    _history_projected: list[Any] = _legacy_projected
    _history_events = list(values.get("history_events") or [])
    _projector_enabled = runtime_bool("HISTORY_EVENT_PROJECTOR_ENABLED", True)
    _shadow_enabled = runtime_bool("HISTORY_EVENT_PROJECTOR_SHADOW_ENABLED", True)
    _branch_ids_provided = "branch_message_ids" in values
    _branch_message_ids: list[str] = [
        str(mid) for mid in (values.get("branch_message_ids") or []) if mid
    ]
    if _history_events and (_shadow_enabled or _projector_enabled):
        try:
            from app.services.chat.event_projector import shadow_compare_projected

            try:
                _compare_limit = int(
                    getattr(loop_settings, "CHAT_HISTORY_LIMIT", 30) or 30
                )
            except (TypeError, ValueError):
                _compare_limit = 30
            _shadow = shadow_compare_projected(
                _legacy_projected,
                _history_events,
                registry=registry,
                native_supported=native_supported,
                max_messages=_compare_limit or None,
                branch_message_ids=(
                    _branch_message_ids if _branch_ids_provided else None
                ),
            )
            _event_projected = _shadow.get("projected_messages") or []
            if _shadow_enabled and not _shadow.get("matched"):
                logger.warning(
                    "history event projector shadow mismatch run_id=%s "
                    "kinds=%s old_len=%s new_len=%s build_ms=%.1f cutover=%s",
                    run_state.identity.run_id,
                    [d.get("kind") for d in (_shadow.get("differences") or [])[:3]],
                    _shadow.get("old_length"),
                    _shadow.get("new_length"),
                    float(_shadow.get("build_seconds") or 0.0) * 1000,
                    bool(_projector_enabled),
                )
            if _projector_enabled:
                if _branch_ids_provided and not _branch_message_ids:
                    logger.warning(
                        "history event projector branch undeterminable; "
                        "falling back to legacy projection run_id=%s",
                        run_state.identity.run_id,
                    )
                    _history_projected = _legacy_projected
                elif _event_projected:
                    _history_projected = list(_event_projected)
                    logger.info(
                        "history event projector cutover using log projection run_id=%s messages=%s",
                        run_state.identity.run_id,
                        len(_history_projected),
                    )
                else:
                    logger.warning(
                        "history event projector produced no messages; falling back to legacy projection run_id=%s",
                        run_state.identity.run_id,
                    )
                    _history_projected = _legacy_projected
        except Exception as exc:
            logger.warning(
                "history event projector failed; falling back to legacy projection run_id=%s error_type=%s",
                run_state.identity.run_id,
                type(exc).__name__,
            )
            _history_projected = _legacy_projected
    elif _projector_enabled and not _history_events and _legacy_projected:
        logger.warning(
            "history event projector enabled but no session events; falling back to legacy projection run_id=%s",
            run_state.identity.run_id,
        )
    messages.extend(_history_projected)
    _session_plan_context = str(values.get("session_plan_context") or "").strip()
    if _session_plan_context:
        messages.append(
            SystemMessage(
                content=(
                    "Session plan context (the current plan document of this "
                    f"conversation):\n{_session_plan_context}"
                )
            )
        )
    directive = str(values.get("directive") or run_state.identity.directive or "")
    if directive:
        messages.append(HumanMessage(content=directive))
    values["messages"] = messages

    ctx = ToolContext.from_state(
        values,
        config=config,
        cancellation=runner._cancellation,
        mounted_tools=frozenset(mounted),
        budget_limit=tool_budget,
    )
    if isinstance(session_events, LoopEventBuffer):
        def record_dispatch(act: dict[str, Any]) -> None:
            session_events.append({
                "event_type": "tool.dispatch",
                "payload": {"call_id": str(act["tool_call_id"]), "name": act["canonical"]},
            })
        ctx.extras["session_event_dispatch"] = record_dispatch
    if isinstance(values.get("_overflow_tool_result_cache"), dict):
        ctx.extras["overflow_tool_result_cache"] = values[
            "_overflow_tool_result_cache"
        ]
        ctx.extras["overflow_tool_cache_replay"] = bool(
            values.get("_overflow_tool_cache_replay")
        )
    if runner._bus is not None:
        ctx.extras["emit_event"] = runner._bus.publish

    answer_parts: list[str] = []
    tool_records: list[dict[str, Any]] = []
    values["tool_records"] = tool_records
    rounds = 0
    tool_calls_used = 0
    call_seq = 0
    in_settlement = False
    settlement_rounds = 0

    def _append_round_event(
        *, kind: str, text: str, native: bool, tool_calls: list[dict[str, Any]]
    ) -> None:
        session_events.append(
            {
                "event_type": "loop.round",
                "payload": {
                    "round": rounds,
                    "kind": kind,
                    "text_chars": len(text),
                    **({"text": text} if isinstance(session_events, LoopEventBuffer) else {}),
                    "duration_ms": int((time.monotonic() - round_started_at) * 1000),
                    "native": bool(native),
                    "tool_calls": tool_calls,
                },
            }
        )

    while True:
        runner._throw_if_cancelled()
        round_started_at = time.monotonic()
        forced = bool(
            in_settlement and settlement_rounds >= _FREE_LOOP_SETTLEMENT_MAX
        )
        if forced:
            session_events.append({"event_type": "loop.forced_finish", "payload": {}})
            messages.append(HumanMessage(content=_FREE_LOOP_FINISH_INSTRUCTION))
        round_gateway, round_prepared = _resolve_with_tools(
            resolver,
            config,
            "agent.free_loop",
            [] if forced else list(frozen_schemas),
        )
        if isinstance(session_events, LoopEventBuffer):
            session_events.append({
                "event_type": "loop.model_request",
                "payload": {
                    "round": rounds + 1,
                    "forced": forced,
                    "requested_provider": getattr(round_prepared, "provider", None),
                    "requested_model": getattr(round_prepared, "model", None),
                    "tools": list(getattr(round_prepared, "tools", ()) or ()),
                    "messages": [
                        {
                            "type": getattr(msg, "type", "unknown"),
                            "content": getattr(msg, "content", ""),
                            "tool_calls": getattr(msg, "tool_calls", []),
                        }
                        for msg in messages
                    ],
                },
            })
        text_parts: list[str] = []
        native_calls: list[dict[str, Any]] = []
        reported_route: tuple[str, str] | None = None
        round_live_emitted = False
        try:
            with token_node("model_loop"):
                async for chunk in round_gateway.stream(round_prepared, messages):
                    runner._throw_if_cancelled()
                    actual_provider = str(getattr(chunk, "provider", "") or "")
                    actual_model = str(getattr(chunk, "model", "") or "")
                    route_identity = (actual_provider, actual_model)
                    if (
                        isinstance(session_events, LoopEventBuffer)
                        and any(route_identity)
                        and route_identity != reported_route
                    ):
                        session_events.append({
                            "event_type": "loop.model_response",
                            "payload": {
                                "round": rounds + 1,
                                "actual_provider": actual_provider or None,
                                "actual_model": actual_model or None,
                            },
                        })
                        reported_route = route_identity
                    if getattr(chunk, "delta_text", ""):
                        delta_text = str(chunk.delta_text)
                        text_parts.append(delta_text)
                        if native_supported:
                            runner._emit("message.delta", {"content": delta_text})
                            round_live_emitted = True
                    native_calls.extend(getattr(chunk, "tool_calls", ()) or ())
        except (StreamCancelled, asyncio.CancelledError):
            if native_supported and text_parts:
                values["final_answer"] = "".join(answer_parts) + "".join(text_parts)
            else:
                values["final_answer"] = "".join(answer_parts)
            raise
        except Exception as exc:
            if is_context_overflow_error(exc):
                if round_live_emitted:
                    runner._emit("message.reset", {})
                raise
            if _is_llm_failure(exc):
                if answer_parts or (native_supported and text_parts):
                    if native_supported and text_parts:
                        answer_parts.append("".join(text_parts))
                    logger.warning(
                        "Free-loop LLM failed after text collected; "
                        "finishing with existing answer run_id=%s error=%s",
                        run_state.identity.run_id,
                        type(exc).__name__,
                    )
                    break
                if rounds == 0:
                    raise RecoverableAgentError(
                        f"Free-loop LLM failed before any text: {type(exc).__name__}"
                    ) from exc
                raise TerminalAgentError(
                    f"Free-loop LLM failed with no usable answer: {type(exc).__name__}"
                ) from exc
            raise

        rounds += 1
        if in_settlement and not forced:
            settlement_rounds += 1
        values["current_turn"] = rounds
        text = "".join(text_parts)

        native_actions = _native_actions(tuple(native_calls)) if not forced else []
        is_native = bool(native_actions)
        actions: list[dict[str, Any]] = native_actions
        narration = text
        if not is_native:
            parsed_action = parse_json_action(text)
            if parsed_action is not None and _is_action_only_text(text):
                narration = _strip_json_action_span(text)
                if not parsed_action.get("done"):
                    actions = [
                        {
                            "tool": parsed_action["tool"],
                            "args": parsed_action.get("args") or {},
                            "tool_call_id": None,
                        }
                    ]

        if forced:
            _append_round_event(
                kind="forced_finish",
                text=text,
                native=False,
                tool_calls=[],
            )
            if narration:
                answer_parts.append(narration)
                if not round_live_emitted:
                    runner._emit("message.delta", {"content": narration})
            break

        if not actions:
            _append_round_event(
                kind="settlement" if in_settlement else "finish",
                text=text,
                native=False,
                tool_calls=[],
            )
            if narration:
                answer_parts.append(narration)
                if not round_live_emitted:
                    runner._emit("message.delta", {"content": narration})
            break

        if narration:
            answer_parts.append(narration)
            if not round_live_emitted:
                runner._emit("message.delta", {"content": narration})
        values["final_answer"] = "".join(answer_parts)

        for act in actions:
            act["canonical"] = _canonical_tool_name(registry, str(act["tool"]))
            if not act.get("tool_call_id"):
                call_seq += 1
                act["tool_call_id"] = f"call_{call_seq}"
            else:
                call_seq += 1

        for act in actions:
            session_events.append(
                {
                    "event_type": "tool.call",
                    "payload": {
                        "call_id": str(act["tool_call_id"]),
                        "name": act["canonical"],
                        "args": (
                            _strip_private_keys(act.get("args") or {})
                            if isinstance(session_events, LoopEventBuffer)
                            else _args_summary(_strip_private_keys(act.get("args") or {}))
                        ),
                    },
                }
            )

        ordered = await runner._execute_free_loop_actions(
            registry, actions, mounted, ctx, rounds
        )

        for act, result in zip(actions, ordered):
            result_text = (
                result.content
                if isinstance(result.content, str)
                else json.dumps(result.content, default=str)
            )
            tool_records.append(
                {
                    "call_id": str(act["tool_call_id"]),
                    "name": act["canonical"],
                    "args": _args_summary(_strip_private_keys(act.get("args") or {})),
                    "result_summary": result_text[:_TOOL_RECORD_RESULT_MAX_CHARS],
                    "status": "completed" if result.success else "failed",
                }
            )
        values["tool_records"] = tool_records

        for record, result in zip(tool_records[-len(actions) :], ordered):
            result_payload = record["result_summary"]
            if isinstance(session_events, LoopEventBuffer):
                result_payload = (
                    result.content
                    if isinstance(result.content, str)
                    else json.dumps(result.content, default=str, ensure_ascii=False)
                )
            session_events.append(
                {
                    "event_type": "tool.result",
                    "payload": {
                        "call_id": record["call_id"],
                        "name": record["name"],
                        "status": record["status"],
                        "result_summary": result_payload,
                    },
                }
            )
        _append_round_event(
            kind="settlement" if in_settlement else "narration",
            text=text,
            native=is_native,
            tool_calls=[
                {
                    "call_id": record["call_id"],
                    "name": record["name"],
                    "status": record["status"],
                }
                for record in tool_records[-len(actions) :]
            ],
        )

        if is_native:
            messages.append(
                AIMessage(
                    content=narration,
                    tool_calls=[
                        {
                            "name": _wire_name(registry, act["canonical"]),
                            "args": act.get("args") or {},
                            "id": str(act["tool_call_id"]),
                            "type": "tool_call",
                        }
                        for act in actions
                    ],
                )
            )
            for idx, (act, result) in enumerate(zip(actions, ordered)):
                messages.append(
                    _make_tool_message(
                        registry,
                        act,
                        act["canonical"],
                        result,
                        idx,
                        native=True,
                    )
                )
        else:
            messages.append(AIMessage(content=narration))
            messages.append(
                HumanMessage(
                    content="\n".join(
                        f"Tool {act['canonical']} result "
                        f"(success={result.success}): "
                        f"{str(result.content)[:2000]}"
                        for act, result in zip(actions, ordered)
                    )
                )
            )

        tool_calls_used += len(actions)
        if (rounds >= max_turns or tool_calls_used >= tool_budget) and not in_settlement:
            in_settlement = True
            session_events.append(
                {
                    "event_type": "loop.settlement_entered",
                    "payload": {
                        "reason": (
                            "tool_budget"
                            if tool_calls_used >= tool_budget
                            else "rounds"
                        )
                    },
                }
            )

    final_text = "".join(answer_parts)
    values["final_answer"] = final_text
    values["is_complete"] = True
    values["tool_records"] = tool_records
    run_state.synthesis.final_answer = final_text
    run_state.synthesis.validated_final_answer = final_text
    run_state.synthesis.citations = []
    run_state.is_complete = True
