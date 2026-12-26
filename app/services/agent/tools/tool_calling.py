"""Reasoner tool-calling turn (T2): native tool-calling with JSON fallback.

The gateway now carries native tool definitions end to end:
``PreparedLLMCall.tools`` holds the neutral OpenAI function schemas
(``ToolDefinition.openai_schema()``), ``prepare_call``/``prepare_gateway_call``
accept ``tools=``, and every adapter translates per provider and emits
*completed* tool calls (aggregated fragments, attached to the finishing
stream chunk) in the normalized ``{index, id, name, arguments}`` shape
consumed by ``_native_actions`` below.

This turn prefers those native calls when present and executes *every*
parseable call of the turn: mounted calls go through
``AgentToolRegistry.execute_batch`` (results committed in call order,
one ``ToolMessage`` per call), a non-mounted call becomes a stub error
for that call only, and ``sandbox.exec`` is an exclusive barrier — the
first valid sandbox call is handed to the sandbox loop via
``_pending_code`` exactly as before and later calls are stubbed skipped.
When a provider emits no native call (weak models, unsupported routes),
it falls back to the JSON-action protocol: the model replies with one
JSON action ``{"tool": "<mounted name>", "args": {...}}`` (or
``{"done": true}``); only then do (reduced) schemas stay in the prompt,
because there is no ``tools=`` channel to carry them. Providers without
the capability simply stay on the JSON protocol / sandbox mode — no
platform-key switching ever happens (§11.1).

``_pending_code`` decision: the fake completion-signal pending code is
dropped for the native/multi-call path (results travel as ToolMessages
in state now). It is kept for the legacy JSON-fallback pure-tool path,
because the runtime loop still needs ``_pending_code`` to run a sandbox
turn and continue searching there; the sandbox.exec branch itself is
unchanged (real code -> pending code -> executor step).
"""

from __future__ import annotations

import inspect
import json
import logging
import re
from dataclasses import is_dataclass, replace as dc_replace
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.config.settings import settings
from app.services.agent.steps.reasoning import build_working_memory
from app.services.agent.tools.contract import ToolContext, ToolResult
from app.services.agent.tools.mount import ToolMountFlags, model_visible_tools, readiness_flags
from app.services.agent.tools.registry import AgentToolRegistry, ToolCallRequest

logger = logging.getLogger(__name__)

_warned_routes: set[str] = set()


def gateway_supports_native_tool_calling(gateway: Any, prepared: Any = None) -> bool:
    """True only if the gateway can *send* tool definitions (not just read)."""
    complete_sig = inspect.signature(getattr(gateway, "complete", object))
    if "tools" in complete_sig.parameters:
        return True
    fields = getattr(type(prepared), "__dataclass_fields__", {}) if prepared is not None else {}
    return "tools" in fields


def _warn_once(gateway: Any, prepared: Any) -> None:
    key = f"{type(gateway).__name__}:{getattr(prepared, 'provider', '')}:{getattr(prepared, 'model', '')}"
    if key not in _warned_routes:
        _warned_routes.add(key)
        logger.warning(
            "Native tool-calling unavailable on route %s; using JSON-action protocol / sandbox mode",
            key,
        )


def parse_json_action(text: str) -> dict[str, Any] | None:
    """Parse one ``{"tool": ..., "args": {...}}`` / ``{"done": true}`` action."""
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("done"):
        return {"done": True}
    tool = payload.get("tool") or payload.get("name")
    if not isinstance(tool, str) or not tool.strip():
        return None
    args = payload.get("args") or payload.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (TypeError, ValueError):
            return None
    if not isinstance(args, dict):
        return None
    return {"tool": tool.strip(), "args": args}


def _resolve_with_tools(
    resolver: Any,
    config: Any,
    caller: str,
    schemas: list[dict[str, Any]],
) -> tuple[Any, Any]:
    """Resolve ``(gateway, prepared)`` carrying the mounted tool schemas.

    Preferred path: the resolver accepts ``tools=`` (the real
    ``prepare_gateway_call`` does). Legacy/fake resolvers with the old
    two-argument signature keep working: they are called unchanged and
    the schemas are attached to the returned prepared object best-effort
    (dataclass ``replace`` when it has a ``tools`` field, else setattr).
    The gateway re-applies its capability gate per route regardless.
    """
    try:
        params = inspect.signature(resolver).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_tools = "tools" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_tools:
        return resolver(config, caller, tools=schemas)
    gateway, prepared = resolver(config, caller)
    if prepared is not None and schemas:
        fields = getattr(type(prepared), "__dataclass_fields__", {})
        try:
            if is_dataclass(prepared) and "tools" in fields:
                prepared = dc_replace(prepared, tools=tuple(schemas))
            else:
                setattr(prepared, "tools", tuple(schemas))
        except Exception:
            logger.debug("Could not attach tools to prepared call", exc_info=True)
    return gateway, prepared


def _canonical_tool_name(registry: AgentToolRegistry, name: str) -> str:
    """Map a provider wire name (``retrieval_fanout``) back to the canonical
    catalog name (``retrieval.fanout``); unknown names pass through."""
    definition = registry.get(name) if registry is not None else None
    return definition.name if definition is not None else name


def _native_actions(tool_calls: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    """Every parseable native call of this turn, in provider call order.

    Each action keeps the provider ``id`` as ``tool_call_id`` so its
    result can travel back as a proper ToolMessage. Ordering follows the
    adapters' stream ``index`` when present (stable for equal/missing
    indexes); unparseable JSON argument strings skip only that call.
    """
    calls = [call for call in (tool_calls or ()) if isinstance(call, dict)]

    def _index_key(call: dict[str, Any]) -> tuple[int, int]:
        raw_index = call.get("index")
        try:
            return (0, int(raw_index))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return (1, 0)

    actions: list[dict[str, Any]] = []
    for call in sorted(calls, key=_index_key):
        name = call.get("name")
        # Adapters emit the normalized "arguments" key (JSON string, or a
        # {"_raw": ...} dict when the provider JSON was unparseable — that
        # dict flows through as args so registry validation reports it).
        raw_args = call.get("arguments")
        if raw_args is None:
            raw_args = call.get("args")
        raw_args = raw_args or {}
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except (TypeError, ValueError):
                continue
        if isinstance(name, str) and name.strip() and isinstance(raw_args, dict):
            actions.append(
                {
                    "tool": name.strip(),
                    "args": raw_args,
                    "tool_call_id": call.get("id") or call.get("tool_call_id"),
                }
            )
    return actions


def _native_action(tool_calls: tuple[dict[str, Any], ...]) -> dict[str, Any] | None:
    """Legacy single-action view: the first parseable native call."""
    actions = _native_actions(tool_calls)
    return actions[0] if actions else None


def _result_message_text(tool_name: str, result: ToolResult) -> str:
    result_text = str(
        result.content if isinstance(result.content, str) else json.dumps(result.content, default=str)
    )[:3000]
    return (
        f"Tool {tool_name} result (success={result.success}): {result_text} "
        f"metadata={ {k: str(v)[:200] for k, v in list((result.metadata or {}).items())[:6]} }"
    )


def _make_tool_message(
    registry: AgentToolRegistry,
    action: dict[str, Any],
    canonical_name: str,
    result: ToolResult,
    position: int,
    *,
    native: bool = False,
) -> ToolMessage:
    definition = registry.get(canonical_name) if registry is not None else None
    wire_name = definition.wire_name if definition is not None else str(action.get("tool") or canonical_name)
    tool_call_id = action.get("tool_call_id") or f"call_{position}"
    return ToolMessage(
        content=_result_message_text(canonical_name, result),
        tool_call_id=str(tool_call_id),
        name=wire_name,
        # Replay metadata (Lát E): a native turn returns ToolMessages only
        # (existing contract), so the call's args/native flag ride along
        # for the next turn to rebuild the assistant tool_calls half of
        # the pair. Adapters ignore ToolMessage additional_kwargs.
        additional_kwargs={
            "tool_call_args": action.get("args") or {},
            "native_tool_call": bool(native),
        },
    )


def _call_ids_of(message: AIMessage) -> list[str]:
    """Provider call ids carried by an AIMessage (LangChain or wire form)."""
    calls = getattr(message, "tool_calls", None) or (
        getattr(message, "additional_kwargs", None) or {}
    ).get("tool_calls")
    ids: list[str] = []
    for call in calls or []:
        if isinstance(call, dict):
            call_id = call.get("id") or call.get("tool_call_id")
        else:
            call_id = getattr(call, "id", None) or getattr(call, "tool_call_id", None)
        if call_id:
            ids.append(str(call_id))
    return ids


def _replayable_tool_pairs(state: dict[str, Any]) -> list[Any]:
    """Native tool-call/tool-result pairs already present in state messages.

    Lát E replay: a multi-turn native loop must resend each completed
    ``AIMessage(tool_calls)`` immediately followed by its ``ToolMessage``
    results so adapters can ship the pair to the provider. Only complete,
    correctly ordered groups are replayed (every tool result after its
    assistant call, no dangling calls); plain-text messages are skipped,
    keeping the working-memory Human the only text of the old shape.

    Our own native turns return ToolMessages only, so an orphan group of
    native-marked ToolMessages (``native_tool_call`` metadata stored by
    ``_make_tool_message``) gets its assistant ``tool_calls`` half rebuilt
    from the stored name/args/id. JSON-fallback ToolMessages are marked
    non-native and never replayed, preserving that path exactly.
    """
    replay: list[Any] = []
    pending_ai: AIMessage | None = None
    pending_ids: list[str] = []
    pending_results: list[ToolMessage] = []
    orphan_results: list[ToolMessage] = []

    def flush_orphans() -> None:
        if not orphan_results:
            return
        replay.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": str(msg.name or ""),
                        "args": (msg.additional_kwargs or {}).get("tool_call_args") or {},
                        "id": str(msg.tool_call_id),
                        "type": "tool_call",
                    }
                    for msg in orphan_results
                ],
            )
        )
        replay.extend(orphan_results)
        orphan_results.clear()

    def flush_pending() -> None:
        nonlocal pending_ai, pending_ids, pending_results
        # Strict pairing: a group ships only when every call was answered.
        if pending_ai is not None and pending_results and not pending_ids:
            replay.append(pending_ai)
            replay.extend(pending_results)
        pending_ai, pending_ids, pending_results = None, [], []

    for msg in state.get("messages", []) or []:
        if isinstance(msg, SystemMessage):
            continue
        if isinstance(msg, AIMessage):
            call_ids = _call_ids_of(msg)
            if call_ids:
                flush_orphans()
                flush_pending()
                pending_ai, pending_ids, pending_results = msg, list(call_ids), []
            else:
                # Plain-text assistant message: not replayed; it closes
                # any open native group (its results, if any ever arrive,
                # then replay as a rebuilt orphan group instead).
                flush_pending()
                flush_orphans()
                pending_ai, pending_ids, pending_results = None, [], []
            continue
        if isinstance(msg, ToolMessage):
            tool_call_id = str(msg.tool_call_id or "")
            if pending_ai is not None and tool_call_id in pending_ids:
                pending_results.append(msg)
                pending_ids.remove(tool_call_id)
                continue
            kwargs = getattr(msg, "additional_kwargs", None) or {}
            if tool_call_id and msg.name and kwargs.get("native_tool_call"):
                flush_pending()
                orphan_results.append(msg)
            else:
                # Unmatched result without native metadata: invalid order,
                # never replayed.
                flush_pending()
                flush_orphans()
            continue
        # Human/other messages are not replayed.
        flush_pending()
        flush_orphans()
    flush_pending()
    flush_orphans()
    return replay


def _wire_name(registry: AgentToolRegistry | None, canonical_name: str) -> str:
    definition = registry.get(canonical_name) if registry is not None else None
    if definition is not None:
        return definition.wire_name
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(canonical_name or ""))


def project_tool_history(
    history: list[dict[str, Any]] | None,
    *,
    registry: AgentToolRegistry | None = None,
    native_supported: bool = True,
) -> list[Any]:
    """Project persisted history entries into LangChain messages (MVP).

    Assistant entries carrying ``tool_records`` (written at turn end by the
    free loop, see ``AgentLoopRunner._run_free_loop``) are rebuilt as an
    ``AIMessage`` with ``tool_calls`` immediately followed by one
    ``ToolMessage`` per record — but only when the current route supports
    native tool-calling. On routes without native tools the tool half is
    dropped entirely (the assistant text itself still projects), because
    providers there cannot consume tool-call/tool-result pairs; this
    mirrors the JSON-fallback path, which never replays pairs either.
    Entries without records project exactly as plain role/content pairs.
    Entries flagged ``_interrupted`` (the nearest FAILED/CANCELLED
    assistant anchor attached by the preparer for chat turns) project
    exactly like ordinary entries: their stored partial text and any
    stored tool pairs are replayed as-is, and no tool is ever re-run.
    """
    projected: list[Any] = []
    for entry in history or []:
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("role") or "").strip().lower()
        content = str(entry.get("content") or "")
        if role == "system":
            projected.append(SystemMessage(content=content))
        elif role == "user":
            projected.append(HumanMessage(content=content))
        elif role == "assistant":
            records = entry.get("tool_records")
            usable = (
                native_supported
                and isinstance(records, list)
                and any(
                    isinstance(record, dict)
                    and str(record.get("call_id") or "").strip()
                    and str(record.get("name") or "").strip()
                    for record in records
                )
            )
            if not usable:
                projected.append(AIMessage(content=content))
                continue
            tool_calls: list[dict[str, Any]] = []
            tool_messages: list[ToolMessage] = []
            for record in records:
                if not isinstance(record, dict):
                    continue
                call_id = str(record.get("call_id") or "").strip()
                name = str(record.get("name") or "").strip()
                if not call_id or not name:
                    continue
                args = record.get("args") if isinstance(record.get("args"), dict) else {}
                wire = _wire_name(registry, name)
                tool_calls.append(
                    {"name": wire, "args": args, "id": call_id, "type": "tool_call"}
                )
                tool_messages.append(
                    ToolMessage(
                        # Mirrors the 4000-char storage cap
                        # (_TOOL_RECORD_RESULT_MAX_CHARS in loop.py).
                        content=str(record.get("result_summary") or "")[:4000],
                        tool_call_id=call_id,
                        name=wire,
                        additional_kwargs={
                            "tool_call_args": args,
                            "native_tool_call": True,
                        },
                    )
                )
            if tool_calls:
                projected.append(AIMessage(content=content, tool_calls=tool_calls))
                projected.extend(tool_messages)
            else:
                projected.append(AIMessage(content=content))
    return projected


def _finish(state: dict[str, Any], message: str, *, tool_result: Any = None) -> dict[str, Any]:
    artifact_error = state.get("retrieval_artifact_error")
    return {
        "_pending_code": None,
        "evidence_reuse_approved": bool(
            state.get("selected_evidence") and not artifact_error
        ),
        "history_reuse_approved": bool(
            state.get("history_evidence") and not artifact_error
            and not state.get("artifact_recovery_required")
        ),
        "stop_reason": state.get("stop_reason"),
        "is_complete": bool(state.get("is_complete", False)),
        "_tool_result": tool_result,
        "_tool_results": [tool_result] if tool_result is not None else [],
        "messages": [AIMessage(content=message)],
    }


async def run_tool_calling_turn(
    state: dict[str, Any],
    config: Any = None,
    *,
    registry: AgentToolRegistry,
    cancellation: Any = None,
    gateway_resolver: Any = None,
    emit: Any = None,
) -> dict[str, Any]:
    """One reasoner turn in tool-calling mode (flag-gated by the host).

    ``emit`` (optional) is the host's ``(event_type, payload)`` publishing
    hook (the run's StreamBus). It travels to the handlers through
    ``ToolContext.extras["emit_event"]`` so a model-callable tool can open a
    public event (``ask.user`` pausing the turn for a user question).
    """
    system_message = None
    for msg in state.get("messages", []) or []:
        if isinstance(msg, SystemMessage):
            system_message = msg
            break
    if system_message is None:
        raise ValueError("SystemMessage missing; planner has not run")

    from app.services.admin.runtime_config_service import get_runtime_bool
    routing_on = get_runtime_bool("AGENT_CAPABILITY_ROUTING_ENABLED", False)
    snapshot = state.get("mode_snapshot") if isinstance(state, dict) else None
    mode_id = snapshot.get("mode_id") if isinstance(snapshot, dict) else getattr(snapshot, "mode_id", None)
    allow_sandbox = (not routing_on) or str(mode_id or "normal").strip().lower() in {"sac", "plan"}
    flags = ToolMountFlags(
        has_documents=bool(state.get("project_id")),
        memory_enabled=bool(settings.MEMORY_RECALL_ENABLED),
        has_spill=bool(state.get("spill_locators")),
        tool_calling_enabled=True,
        sandbox_enabled=True,
        allow_sandbox=allow_sandbox,
        facet_pipeline_enabled=get_runtime_bool("AGENT_FACET_PIPELINE_ENABLED", False),
        agent_tools_enabled=True,
        interaction_enabled=bool(getattr(settings, "AGENT_ASK_USER_ENABLED", True)),
        # Slice H: user-disabled tools leave the model-visible surface.
        disabled_tools=frozenset(str(n) for n in (state.get("disabled_tools") or [])),
        **readiness_flags(),
    )
    mounted = model_visible_tools(flags)
    schemas = [
        registry.get(name).openai_schema() for name in mounted if registry.get(name) is not None
    ]
    working_memory = build_working_memory(state)
    resolver = gateway_resolver
    if resolver is None:
        from app.services.llm.gateway import prepare_gateway_call

        resolver = lambda cfg, caller, tools=None: prepare_gateway_call(  # noqa: E731
            cfg, caller=caller, tools=tools
        )
    gateway, prepared = _resolve_with_tools(resolver, config, "agent.reasoner.tools", schemas)
    native_supported = gateway_supports_native_tool_calling(gateway, prepared)
    if not native_supported:
        _warn_once(gateway, prepared)
    hints_text = registry.prompt_hints_text(mounted)
    if native_supported:
        # Schemas travel only through the gateway `tools=` channel; the
        # prompt keeps hints + canonical names + the wire-name note.
        instruction = (
            "\n\nTool-calling mode: call mounted tools through the native tool-calling channel; "
            "do not write JSON actions or code fences for tool calls.\n"
            '{"done": true} when evidence is sufficient and no further tool call is needed. '
            "sandbox.exec runs Python code in the sandbox, exclusively on its own.\n"
            f"Tool guidance:\n{hints_text}\n"
            "Note: native tool calls use the schema names (underscores, e.g. retrieval_fanout); "
            "JSON actions may use either those wire names or the canonical dotted names below — both are accepted.\n"
            f"Mounted tool names: {mounted}"
        )
    else:
        # Legacy/fake gateways cannot carry `tools=`; the JSON fallback
        # still needs the (reduced) schemas inline to be usable at all.
        instruction = (
            "\n\nTool-calling mode: reply with ONLY one JSON action object, no prose, no code fences.\n"
            'Use {"tool": "<name>", "args": {...}} to call exactly one mounted tool, '
            '{"done": true} when evidence is sufficient. sandbox.exec runs Python code in the sandbox.\n'
            f"Tool guidance:\n{hints_text}\n"
            f"Mounted tools (schemas): {json.dumps(schemas, ensure_ascii=False)[:6000]}\n"
            "Note: native tool calls use the schema names above (underscores, e.g. retrieval_fanout); "
            "JSON actions may use either those wire names or the canonical dotted names below — both are accepted.\n"
            f"Mounted tool names: {mounted}"
        )
    # Lát E: replay completed native tool-call/tool-result pairs from
    # state between the system prompt and this turn's Human instruction
    # (empty unless a previous native turn left a valid pair behind).
    # Gemini requires every model function_call turn to follow a user turn
    # or a function_response turn, so whenever replay pairs exist we seed
    # an initial HumanMessage (the user's directive) before the first pair.
    replay_pairs = _replayable_tool_pairs(state)
    if replay_pairs:
        seed_user = str(state.get("directive") or "").strip() or "Tiếp tục xử lý yêu cầu từ tài liệu."
        messages = [
            system_message,
            HumanMessage(content=seed_user),
            *replay_pairs,
            HumanMessage(content=working_memory + instruction),
        ]
    else:
        messages = [
            system_message,
            HumanMessage(content=working_memory + instruction),
        ]

    text_parts: list[str] = []
    native_calls: list[dict[str, Any]] = []
    async for chunk in gateway.stream(prepared, messages):
        if getattr(chunk, "delta_text", ""):
            text_parts.append(chunk.delta_text)
        native_calls.extend(getattr(chunk, "tool_calls", ()) or ())
    response_text = "".join(text_parts)
    native_actions = _native_actions(tuple(native_calls))
    is_native = bool(native_actions)
    if is_native:
        actions = native_actions
    else:
        parsed_action = parse_json_action(response_text)
        if parsed_action is None or parsed_action.get("done"):
            return _finish(state, response_text or "Tool-calling turn finished without an action.")
        actions = [
            {
                "tool": parsed_action["tool"],
                "args": parsed_action.get("args") or {},
                "tool_call_id": None,
            }
        ]

    for act in actions:
        act["canonical"] = _canonical_tool_name(registry, str(act["tool"]))
    mounted_set = set(mounted)
    for act in actions:
        if act["canonical"] not in mounted_set:
            logger.warning(
                "Tool-calling blocked non-mounted tool=%s mounted=%s (stub for this call only)",
                act["canonical"],
                mounted,
            )

    ctx = ToolContext.from_state(
        state,
        config=config,
        cancellation=cancellation,
        mounted_tools=frozenset(mounted),
        budget_limit=settings.TOOL_CALL_BUDGET_PER_RUN,
    )
    ctx.turn_number = int(state.get("current_turn", 0) or 0) + 1
    if emit is not None:
        # Host-side hook for tools that must open a public event (ask.user).
        # Never taken from model args or from serialized state.
        ctx.extras["emit_event"] = emit

    async def _run_segment(indices: list[int]) -> dict[int, ToolResult]:
        """Execute mounted non-sandbox calls of ``indices`` via the batch
        scheduler (committed in call order); unmounted / empty-sandbox
        calls in the segment become per-call stub errors."""
        results: dict[int, ToolResult] = {}
        to_run: list[int] = []
        for idx in indices:
            act = actions[idx]
            canonical = act["canonical"]
            if canonical not in mounted_set:
                results[idx] = ToolResult(
                    content=(
                        f"Tool {canonical!r} is not mounted for this turn and was blocked. "
                        f"Mounted: {mounted}"
                    ),
                    success=False,
                    metadata={"error_type": "NotMounted", "tool": canonical},
                )
            elif canonical == "sandbox.exec":
                results[idx] = ToolResult(
                    content="sandbox.exec requires a non-empty code argument.",
                    success=False,
                    metadata={"error_type": "ValidationError", "tool": canonical},
                )
            else:
                to_run.append(idx)
        if to_run:
            requests = [
                ToolCallRequest(
                    name=actions[idx]["canonical"],
                    args=actions[idx].get("args") or {},
                )
                for idx in to_run
            ]
            batch_results = await registry.execute_batch(requests, ctx)
            for idx, batch_result in zip(to_run, batch_results):
                results[idx] = batch_result
        return results

    # sandbox.exec is an exclusive barrier: the first mounted call with
    # real code is handed to the sandbox loop via _pending_code (legacy
    # branch preserved); calls before it run now, calls after it stub.
    sandbox_idx: int | None = None
    sandbox_code = ""
    for position, act in enumerate(actions):
        if act["canonical"] == "sandbox.exec" and act["canonical"] in mounted_set:
            candidate = str((act.get("args") or {}).get("code") or "")
            if candidate.strip():
                sandbox_idx = position
                sandbox_code = candidate
                break

    if sandbox_idx is not None:
        placeholder = ToolResult(
            content=f"Executing sandbox.exec via generated code ({len(sandbox_code)} chars).",
            success=True,
            metadata={"tool": "sandbox.exec", "sandbox_pending": True},
        )
        if len(actions) == 1:
            return {
                "_pending_code": sandbox_code,
                "evidence_reuse_approved": False,
                "history_reuse_approved": False,
                "stop_reason": state.get("stop_reason"),
                "is_complete": False,
                "messages": [AIMessage(content=placeholder.content)],
            }
        results_by_idx = await _run_segment(list(range(sandbox_idx)))
        results_by_idx[sandbox_idx] = placeholder
        for idx in range(sandbox_idx + 1, len(actions)):
            results_by_idx[idx] = ToolResult(
                content=(
                    "Call skipped: sandbox.exec is an exclusive barrier; "
                    "call again next step."
                ),
                success=False,
                metadata={
                    "skipped": True,
                    "reason": "sandbox_barrier",
                    "tool": actions[idx]["canonical"],
                },
            )
        ordered = [results_by_idx[idx] for idx in range(len(actions))]
        messages: list[Any] = []
        for idx, act in enumerate(actions):
            if idx == sandbox_idx:
                messages.append(AIMessage(content=placeholder.content))
            else:
                messages.append(
                    _make_tool_message(
                        registry, act, act["canonical"], ordered[idx], idx, native=is_native
                    )
                )
        return {
            "_pending_code": sandbox_code,
            "evidence_reuse_approved": False,
            "history_reuse_approved": False,
            "stop_reason": state.get("stop_reason"),
            "is_complete": False,
            "_tool_result": ordered[0].to_dict(),
            "_tool_results": [result.to_dict() for result in ordered],
            "messages": messages,
        }

    results_by_idx = await _run_segment(list(range(len(actions))))
    ordered = [results_by_idx[idx] for idx in range(len(actions))]
    executed_any = any(
        act["canonical"] in mounted_set and act["canonical"] != "sandbox.exec"
        for act in actions
    )
    # Native path: no fake completion-signal pending code (ToolMessages
    # carry the results). Legacy JSON fallback keeps it — the runtime
    # loop needs _pending_code to run a sandbox turn and continue there.
    pending_code: str | None = None
    if not is_native and executed_any:
        pending_code = (
            "from pathlib import Path\nimport json\n"
            "Path(STATE_DIR / 'completion_signal.json').write_text("
            "json.dumps({'is_complete': False, 'coverage_score': 0.0, 'confidence_score': 0.0}))\n"
        )
    return {
        "_pending_code": pending_code,
        "evidence_reuse_approved": False,
        "history_reuse_approved": False,
        "stop_reason": state.get("stop_reason"),
        "is_complete": False,
        "_tool_result": ordered[0].to_dict() if ordered else None,
        "_tool_results": [result.to_dict() for result in ordered],
        "messages": [
            _make_tool_message(
                registry, act, act["canonical"], ordered[idx], idx, native=is_native
            )
            for idx, act in enumerate(actions)
        ],
    }


__all__ = [
    "gateway_supports_native_tool_calling",
    "parse_json_action",
    "project_tool_history",
    "run_tool_calling_turn",
]
