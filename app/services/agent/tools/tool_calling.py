"""Reasoner tool-calling turn (T2): JSON-action protocol behind a flag.

Gateway inspection (2026-12-15): ``LLMGateway.complete/stream`` accept no
``tools=`` argument and ``PreparedLLMCall`` has no tools field, although
adapters already *normalize* provider ``tool_calls`` into
``LLMStreamChunk.tool_calls`` when a provider emits them. There is therefore
no clean native function-calling path to send schemas on every adapter yet.

This module implements the minimal intermediate protocol allowed by the
plan: the model replies with one JSON action
``{"tool": "<mounted name>", "args": {...}}`` (or ``{"done": true}``),
schemas are included in the prompt, non-mounted tools are blocked at this
adapter, and execution goes through the registry (audited). If a future
gateway gains native tools, ``gateway_supports_native_tool_calling`` flips
and native ``tool_calls`` chunks are consumed here unchanged. Providers
without the capability simply stay on the JSON protocol / sandbox mode —
no platform-key switching ever happens (§11.1).
"""

from __future__ import annotations

import inspect
import json
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.config.settings import settings
from app.services.agent.steps.reasoning import build_working_memory
from app.services.agent.tools.contract import ToolContext
from app.services.agent.tools.mount import ToolMountFlags, model_visible_tools, readiness_flags
from app.services.agent.tools.registry import AgentToolRegistry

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


def _native_action(tool_calls: tuple[dict[str, Any], ...]) -> dict[str, Any] | None:
    for call in tool_calls or ():
        name = call.get("name")
        raw_args = call.get("arguments") or {}
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except (TypeError, ValueError):
                continue
        if isinstance(name, str) and name.strip() and isinstance(raw_args, dict):
            return {"tool": name.strip(), "args": raw_args}
    return None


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
        "messages": [AIMessage(content=message)],
    }


async def run_tool_calling_turn(
    state: dict[str, Any],
    config: Any = None,
    *,
    registry: AgentToolRegistry,
    cancellation: Any = None,
    gateway_resolver: Any = None,
) -> dict[str, Any]:
    """One reasoner turn in tool-calling mode (flag-gated by the host)."""
    system_message = None
    for msg in state.get("messages", []) or []:
        if isinstance(msg, SystemMessage):
            system_message = msg
            break
    if system_message is None:
        raise ValueError("SystemMessage missing; planner has not run")

    flags = ToolMountFlags(
        has_documents=bool(state.get("project_id")),
        memory_enabled=bool(settings.MEMORY_RECALL_ENABLED),
        has_spill=bool(state.get("spill_locators")),
        tool_calling_enabled=True,
        sandbox_enabled=True,
        facet_pipeline_enabled=bool(settings.AGENT_FACET_PIPELINE_ENABLED),
        agent_tools_enabled=True,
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

        resolver = lambda cfg, caller: prepare_gateway_call(cfg, caller=caller)  # noqa: E731
    gateway, prepared = resolver(config, "agent.reasoner.tools")
    if not gateway_supports_native_tool_calling(gateway, prepared):
        _warn_once(gateway, prepared)
    hints_text = registry.prompt_hints_text(mounted)
    instruction = (
        "\n\nTool-calling mode: reply with ONLY one JSON action object, no prose, no code fences.\n"
        'Use {"tool": "<name>", "args": {...}} to call exactly one mounted tool, '
        '{"done": true} when evidence is sufficient. sandbox.exec runs Python code in the sandbox.\n'
        f"Tool guidance:\n{hints_text}\n"
        f"Mounted tools (schemas): {json.dumps(schemas, ensure_ascii=False)[:6000]}\n"
        f"Mounted tool names: {mounted}"
    )
    messages = [system_message, HumanMessage(content=working_memory + instruction)]

    text_parts: list[str] = []
    native_calls: list[dict[str, Any]] = []
    async for chunk in gateway.stream(prepared, messages):
        if getattr(chunk, "delta_text", ""):
            text_parts.append(chunk.delta_text)
        native_calls.extend(getattr(chunk, "tool_calls", ()) or ())
    response_text = "".join(text_parts)
    action = _native_action(tuple(native_calls)) or parse_json_action(response_text)
    if action is None or action.get("done"):
        return _finish(state, response_text or "Tool-calling turn finished without an action.")

    tool_name = str(action["tool"])
    tool_args = action.get("args") or {}
    if tool_name not in mounted:
        logger.warning("Tool-calling blocked non-mounted tool=%s mounted=%s", tool_name, mounted)
        return _finish(
            state,
            f"Tool {tool_name!r} is not mounted for this turn and was blocked. Mounted: {mounted}",
        )
    if tool_name == "sandbox.exec":
        code = str(tool_args.get("code") or "")
        if not code.strip():
            return _finish(state, "sandbox.exec requires a non-empty code argument.")
        return {
            "_pending_code": code,
            "evidence_reuse_approved": False,
            "history_reuse_approved": False,
            "stop_reason": state.get("stop_reason"),
            "is_complete": False,
            "messages": [AIMessage(content=f"Executing sandbox.exec via generated code ({len(code)} chars).")],
        }

    ctx = ToolContext.from_state(
        state,
        config=config,
        cancellation=cancellation,
        mounted_tools=frozenset(mounted),
        budget_limit=settings.TOOL_CALL_BUDGET_PER_RUN,
    )
    ctx.turn_number = int(state.get("current_turn", 0) or 0) + 1
    result = await registry.execute(tool_name, ctx, tool_args)
    result_text = str(result.content if isinstance(result.content, str) else json.dumps(result.content, default=str))[:3000]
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
        "_tool_result": result.to_dict(),
        "messages": [
            AIMessage(
                content=(
                    f"Tool {tool_name} result (success={result.success}): {result_text} "
                    f"metadata={ {k: str(v)[:200] for k, v in list(result.metadata.items())[:6]} }"
                )
            )
        ],
    }


__all__ = [
    "gateway_supports_native_tool_calling",
    "parse_json_action",
    "run_tool_calling_turn",
]
