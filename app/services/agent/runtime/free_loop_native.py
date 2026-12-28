"""Native tool-calling helpers, scope filtering, and action execution for FREE_LOOP."""
from __future__ import annotations

import json
import re
from typing import Any

from app.services.agent.tools.contract import ToolContext, ToolResult
from app.services.agent.tools.registry import ToolCallRequest

_FREE_LOOP_SETTLEMENT_MAX = 3
_TOOL_RECORD_RESULT_MAX_CHARS = 4000
_FREE_LOOP_FINISH_INSTRUCTION = (
    "[Finish instruction] The exploration budget for this turn is exhausted. "
    "Answer now with plain text only — do not call any tool."
)


def _free_loop_prior_tool_order(history: Any) -> list[str]:
    """Wire-name order frozen by the newest prior turn carrying one."""
    for entry in reversed(list(history or [])):
        if not isinstance(entry, dict):
            continue
        raw = entry.get("tool_order")
        if not isinstance(raw, list):
            continue
        order: list[str] = []
        seen: set[str] = set()
        for item in raw:
            if isinstance(item, str) and item.strip() and item.strip() not in seen:
                seen.add(item.strip())
                order.append(item.strip())
        if order:
            return order
    return []


def _apply_prior_tool_order(
    items: list[Any], wire_of: Any, prior_order: list[str]
) -> list[Any]:
    """Reorder ``items`` by a prior turn's wire order (stable)."""
    if not prior_order:
        return list(items)
    by_wire: dict[str, Any] = {}
    for item in items:
        by_wire.setdefault(str(wire_of(item)), item)
    ordered: list[Any] = []
    seen: set[str] = set()
    for wire in prior_order:
        item = by_wire.get(wire)
        if item is not None and wire not in seen:
            ordered.append(item)
            seen.add(wire)
    for item in items:
        wire = str(wire_of(item))
        if wire not in seen:
            ordered.append(item)
            seen.add(wire)
    return ordered


def _resolve_free_loop_policy(values: dict[str, Any]) -> str:
    """Per-project Thường policy for this run (missing/invalid -> doc_creative)."""
    from app.services.chat.scope_gate import resolve_chat_mode_policy

    return resolve_chat_mode_policy(
        {"chat_mode_policy": values.get("chat_mode_policy")}
    )


def filter_free_loop_tools(mounted: list[str], policy: str) -> list[str]:
    """FREE_LOOP ToolStep filter (second line of defence after the scope gate)."""
    if policy == "open":
        return list(mounted)
    from app.services.chat.scope_gate import POLICY_EXCLUDED_TOOLS

    excluded = POLICY_EXCLUDED_TOOLS.get(policy) or frozenset({"sandbox.exec"})
    return [name for name in mounted if name not in excluded]


def _free_loop_scope_message(policy: str) -> str:
    """Short scope instruction prepended to a non-open FREE_LOOP conversation."""
    if policy == "off":
        return (
            "[Phạm vi project] Mode Thường đang tắt cho project này: chỉ trả lời "
            "ngắn rằng yêu cầu chưa được xử lý được và gợi ý dùng mode Tài liệu "
            "hoặc project phù hợp hơn."
        )
    research_note = (
        " và nghiên cứu web liên quan đến chủ đề của project"
        if policy == "research"
        else ""
    )
    return (
        "[Phạm vi project] Chỉ xử lý các yêu cầu liên quan đến tài liệu/chủ đề "
        f"của project{research_note}, và các câu hỏi về chính cuộc trò chuyện này. "
        "Ngoài phạm vi thì từ chối ngắn gọn và gợi ý dùng mode Tài liệu hoặc "
        "project phù hợp hơn. Bạn có quyền truy cập tài liệu của project "
        "qua các công cụ tra cứu đã được mount; câu hỏi trực tiếp về số "
        "liệu, phí, hạn hoặc quy định thuộc chủ đề của project là trong "
        "phạm vi — hãy gọi công cụ tra cứu trước khi trả lời thay vì từ "
        "chối hoặc đề nghị người dùng cung cấp tài liệu. Không tự nhận "
        "đã tra tài liệu khi chưa gọi công cụ tra cứu."
    )


def _is_action_only_text(text: str) -> bool:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned)
    return cleaned.startswith("{")


def _strip_json_action_span(text: str) -> str:
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return text or ""
    return (text[: match.start()] + text[match.end() :]).strip()


async def execute_free_loop_actions(
    registry: Any,
    actions: list[dict[str, Any]],
    mounted: list[str],
    ctx: ToolContext,
    round_number: int,
) -> list[ToolResult]:
    """Execute one round's actions via the registry batch scheduler."""
    ctx.turn_number = round_number
    mounted_set = set(mounted)
    cached_tool_results = ctx.extras.get("overflow_tool_result_cache")
    reuse_cached_results = bool(
        ctx.extras.get("overflow_tool_cache_replay")
        and isinstance(cached_tool_results, dict)
    )

    def _cache_key(action: dict[str, Any]) -> tuple[str, str]:
        return (
            str(action["canonical"]),
            json.dumps(action.get("args") or {}, sort_keys=True, default=str),
        )

    async def _segment(indices: list[int]) -> dict[int, ToolResult]:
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
            elif canonical == "sandbox.exec" and not str(
                (act.get("args") or {}).get("code") or ""
            ).strip():
                results[idx] = ToolResult(
                    content="sandbox.exec requires a non-empty code argument.",
                    success=False,
                    metadata={"error_type": "ValidationError", "tool": canonical},
                )
            elif reuse_cached_results and _cache_key(act) in cached_tool_results:
                results[idx] = cached_tool_results[_cache_key(act)]
            else:
                to_run.append(idx)
        if to_run:
            dispatch = ctx.extras.get("session_event_dispatch")
            if callable(dispatch):
                for idx in to_run:
                    dispatch(actions[idx])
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
                if isinstance(cached_tool_results, dict):
                    cached_tool_results[_cache_key(actions[idx])] = batch_result
        return results

    sandbox_idx: int | None = None
    for position, act in enumerate(actions):
        if (
            act["canonical"] == "sandbox.exec"
            and act["canonical"] in mounted_set
            and str((act.get("args") or {}).get("code") or "").strip()
        ):
            sandbox_idx = position
            break

    if sandbox_idx is None:
        by_idx = await _segment(list(range(len(actions))))
        return [by_idx[i] for i in range(len(actions))]

    by_idx = await _segment(list(range(sandbox_idx)))
    by_idx.update(await _segment([sandbox_idx]))
    for idx in range(sandbox_idx + 1, len(actions)):
        by_idx[idx] = ToolResult(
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
    return [by_idx[i] for i in range(len(actions))]
