"""facet.plan tool: structured LLM decomposition with 1-facet fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config.settings import settings
from app.services.agent.tools.catalog.llm_helpers import resolve_gateway
from app.services.agent.prompts import render_prompt
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult

logger = logging.getLogger(__name__)

_MAX_FACETS = 8


def _usage_tokens(source: Any) -> tuple[int, int, int]:
    """``(input, output, cached)`` tokens from a gateway result.

    Reads the normalized ``usage`` dict when present (``LLMResult``),
    falling back to token attributes on the result object itself.
    Fake gateways without usage keep ``(0, 0, 0)``.
    """
    if source is None:
        return 0, 0, 0
    usage = source if isinstance(source, dict) else getattr(source, "usage", None)

    def _to_int(value: Any) -> int:
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return 0

    if isinstance(usage, dict) and usage:
        cached = _to_int(usage.get("cached_tokens"))
        if not cached:
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                cached = _to_int(details.get("cached_tokens"))
        return (
            _to_int(usage.get("input_tokens", usage.get("prompt_tokens"))),
            _to_int(usage.get("output_tokens", usage.get("completion_tokens"))),
            cached,
        )
    if isinstance(source, dict):
        return 0, 0, 0
    return (
        _to_int(getattr(source, "input_tokens", 0)),
        _to_int(getattr(source, "output_tokens", 0)),
        _to_int(getattr(source, "cached_tokens", 0)),
    )


class FacetPlanArgs(BaseModel):
    directive: str = Field(min_length=1, description="The user's current question or directive to decompose.")
    max_facets: int = Field(default=5, ge=1, le=16, description="Maximum number of facets to return (1-16).")


def _parse_facets(text: str) -> list[tuple[str, str]]:
    """Parse the plan JSON into ``(facet_text, group_id)`` pairs.

    Backward compatible: a facet item may be a plain string (legacy,
    group ``""``) or an object ``{"text": ..., "group_id": ...}`` (the
    legacy ``shared_basis`` key is accepted as an alias). A parallel
    ``facet_groups`` list in the payload is honoured when items carry no
    group of their own. ``group_id`` is a free-text label for the shared
    total the facet allocates from (e.g. "the additional 9 sick days");
    empty means the facet stands alone.
    """
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return []
    try:
        payload = json.loads(match.group(0))
    except (TypeError, ValueError):
        return []
    raw = payload.get("facets") if isinstance(payload, dict) else payload
    if not isinstance(raw, list):
        return []
    parallel = payload.get("facet_groups") if isinstance(payload, dict) else None
    if not isinstance(parallel, list):
        parallel = []
    facets: list[tuple[str, str]] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw):
        if isinstance(item, dict):
            value = str(item.get("text") or item.get("facet") or "").strip()
            group = str(item.get("group_id") or item.get("shared_basis") or "").strip()
        else:
            value = str(item or "").strip()
            group = ""
        if not group and idx < len(parallel):
            group = str(parallel[idx] or "").strip()
        if value and value not in seen:
            seen.add(value)
            facets.append((value, group))
    return facets


async def facet_plan_handler(ctx: ToolContext, args: FacetPlanArgs) -> ToolResult:
    directive = args.directive.strip()
    fallback = [directive]
    input_tokens = output_tokens = cached_tokens = 0
    try:
        gateway, prepared = resolve_gateway(ctx, caller="agent.facet.plan")
        messages = [
            SystemMessage(
                content=(
                    render_prompt("facet_plan_system.txt", max_facets=args.max_facets)
                )
            ),
            HumanMessage(content=f"Question: {directive}"),
        ]
        try:
            result = await gateway.complete(
                prepared, messages, response_format={"type": "json_object"}
            )
        except TypeError:
            result = await gateway.complete(prepared, messages)
        text = str(getattr(result, "content", "") or "")
        input_tokens, output_tokens, cached_tokens = _usage_tokens(result)
        parsed = _parse_facets(text)[: args.max_facets]
        if not parsed:
            raise ValueError("empty facet plan")
        facets = [text_ for text_, _group in parsed]
        facet_groups = [group for _text, group in parsed]
    except Exception as exc:
        logger.warning("facet.plan falling back to single facet: %s", type(exc).__name__)
        facets = fallback
        facet_groups = ["" for _ in facets]
        metadata: dict[str, Any] = {
            "facets": facets, "facet_groups": facet_groups,
            "fallback": True, "error_type": type(exc).__name__,
        }
    else:
        metadata = {"facets": facets, "facet_groups": facet_groups, "fallback": False}
    if ctx.facet_tracker is not None:
        try:
            from app.services.agent.facet_tracker import FacetTracker

            ctx.facet_tracker.facets = FacetTracker(facets).facets
        except Exception:
            logger.warning("Failed to seed FacetTracker from facet.plan", exc_info=True)
    return ToolResult(
        content=json.dumps(facets, ensure_ascii=False), metadata=metadata,
        input_tokens=input_tokens, output_tokens=output_tokens,
        cached_tokens=cached_tokens,
    )


def register_plan_tools(register) -> None:
    register(ToolDefinition(
        name="facet.plan",
        description="Decompose the current directive into atomic sub-questions that must be answered from the project documents. Pipeline-only; never fails the turn (single-facet fallback).",
        args_model=FacetPlanArgs, handler=facet_plan_handler,
        timeout_s=settings.TOOL_TIMEOUT_FACET_PLAN_S, mode=ToolMode.PIPELINE,
        concurrency_safe=False,
        when_to_use="Internal pipeline step at the start of a run to make per-facet retrieval, coverage, and verification possible.",
        input_format='{"directive": "the full user question", "max_facets": 5}',
        guideline="Facets follow the question's own part structure, are written in the question's language, and exclude facts already given in the question (inputs, not facets) and formatting/citation instructions. Facets that allocate shares of one shared total (e.g. full-pay / 70% / unpaid days within the additional sick days) MUST carry the same group_id naming that total; the pipeline merges them into one composed segment so the split is computed once, consistently.",
        phase="exploration",
    ))
