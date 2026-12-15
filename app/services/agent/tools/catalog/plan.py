"""facet.plan tool: structured LLM decomposition with 1-facet fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config.settings import settings
from app.services.agent.tools.catalog.llm_helpers import complete_text, resolve_gateway
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult

logger = logging.getLogger(__name__)

_MAX_FACETS = 8


class FacetPlanArgs(BaseModel):
    directive: str = Field(min_length=1, description="The user's current question or directive to decompose.")
    max_facets: int = Field(default=5, ge=1, le=16, description="Maximum number of facets to return (1-16).")


def _parse_facets(text: str) -> list[str]:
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
    facets: list[str] = []
    for item in raw:
        value = str(item or "").strip()
        if value and value not in facets:
            facets.append(value)
    return facets


async def facet_plan_handler(ctx: ToolContext, args: FacetPlanArgs) -> ToolResult:
    directive = args.directive.strip()
    fallback = [directive]
    try:
        gateway, prepared = resolve_gateway(ctx, caller="agent.facet.plan")
        messages = [
            SystemMessage(
                content=(
                    "Split the user's question into answer facets that must be answered "
                    "FROM THE PROJECT DOCUMENTS. Reply with ONLY JSON: "
                    '{"facets": ["...", "..."]}. '
                    "Rules: (0) write every facet in the SAME language as the question "
                    "(documents are matched lexically per facet, so a language switch breaks evidence assignment); "
                    "(1) follow the question's own numbered/part structure first; "
                    "(2) facts already given in the question (numbers already used, dates, "
                    "scenarios) are INPUTS, never facets - do not turn them into facets; "
                    "(3) formatting/citation instructions ('answer as a table', 'cite sources') "
                    "are never facets; (4) each facet is one sub-question the documents must "
                    "answer, phrased self-containedly with its key terms (keep derived quantities "
                    "together with their inputs, e.g. 'in the additional 9 sick days, how many "
                    "days are paid at full salary vs 70% vs unpaid'); (5) prefer 2-5 facets, "
                    f"at most {args.max_facets}; use one facet for a single-detail question."
                )
            ),
            HumanMessage(content=f"Question: {directive}"),
        ]
        try:
            text = await complete_text(
                gateway, prepared, messages, response_format={"type": "json_object"}
            )
        except TypeError:
            text = await complete_text(gateway, prepared, messages)
        facets = _parse_facets(text)[: args.max_facets]
        if not facets:
            raise ValueError("empty facet plan")
    except Exception as exc:
        logger.warning("facet.plan falling back to single facet: %s", type(exc).__name__)
        facets = fallback
        metadata: dict[str, Any] = {"facets": facets, "fallback": True, "error_type": type(exc).__name__}
    else:
        metadata = {"facets": facets, "fallback": False}
    if ctx.facet_tracker is not None:
        try:
            from app.services.agent.facet_tracker import FacetTracker

            ctx.facet_tracker.facets = FacetTracker(facets).facets
        except Exception:
            logger.warning("Failed to seed FacetTracker from facet.plan", exc_info=True)
    return ToolResult(content=json.dumps(facets, ensure_ascii=False), metadata=metadata)


def register_plan_tools(register) -> None:
    register(ToolDefinition(
        name="facet.plan",
        description="Decompose the current directive into atomic sub-questions that must be answered from the project documents. Pipeline-only; never fails the turn (single-facet fallback).",
        args_model=FacetPlanArgs, handler=facet_plan_handler,
        timeout_s=settings.TOOL_TIMEOUT_FACET_PLAN_S, mode=ToolMode.PIPELINE,
        concurrency_safe=False,
        when_to_use="Internal pipeline step at the start of a run to make per-facet retrieval, coverage, and verification possible.",
        input_format='{"directive": "the full user question", "max_facets": 5}',
        guideline="Facets follow the question's own part structure, are written in the question's language, and exclude facts already given in the question (inputs, not facets) and formatting/citation instructions.",
        phase="exploration",
    ))
