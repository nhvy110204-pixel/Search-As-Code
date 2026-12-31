from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config.settings import settings
from app.services.agent.tools.catalog.llm_helpers import resolve_gateway
from app.services.agent.prompts import load_prompt
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult
from app.shared.language import response_language_instruction

logger = logging.getLogger(__name__)


class EvidenceEntry(BaseModel):
    evidence_index: int
    title: str = "Document"
    page_number: int | None = None
    content: str = ""


class ComposeFacetArgs(BaseModel):
    facet: str = Field(min_length=1, description="The single sub-question this segment must answer.")
    directive: str = Field(default="", description="The full original directive, for context only.")
    evidence: list[EvidenceEntry] = Field(default_factory=list, description="Filtered evidence entries for this facet, each with its public citation index.")
    response_language: str = Field(default="vi", description="Language code for the segment (vi/en/...).")
    feedback: str = Field(default="", description="Previous verification feedback to address when recomposing a rejected segment.")
    instruction: str = Field(default="", description="Optional formatting instruction from the user-selected command (slice G registry template); injected as its own prompt section without overriding citation rules.")
    session_plan_context: str = Field(default="", description="Snapshot of the current session plan document, when the session has one; context for discussing the plan, not evidence.")


_EVIDENCE_DISCIPLINE = (
    load_prompt("compose_discipline.txt")
)


def _usage_tokens(source: Any) -> tuple[int, int, int]:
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


async def compose_facet_handler(ctx: ToolContext, args: ComposeFacetArgs) -> ToolResult:
    evidence_str = "\n\n".join(
        f"[{e.evidence_index}] Source: {e.title} (Page: {e.page_number})\nContent: {e.content}"
        for e in args.evidence
    )
    gateway, prepared = resolve_gateway(ctx, caller="agent.answer.compose_facet")
    system_prompt = (
        load_prompt("compose_system.txt")
        + _EVIDENCE_DISCIPLINE
        + response_language_instruction(args.response_language or "vi")
    )
    if args.instruction and args.instruction.strip():
        system_prompt += (
            f"\nYêu cầu định dạng từ lệnh người dùng: {args.instruction.strip()}\n"
        )
    if args.feedback:
        system_prompt += f"\nPrevious attempt failed verification: {args.feedback}. Fix it."
    if args.session_plan_context and args.session_plan_context.strip():
        system_prompt += (
            "\nCurrent session plan (context for discussing the plan, not "
            f"independent evidence; execute only when its status is approved):\n{args.session_plan_context.strip()}\n"
        )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=(
                f"Question: {args.directive}\nFacet to answer: {args.facet}\n\n"
                f"Evidence:\n{evidence_str or '(no evidence)'}"
            )
        ),
    ]
    parts: list[str] = []
    input_tokens = output_tokens = cached_tokens = 0
    async for chunk in gateway.stream(prepared, messages):
        delta = getattr(chunk, "delta_text", "")
        if delta:
            parts.append(delta)
        chunk_tokens = _usage_tokens(chunk)
        if chunk_tokens != (0, 0, 0):
            input_tokens, output_tokens, cached_tokens = chunk_tokens
    return ToolResult(
        content="".join(parts).strip(),
        metadata={"facet": args.facet, "evidence_indexes": [e.evidence_index for e in args.evidence]},
        input_tokens=input_tokens, output_tokens=output_tokens,
        cached_tokens=cached_tokens,
    )


def register_compose_tools(register) -> None:
    register(ToolDefinition(
        name="answer.compose_facet",
        description="Compose the answer segment for exactly one facet from its filtered evidence entries, citing every factual claim with the evidence index that supports it.",
        args_model=ComposeFacetArgs, handler=compose_facet_handler,
        timeout_s=settings.TOOL_TIMEOUT_COMPOSE_S, mode=ToolMode.PIPELINE,
        concurrency_safe=True,
        when_to_use="Internal pipeline step: one call per facet during synthesis, never for the whole answer at once.",
        input_format='{"facet": "...", "directive": "...", "evidence": [{"evidence_index": 1, "content": "..."}]}',
        guideline="One factual claim per sentence, citation at the sentence end. Derived conclusions combine their premise citations in the same sentence; hypothetical conclusions must open with an explicit frame and restate their premises with citations.",
        phase="synthesis",
    ))
