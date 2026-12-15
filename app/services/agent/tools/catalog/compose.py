"""answer.compose_facet: compose exactly one facet from filtered evidence."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config.settings import settings
from app.services.agent.tools.catalog.llm_helpers import resolve_gateway, stream_text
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


_EVIDENCE_DISCIPLINE = (
    "Derived and hypothetical conclusions: when a conclusion is derived from cited premises "
    "or is an explicit hypothetical ('nếu...', 'giả sử...', 'suppose/if ...'), state the "
    "premises with their citations in the same sentence and open with an explicit hypothetical "
    "frame; never present a hypothetical conclusion as a fact stated by the document. "
    "When restating or rephrasing a prior assistant answer, keep the citations that supported "
    "the original claim. A citation marker such as [2] identifies the evidence entry, never "
    "the PDF page number; copy markers exactly. Write article/page numbers as plain text, "
    "never in brackets. Match each claim to the entry whose excerpt shows the same article "
    "and topic, not merely the same page. One factual claim per sentence, citation at the "
    "sentence end; cite BOTH markers when a conclusion combines two excerpts."
)


async def compose_facet_handler(ctx: ToolContext, args: ComposeFacetArgs) -> ToolResult:
    evidence_str = "\n\n".join(
        f"[{e.evidence_index}] Source: {e.title} (Page: {e.page_number})\nContent: {e.content}"
        for e in args.evidence
    )
    gateway, prepared = resolve_gateway(ctx, caller="agent.answer.compose_facet")
    system_prompt = (
        "You are a helpful assistant. Answer ONLY the single facet below, using ONLY the "
        "evidence entries provided. Every factual claim must end with its citation marker "
        "copied exactly from the evidence list (e.g. [1]). Do not invent markers. "
        "If the evidence does not specify the facet, say so in one sentence without a citation. "
        + _EVIDENCE_DISCIPLINE
        + response_language_instruction(args.response_language or "vi")
    )
    if args.feedback:
        system_prompt += f"\nPrevious attempt failed verification: {args.feedback}. Fix it."
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=(
                f"Question: {args.directive}\nFacet to answer: {args.facet}\n\n"
                f"Evidence:\n{evidence_str or '(no evidence)'}"
            )
        ),
    ]
    text = await stream_text(gateway, prepared, messages)
    return ToolResult(
        content=text.strip(),
        metadata={"facet": args.facet, "evidence_indexes": [e.evidence_index for e in args.evidence]},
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
