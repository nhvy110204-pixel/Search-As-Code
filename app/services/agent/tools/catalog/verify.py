"""citation.verify_facet: deterministic narrowing + LLM verifier, fail-open."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config.settings import settings
from app.services.agent.steps.citation_support import _uncited_factual_sentences
from app.services.agent.tools.catalog.compose import EvidenceEntry
from app.services.agent.tools.catalog.llm_helpers import resolve_gateway
from app.services.agent.prompts import load_prompt
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult

logger = logging.getLogger(__name__)

_MARKER = re.compile(r"\[(\d+)\]")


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


class VerifyFacetArgs(BaseModel):
    facet: str = Field(min_length=1, description="The facet the draft segment claims to answer.")
    draft: str = Field(default="", description="The composed answer segment to verify.")
    evidence: list[EvidenceEntry] = Field(default_factory=list, description="Evidence entries the facet is allowed to cite, with their public citation indexes.")


async def verify_facet_handler(ctx: ToolContext, args: VerifyFacetArgs) -> ToolResult:
    reasons: list[str] = []
    allowed = {e.evidence_index for e in args.evidence}
    markers = [int(m) for m in _MARKER.findall(args.draft or "")]
    invalid = sorted({m for m in markers if m not in allowed})
    if invalid:
        reasons.append(f"citation markers not in facet evidence: {invalid}")
    uncited = _uncited_factual_sentences(args.draft or "")
    # A segment that explicitly says the evidence does not specify the facet
    # is a legitimate missing-evidence segment, not an uncited claim.
    lowered = (args.draft or "").casefold()
    is_missing_segment = "chưa nêu trong đoạn trích" in lowered or "not specified in the retrieved" in lowered
    if uncited and not is_missing_segment and markers:
        reasons.append(f"uncited factual sentences: {[c[:120] for c in uncited[:3]]}")
    if reasons:
        return ToolResult(
            content=args.draft,
            metadata={"facet": args.facet, "verdict": "unsupported", "reasons": reasons},
        )
    if not markers:
        verdict = "missing_evidence" if is_missing_segment else "unsupported"
        if not is_missing_segment:
            reasons.append("draft contains no citation markers")
        return ToolResult(
            content=args.draft,
            metadata={"facet": args.facet, "verdict": verdict, "reasons": reasons},
        )
    # LLM verifier, narrowed to this facet + its cited excerpts. Fail-open
    # on infrastructure errors, exactly like the current citation validator.
    input_tokens = output_tokens = cached_tokens = 0
    try:
        cited = [e for e in args.evidence if e.evidence_index in set(markers)]
        excerpt = "\n\n".join(
            f"[{e.evidence_index}] {e.content[:1500]}" for e in cited
        )
        gateway, prepared = resolve_gateway(ctx, caller="agent.citation.verify_facet")
        result = await gateway.complete(prepared, [
            SystemMessage(content=(
                load_prompt("verify_facet_system.txt")
            )),
            HumanMessage(content=f"Facet: {args.facet}\nSegment: {args.draft}\nExcerpts:\n{excerpt}"),
        ])
        text = str(getattr(result, "content", "") or "")
        input_tokens, output_tokens, cached_tokens = _usage_tokens(result)
        match = re.search(r"\{.*\}", text or "", re.DOTALL)
        payload = json.loads(match.group(0)) if match else {}
        if payload.get("supported") is False:
            reasons.append(str(payload.get("reason") or "LLM verifier: unsupported"))
            return ToolResult(
                content=args.draft,
                metadata={"facet": args.facet, "verdict": "unsupported", "reasons": reasons},
                input_tokens=input_tokens, output_tokens=output_tokens,
                cached_tokens=cached_tokens,
            )
    except Exception as exc:
        logger.warning("citation.verify_facet LLM verifier unavailable (fail-open): %s", type(exc).__name__)
    return ToolResult(
        content=args.draft,
        metadata={"facet": args.facet, "verdict": "supported", "reasons": reasons},
        input_tokens=input_tokens, output_tokens=output_tokens,
        cached_tokens=cached_tokens,
    )


def register_verify_tools(register) -> None:
    register(ToolDefinition(
        name="citation.verify_facet",
        description="Verify one facet segment against its excerpts: deterministic marker/claim checks plus a narrowed LLM entailment verifier (fail-open on infrastructure errors). Returns a supported/unsupported verdict with reasons.",
        args_model=VerifyFacetArgs, handler=verify_facet_handler,
        timeout_s=settings.TOOL_TIMEOUT_VERIFY_S, mode=ToolMode.PIPELINE,
        concurrency_safe=True,
        when_to_use="Internal pipeline step immediately after composing a facet segment, before assembly.",
        input_format='{"facet": "...", "draft": "...", "evidence": [{"evidence_index": 1, "content": "..."}]}',
        guideline="Derived conclusions count as supported when every input number/condition is in the cited excerpt; explicitly framed hypotheticals are judged by their cited premises. Markers outside the facet's evidence are always rejected.",
        phase="verification",
    ))
