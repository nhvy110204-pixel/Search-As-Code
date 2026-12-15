"""Retrieval tools wrapping the SDK low-level functions (one source of truth)."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from app.config.settings import settings
from app.sdk.low_level.retrieval import (
    fanout_detailed,
    retrieve,
    sdk_task_context,
)
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult

logger = logging.getLogger(__name__)


class RetrievalQueryArgs(BaseModel):
    query: str = Field(min_length=1, description="One natural-language search query, preferably a concise topic phrase from the question.")
    source: str = Field(default="index", description="Retrieval source index; keep the default unless you know a specialised index.")
    limit: int = Field(default=10, ge=1, le=100, description="Maximum hits to return (1-100).")
    filters: dict[str, Any] | None = Field(default=None, description="Optional typed filters (document_id, asset_type, page_number); project scope is always forced server-side.")
    # Accepted for schema compatibility but ALWAYS replaced by the project
    # from ToolContext at execution time (server-side scope, plan §3.1).
    project_id: str | None = None


class RetrievalFanoutArgs(BaseModel):
    base_query: str = Field(min_length=1, description="The core query every variant builds on.")
    variants: list[str] = Field(min_length=1, description="One concise variant per independently answerable subtopic; do not add variants for citation or formatting instructions.")
    concurrency: int | None = None
    timeout_s: float | None = None
    limit_per_variant: int | None = None
    top_k: int | None = None
    project_id: str | None = None


def _task_context(ctx: ToolContext):
    return sdk_task_context(
        task_id=str(ctx.task_id or ctx.run_id or ""),
        user_id=str(ctx.user_id or ""),
        project_id=str(ctx.project_id or ""),
        turn_number=max(1, int(ctx.turn_number or 1)),
        evidence_dir=ctx.evidence_dir or ctx.state_dir or None,
        state_dir=ctx.state_dir or None,
    )


def _hits_to_content(hits: list[Any]) -> str:
    lines: list[str] = []
    for hit in hits:
        meta = hit.metadata if hasattr(hit, "metadata") else {}
        lines.append(
            f"- chunk_id={meta.get('chunk_id')} document={getattr(hit, 'title', '')} "
            f"page={meta.get('page_number')} score={getattr(hit, 'score', '')}: "
            f"{str(getattr(hit, 'content', ''))[:400]}"
        )
    return "\n".join(lines)


async def retrieval_query_handler(ctx: ToolContext, args: RetrievalQueryArgs) -> ToolResult:
    if ctx.project_id is None:
        return ToolResult(content="retrieval.query requires a project in tool context.", success=False)
    with _task_context(ctx):
        hits = await retrieve(
            query=args.query, source=args.source, limit=args.limit, filters=args.filters
        )
    sources = [hit.model_dump(mode="json") for hit in hits]
    return ToolResult(
        content=_hits_to_content(hits), sources=sources,
        metadata={"hits": hits, "count": len(hits), "project_id": str(ctx.project_id)},
    )


async def retrieval_fanout_handler(ctx: ToolContext, args: RetrievalFanoutArgs) -> ToolResult:
    if ctx.project_id is None:
        return ToolResult(content="retrieval.fanout requires a project in tool context.", success=False)

    async def _run() -> Any:
        with _task_context(ctx):
            return await fanout_detailed(
                base_query=args.base_query,
                variants=args.variants,
                concurrency=args.concurrency,
                timeout_s=args.timeout_s,
                limit_per_variant=args.limit_per_variant,
                top_k=args.top_k,
            )

    outcome = await _run()
    hits = list(outcome.hits)
    sources = [hit.model_dump(mode="json") for hit in hits]
    return ToolResult(
        content=_hits_to_content(hits), sources=sources,
        metadata={
            "hits": hits, "count": len(hits), "degraded": outcome.degraded,
            "status": outcome.status, "variant_status": outcome.variant_status,
            "project_id": str(ctx.project_id),
        },
    )


def register_retrieval_tools(register) -> None:
    register(ToolDefinition(
        name="retrieval.query",
        description="Retrieve the most relevant chunks for one query from the current project's documents. Returns ranked hits with document, page, and score.",
        args_model=RetrievalQueryArgs, handler=retrieval_query_handler,
        timeout_s=settings.TOOL_TIMEOUT_RETRIEVAL_S, mode=ToolMode.MODEL_CALLABLE,
        concurrency_safe=True,
        when_to_use="Use for a single focused fact, definition, or figure likely covered by one passage.",
        input_format='{"query": "concise topic phrase from the question", "limit": 10}',
        guideline="Inspect each hit's content before treating it as support; a nearby topic or weak score is not evidence. Search in the documents' language too when the question language differs.",
        note="Project scope is forced server-side from the run context; any project you pass is ignored. In sandbox code this is `await sdk.retrieve(...)`.",
        phase="exploration",
    ))
    register(ToolDefinition(
        name="retrieval.fanout",
        description="Run several query variants in parallel and return merged, deduplicated hits plus a degraded flag when any variant failed or timed out.",
        args_model=RetrievalFanoutArgs, handler=retrieval_fanout_handler,
        timeout_s=settings.TOOL_TIMEOUT_RETRIEVAL_S + 15.0, mode=ToolMode.MODEL_CALLABLE,
        concurrency_safe=True,
        when_to_use="Use for multi-part, comparison, or list questions whose subtopics should be searched independently in one round.",
        input_format='{"base_query": "...", "variants": ["one concise variant per subtopic"]}',
        guideline="One variant per independently answerable factual subtopic (about four for a four-part question). Never create variants from instructions about citation format, answer order, or missing-evidence wording. Treat degraded results as partial evidence, not complete coverage.",
        note="In sandbox code this is `await sdk.fanout(base_query, variants=[...], concurrency=4)`. Hits are SearchHit objects: use hit.score/hit.title/hit.content attributes, not dict keys.",
        phase="exploration",
    ))
