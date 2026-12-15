"""Document tools: outline + summaries over the SDK low-level functions."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from app.config.settings import settings
from app.sdk.low_level.retrieval import (
    document_outline,
    list_document_summaries,
    sdk_task_context,
)
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult

logger = logging.getLogger(__name__)


class DocumentOutlineArgs(BaseModel):
    document_id: str | None = Field(default=None, description="Optional single document to outline; omit for every document in the project.")
    limit: int = Field(default=200, ge=1, le=1000, description="Maximum headings to return per document (1-1000).")
    project_id: str | None = None  # ignored; scope comes from ToolContext


class DocumentSummariesArgs(BaseModel):
    project_id: str | None = None  # ignored; scope comes from ToolContext


def _in_context(ctx: ToolContext, fn: Any, *a: Any, **kw: Any) -> Any:
    with sdk_task_context(
        task_id=str(ctx.task_id or ctx.run_id or ""),
        user_id=str(ctx.user_id or ""),
        project_id=str(ctx.project_id or ""),
        turn_number=max(1, int(ctx.turn_number or 1)),
        evidence_dir=ctx.evidence_dir or ctx.state_dir or None,
        state_dir=ctx.state_dir or None,
    ):
        return fn(*a, **kw)


async def document_outline_handler(ctx: ToolContext, args: DocumentOutlineArgs) -> ToolResult:
    if ctx.project_id is None:
        return ToolResult(content="document.outline requires a project in tool context.", success=False)
    outlines = await asyncio.to_thread(
        _in_context, ctx, document_outline, args.document_id, args.limit
    )
    return ToolResult(
        content=json.dumps(outlines, ensure_ascii=False)[:8000],
        metadata={"outlines": outlines},
    )


async def document_summaries_handler(ctx: ToolContext, args: DocumentSummariesArgs) -> ToolResult:
    if ctx.project_id is None:
        return ToolResult(content="document.summaries requires a project in tool context.", success=False)
    summaries = await asyncio.to_thread(_in_context, ctx, list_document_summaries)
    return ToolResult(
        content=json.dumps(summaries, ensure_ascii=False)[:8000],
        metadata={"summaries": summaries},
    )


def register_document_tools(register) -> None:
    register(ToolDefinition(
        name="document.outline",
        description="Return the deterministic heading outline of the project's documents: one entry per document with its headings (title, level, page_number, chunk_id).",
        args_model=DocumentOutlineArgs, handler=document_outline_handler,
        timeout_s=settings.TOOL_TIMEOUT_OUTLINE_S, mode=ToolMode.MODEL_CALLABLE,
        concurrency_safe=True,
        when_to_use="Use FIRST for whole-document, counting, listing, table-of-contents, or 'is X present' questions.",
        input_format='{"document_id": "optional single document", "limit": 200}',
        guideline="Ground counts and lists in these headings, never in top-k vector hits: vector search alone never proves a total or an absence. If the outline has no headings, say so instead of inferring structure.",
        note="Result is a per-document list; read headings via outline[i]['headings'] — top-level entries have no 'level'. In sandbox code: `sdk.document_outline()` (synchronous, no await).",
        phase="exploration",
    ))
    register(ToolDefinition(
        name="document.summaries",
        description="Return generated per-document summaries with their freshness status for the current project.",
        args_model=DocumentSummariesArgs, handler=document_summaries_handler,
        timeout_s=10.0, mode=ToolMode.PIPELINE, concurrency_safe=True,
        when_to_use="Use only to plan a chunk search for broad overview questions, or to scope retrieval to one clearly targeted document.",
        input_format="No parameters (project scope comes from the run context).",
        guideline="Use a summary to form a query or pick a document_id, then retrieve real chunks for evidence.",
        note="A summary is never citation evidence: final claims must cite retrieved chunks, not summaries. In sandbox code: `sdk.list_document_summaries()` (synchronous).",
        phase="exploration",
    ))
