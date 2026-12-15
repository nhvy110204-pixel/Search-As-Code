"""memory.recall_context tool (planner recall moved behind the registry)."""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from sqlalchemy.orm import Session

from app.repositories.user_preference import UserPreferenceRepository
from app.services.agent.memory_service import MemoryService
from app.services.agent.runtime.db import run_db_task
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult

logger = logging.getLogger(__name__)


class MemoryRecallArgs(BaseModel):
    query: str = Field(default="", description="The current directive, used to rank relevant memories.")


def _load_explicit_preferences(session: Session, user_id: str) -> dict | None:
    pref = UserPreferenceRepository(session).get_by_user_id(user_id)
    if pref is None:
        return None
    return dict(pref.preferences or {})


async def _default_recall(ctx: ToolContext, query: str):
    return await MemoryService.recall_context(
        user_id=ctx.user_id, project_id=ctx.project_id, query=query
    )


async def _default_preferences(ctx: ToolContext) -> dict | None:
    if ctx.user_id is None:
        return None
    return await run_db_task(
        _load_explicit_preferences, str(ctx.user_id),
        operation="memory_tool.explicit_preferences",
    )


def make_memory_tool(recall_fn=None, preferences_fn=None) -> ToolDefinition:
    recall = recall_fn or _default_recall
    prefs = preferences_fn or _default_preferences

    async def _handler(ctx: ToolContext, args: MemoryRecallArgs) -> ToolResult:
        if ctx.user_id is None:
            return ToolResult(content="memory.recall_context requires a user in tool context.", success=False)
        recall_context = await recall(ctx, args.query)
        explicit = await prefs(ctx)
        return ToolResult(
            content="memory recalled",
            metadata={
                "recall_context": recall_context,
                "explicit_preferences": explicit,
                "l1_count": len(getattr(recall_context, "l1_recent", []) or []),
                "l2_count": len(getattr(recall_context, "l2_project", []) or []),
                "l3_count": len(getattr(recall_context, "l3_global", []) or []),
            },
        )

    return ToolDefinition(
        name="memory.recall_context",
        description="Recall the user's layered long-term memory for this run: recent activity (L1), project-scoped facts (L2), global profile (L3), plus explicit preferences.",
        args_model=MemoryRecallArgs, handler=_handler,
        timeout_s=5.0, mode=ToolMode.PIPELINE, concurrency_safe=True,
        when_to_use="When the answer's tone, depth, format, or personalisation can be meaningfully shaped by THIS user, or when the question asks about the user themselves. Skip for pure document facts with no personal element.",
        input_format='{"query": "the current directive"} (user and project scope come from the run context)',
        guideline="Use memory to shape HOW you answer and to answer questions about the user. Explicit preferences are authoritative and win over inferred memory. Do NOT quote memory back as document evidence and never attach [n] citations to memory.",
        note="When the user has no stored memory yet, the recall is simply empty — treat the question as generic.",
        phase="exploration",
    )


def register_memory_tools(register, *, recall_fn=None, preferences_fn=None) -> None:
    register(make_memory_tool(recall_fn=recall_fn, preferences_fn=preferences_fn))
