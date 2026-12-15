"""facets.check tool over ``sdk.utils.check_facets``."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from app.sdk.utils import check_facets
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult

logger = logging.getLogger(__name__)


class FacetsCheckArgs(BaseModel):
    facets: list[str] = Field(default_factory=list, description="The question's subtopics, one concise facet text per subtopic.")
    hits: list[dict[str, Any]] = Field(default_factory=list, description="Retrieved hits to check coverage against.")


async def facets_check_handler(ctx: ToolContext, args: FacetsCheckArgs) -> ToolResult:
    result = check_facets(list(args.facets), list(args.hits))
    if ctx.facet_tracker is not None:
        try:
            ctx.facet_tracker.update_coverage(result)
        except Exception:
            logger.warning("FacetTracker coverage update failed", exc_info=True)
    return ToolResult(content=str(result), metadata={"check": result, "coverage": result.get("coverage")})


def register_facets_tools(register) -> None:
    register(ToolDefinition(
        name="facets.check",
        description="Deterministically check which question facets are covered by retrieved hits. Returns coverage plus per-facet covered/missing terms with supporting chunk ids.",
        args_model=FacetsCheckArgs, handler=facets_check_handler,
        timeout_s=5.0, mode=ToolMode.MODEL_CALLABLE, concurrency_safe=True,
        when_to_use="Use after retrieval on multi-facet questions, before writing any completion signal.",
        input_format='{"facets": ["facet text", ...], "hits": [...]}',
        guideline="Report the returned coverage value in the completion signal; never assert 1.0 without checking. A facet counts as covered only when all its significant terms appear in a single hit.",
        note="Result keys are `coverage`, `covered`, `missing`, `facets` — there is no `coverage_score` key. In sandbox code: `sdk.check_facets(...)` (synchronous, no await).",
        phase="expansion",
    ))
