"""spill.read tool over ``read_spill_slice`` (scoped to the run state dir)."""

from __future__ import annotations

import asyncio
import logging

from pydantic import BaseModel, Field

from app.sdk.low_level.spill import READ_MAX_CHARS, read_spill_slice, spill_dir_for
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult

logger = logging.getLogger(__name__)


class SpillReadArgs(BaseModel):
    locator: str = Field(min_length=1, description="The spill locator exactly as returned in the earlier truncated observation.")
    offset_chars: int = Field(default=0, ge=0, description="Character offset to start reading from.")
    limit_chars: int = Field(default=READ_MAX_CHARS, ge=1, le=READ_MAX_CHARS, description=f"Maximum characters to return (hard cap {READ_MAX_CHARS}).")


async def spill_read_handler(ctx: ToolContext, args: SpillReadArgs) -> ToolResult:
    if not ctx.state_dir:
        return ToolResult(content="spill.read requires a run state dir in tool context.", success=False)
    result = await asyncio.to_thread(
        read_spill_slice,
        spill_dir_for(ctx.state_dir),
        args.locator,
        args.offset_chars,
        args.limit_chars,
    )
    return ToolResult(content=str(result.get("text") or ""), metadata={"spill": result})


def register_spill_tools(register) -> None:
    register(ToolDefinition(
        name="spill.read",
        description="Read a bounded slice of sandbox output that was spilled to disk earlier in this run because it exceeded the inline limit. Returns the requested character slice plus total length.",
        args_model=SpillReadArgs, handler=spill_read_handler,
        timeout_s=5.0, mode=ToolMode.MODEL_CALLABLE, concurrency_safe=True,
        when_to_use="Only when an earlier observation says its output was spilled and you need content beyond the head/tail preview it showed.",
        input_format='{"locator": "spill_...txt", "offset_chars": 0, "limit_chars": 8000}',
        guideline="Page through with increasing offset values; do not re-run the producing code just to see the full output again.",
        note="Locators are valid only within the run that created them and cannot address other runs' files. In sandbox code: `sdk.read_spill(locator, ...)` (synchronous, no await).",
        phase="expansion",
    ))
