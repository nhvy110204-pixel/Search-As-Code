"""sandbox.exec tool: wraps SandboxExecutor (AST validation + runner kept)."""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, Field

from app.config.settings import settings
from app.guardrails.sandbox import SandboxExecutor
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult

logger = logging.getLogger(__name__)


class SandboxExecArgs(BaseModel):
    code: str = Field(min_length=1, description="Complete Python source to execute in the sandbox, using the sdk primitives; write non-evidence outputs under STATE_DIR.")


async def sandbox_exec_handler(ctx: ToolContext, args: SandboxExecArgs) -> ToolResult:
    if not ctx.state_dir or not ctx.task_id:
        return ToolResult(content="sandbox.exec requires state_dir and task_id in tool context.", success=False)
    executor = SandboxExecutor(
        task_id=str(ctx.task_id),
        state_dir=Path(ctx.state_dir),
        evidence_dir=Path(ctx.evidence_dir or ctx.state_dir),
        project_id=str(ctx.project_id) if ctx.project_id else None,
        user_id=str(ctx.user_id) if ctx.user_id else None,
    )
    result = await executor.execute(
        args.code,
        timeout=int(settings.TOOL_TIMEOUT_SANDBOX_S),
        turn_number=max(1, int(ctx.turn_number or 1)),
        cancel_event=ctx.cancellation,
    )
    success = result.returncode == 0
    return ToolResult(
        content=result.stdout or result.stderr or "",
        metadata={
            "stdout": result.stdout, "stderr": result.stderr,
            "returncode": result.returncode,
        },
        success=success,
    )


def register_sandbox_tools(register) -> None:
    register(ToolDefinition(
        name="sandbox.exec",
        description="Execute generated Python in the validated, slot-limited sandbox and return stdout/stderr plus produced files. Escape hatch for work the typed tools cannot express.",
        args_model=SandboxExecArgs, handler=sandbox_exec_handler,
        timeout_s=settings.TOOL_TIMEOUT_SANDBOX_S, mode=ToolMode.MODEL_CALLABLE,
        read_only=False, concurrency_safe=False,
        when_to_use="For calculations, custom data processing, multi-step retrieval code, or deliverable generation that the typed retrieval tools cannot express in one call.",
        input_format="Complete Python source using `from app.sdk import sdk`; inspect retrieved SearchHit objects in the same script and write only non-evidence outputs under STATE_DIR.",
        guideline="Prefer the typed retrieval tools for plain searching. When you do run code: synchronous SDK helpers (document_outline, list_document_summaries, check_facets, read_spill) take NO await; retrieve/fanout/embed/llm calls DO take await. Inspect STDERR and fix the source — never retry identical code.",
        note="open/eval/exec/sys/subprocess and dangerous OS calls are blocked by AST validation; a validation rejection is not a sandbox outage. Never read retrieval-artifact paths directly — call retrieval again instead.",
        phase="expansion",
    ))
