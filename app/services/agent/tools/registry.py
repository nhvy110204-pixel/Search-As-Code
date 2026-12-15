"""AgentToolRegistry: register / mount-check / execute / batch (§3.2, §3.5).

Execution chain per call: strip ``_``-prefixed model keys -> mount check ->
args validation -> declared timeout -> handler -> post-process (token
budget cut, spill of oversized text, evidence registration) -> audit
start/settle. Business failures return ``ToolResult(success=False)``;
``LLMError`` (infrastructure) propagates so the loop keeps its existing
recoverable/terminal mapping.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from app.config.settings import settings
from app.core.llm.types import LLMError
from app.core.llm.usage_tracking import get_token_usage_collector, token_node
from app.core.utils import count_tokens
from app.services.agent.tool_call_audit import ToolCallAuditService
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolResult
from app.services.agent.tools.mount import ToolMountFlags, compose_enabled_tools

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolCallRequest:
    name: str
    args: Any = None


def _strip_private_keys(raw: Any) -> dict[str, Any]:
    if isinstance(raw, BaseModel):
        raw = raw.model_dump(mode="json")
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return {str(k): v for k, v in raw.items() if not str(k).startswith("_")}
    return {"value": raw}


def _args_summary(raw: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in list(raw.items())[:20]:
        if isinstance(value, str):
            summary[key] = value[:300]
        elif isinstance(value, (int, float, bool)) or value is None:
            summary[key] = value
        elif isinstance(value, list):
            summary[key] = [str(v)[:120] for v in value[:10]]
        elif isinstance(value, dict):
            summary[key] = {str(k)[:80]: str(v)[:120] for k, v in list(value.items())[:10]}
        else:
            summary[key] = str(value)[:300]
    return summary


def _normalize_key(name: str, raw_args: dict[str, Any]) -> str:
    try:
        return name + "|" + json.dumps(raw_args, sort_keys=True, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        return name + "|" + repr(raw_args)


class AgentToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._wire_aliases: dict[str, str] = {}

    # -- registration --------------------------------------------------------
    def register(self, definition: ToolDefinition) -> ToolDefinition:
        self._tools[definition.name] = definition
        if definition.wire_name != definition.name:
            self._wire_aliases[definition.wire_name] = definition.name
        return definition

    def get(self, name: str) -> ToolDefinition | None:
        direct = self._tools.get(name)
        if direct is not None:
            return direct
        canonical = self._wire_aliases.get(name)
        return self._tools.get(canonical) if canonical else None

    def list_tools(self) -> list[ToolDefinition]:
        return list(self._tools.values())

    # -- prompt rendering (DeepTutor ToolPromptComposer shape) -----------------
    _PHASE_ORDER = ("exploration", "expansion", "synthesis", "verification", "other")
    _PHASE_LABELS = {
        "exploration": "Phase 1: Exploration",
        "expansion": "Phase 2: Expansion",
        "synthesis": "Phase 3: Synthesis",
        "verification": "Phase 4: Verification",
        "other": "Other Tools",
    }

    def prompt_hints_text(self, names: list[str] | None = None) -> str:
        """Render model-facing tool guidance grouped by phase.

        Mirrors DeepTutor's phased composer: one bullet per tool with its
        one-sentence description, then indented When-to-use/Input lines and
        an optional guideline/note, so the model knows *whether* and *how*
        to call each tool — not just that it exists. Tools without a
        description are skipped (never emit empty bullets).
        """
        selected = [
            self._tools[name]
            for name in (names or [])
            if name in self._tools and self._tools[name].description
        ] if names is not None else [
            d for d in self._tools.values() if d.description
        ]
        grouped: dict[str, list[str]] = {p: [] for p in self._PHASE_ORDER}
        for definition in selected:
            lines = [f"- `{definition.name}` — {definition.description}"]
            if definition.when_to_use:
                lines.append(f"    When to use: {definition.when_to_use}")
            if definition.input_format:
                lines.append(f"    Input: {definition.input_format}")
            if definition.guideline:
                lines.append(f"    Guideline: {definition.guideline}")
            if definition.note:
                lines.append(f"    Note: {definition.note}")
            phase = definition.phase if definition.phase in grouped else "other"
            grouped[phase].append("\n".join(lines))
        sections: list[str] = []
        for phase in self._PHASE_ORDER:
            items = grouped[phase]
            if items:
                sections.append(f"**{self._PHASE_LABELS[phase]}**\n" + "\n".join(items))
        return "\n\n".join(sections)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    # -- mount policy --------------------------------------------------------
    @staticmethod
    def compose_enabled_tools(flags: ToolMountFlags) -> list[str]:
        return compose_enabled_tools(flags)

    # -- audit helpers ---------------------------------------------------------
    async def _audit_start(
        self,
        ctx: ToolContext,
        name: str,
        definition: ToolDefinition | None,
        raw_args: dict[str, Any],
        *,
        batch_id: Any = None,
        call_index: int | None = None,
    ) -> Any:
        return await ToolCallAuditService.record_start(
            tool_name=name,
            tool_mode=str(definition.mode.value if definition else "pipeline"),
            run_id=ctx.run_id,
            task_id=ctx.task_id,
            user_id=ctx.user_id,
            project_id=ctx.project_id,
            batch_id=batch_id,
            call_index=call_index,
            args_summary=_args_summary(raw_args),
        )

    async def _audit_settle(
        self,
        call_id: Any,
        *,
        status: str,
        started: float,
        result: ToolResult | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> None:
        duration_ms = int((time.perf_counter() - started) * 1000)
        summary: dict[str, Any] = {}
        if result is not None:
            summary = {
                "success": result.success,
                "sources": len(result.sources or []),
                "metadata": {
                    str(k)[:80]: (str(v)[:200] if not isinstance(v, (int, float, bool)) else v)
                    for k, v in list((result.metadata or {}).items())[:10]
                },
            }
        await ToolCallAuditService.settle(
            call_id,
            status=status,
            duration_ms=duration_ms,
            error_type=error_type,
            error_message=error_message,
            result_summary=summary,
            input_tokens=result.input_tokens if result is not None else None,
            output_tokens=result.output_tokens if result is not None else None,
            cached_tokens=result.cached_tokens if result is not None else None,
        )

    async def _audit_skipped(
        self,
        ctx: ToolContext,
        name: str,
        raw_args: dict[str, Any],
        *,
        batch_id: Any,
        call_index: int,
        reason: str,
    ) -> None:
        started = time.perf_counter()
        definition = self.get(name)
        call_id = await self._audit_start(
            ctx, definition.name if definition is not None else name, definition,
            raw_args, batch_id=batch_id, call_index=call_index,
        )
        await self._audit_settle(
            call_id,
            status="skipped",
            started=started,
            error_type="Skipped",
            error_message=reason,
        )

    # -- single execution ------------------------------------------------------
    async def execute(
        self,
        name: str,
        ctx: ToolContext,
        args: Any = None,
        *,
        batch_id: Any = None,
        call_index: int | None = None,
        _defer_evidence_registration: bool = False,
    ) -> ToolResult:
        started = time.perf_counter()
        raw_args = _strip_private_keys(args)
        definition = self.get(name)
        canonical_name = definition.name if definition is not None else name
        call_id = await self._audit_start(
            ctx, canonical_name, definition, raw_args, batch_id=batch_id, call_index=call_index
        )

        async def _fail(
            message: str, *, status: str = "failed", error_type: str = "ToolError"
        ) -> ToolResult:
            if ctx.budget_limit is not None:
                pass  # failed calls still settle below; budget checked pre-run
            result = ToolResult(content=message, success=False, metadata={"error_type": error_type})
            await self._audit_settle(
                call_id, status=status, started=started, result=result,
                error_type=error_type, error_message=message,
            )
            return result

        if definition is None:
            return await _fail(
                f"Unknown tool {name!r}. Available tools: {sorted(self._tools)}",
                status="blocked", error_type="UnknownTool",
            )
        if ctx.mounted_tools is not None and canonical_name not in ctx.mounted_tools:
            return await _fail(
                f"Tool {name!r} is not mounted for this turn.",
                status="blocked", error_type="NotMounted",
            )
        if ctx.budget_limit is not None and ctx.budget_used + definition.budget_cost > ctx.budget_limit:
            return await _fail(
                f"Tool call budget exhausted for this run (limit {ctx.budget_limit}).",
                status="blocked", error_type="BudgetExhausted",
            )
        try:
            validated = definition.args_model.model_validate(raw_args)
        except ValidationError as exc:
            return await _fail(
                f"Invalid arguments for {name}: {exc.errors()[:3]}. "
                "Fix the arguments and call again.",
                status="failed", error_type="ValidationError",
            )
        ctx.budget_used += definition.budget_cost
        _usage_before = None
        _collector = get_token_usage_collector()
        if _collector is not None and batch_id is None:
            _usage_before = _collector.snapshot()
        try:
            with token_node(f"tool:{canonical_name}"):
                if inspect.iscoroutinefunction(definition.handler):
                    result = await asyncio.wait_for(
                        definition.handler(ctx, validated), timeout=definition.timeout_s
                    )
                else:
                    # Sync handlers (blocking DB/file work) run off the event loop.
                    def _run_sync() -> Any:
                        return definition.handler(ctx, validated)

                    result = await asyncio.wait_for(
                        asyncio.to_thread(_run_sync), timeout=definition.timeout_s
                    )
                    if inspect.isawaitable(result):
                        result = await result
        except asyncio.TimeoutError:
            return await _fail(
                f"Tool {name} timed out after {definition.timeout_s}s.",
                status="failed", error_type="TimeoutError",
            )
        except LLMError:
            # Infrastructure: settle, then propagate for loop mapping (§3.1).
            await self._audit_settle(
                call_id, status="failed", started=started,
                error_type="LLMError", error_message="LLM infrastructure error",
            )
            raise
        except Exception as exc:
            return await _fail(
                f"Tool {name} failed: {type(exc).__name__}: {exc}"[:800],
                status="failed", error_type=type(exc).__name__,
            )
        if not isinstance(result, ToolResult):
            result = ToolResult(content=result)
        # Attribute gateway usage recorded during the handler (embeddings,
        # internal LLM calls) to this tool's audit row when the handler did
        # not report its own usage. Single (non-batch) calls only: parallel
        # batch members share the collector and deltas would cross-attribute.
        if (
            _usage_before is not None
            and _collector is not None
            and not (result.input_tokens or result.output_tokens or result.cached_tokens)
        ):
            _after = _collector.snapshot()
            result.input_tokens = max(0, _after[0] - _usage_before[0])
            result.output_tokens = max(0, _after[1] - _usage_before[1])
            result.cached_tokens = max(0, _after[2] - _usage_before[2])
        if not _defer_evidence_registration:
            result = self._register_evidence(ctx, result)
        result = await self._post_process(ctx, definition, result)
        await self._audit_settle(
            call_id,
            status="completed" if result.success else "failed",
            started=started,
            result=result,
            error_type=None if result.success else str(result.metadata.get("error_type") or "ToolError"),
            error_message=None if result.success else str(result.content)[:500],
        )
        return result

    def _register_evidence(self, ctx: ToolContext, result: ToolResult) -> ToolResult:
        registry = ctx.evidence_registry
        if registry is None or not result.sources:
            return result
        registered = registry.register_hits(list(result.sources))
        result = ToolResult(
            content=result.content,
            sources=registered,
            metadata=dict(result.metadata),
            success=result.success,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cached_tokens=result.cached_tokens,
        )
        result.metadata.setdefault("evidence_indexes", [r.get("evidence_index") for r in registered])
        return result

    async def _post_process(
        self, ctx: ToolContext, definition: ToolDefinition, result: ToolResult
    ) -> ToolResult:
        content = result.content
        max_tokens = definition.max_output_tokens or settings.TOOL_OUTPUT_MAX_TOKENS
        if isinstance(content, str) and content:
            tokens = await asyncio.to_thread(count_tokens, content)
            if max_tokens and tokens > max_tokens:
                # Spill oversized text (harness spill-policy as post-process),
                # then cut what stays inline to the token budget.
                logger.info(
                    "Tool output exceeds token budget tool=%s tokens=%s max=%s",
                    definition.name, tokens, max_tokens,
                )
                if ctx.state_dir:
                    try:
                        from app.services.agent.runtime.spill import SpillStore

                        ref = await asyncio.to_thread(
                            lambda: SpillStore(ctx.state_dir).store(content)
                        )
                        if ref is not None:
                            result.metadata["spill_locator"] = ref.locator
                            result.metadata["spill_total_chars"] = ref.total_chars
                    except Exception:
                        logger.warning("Failed to spill tool output tool=%s", definition.name, exc_info=True)
                # Char-bounded cut approximating the token budget.
                limit_chars = max(500, max_tokens * 4)
                if len(content) > limit_chars:
                    content = content[:limit_chars] + "\n...[truncated by tool token budget]"
                    if result.metadata.get("spill_locator"):
                        content += f"\n[full output spilled: {result.metadata['spill_locator']}]"
                    result = ToolResult(
                        content=content, sources=result.sources,
                        metadata=result.metadata, success=result.success,
                        input_tokens=result.input_tokens,
                        output_tokens=result.output_tokens,
                        cached_tokens=result.cached_tokens,
                    )
        return result

    # -- batch execution (§3.5) ------------------------------------------------
    async def execute_batch(
        self,
        calls: list[ToolCallRequest],
        ctx: ToolContext,
        *,
        max_parallel: int | None = None,
        max_calls_per_step: int | None = None,
    ) -> list[ToolResult]:
        """Execute a đợt of calls: safe groups in a bounded pool, barriers
        flush the pool, duplicates collapse to stubs, excess calls stubbed,
        results committed in call order with deterministic evidence numbering."""
        batch_id = uuid.uuid4()
        parallel_cap = max(1, int(max_parallel or settings.TOOL_MAX_PARALLEL_CALLS or 8))
        per_step_cap = max(1, int(max_calls_per_step or settings.TOOL_CALLS_PER_STEP_MAX or 12))
        semaphore = asyncio.Semaphore(parallel_cap)
        results: list[ToolResult | None] = [None] * len(calls)
        seen: dict[str, int] = {}
        index = 0
        while index < len(calls):
            if ctx.is_cancelled():
                # Drain: everything not yet started becomes a skipped stub.
                for rest in range(index, len(calls)):
                    raw = _strip_private_keys(calls[rest].args)
                    await self._audit_skipped(
                        ctx, calls[rest].name, raw, batch_id=batch_id,
                        call_index=rest, reason="cancelled before execution",
                    )
                    results[rest] = ToolResult(
                        content="Call skipped: run cancelled before execution.",
                        success=False,
                        metadata={"skipped": True, "reason": "cancelled"},
                    )
                break
            # Build the next group of consecutive concurrency-safe calls.
            group: list[int] = []
            probe = index
            while probe < len(calls):
                if probe >= per_step_cap:
                    break
                definition = self._tools.get(calls[probe].name)
                raw = _strip_private_keys(calls[probe].args)
                if definition is None or not definition.is_concurrency_safe(raw):
                    break
                group.append(probe)
                probe += 1
            if group:
                await self._run_parallel_group(
                    calls, ctx, group, results, seen,
                    batch_id=batch_id, semaphore=semaphore, per_step_cap=per_step_cap,
                )
                index = group[-1] + 1
                continue
            # Barrier (or unknown/excess) call: runs alone, in order.
            call_index = index
            if call_index >= per_step_cap:
                raw = _strip_private_keys(calls[call_index].args)
                await self._audit_skipped(
                    ctx, calls[call_index].name, raw, batch_id=batch_id,
                    call_index=call_index, reason="exceeds TOOL_CALLS_PER_STEP_MAX",
                )
                results[call_index] = ToolResult(
                    content="Call skipped: per-step call limit reached; call again next step.",
                    success=False, metadata={"skipped": True, "reason": "per_step_limit"},
                )
                index += 1
                continue
            raw = _strip_private_keys(calls[call_index].args)
            key = _normalize_key(calls[call_index].name, raw)
            if key in seen:
                await self._audit_skipped(
                    ctx, calls[call_index].name, raw, batch_id=batch_id,
                    call_index=call_index, reason="duplicate call in batch",
                )
                results[call_index] = ToolResult(
                    content="Duplicate call skipped; identical call already ran in this batch.",
                    success=True,
                    metadata={"skipped": True, "duplicate_of": seen[key]},
                )
                index += 1
                continue
            seen[key] = call_index
            results[call_index] = await self.execute(
                calls[call_index].name, ctx, calls[call_index].args,
                batch_id=batch_id, call_index=call_index,
            )
            index += 1
        # Commit evidence numbering in call order for parallel groups whose
        # registration was deferred.
        for pos, result in enumerate(results):
            if result is not None and result.metadata.get("_defer_evidence"):
                cleaned = ToolResult(
                    content=result.content, sources=result.sources,
                    metadata={k: v for k, v in result.metadata.items() if k != "_defer_evidence"},
                    success=result.success,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    cached_tokens=result.cached_tokens,
                )
                results[pos] = self._register_evidence(ctx, cleaned)
        return [r if r is not None else ToolResult(content="Call skipped.", success=False) for r in results]

    async def _run_parallel_group(
        self,
        calls: list[ToolCallRequest],
        ctx: ToolContext,
        group: list[int],
        results: list[ToolResult | None],
        seen: dict[str, int],
        *,
        batch_id: uuid.UUID,
        semaphore: asyncio.Semaphore,
        per_step_cap: int,
    ) -> None:
        async def _one(pos: int) -> ToolResult:
            async with semaphore:
                return await self.execute(
                    calls[pos].name, ctx, calls[pos].args,
                    batch_id=batch_id, call_index=pos,
                    _defer_evidence_registration=True,
                )

        tasks: dict[int, Any] = {}
        for pos in group:
            raw = _strip_private_keys(calls[pos].args)
            key = _normalize_key(calls[pos].name, raw)
            if key in seen:
                await self._audit_skipped(
                    ctx, calls[pos].name, raw, batch_id=batch_id,
                    call_index=pos, reason="duplicate call in batch",
                )
                results[pos] = ToolResult(
                    content="Duplicate call skipped; identical call already ran in this batch.",
                    success=True,
                    metadata={"skipped": True, "duplicate_of": seen[key]},
                )
                continue
            seen[key] = pos
            tasks[pos] = asyncio.create_task(_one(pos))
        if tasks:
            outcomes = await asyncio.gather(*tasks.values(), return_exceptions=True)
            for pos, outcome in zip(tasks.keys(), outcomes):
                if isinstance(outcome, BaseException) and not isinstance(outcome, asyncio.CancelledError):
                    # LLMError and other infra errors propagate like execute().
                    if isinstance(outcome, LLMError):
                        raise outcome
                    results[pos] = ToolResult(
                        content=f"Tool {calls[pos].name} failed: {type(outcome).__name__}: {outcome}"[:800],
                        success=False, metadata={"error_type": type(outcome).__name__},
                    )
                elif isinstance(outcome, asyncio.CancelledError):
                    raise outcome
                else:
                    tagged = ToolResult(
                        content=outcome.content, sources=outcome.sources,
                        metadata={**outcome.metadata, "_defer_evidence": True},
                        success=outcome.success,
                        input_tokens=outcome.input_tokens,
                        output_tokens=outcome.output_tokens,
                        cached_tokens=outcome.cached_tokens,
                    )
                    results[pos] = tagged


__all__ = ["AgentToolRegistry", "ToolCallRequest", "compose_enabled_tools"]
