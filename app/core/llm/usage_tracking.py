"""Per-run token usage collection for every LLM call (incl. embeddings).

Pattern follows the two reference projects (see
``docs/comparison_3projects_2026-12-15.md``):

* DeepTutor canonicalises provider usage dialects into
  prompt/completion/total + cache read/creation, records every call in a
  durable ledger (numbers/ids only, never prompts or secrets), and
  aggregates a per-turn cost summary with a cache-hit rate.
* deepseek-harness keeps a per-step token measurement anchor
  (input/output/total/cache-read) in the session projection so totals are
  reconstructable per step.

Here the gateway records each successful call into a run-scoped collector
bound via a context variable; loop steps and tool executions set the
current node label so usage attributes to planner/reasoner/tools/etc.
No collector bound (background jobs, tests) -> recording is a no-op.
"""

from __future__ import annotations

import contextvars
import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class TokenUsageRecord:
    provider: str
    model: str
    node: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    duration_ms: float | None = None
    status: str = "ok"

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class TokenUsageCollector:
    """Append-only per-run usage records with aggregation helpers."""

    records: list[TokenUsageRecord] = field(default_factory=list)

    def record(
        self,
        provider: str,
        model: str,
        node: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        duration_ms: float | None = None,
        status: str = "ok",
    ) -> None:
        self.records.append(
            TokenUsageRecord(
                provider=provider or "",
                model=model or "",
                node=node or "unknown",
                input_tokens=int(input_tokens or 0),
                output_tokens=int(output_tokens or 0),
                cached_tokens=int(cached_tokens or 0),
                duration_ms=duration_ms,
                status=status or "ok",
            )
        )

    def snapshot(self) -> tuple[int, int, int]:
        """Current (input, output, cached) sums for delta attribution."""
        totals = self.totals()
        return (
            totals["input_tokens"],
            totals["output_tokens"],
            totals["cached_tokens"],
        )

    def totals(self) -> dict[str, Any]:
        by_node: dict[str, dict[str, int]] = {}
        by_model: dict[str, dict[str, int]] = {}
        input_total = output_total = cached_total = 0
        for record in self.records:
            input_total += record.input_tokens
            output_total += record.output_tokens
            cached_total += record.cached_tokens
            node_agg = by_node.setdefault(
                record.node,
                {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "calls": 0},
            )
            node_agg["input_tokens"] += record.input_tokens
            node_agg["output_tokens"] += record.output_tokens
            node_agg["cached_tokens"] += record.cached_tokens
            node_agg["calls"] += 1
            model_key = f"{record.provider}:{record.model}" if record.provider else record.model
            model_agg = by_model.setdefault(
                model_key,
                {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "calls": 0},
            )
            model_agg["input_tokens"] += record.input_tokens
            model_agg["output_tokens"] += record.output_tokens
            model_agg["cached_tokens"] += record.cached_tokens
            model_agg["calls"] += 1
        return {
            "input_tokens": input_total,
            "output_tokens": output_total,
            "cached_tokens": cached_total,
            "total_tokens": input_total + output_total,
            "cache_hit_rate": (cached_total / input_total) if input_total else 0.0,
            "calls": len(self.records),
            "by_node": by_node,
            "by_model": by_model,
        }


_collector_var: contextvars.ContextVar[TokenUsageCollector | None] = contextvars.ContextVar(
    "ragflash_token_usage_collector", default=None
)
_node_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "ragflash_token_usage_node", default="unknown"
)


def get_token_usage_collector() -> TokenUsageCollector | None:
    return _collector_var.get()


def current_token_node() -> str:
    return _node_var.get() or "unknown"


@contextmanager
def token_usage_scope(
    collector: TokenUsageCollector | None = None,
) -> Iterator[TokenUsageCollector]:
    """Bind a collector (a fresh one when omitted) for this async context."""
    bound = collector if collector is not None else TokenUsageCollector()
    token_collector = _collector_var.set(bound)
    token_node = _node_var.set("run")
    try:
        yield bound
    finally:
        _node_var.reset(token_node)
        _collector_var.reset(token_collector)


@contextmanager
def token_node(name: str) -> Iterator[None]:
    """Attribute gateway usage recorded inside the block to ``name``."""
    token = _node_var.set(name or "unknown")
    try:
        yield
    finally:
        _node_var.reset(token)


def _usage_int(usage: Mapping[str, Any], *keys: str) -> int:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, Mapping):
            continue
        try:
            if value:
                return int(value)
        except (TypeError, ValueError):
            continue
    return 0


def record_usage(
    provider: str,
    model: str,
    usage: Mapping[str, Any] | None,
    *,
    duration_ms: float | None = None,
    status: str = "ok",
) -> None:
    """Record one gateway call into the bound collector, if any.

    Usage dicts come from the adapters' normalised shape
    (``input_tokens``/``output_tokens``/``cached_tokens``); the common
    provider aliases are accepted defensively. All-zero usage (fake
    adapters, providers that do not report) records nothing.
    """
    collector = _collector_var.get()
    if collector is None or not usage:
        return
    input_tokens = _usage_int(usage, "input_tokens", "prompt_tokens", "promptTokens")
    output_tokens = _usage_int(usage, "output_tokens", "completion_tokens", "completionTokens")
    cached_tokens = _usage_int(
        usage, "cached_tokens", "cache_read_input_tokens", "cacheReadTokens"
    )
    if not cached_tokens:
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
        if isinstance(details, Mapping):
            cached_tokens = _usage_int(details, "cached_tokens", "cache_read_tokens")
    if not (input_tokens or output_tokens or cached_tokens):
        return
    collector.record(
        provider,
        model,
        current_token_node(),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        duration_ms=duration_ms,
        status=status,
    )


__all__ = [
    "TokenUsageCollector",
    "TokenUsageRecord",
    "current_token_node",
    "get_token_usage_collector",
    "record_usage",
    "token_node",
    "token_usage_scope",
]
