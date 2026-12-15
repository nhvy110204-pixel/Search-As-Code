"""Durable audit writer for agent tool calls (``agent_tool_calls`` table).

Lifecycle: the tool registry (see AGENT_TOOLS_PROD_PLAN.md) records a call at
start and settles the same row with its outcome. Both operations are
fail-safe: audit failures are logged and swallowed so bookkeeping can never
fail or delay the answer path. Summaries are bounded recursively (long
strings truncated, wide dicts trimmed) and keys that look secret-bearing
are dropped by the caller-side convention of only passing display-safe
summaries; the writer never invents payloads.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.core.logger import service_boundary
from app.models.agent_tool_call import AgentToolCall
from app.services.agent.runtime.db import run_db_task

logger = logging.getLogger(__name__)

_MAX_STR_CHARS = 300
_MAX_DICT_KEYS = 20
_MAX_LIST_ITEMS = 10
_MAX_ERROR_CHARS = 1000


def _bound_summary(value: Any, depth: int = 0) -> Any:
    """Recursively bound a summary payload to small, log-safe sizes."""
    if depth > 3:
        return "..."
    if isinstance(value, str):
        return value[:_MAX_STR_CHARS]
    if isinstance(value, dict):
        return {
            str(k)[:80]: _bound_summary(v, depth + 1)
            for k, v in list(value.items())[:_MAX_DICT_KEYS]
        }
    if isinstance(value, (list, tuple)):
        return [_bound_summary(v, depth + 1) for v in list(value)[:_MAX_LIST_ITEMS]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:_MAX_STR_CHARS]


def _insert_call(session: Session, **fields: Any) -> str:
    row = AgentToolCall(**fields)
    session.add(row)
    session.flush()
    session.commit()
    return str(row.id)


def _settle_call(session: Session, call_id: str, **fields: Any) -> bool:
    row = session.get(AgentToolCall, uuid.UUID(call_id))
    if row is None:
        return False
    for key, value in fields.items():
        if value is not None:
            setattr(row, key, value)
    session.commit()
    return True


class ToolCallAuditService:
    """Fail-safe audit writes for agent tool invocations."""

    @staticmethod
    @service_boundary("tool_call.record_start")
    async def record_start(
        *,
        tool_name: str,
        tool_mode: str = "pipeline",
        run_id: Any = None,
        task_id: Any = None,
        user_id: Any = None,
        project_id: Any = None,
        batch_id: Any = None,
        call_index: int | None = None,
        args_summary: dict[str, Any] | None = None,
        attempt: int = 0,
    ) -> uuid.UUID | None:
        """Insert a ``started`` audit row; return its id (None on failure)."""
        try:
            row_id = await run_db_task(
                _insert_call,
                tool_name=tool_name,
                tool_mode=tool_mode,
                run_id=uuid.UUID(str(run_id)) if run_id else None,
                task_id=uuid.UUID(str(task_id)) if task_id else None,
                user_id=uuid.UUID(str(user_id)) if user_id else None,
                project_id=uuid.UUID(str(project_id)) if project_id else None,
                batch_id=uuid.UUID(str(batch_id)) if batch_id else None,
                call_index=call_index,
                status="started",
                args_summary=_bound_summary(args_summary or {}),
                result_summary={},
                attempt=int(attempt or 0),
                operation="tool_call.record_start",
            )
            return uuid.UUID(row_id)
        except Exception:
            logger.warning(
                "Failed to write tool-call audit start tool=%s", tool_name, exc_info=True
            )
            return None

    @staticmethod
    @service_boundary("tool_call.settle")
    async def settle(
        call_id: Any,
        *,
        status: str,
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        result_summary: dict[str, Any] | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cached_tokens: int | None = None,
        attempt: int | None = None,
    ) -> bool:
        """Settle a previously recorded call; False when unwritten/missing."""
        if not call_id:
            return False
        try:
            return await run_db_task(
                _settle_call,
                str(call_id),
                status=status,
                duration_ms=duration_ms,
                error_type=error_type,
                error_message=(error_message or "")[:_MAX_ERROR_CHARS] or None,
                result_summary=(
                    _bound_summary(result_summary) if result_summary is not None else None
                ),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=cached_tokens,
                attempt=attempt,
                operation="tool_call.settle",
            )
        except Exception:
            logger.warning(
                "Failed to settle tool-call audit call_id=%s", call_id, exc_info=True
            )
            return False
