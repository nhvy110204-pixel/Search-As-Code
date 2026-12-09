"""Per-task spend limits and per-user platform-key daily quotas.

Phase 0.5: every write in this module can be executed off the event loop. The
sync entry points stay for Celery/worker and script callers, the ``*_async``
wrappers run the same logic in a worker thread with their own session so the
FastAPI event loop is never blocked by a budget round trip.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from decimal import Decimal
import logging
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.config.plans import get_plan
from app.config.settings import settings
from app.core.database import SessionLocal
from app.core.logger import service_boundary
from app.repositories.sac_task import SACTaskRepository
from app.repositories.user import UserRepository
from app.services.agent.runtime.db import run_db_task
from app.services.core.redis_service import redis_cache_service
from app.shared.enums import TaskStatus


_DAILY_USAGE_SCRIPT = """
local tokens = redis.call('INCRBY', KEYS[1], ARGV[1])
local cost = redis.call('INCRBYFLOAT', KEYS[2], ARGV[2])
redis.call('EXPIRE', KEYS[1], ARGV[3])
redis.call('EXPIRE', KEYS[2], ARGV[3])
return {tokens, cost}
"""
logger = logging.getLogger(__name__)


def _resolve_plan(user_id: UUID, db: Session | None = None):
    """Gói tài khoản quyết định hạn mức; lỗi đọc DB thì dùng gói mặc định."""
    owns_session = db is None
    session = db if db is not None else SessionLocal()
    try:
        return get_plan(UserRepository(session).get_plan(user_id))
    except Exception:
        logger.warning("Unable to resolve plan for user_id=%s", user_id, exc_info=True)
        return get_plan(None)
    finally:
        if owns_session:
            session.close()


def _daily_usage_prefix(user_id: UUID) -> str:
    day = datetime.now(timezone.utc).date().isoformat()
    return f"budget:platform:{user_id}:{day}"


def _apply_task_usage(
    db: Session,
    task_id: UUID,
    tokens: int,
    cost_usd: float,
    count_step: bool,
) -> bool:
    """Apply one usage record to the task row and report a budget overrun."""
    task = SACTaskRepository(db).get_for_update(task_id)
    if task is None or task.status != TaskStatus.RUNNING:
        raise HTTPException(status_code=429, detail="Task is no longer active")
    task.total_tokens = int(task.total_tokens or 0) + max(0, int(tokens))
    task.total_cost_usd = Decimal(str(task.total_cost_usd or 0)) + Decimal(str(max(0.0, cost_usd)))
    if count_step:
        task.total_steps = int(task.total_steps or 0) + 1
    limits = _resolve_plan(task.user_id, db) if task.user_id else get_plan(None)
    exceeded = (
        task.total_tokens >= limits.max_tokens_per_task
        or float(task.total_cost_usd) >= limits.max_cost_usd_per_task
    )
    if exceeded:
        task.status = TaskStatus.FAILED
        task.completed_at = datetime.now(timezone.utc)
        task.context = {**(task.context or {}), "budget_exceeded": True}
    db.commit()
    return exceeded


@service_boundary("Record Task Usage")
def record_task_usage(
    task_id: UUID,
    tokens: int,
    cost_usd: float,
    *,
    count_step: bool = True,
) -> bool:
    """Persist usage atomically; return whether the task budget was exceeded.

    ``count_step`` keeps ``task.total_steps`` aligned with the number of
    accounted LLM steps. It is only disabled for the residual flush that
    happens when a stream is cancelled or fails, where the tokens belong to a
    step that was already counted.
    """
    db = SessionLocal()
    try:
        return _apply_task_usage(db, task_id, tokens, cost_usd, count_step)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


async def record_task_usage_async(
    task_id: UUID,
    tokens: int,
    cost_usd: float,
    *,
    count_step: bool = True,
) -> bool:
    """Async variant of :func:`record_task_usage` that never blocks the loop."""

    def _task(db: Session) -> bool:
        try:
            return _apply_task_usage(db, task_id, tokens, cost_usd, count_step)
        except Exception:
            db.rollback()
            raise

    return await run_db_task(
        _task,
        operation="budget.record_task_usage",
    )


@service_boundary("Record Platform Daily Usage")
def record_platform_daily_usage(user_id: UUID, tokens: int, cost_usd: float) -> bool:
    """Atomically charge platform usage and report whether a daily quota was crossed."""
    redis = redis_cache_service.redis
    if redis is None:
        if settings.APP_ENV == "prod":
            raise HTTPException(status_code=503, detail="Usage budget service is unavailable")
        return False
    prefix = _daily_usage_prefix(user_id)
    try:
        current_tokens, current_cost = redis.eval(
            _DAILY_USAGE_SCRIPT,
            2,
            f"{prefix}:tokens",
            f"{prefix}:cost",
            max(0, int(tokens)),
            max(0.0, float(cost_usd)),
            172800,
        )
        limits = _resolve_plan(user_id)
        return (
            int(current_tokens) >= limits.daily_platform_tokens
            or float(current_cost) >= limits.daily_platform_cost_usd
        )
    except Exception as exc:
        logger.exception("Unable to record platform daily usage user_id=%s", user_id)
        if settings.APP_ENV == "prod":
            raise HTTPException(status_code=503, detail="Usage budget service is unavailable") from exc
        return False


async def record_platform_daily_usage_async(
    user_id: UUID, tokens: int, cost_usd: float
) -> bool:
    """Async variant of :func:`record_platform_daily_usage`.

    The Redis round trip and the plan lookup are both blocking, so the whole
    body runs in a worker thread.
    """
    return await asyncio.to_thread(
        record_platform_daily_usage, user_id, tokens, cost_usd
    )


@service_boundary("Get Platform Daily Usage")
def get_platform_daily_usage(user_id: UUID) -> tuple[int, float]:
    """Token và chi phí đã dùng hôm nay với khóa nền tảng."""
    redis = redis_cache_service.redis
    if redis is None:
        return 0, 0.0
    prefix = _daily_usage_prefix(user_id)
    try:
        tokens = redis.get(f"{prefix}:tokens")
        cost = redis.get(f"{prefix}:cost")
        return int(tokens or 0), float(cost or 0.0)
    except Exception:
        logger.warning("Unable to read platform daily usage user_id=%s", user_id, exc_info=True)
        return 0, 0.0


def _apply_budget_exceeded(db: Session, task_id: UUID, reason: str) -> None:
    task = SACTaskRepository(db).get(task_id)
    if task is None:
        return
    task.status = TaskStatus.FAILED
    task.completed_at = datetime.now(timezone.utc)
    task.context = {**(task.context or {}), "budget_exceeded": True, "budget_reason": reason}
    db.commit()


@service_boundary("Mark Task Budget Exceeded")
def mark_task_budget_exceeded(task_id: UUID, *, reason: str = "daily_platform_budget") -> None:
    db = SessionLocal()
    try:
        _apply_budget_exceeded(db, task_id, reason)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


async def mark_task_budget_exceeded_async(
    task_id: UUID, *, reason: str = "daily_platform_budget"
) -> None:
    """Async variant of :func:`mark_task_budget_exceeded`."""

    def _task(db: Session) -> None:
        try:
            _apply_budget_exceeded(db, task_id, reason)
        except Exception:
            db.rollback()
            raise

    await run_db_task(
        _task,
        operation="budget.mark_task_budget_exceeded",
    )
