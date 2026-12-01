"""Per-task spend limits and per-user platform-key daily quotas."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import logging
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select

from app.config.settings import settings
from app.core.database import SessionLocal
from app.models.sac_task import SACTask
from app.services.core.redis_service import redis_cache_service
from app.core.logger import service_boundary
from app.shared.enums import TaskStatus


_DAILY_USAGE_SCRIPT = """
local tokens = redis.call('INCRBY', KEYS[1], ARGV[1])
local cost = redis.call('INCRBYFLOAT', KEYS[2], ARGV[2])
redis.call('EXPIRE', KEYS[1], ARGV[3])
redis.call('EXPIRE', KEYS[2], ARGV[3])
return {tokens, cost}
"""
logger = logging.getLogger(__name__)


@service_boundary("Record Task Usage")
def record_task_usage(task_id: UUID, tokens: int, cost_usd: float) -> bool:
    """Persist usage atomically; return whether the task budget was exceeded."""
    db = SessionLocal()
    try:
        task = db.scalar(select(SACTask).where(SACTask.id == task_id).with_for_update())
        if task is None or task.status != TaskStatus.RUNNING:
            raise HTTPException(status_code=429, detail="Task is no longer active")
        task.total_tokens = int(task.total_tokens or 0) + max(0, int(tokens))
        task.total_cost_usd = Decimal(str(task.total_cost_usd or 0)) + Decimal(str(max(0.0, cost_usd)))
        task.total_steps = int(task.total_steps or 0) + 1
        exceeded = (
            task.total_tokens >= settings.MAX_TOKENS_PER_TASK
            or float(task.total_cost_usd) >= settings.MAX_COST_USD_PER_TASK
        )
        if exceeded:
            task.status = TaskStatus.FAILED
            task.completed_at = datetime.now(timezone.utc)
            task.context = {**(task.context or {}), "budget_exceeded": True}
        db.commit()
        return exceeded
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@service_boundary("Record Platform Daily Usage")
def record_platform_daily_usage(user_id: UUID, tokens: int, cost_usd: float) -> bool:
    """Atomically charge platform usage and report whether a daily quota was crossed."""
    redis = redis_cache_service.redis
    if redis is None:
        if settings.APP_ENV == "prod":
            raise HTTPException(status_code=503, detail="Usage budget service is unavailable")
        return False
    day = datetime.now(timezone.utc).date().isoformat()
    prefix = f"budget:platform:{user_id}:{day}"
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
        return (
            int(current_tokens) >= settings.MAX_PLATFORM_TOKENS_PER_USER_DAILY
            or float(current_cost) >= settings.MAX_PLATFORM_COST_USD_PER_USER_DAILY
        )
    except Exception as exc:
        logger.exception("Unable to record platform daily usage user_id=%s", user_id)
        if settings.APP_ENV == "prod":
            raise HTTPException(status_code=503, detail="Usage budget service is unavailable") from exc
        return False


@service_boundary("Mark Task Budget Exceeded")
def mark_task_budget_exceeded(task_id: UUID, *, reason: str = "daily_platform_budget") -> None:
    db = SessionLocal()
    try:
        task = db.get(SACTask, task_id)
        if task is None:
            return
        task.status = TaskStatus.FAILED
        task.completed_at = datetime.now(timezone.utc)
        task.context = {**(task.context or {}), "budget_exceeded": True, "budget_reason": reason}
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
