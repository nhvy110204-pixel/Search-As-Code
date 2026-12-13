from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from fastapi import Depends, Header, HTTPException, status
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.core.database import get_db
from app.models.sac_task import SACTask
from app.shared.enums import TaskStatus


@dataclass(frozen=True)
class SDKTaskContext:
    task_id: uuid.UUID
    user_id: uuid.UUID
    project_id: uuid.UUID
    turn_number: int


def _sdk_secret() -> str | None:
    """Internal SDK signing secret.

    Production requires the dedicated ``INTERNAL_SDK_TOKEN_SECRET`` (enforced
    by settings validation). Outside production we fall back to the JWT
    secret so the local sandbox subprocess can use the HTTP SDK client
    without extra configuration.
    """
    if settings.INTERNAL_SDK_TOKEN_SECRET:
        return settings.INTERNAL_SDK_TOKEN_SECRET
    if settings.APP_ENV == "prod":
        return None
    return settings.JWT_SECRET_KEY or None


def issue_sdk_task_token(
    *, task_id: uuid.UUID, user_id: uuid.UUID, project_id: uuid.UUID,
    turn_number: int, ttl_seconds: int = 180,
) -> str:
    secret = _sdk_secret()
    if not secret:
        raise RuntimeError("INTERNAL_SDK_TOKEN_SECRET is required for runner SDK access")
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {
            "typ": "sac_sdk", "task_id": str(task_id), "sub": str(user_id),
            "project_id": str(project_id), "turn_number": turn_number,
            "iat": int(now.timestamp()), "exp": now + timedelta(seconds=min(max(ttl_seconds, 30), 300)),
        },
        secret,
        algorithm="HS256",
    )


def get_sdk_task_context(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> SDKTaskContext:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid runner token")
    secret = _sdk_secret()
    if not secret:
        raise HTTPException(status_code=503, detail="Internal SDK is not configured")
    try:
        payload = jwt.decode(authorization[7:], secret, algorithms=["HS256"])
        if payload.get("typ") != "sac_sdk":
            raise ValueError("Wrong token type")
        context = SDKTaskContext(
            task_id=uuid.UUID(payload["task_id"]),
            user_id=uuid.UUID(payload["sub"]),
            project_id=uuid.UUID(payload["project_id"]),
            turn_number=int(payload["turn_number"]),
        )
        if context.turn_number < 1:
            raise ValueError("Invalid turn")
    except (JWTError, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=401, detail="Invalid runner token") from exc
    task = db.get(SACTask, context.task_id)
    if (
        task is None or task.status != TaskStatus.RUNNING
        or task.user_id != context.user_id or task.project_id != context.project_id
    ):
        raise HTTPException(status_code=401, detail="Runner task is no longer active")
    if task.total_tokens >= settings.MAX_TOKENS_PER_TASK or float(task.total_cost_usd or 0) >= settings.MAX_COST_USD_PER_TASK:
        task.status = TaskStatus.FAILED
        task.completed_at = datetime.now(timezone.utc)
        task.context = {**(task.context or {}), "budget_exceeded": True}
        db.commit()
        raise HTTPException(status_code=429, detail="Task LLM budget exceeded")
    return context
