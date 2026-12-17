from __future__ import annotations

import json
import uuid
import logging
import hashlib
from datetime import datetime
from typing import Any, Optional
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.core.database import get_db
from app.core.security import decode_access_token
from app.models.user import User
from app.repositories.user import UserRepository
from app.services.core.redis_service import redis_cache_service

bearer_scheme = HTTPBearer(auto_error=False)
logger = logging.getLogger(__name__)


def _profile_checksum(user_data: dict[str, Any]) -> str:
    """Checksum của toàn bộ profile được cache (không bao gồm secret)."""
    parts = [
        str(user_data.get("id")),
        str(user_data.get("username")),
        str(user_data.get("email")),
        str(user_data.get("full_name")),
        str(user_data.get("avatar_url")),
        str(user_data.get("is_active")),
        str(user_data.get("is_deleted")),
        str(user_data.get("has_custom_keys")),
        str(user_data.get("plan")),
        str(user_data.get("updated_at")),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _parse_datetime(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = decode_access_token(credentials.credentials)

    # 1. Try to fetch user from Redis Cache
    cache_key = f"user:session:{user_id}"
    try:
        r = redis_cache_service.redis
        if r is not None:
            cached_data = r.get(cache_key)
            if cached_data:
                user_data = json.loads(cached_data)

                # Verify checksum to ensure data integrity
                if user_data.get("checksum") == _profile_checksum(user_data):
                    # Construct transient User model (never caches actual custom API keys)
                    user = User(
                        id=uuid.UUID(user_data["id"]),
                        username=user_data["username"],
                        email=user_data["email"],
                        full_name=user_data.get("full_name"),
                        avatar_url=user_data.get("avatar_url"),
                        is_active=bool(user_data["is_active"]),
                        is_deleted=bool(user_data["is_deleted"]),
                        plan=user_data.get("plan") or "free",
                        metadata_=user_data.get("metadata_") or {},
                        deleted_at=_parse_datetime(user_data.get("deleted_at")),
                        created_at=_parse_datetime(user_data.get("created_at")),
                        updated_at=_parse_datetime(user_data.get("updated_at")),
                        encrypted_custom_api_keys=None
                    )

                    if user.is_deleted or not user.is_active:
                        raise HTTPException(
                            status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="Invalid or inactive user",
                            headers={"WWW-Authenticate": "Bearer"},
                        )
                    return user
    except HTTPException:
        raise
    except Exception as e:
        logger.warning("Redis user session cache error: %s. Falling back to DB.", e)

    # 2. Cache Miss: Query PostgreSQL
    user = UserRepository(db).get_user(user_id)
    if not user or user.is_deleted or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or inactive user",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 3. Populate Redis Cache (Flag + Checksum)
    try:
        r = redis_cache_service.redis
        if r is not None:
            has_custom_keys = user.encrypted_custom_api_keys is not None

            user_data = {
                "id": str(user.id),
                "username": user.username,
                "email": user.email,
                "full_name": user.full_name,
                "avatar_url": user.avatar_url,
                "is_active": user.is_active,
                "is_deleted": user.is_deleted,
                "metadata_": user.metadata_ or {},
                "plan": user.plan or "free",
                "deleted_at": user.deleted_at.isoformat() if user.deleted_at else None,
                "created_at": user.created_at.isoformat() if user.created_at else None,
                "updated_at": user.updated_at.isoformat() if user.updated_at else None,
                "has_custom_keys": has_custom_keys,
            }
            user_data["checksum"] = _profile_checksum(user_data)

            r.setex(cache_key, 300, json.dumps(user_data))
    except Exception as e:
        logger.warning("Failed to cache user session in Redis: %s", e)

    return user


def require_admin(current_user: User = Depends(get_current_user)) -> User:
    """Bắt buộc quyền Admin cho các endpoint quản trị hệ thống."""
    allowlist = {
        str(email).strip().lower()
        for email in (getattr(settings, "ADMIN_EMAILS", None) or [])
        if str(email).strip()
    }
    user_email = (current_user.email or "").strip().lower()
    if allowlist:
        if user_email not in allowlist:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin privileges required",
            )
        return current_user

    if getattr(settings, "APP_ENV", "dev") == "prod":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin allowlist is not configured",
        )
    return current_user
