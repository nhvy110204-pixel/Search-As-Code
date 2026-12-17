from __future__ import annotations

from typing import Any, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from app.models.system_config import SystemConfig
from app.repositories.base import BaseRepository


class SystemConfigRepository(BaseRepository[SystemConfig, object, object]):
    """Repository truy cập bảng `system_configs` cho runtime flags."""

    def __init__(self, db: Session):
        super().__init__(SystemConfig, db)

    def get_by_key(self, key: str) -> Optional[SystemConfig]:
        return self.db.query(SystemConfig).filter(SystemConfig.key == key).first()

    def list_by_keys(self, keys: list[str]) -> list[SystemConfig]:
        if not keys:
            return []
        return (
            self.db.query(SystemConfig)
            .filter(SystemConfig.key.in_(keys))
            .all()
        )

    def upsert_key(
        self,
        key: str,
        value: Any,
        *,
        updated_by: Optional[UUID] = None,
    ) -> SystemConfig:
        existing = self.get_by_key(key)
        if existing is not None:
            existing.value = value
            existing.updated_by = updated_by
            self.db.flush()
            self.db.refresh(existing)
            return existing
        return self.create({"key": key, "value": value, "updated_by": updated_by})

    def delete_keys(self, keys: list[str]) -> int:
        if not keys:
            return 0
        deleted = (
            self.db.query(SystemConfig)
            .filter(SystemConfig.key.in_(keys))
            .delete(synchronize_session=False)
        )
        self.db.flush()
        return int(deleted or 0)
