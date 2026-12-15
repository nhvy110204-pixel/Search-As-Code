from typing import Any, Optional
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.user import User
from app.repositories.base import BaseRepository


def _normalize_id_list(value: Any) -> list[str]:
    """Coerce a stored preference id list to unique stripped strings."""
    if not isinstance(value, (list, tuple)):
        return []
    seen: set[str] = set()
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def normalize_user_preferences(raw: Any) -> dict[str, Any]:
    """Normalize the ``users.metadata_["preferences"]`` blob (slice H).

    Unknown shapes fail closed to empty preferences so a malformed blob
    can never disable tools/commands or force a citation mode.
    """
    data = raw if isinstance(raw, dict) else {}
    citation = data.get("citation_mode_default")
    if isinstance(citation, str):
        citation = citation.strip().lower()
        if citation not in {"off", "verified"}:
            citation = None
    else:
        citation = None
    return {
        "disabled_tools": _normalize_id_list(data.get("disabled_tools")),
        "disabled_commands": _normalize_id_list(data.get("disabled_commands")),
        "citation_mode_default": citation,
    }


def merge_user_preferences(current: Any, partial: dict[str, Any]) -> dict[str, Any]:
    """Merge a partial preferences update over the normalized current blob.

    Only keys present in ``partial`` change; an explicit ``None`` for
    ``citation_mode_default`` clears the user default, and an explicit
    empty list re-enables every tool/command.
    """
    merged = normalize_user_preferences(current)
    if "disabled_tools" in partial:
        merged["disabled_tools"] = _normalize_id_list(partial.get("disabled_tools"))
    if "disabled_commands" in partial:
        merged["disabled_commands"] = _normalize_id_list(partial.get("disabled_commands"))
    if "citation_mode_default" in partial:
        merged["citation_mode_default"] = normalize_user_preferences(
            {"citation_mode_default": partial.get("citation_mode_default")}
        )["citation_mode_default"]
    return merged

class UserRepository(BaseRepository[User, object, object]):
    def __init__(self, db: Session):
        super().__init__(User, db)

    def get_by_email(self, email: str) -> Optional[User]:
        return self.get_by(email=email)

    def get_by_username(self, username: str) -> Optional[User]:
        return self.get_by(username=username)

    def get_plan(self, user_id: UUID) -> Optional[str]:
        """Gói tài khoản hiện tại; None nếu không tìm thấy user."""
        return self.db.scalar(select(User.plan).where(User.id == user_id))

    def create_user(self, internal_model) -> User:
        return super().create(internal_model)
    
    def get_user(self, id, include_deleted: bool = False, options: list | None = None) -> Optional[User]:
        return self.get(id=id, include_deleted=include_deleted, options=options)

    def get_user_preferences(self, user_id: UUID) -> dict[str, Any]:
        """Stored slice-H preferences for a user (normalized; empty if absent)."""
        user = self.get(id=user_id)
        if user is None:
            return normalize_user_preferences(None)
        metadata = user.metadata_ if isinstance(user.metadata_, dict) else {}
        return normalize_user_preferences(metadata.get("preferences"))

    def update_user_preferences(
        self, user_id: UUID, partial: dict[str, Any]
    ) -> Optional[dict[str, Any]]:
        """Merge ``partial`` into ``users.metadata_["preferences"]``.

        Other ``metadata_`` keys are preserved. Assigning a fresh dict
        (instead of mutating the loaded JSONB value in place) makes
        SQLAlchemy notice the change. Flush only — the UnitOfWork owns
        the commit. Returns the merged normalized preferences, or None
        when the user does not exist.
        """
        user = self.get(id=user_id)
        if user is None:
            return None
        metadata = dict(user.metadata_) if isinstance(user.metadata_, dict) else {}
        merged = merge_user_preferences(metadata.get("preferences"), partial)
        metadata["preferences"] = merged
        user.metadata_ = metadata
        self.db.add(user)
        self.db.flush()
        return merged

    def list_users(
        self,
        page: int = 1,
        page_size: int = 100,
        filters: dict | None = None,
        order_by: list | None = None,
        options: list | None = None,
        include_deleted: bool = False,
    ):
        if page < 1:
            page = 1
        skip = (page - 1) * page_size
        items = self.get_multi(skip=skip, limit=page_size, filters=filters, order_by=order_by, options=options, include_deleted=include_deleted)
        total = self.count(filters=filters, include_deleted=include_deleted)
        return items, total
    