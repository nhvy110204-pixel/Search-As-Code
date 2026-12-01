from sqlalchemy import update
from sqlalchemy.orm import Session
from uuid import UUID

from app.models.user_llm_key import UserLLMKey
from app.repositories.base import BaseRepository


class UserLLMKeyRepository(BaseRepository[UserLLMKey, None, None]):
    def __init__(self, db: Session):
        super().__init__(UserLLMKey, db)

    def list_for_user(self, user_id: UUID) -> list[UserLLMKey]:
        return self.get_multi(filters={"user_id": user_id}, order_by=["provider", "label"])

    def unset_other_defaults(self, user_id: UUID, provider: str, except_id: UUID | None = None) -> None:
        stmt = update(UserLLMKey).where(
            UserLLMKey.user_id == user_id,
            UserLLMKey.provider == provider,
            UserLLMKey.is_default.is_(True),
        )
        if except_id:
            stmt = stmt.where(UserLLMKey.id != except_id)
        self.db.execute(stmt.values(is_default=False))
        self.db.flush()
