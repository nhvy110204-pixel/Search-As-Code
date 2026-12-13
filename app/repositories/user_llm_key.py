from sqlalchemy.orm import Session
from uuid import UUID

from app.models.user_llm_key import UserLLMKey
from app.repositories.base import BaseRepository


class UserLLMKeyRepository(BaseRepository[UserLLMKey, None, None]):
    def __init__(self, db: Session):
        super().__init__(UserLLMKey, db)

    def list_for_user(self, user_id: UUID) -> list[UserLLMKey]:
        return self.get_multi(filters={"user_id": user_id}, order_by=["provider", "label"])
