from sqlalchemy.orm import Session

from app.models.sdk_operation import SDKOperation
from app.repositories.base import BaseRepository


class SDKOperationRepository(BaseRepository[SDKOperation, None, None]):
    def __init__(self, db: Session):
        super().__init__(SDKOperation, db)
