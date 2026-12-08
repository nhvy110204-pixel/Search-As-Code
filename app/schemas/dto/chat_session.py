import uuid
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class ChatSessionBase(BaseModel):
    title: Optional[str] = Field(None, max_length=255, description="Tiêu đề gợi nhớ của hội thoại")


class ChatSessionCreate(ChatSessionBase):
    project_id: uuid.UUID = Field(..., description="ID của project")
    user_id: Optional[uuid.UUID] = Field(None, description="ID của user sở hữu phiên hội thoại")


class ChatSessionUpdate(ChatSessionBase):
    llm_key_id: Optional[uuid.UUID] = Field(
        None,
        description="Khóa LLM cá nhân (BYOK) dùng cho phiên; null = dùng khóa mặc định hoặc khóa nền tảng",
    )


class ChatSessionResponse(ChatSessionBase):
    id: uuid.UUID
    user_id: uuid.UUID
    project_id: uuid.UUID
    llm_key_id: Optional[uuid.UUID] = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatSessionListResponse(BaseModel):
    items: List[ChatSessionResponse]
    total: int
    page: int
    page_size: int
