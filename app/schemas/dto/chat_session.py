import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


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
    plan_active: Optional[bool] = Field(
        None, description="Bật/tắt plan mode bền theo phiên (logged plan state)"
    )


class ChatSessionResponse(ChatSessionBase):
    id: uuid.UUID
    user_id: uuid.UUID
    project_id: uuid.UUID
    llm_key_id: Optional[uuid.UUID] = None
    created_at: datetime
    updated_at: datetime
    plan_active: bool = False
    plan_doc: Optional[Dict[str, Any]] = None

    model_config = ConfigDict(from_attributes=True)

    @model_validator(mode="before")
    @classmethod
    def _extract_plan_state(cls, data):
        meta = getattr(data, "metadata_", None) if not isinstance(data, dict) else data.get("metadata_")
        if not isinstance(meta, dict):
            return data
        plan = meta.get("plan") or {}
        if not isinstance(plan, dict):
            return data
        values = {"plan_active": bool(plan.get("active")), "plan_doc": plan.get("doc")}
        if isinstance(data, dict):
            return {**data, **values}
        return {
            **{
                f: getattr(data, f, None)
                for f in ("id", "user_id", "project_id", "llm_key_id", "created_at", "updated_at", "title")
            },
            **values,
        }


class ChatSessionListResponse(BaseModel):
    items: List[ChatSessionResponse]
    total: int
    page: int
    page_size: int
