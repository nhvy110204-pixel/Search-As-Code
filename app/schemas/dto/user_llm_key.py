from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class UserLLMKeyCreate(BaseModel):
    provider: str = Field(min_length=2, max_length=50, pattern=r"^[a-zA-Z0-9_-]+$")
    label: str = Field(min_length=1, max_length=100)
    api_key: str = Field(min_length=8, max_length=4096, repr=False)
    base_url: str | None = Field(None, max_length=500)
    default_model: str | None = Field(None, max_length=100)
    is_default: bool = False


class UserLLMKeyUpdate(BaseModel):
    label: str | None = Field(None, min_length=1, max_length=100)
    api_key: str | None = Field(None, min_length=8, max_length=4096, repr=False)
    base_url: str | None = Field(None, max_length=500)
    default_model: str | None = Field(None, max_length=100)
    is_default: bool | None = None
    is_active: bool | None = None


class UserLLMKeyResponse(BaseModel):
    id: UUID
    provider: str
    label: str
    base_url: str | None = None
    default_model: str | None = None
    key_hint: str
    is_default: bool
    is_active: bool
    created_at: datetime
    updated_at: datetime
    model_config = ConfigDict(from_attributes=True)
