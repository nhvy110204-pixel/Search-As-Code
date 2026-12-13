from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class UserLLMKeyCreate(BaseModel):
    provider: str = Field(min_length=2, max_length=50, pattern=r"^[a-zA-Z0-9_-]+$")
    label: str = Field(min_length=1, max_length=100)
    api_key: str = Field(min_length=8, max_length=4096, repr=False)
    base_url: str | None = Field(None, max_length=500)
    default_model: str | None = Field(None, max_length=100)
    # Model ids live-fetched for this credential in the settings UI.
    discovered_models: list[str] | None = Field(None, max_length=1000)


class UserLLMKeyUpdate(BaseModel):
    label: str | None = Field(None, min_length=1, max_length=100)
    api_key: str | None = Field(None, min_length=8, max_length=4096, repr=False)
    base_url: str | None = Field(None, max_length=500)
    default_model: str | None = Field(None, max_length=100)
    discovered_models: list[str] | None = Field(None, max_length=1000)
    is_active: bool | None = None


class UserLLMKeyResponse(BaseModel):
    id: UUID
    provider: str
    label: str
    base_url: str | None = None
    default_model: str | None = None
    key_hint: str
    is_active: bool
    discovered_models: list[str] = []
    discovered_at: datetime | None = None
    created_at: datetime
    updated_at: datetime
    model_config = ConfigDict(from_attributes=True)
