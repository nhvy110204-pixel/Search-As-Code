from datetime import datetime
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
)
from uuid import UUID


class UserCreate(BaseModel):
    email: EmailStr
    username: str = Field(
        min_length=3,
        max_length=50,
        pattern=r"^[a-zA-Z0-9_]+$"  
    )
    full_name: str | None = Field(None, max_length=100)
    avatar_url: str | None = Field(None, max_length=500)
    password: str = Field(
        min_length=8,
        max_length=128,
    )
    is_active: bool = True


class UserUpdate(BaseModel):
    email: EmailStr | None = None
    username: str | None = Field(None, min_length=3, max_length=50)
    full_name: str | None = Field(None, max_length=100)
    avatar_url: str | None = Field(None, max_length=500)
    is_active: bool | None = None
    metadata_: dict[str, Any] | None = None


class UserLogin(BaseModel):
    identifier: str = Field(min_length=3, max_length=255, description="Email or username")
    password: str


class TokenRefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=16)


class UserChangePassword(BaseModel):
    current_password: str
    new_password: str = Field(
        min_length=8,
        max_length=128,
    )


class UserCreateInternal(BaseModel):
    email: EmailStr
    username: str
    full_name: str | None = None
    avatar_url: str | None = None
    hashed_password: str
    is_active: bool = True


class UserUpdateInternal(UserUpdate):
    hashed_password: str | None = None


class UserResponse(BaseModel):
    id: UUID
    email: EmailStr
    username: str
    full_name: str | None
    avatar_url: str | None
    is_active: bool
    plan: str = "free"
    metadata_: dict[str, Any]
    is_deleted: bool
    deleted_at: datetime | None
    created_at: datetime
    updated_at: datetime
    model_config = ConfigDict(
        from_attributes=True
    )


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in_seconds: int
    refresh_expires_in_seconds: int
    user: UserResponse


class UserListResponse(BaseModel):
    items: list[UserResponse]
    total: int
    page: int
    page_size: int
    model_config = ConfigDict(
        from_attributes=True
    )


# ------------------------------------------------------- slice H: preferences
class ToolPreference(BaseModel):
    id: str
    name: str
    description: str
    available: bool
    enabled: bool
    unavailable_reason: str | None = None


class CommandPreference(BaseModel):
    id: str
    label: str
    detail: str
    available: bool
    enabled: bool


class ModePreference(BaseModel):
    id: str
    label: str
    available: bool
    enabled: bool


class UserPreferencesResponse(BaseModel):
    tools: list[ToolPreference]
    commands: list[CommandPreference]
    modes: list[ModePreference]
    citation_mode_default: Literal["off", "verified"] | None = None


class UserPreferencesUpdate(BaseModel):
    """Partial preferences update; only fields the client sends change.

    ``citation_mode_default=None`` sent explicitly clears the user
    default (falls back to the server setting); omit the field to keep
    the stored value. An explicit empty ``disabled_*`` list re-enables
    everything in that group.
    """

    disabled_tools: list[str] | None = None
    disabled_commands: list[str] | None = None
    citation_mode_default: Literal["off", "verified"] | None = None
