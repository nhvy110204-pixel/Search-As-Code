from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


RuntimeFlagKey = Literal[
    "AGENT_TOOLS_ENABLED",
    "AGENT_FACET_PIPELINE_ENABLED",
    "AGENT_FAST_PATH_ENABLED",
    "AGENT_CAPABILITY_ROUTING_ENABLED",
    "SANDBOX_APPROVAL_ENABLED",
    "CITATION_MODE_DEFAULT",
]


class RuntimeConfigResponse(BaseModel):
    """Cấu hình runtime hiệu lực của hệ thống kèm nguồn (db hoặc env)."""

    model_config = ConfigDict(from_attributes=True)

    agent_tools_enabled: bool
    agent_facet_pipeline_enabled: bool
    agent_fast_path_enabled: bool
    agent_capability_routing_enabled: bool
    sandbox_approval_enabled: bool
    citation_mode_default: Literal["off", "verified"]
    sources: dict[str, Literal["db", "env"]] = Field(default_factory=dict)
    updated_at: Optional[datetime] = None


class RuntimeConfigUpdate(BaseModel):
    """Cập nhật một phần cấu hình runtime từ trang Admin."""

    agent_tools_enabled: Optional[bool] = None
    agent_facet_pipeline_enabled: Optional[bool] = None
    agent_fast_path_enabled: Optional[bool] = None
    agent_capability_routing_enabled: Optional[bool] = None
    sandbox_approval_enabled: Optional[bool] = None
    citation_mode_default: Optional[Literal["off", "verified"]] = None
    reset_keys: Optional[list[RuntimeFlagKey]] = Field(
        default=None,
        description="Danh sách key muốn xóa override ở DB để quay về mặc định .env.",
    )
