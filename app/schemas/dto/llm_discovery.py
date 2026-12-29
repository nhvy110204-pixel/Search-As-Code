from typing import Literal

from pydantic import BaseModel, Field


class LlmModelDiscoveryRequest(BaseModel):
    provider: str
    api_key: str = Field(..., min_length=1, max_length=512, repr=False)
    base_url: str | None = Field(default=None, max_length=2048)


class LlmModelDiscoveryResponse(BaseModel):
    provider: str
    models: list[str] = []
    source: Literal["live"] = "live"
