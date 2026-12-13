from typing import Literal

from pydantic import BaseModel, Field


class LlmModelDiscoveryRequest(BaseModel):
    """Live model-list probe for one provider credential.

    ``api_key`` is write-only: it is only used to authorize the upstream
    ``GET /models`` call and must never be echoed, logged, or persisted.
    ``repr=False`` keeps it out of Pydantic reprs (and therefore logs).
    """

    provider: str
    api_key: str = Field(..., min_length=1, max_length=512, repr=False)
    base_url: str | None = Field(default=None, max_length=2048)


class LlmModelDiscoveryResponse(BaseModel):
    provider: str
    models: list[str] = []
    source: Literal["live"] = "live"
