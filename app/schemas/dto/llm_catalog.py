from pydantic import BaseModel


class LlmProviderCatalogResponse(BaseModel):
    id: str
    label: str
    default_model: str | None = None
    requires_model: bool = False
    supports_base_url: bool = False
    supports_reasoning_effort: bool = False
    api_keys_url: str | None = None
    model_placeholder: str = ""
    models: list[str] = []

    efforts_by_model: dict[str, list[str]] = {}
