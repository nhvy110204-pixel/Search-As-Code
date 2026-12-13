from pydantic import BaseModel


class LlmProviderCatalogResponse(BaseModel):
    """One BYOK provider as the settings/composer UI may offer it."""

    id: str
    label: str
    default_model: str | None = None
    requires_model: bool = False
    supports_base_url: bool = False
    supports_reasoning_effort: bool = False
    api_keys_url: str | None = None
    model_placeholder: str = ""
    models: list[str] = []
    # Per-model reasoning levels; models absent here accept none.
    efforts_by_model: dict[str, list[str]] = {}
