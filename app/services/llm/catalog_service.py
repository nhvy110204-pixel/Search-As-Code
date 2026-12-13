from app.config.settings import settings
from app.core.llm.catalog import PROVIDER_CATALOG, supported_reasoning_efforts
from app.core.logger import service_boundary
from app.schemas.dto.llm_catalog import LlmProviderCatalogResponse


class LlmCatalogService:
    """Read-only provider catalog for settings/composer surfaces.

    The catalog is static deployment data (see ``core.llm.catalog``), so
    this service needs no repository/UoW; it only resolves each entry's
    effective default model against current settings and derives the
    per-model reasoning levels from the shared family table.
    """

    @service_boundary("List LLM Provider Catalog")
    def list_providers(self) -> list[LlmProviderCatalogResponse]:
        providers: list[LlmProviderCatalogResponse] = []
        for entry in PROVIDER_CATALOG:
            default_model = entry.default_model or settings.CHAT_MODEL_NAME
            efforts_by_model = {
                model: list(supported_reasoning_efforts(entry.id, model))
                for model in entry.models
                if supported_reasoning_efforts(entry.id, model)
            }
            providers.append(
                LlmProviderCatalogResponse(
                    id=entry.id,
                    label=entry.label,
                    default_model=default_model,
                    requires_model=entry.requires_model,
                    supports_base_url=entry.supports_base_url,
                    supports_reasoning_effort=bool(efforts_by_model),
                    api_keys_url=entry.api_keys_url,
                    model_placeholder=entry.model_placeholder or default_model,
                    models=list(entry.models),
                    efforts_by_model=efforts_by_model,
                )
            )
        return providers
