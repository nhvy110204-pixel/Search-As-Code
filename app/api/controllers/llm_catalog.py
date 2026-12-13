from fastapi import APIRouter, Depends

from app.api.dependencies.auth import get_current_user
from app.models.user import User
from app.schemas.dto.llm_catalog import LlmProviderCatalogResponse
from app.services.llm.catalog_service import LlmCatalogService

router = APIRouter(prefix="/llm-providers", tags=["LLM Providers"])


def get_llm_catalog_service() -> LlmCatalogService:
    return LlmCatalogService()


@router.get("/", response_model=list[LlmProviderCatalogResponse])
def list_llm_providers(
    current_user: User = Depends(get_current_user),
    service: LlmCatalogService = Depends(get_llm_catalog_service),
):
    return service.list_providers()
