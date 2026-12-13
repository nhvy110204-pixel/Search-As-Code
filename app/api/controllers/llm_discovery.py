from fastapi import APIRouter, Depends

from app.api.dependencies.auth import get_current_user
from app.models.user import User
from app.schemas.dto.llm_discovery import (
    LlmModelDiscoveryRequest,
    LlmModelDiscoveryResponse,
)
from app.services.llm.model_discovery_service import ModelDiscoveryService

router = APIRouter(prefix="/llm-discovery", tags=["LLM Discovery"])


def get_model_discovery_service() -> ModelDiscoveryService:
    return ModelDiscoveryService()


@router.post("/models", response_model=LlmModelDiscoveryResponse)
async def discover_models(
    payload: LlmModelDiscoveryRequest,
    current_user: User = Depends(get_current_user),
    service: ModelDiscoveryService = Depends(get_model_discovery_service),
):
    return await service.list_models(payload)
