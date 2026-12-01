from fastapi import APIRouter, Query, Depends
from typing import Optional
from app.api.dependencies.auth import get_current_user
from app.models.user import User
from app.schemas.dto.models import ModelsResponse, OpenAIModelsRequest, AnthropicModelsRequest, IBMModelsRequest
from app.services.llm.llm_model_service import ModelService

router = APIRouter(prefix="/models", tags=["Models"])

@router.post("/openai", response_model=ModelsResponse)
def get_openai_models(payload: OpenAIModelsRequest, current_user: User = Depends(get_current_user)):
    return ModelService.get_openai_models(payload.api_key)

@router.post("/anthropic", response_model=ModelsResponse)
def get_anthropic_models(payload: AnthropicModelsRequest, current_user: User = Depends(get_current_user)):
    return ModelService.get_anthropic_models(payload.api_key)

@router.get("/ollama", response_model=ModelsResponse)
def get_ollama_models(endpoint: Optional[str] = Query("http://localhost:11434"), current_user: User = Depends(get_current_user)):
    return ModelService.get_ollama_models(endpoint)

@router.post("/ibm", response_model=ModelsResponse)
def get_ibm_models(payload: IBMModelsRequest, current_user: User = Depends(get_current_user)):
    return ModelService.get_ibm_models(payload.endpoint, payload.api_key, payload.project_id)
