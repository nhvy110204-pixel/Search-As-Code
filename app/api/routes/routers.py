from fastapi import APIRouter
from app.api.controllers.users import router as users_router
from app.api.controllers.auth import router as auth_router
from app.api.controllers.project import router as project_router
from app.api.controllers.document import router as document_router
from app.api.controllers.document_chunk import router as document_chunk_router
from app.api.controllers.chat_session import router as chat_session_router
from app.api.controllers.chat_message import router as chat_message_router
from app.api.controllers.chat import router as chat_router
from app.api.controllers.chat import session_events_router
from app.api.controllers.ingestion import router as ingestion_router, tasks_router
from app.api.controllers.settings import router as settings_router
from app.api.controllers.models import router as models_router
from app.api.controllers.search import router as search_router
from app.api.controllers.source_preview import router as source_preview_router
from app.api.controllers.user_llm_keys import router as user_llm_keys_router
from app.api.controllers.llm_catalog import router as llm_catalog_router
from app.api.controllers.llm_discovery import router as llm_discovery_router
from app.api.controllers.usage import router as usage_router
from app.api.controllers.internal_sdk import router as internal_sdk_router
from app.api.controllers.task_artifacts import router as task_artifacts_router
from app.api.controllers.memory import router as memory_router
from app.api.controllers.admin_runtime_config import router as admin_runtime_config_router

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(auth_router)
api_router.include_router(users_router)
api_router.include_router(project_router)
api_router.include_router(document_router)
api_router.include_router(document_chunk_router)
api_router.include_router(chat_session_router)
api_router.include_router(chat_message_router)
api_router.include_router(chat_router)
api_router.include_router(session_events_router)
api_router.include_router(ingestion_router)
api_router.include_router(tasks_router)
api_router.include_router(settings_router)
api_router.include_router(models_router)
api_router.include_router(search_router)
api_router.include_router(source_preview_router)
api_router.include_router(user_llm_keys_router)
api_router.include_router(llm_catalog_router)
api_router.include_router(llm_discovery_router)
api_router.include_router(usage_router)
api_router.include_router(internal_sdk_router)
api_router.include_router(task_artifacts_router)
api_router.include_router(memory_router)
api_router.include_router(admin_runtime_config_router)

__all__ = ["api_router"]
