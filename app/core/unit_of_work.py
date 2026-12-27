from contextlib import AbstractContextManager
from sqlalchemy.orm import Session
import logging

from app.repositories.user import UserRepository
from app.repositories.project import ProjectRepository
from app.repositories.document import DocumentRepository
from app.repositories.document_chunk import DocumentChunkRepository
from app.repositories.document_chunk_link import DocumentChunkLinkRepository
from app.repositories.ingestion_task import IngestionTaskRepository
from app.repositories.chat_session import ChatSessionRepository
from app.repositories.chat_message import ChatMessageRepository
from app.repositories.chat_stream_run import ChatStreamRunRepository
from app.repositories.chat_stream_event import ChatStreamEventRepository
from app.repositories.audit_log import AuditLogRepository
from app.repositories.api_key import APIKeyRepository
from app.repositories.user_preference import UserPreferenceRepository
from app.repositories.sac_task import SACTaskRepository
from app.repositories.sdk_operation import SDKOperationRepository
from app.repositories.task_artifact import TaskArtifactRepository
from app.repositories.user_llm_key import UserLLMKeyRepository
from app.repositories.agent_tool_call import AgentToolCallRepository
from app.repositories.user_memory import UserMemoryRepository
from app.repositories.memory_event import MemoryEventRepository
from app.repositories.system_config import SystemConfigRepository
from app.repositories.chat_history_checkpoint import ChatHistoryCheckpointRepository
from app.repositories.session_event import SessionEventRepository
from app.repositories.session_event_archive import SessionEventArchiveRepository

logger = logging.getLogger(__name__)


class UnitOfWork(AbstractContextManager):

    def __init__(self, db: Session, read_only: bool = False):
        self.db: Session = db
        self.read_only = read_only
        self._committed = False
        # add repositories
        self.users = UserRepository(self.db)
        self.projects = ProjectRepository(self.db)
        self.documents = DocumentRepository(self.db)
        self.document_chunks = DocumentChunkRepository(self.db)
        self.document_chunk_links = DocumentChunkLinkRepository(self.db)
        self.ingestion_tasks = IngestionTaskRepository(self.db)
        self.chat_sessions = ChatSessionRepository(self.db)
        self.chat_messages = ChatMessageRepository(self.db)
        self.chat_stream_runs = ChatStreamRunRepository(self.db)
        self.chat_stream_events = ChatStreamEventRepository(self.db)
        self.audit_logs = AuditLogRepository(self.db)
        self.api_keys = APIKeyRepository(self.db)
        self.user_preferences = UserPreferenceRepository(self.db)
        self.sac_tasks = SACTaskRepository(self.db)
        self.sdk_operations = SDKOperationRepository(self.db)
        self.task_artifacts = TaskArtifactRepository(self.db)
        self.user_llm_keys = UserLLMKeyRepository(self.db)
        self.agent_tool_calls = AgentToolCallRepository(self.db)
        self.user_memories = UserMemoryRepository(self.db)
        self.memory_events = MemoryEventRepository(self.db)
        self.system_configs = SystemConfigRepository(self.db)
        self.chat_history_checkpoints = ChatHistoryCheckpointRepository(self.db)
        self.session_events = SessionEventRepository(self.db)
        self.session_event_archives = SessionEventArchiveRepository(self.db)

    def __call__(self):
        return self

    def __enter__(self):
        logger.debug("Entering UnitOfWork (read_only=%s)", self.read_only)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
            try:
                if exc_type is not None:
                    logger.debug("UnitOfWork exiting with exception; rolling back")
                    self._safe_rollback()
                    return False 

                if self.read_only:
                    logger.debug("UnitOfWork read-only: rolling back to discard changes")
                    self._safe_rollback()
                else:
                    logger.debug("UnitOfWork committing transaction")
                    self.db.commit()
                    self._committed = True
            except Exception:
                logger.exception("Error occurred during UnitOfWork exit processing")
                self._safe_rollback()
                raise

    def _safe_rollback(self) -> None:
        """Rollback không được làm mất lỗi gốc đang được xử lý."""
        try:
            self.db.rollback()
        except Exception:
            logger.exception("UnitOfWork rollback failed")

    def commit(self):
        logger.debug("UnitOfWork explicit commit")
        self.db.commit()
        self._committed = True

    def rollback(self):
        logger.debug("UnitOfWork explicit rollback")
        self.db.rollback()
