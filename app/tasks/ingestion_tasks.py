from uuid import UUID
import logging
import asyncio
from contextlib import contextmanager
from celery import Task
from app.tasks.celery_app import celery_app
from app.rag.ingestion.ingestion_pipeline import IngestionPipeline
from app.rag.ingestion.pipeline_state import PipelineState
from app.rag.ingestion.handlers.embed_handler import embed_handler
from app.core.unit_of_work import UnitOfWork
from app.core.database import SessionLocal
from app.observability.metrics import (
    track_ingestion_task_status,
    track_failed_chunks,
    set_active_tasks
)

logger = logging.getLogger(__name__)


class DatabaseTask(Task):
    @contextmanager
    def session_scope(self):
        """Mỗi lần thực thi task dùng session riêng, luôn đóng lại khi kết thúc.

        Session dùng chung cho mọi task khiến một transaction hỏng của task trước
        làm mọi task sau đều fail với InFailedSqlTransaction.
        """
        db = SessionLocal()
        try:
            yield db
        except Exception:
            try:
                db.rollback()
            except Exception:
                logger.exception("Session rollback failed")
            raise
        finally:
            db.close()

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        logger.error(f"Task {task_id} failed: {exc}")

        if self.request.retries >= self.max_retries:
            logger.warning(f"Task {task_id} exceeded max retries, sending to dead-letter queue")

            document_id = str(args[1]) if len(args) >= 2 else None
            try:
                with self.session_scope() as db:
                    with UnitOfWork(db) as uow:
                        if len(args) >= 1:
                            task_id_uuid = UUID(args[0])
                            uow.ingestion_tasks.update_task_progress(
                                task_id_uuid,
                                "failed",
                                0.0,
                                error_message=f"Task failed after {self.max_retries} retries: {str(exc)}",
                                last_error_step="unknown"
                            )
                            uow.commit()
            except Exception as e:
                logger.error(f"Failed to update task status on failure: {e}")

            # Không re-publish chính task này: worker cũng consume queue DLQ nên
            # sẽ tự lặp vô hạn và giữ task ở trạng thái retry mãi mãi.
            try:
                record_dead_letter.apply_async(
                    args=[str(args[0]) if args else str(task_id), document_id, str(exc)],
                    queue=f"{celery_app.conf.task_default_queue}_dlq",
                    routing_key=f"{celery_app.conf.task_default_queue}_dlq"
                )
            except Exception as e:
                logger.error(f"Failed to publish dead-letter record: {e}")

        super().on_failure(exc, task_id, args, kwargs, einfo)


@celery_app.task(bind=True, base=DatabaseTask, max_retries=3, retry_backoff=True, retry_jitter=True, retry_backoff_max=600)
def ingest_document(
    self,
    task_id: str,
    document_id: str,
    project_id: str,
    worker_id: str = None
):
    try:
        logger.info(f"Starting ingestion for document {document_id}, task {task_id}")

        set_active_tasks(1)

        with self.session_scope() as db:
            uow = UnitOfWork(db)
            existing_task = uow.ingestion_tasks.get(UUID(task_id))
            if existing_task and existing_task.status == "cancelled":
                logger.info(f"Task {task_id} was cancelled before execution. Aborting.")
                set_active_tasks(0)
                return {"status": "cancelled", "chunk_count": 0, "failed_chunk_ids": []}

            if not uow.documents.get(UUID(document_id)):
                logger.warning(f"Document {document_id} no longer exists; marking task {task_id} as failed.")
                uow.ingestion_tasks.update_task_progress(
                    UUID(task_id),
                    "failed",
                    0.0,
                    error_message=f"Document {document_id} not found",
                    last_error_step="document_lookup"
                )
                uow.commit()
                set_active_tasks(0)
                return {"status": "failed", "chunk_count": 0, "failed_chunk_ids": []}

            uow.ingestion_tasks.update_task_progress(
                UUID(task_id),
                "processing",
                0.0,
                worker_id=worker_id
            )
            uow.commit()

        track_ingestion_task_status("processing")

        with self.session_scope() as db:
            uow = UnitOfWork(db)
            pipeline = IngestionPipeline(uow)

            result = asyncio.run(pipeline.execute_async(
                UUID(task_id),
                UUID(document_id),
                UUID(project_id),
                worker_id
            ))

        if result.get("status") == "cancelled":
            logger.info(f"Task {task_id} was cancelled during execution.")
        elif result.get("failed_chunk_ids"):
            track_ingestion_task_status("completed_with_warnings")
            track_failed_chunks(document_id, len(result["failed_chunk_ids"]))
        else:
            track_ingestion_task_status("completed")

        logger.info(f"Completed ingestion for document {document_id}: {result}")

        set_active_tasks(0)

        return result

    except Exception as e:
        logger.error(f"Ingestion failed for document {document_id}: {e}")

        is_cancelled = False
        try:
            with self.session_scope() as db:
                uow = UnitOfWork(db)
                current_task = uow.ingestion_tasks.get(UUID(task_id))
                if current_task and current_task.status == "cancelled":
                    is_cancelled = True
                else:
                    uow.ingestion_tasks.increment_attempts(UUID(task_id))
                    uow.commit()
        except Exception:
            logger.exception("Failed to record ingestion attempt")

        track_ingestion_task_status("failed")
        set_active_tasks(0)

        if is_cancelled:
            return {"status": "cancelled", "chunk_count": 0, "failed_chunk_ids": []}

        raise self.retry(exc=e, countdown=60 * (2 ** self.request.retries))


@celery_app.task(name="app.tasks.ingestion_tasks.record_dead_letter")
def record_dead_letter(ingestion_task_id: str, document_id: str, error: str):
    """Ghi nhận task chết: task này không re-queue nên không tạo vòng lặp vô hạn."""
    logger.error(f"Dead-letter recorded for ingestion task {ingestion_task_id} (document={document_id}): {error}")
    return {"status": "recorded", "ingestion_task_id": ingestion_task_id}


@celery_app.task(
    bind=True,
    base=DatabaseTask,
    max_retries=3,
    retry_backoff=True,
    retry_jitter=True,
)
def reembed_failed_chunks(
    self,
    document_id: str,
    failed_chunk_ids: list[str],
    worker_id: str = None
):
    try:
        logger.info(f"Re-embedding {len(failed_chunk_ids)} failed chunks for document {document_id}")
        with self.session_scope() as db:
            uow = UnitOfWork(db)
            pipeline_state = PipelineState()
            pipeline_state.new_chunk_ids = failed_chunk_ids

            result = asyncio.run(embed_handler(
                uow,
                UUID(document_id),
                UUID("00000000-0000-0000-0000-000000000000"),  
                pipeline_state
            ))
            
            uow.commit()
        
        logger.info(f"Completed re-embedding for document {document_id}: {result}")
        return {"status": "completed", "reembedded_count": len(result.get("embedded_chunk_ids", []))}
        
    except Exception as e:
        logger.error(f"Re-embedding failed for document {document_id}: {e}")
        raise self.retry(exc=e, countdown=60 * (2 ** self.request.retries))



@celery_app.task(
    bind=True,
    base=DatabaseTask,
)
def process_dead_letter_queue(self):
    try:
        logger.info("Processing dead-letter queue")
        logger.warning("Dead-letter queue processing not fully implemented")
        
        return {"status": "not_implemented"}
        
    except Exception as e:
        logger.error(f"Failed to process dead-letter queue: {e}")
        raise
