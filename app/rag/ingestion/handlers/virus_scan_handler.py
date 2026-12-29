from uuid import UUID
from typing import Dict, Any
import logging
from app.observability.metrics import track_step_duration

logger = logging.getLogger(__name__)


@track_step_duration("virus_scan")
async def virus_scan_handler(
    uow,
    document_id: UUID,
    project_id: UUID,
    pipeline_state
) -> Dict[str, Any]:
    document = uow.documents.get(document_id)

    if not document:
        raise ValueError(f"Document {document_id} not found")

    logger.info(f"Virus scan placeholder for document {document_id} - passing (MVP mode)")

    return {
        "scan_result": "clean",
        "threats": [],
        "scan_engine": "placeholder",
        "scan_timestamp": None,
    }
