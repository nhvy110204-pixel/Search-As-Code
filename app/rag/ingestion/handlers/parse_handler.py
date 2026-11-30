import logging
import os
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID

from app.core.compression import decompress_data
from app.observability.metrics import track_step_duration
from app.rag.parsing import get_parse_service
from app.rag.parsing.types import ParsedDocument, ParserError

logger = logging.getLogger(__name__)

_PRIVATE_BLOCK_KEYS = frozenset({"file_path", "storage_path", "file_content"})


def _safe_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def sanitize(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                str(key): sanitize(item)
                for key, item in value.items()
                if str(key) not in _PRIVATE_BLOCK_KEYS
            }
        if isinstance(value, list):
            return [sanitize(item) for item in value]
        if isinstance(value, tuple):
            return [sanitize(item) for item in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    return [sanitize(block) for block in blocks]


def _read_document_bytes(document: Any) -> bytes:
    file_content = document.file_content
    if file_content:
        return decompress_data(file_content) if document.is_compressed else file_content

    storage_path = document.storage_path
    if not storage_path:
        raise ParserError(f"No source content is available for {document.file_name}.")

    source_path = Path(storage_path)
    if not source_path.is_file():
        raise ParserError(f"Stored source file not found: {source_path}")
    return source_path.read_bytes()


def _store_parse_metadata(
    document: Any,
    pipeline_state: Any,
    parsed: ParsedDocument,
) -> None:
    metadata = {
        "source_hash": parsed.source_hash,
        "parser_signature": parsed.parser_signature,
        "parser_engine": parsed.engine,
        "has_structure": parsed.has_structure,
        "blocks": _safe_blocks(parsed.blocks or []),
    }
    pipeline_state.parse.metadata.update(metadata)
    if parsed.pages:
        page_ranges = [
            {
                "page_index": page["page_index"],
                "start": page["start"],
                "end": page["end"],
            }
            for page in parsed.pages
            if type(page.get("page_index")) is int
            and type(page.get("start")) is int
            and type(page.get("end")) is int
        ]
        if page_ranges:
            pipeline_state.parse.metadata["pages"] = page_ranges
        else:
            pipeline_state.parse.metadata["pages"] = _safe_blocks(parsed.pages)
    else:
        pipeline_state.parse.metadata["pages"] = []
    document_metadata = document.processing_metadata or {}
    if not isinstance(document_metadata, dict):
        document_metadata = {}
    previous_summary = document_metadata.get("summary")
    if (
        isinstance(previous_summary, dict)
        and previous_summary.get("source_digest") != parsed.source_hash
    ):
        document_metadata["summary"] = {
            **previous_summary,
            "status": "stale",
        }
    document_metadata["parser"] = metadata
    document.processing_metadata = document_metadata


@track_step_duration("parse")
async def parse_handler(
    uow: Any,
    document_id: UUID,
    project_id: UUID,
    pipeline_state: Any,
    task_id: UUID | None = None,
) -> dict[str, Any]:
    document = uow.documents.get(document_id)
    if not document:
        raise ValueError(f"Document {document_id} not found")

    temporary_path: str | None = None
    try:
        source_bytes = _read_document_bytes(document)
        suffix = Path(document.file_name).suffix or ".bin"
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=suffix,
            prefix="ragflash-parse-",
            delete=False,
        ) as temporary_file:
            temporary_file.write(source_bytes)
            temporary_path = temporary_file.name

        parsed = get_parse_service().parse(temporary_path)
        document.markdown_content = parsed.markdown
        _store_parse_metadata(document, pipeline_state, parsed)
        uow.commit()

        return {
            "parser_signature": parsed.parser_signature,
            "parser_engine": parsed.engine,
            "source_hash": parsed.source_hash,
        }
    except ParserError:
        logger.error(
            "Parsing failed for document %s",
            document_id,
            extra={"project_id": str(project_id), "task_id": str(task_id) if task_id else None},
            exc_info=True,
        )
        raise
    finally:
        if temporary_path:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("Failed to remove parse temporary file %s", temporary_path, exc_info=True)
