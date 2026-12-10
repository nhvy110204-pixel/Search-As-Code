from uuid import UUID
from typing import Dict, Any
import logging

from app.config.settings import settings
from app.observability.metrics import track_cost, track_step_duration
from app.core.utils import get_chat_cost
from app.services.llm.gateway import get_llm_gateway
from app.core.llm.resolver import resolve_llm_route
from app.core.llm.types import LLMError

logger = logging.getLogger(__name__)


@track_step_duration("summary")
async def summary_handler(
    uow,
    document_id: UUID,
    project_id: UUID,
    pipeline_state
) -> Dict[str, Any]:

    document = uow.documents.get(document_id)

    if not document:
        raise ValueError(f"Document {document_id} not found")

    if not document.markdown_content:
        raise ValueError(f"Document {document_id} has no markdown content")

    parser_metadata = (document.processing_metadata or {}).get("parser", {})
    if not isinstance(parser_metadata, dict):
        parser_metadata = {}
    summary_metadata = {
        "status": "missing",
        "source_digest": parser_metadata.get("source_hash"),
        "parser_signature": parser_metadata.get("parser_signature"),
    }

    # Phase 1: no hard-coded proxy check — the shared resolver decides
    # whether a platform/BYOK route is configured at all.
    route = resolve_llm_route()
    if not route.api_key:
        logger.warning("Summary generation skipped because no LLM route is configured")
        content_length = len(document.markdown_content)
        summary_metadata.update(
            status="placeholder",
            reason="llm_not_configured",
            character_count=content_length,
        )
        pipeline_state.global_summary = None
        pipeline_state.summary_metadata = summary_metadata
        return {
            "global_summary": None,
            "summary_metadata": summary_metadata,
        }

    try:
        content = document.markdown_content
        max_chars = 10000  # Approx 4000 tokens
        if len(content) > max_chars:
            content = content[:max_chars] + "..."

        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant that summarizes documents concisely. Provide a 2-3 sentence summary of the main topic and key points."
            },
            {
                "role": "user",
                "content": f"Summarize this document:\n\n{content}"
            }
        ]

        gateway = get_llm_gateway()
        prepared = gateway.prepare_call(
            temperature=0.3,
            max_tokens=300,
            caller="ingestion.summary",
        )
        result = await gateway.complete(prepared, messages)

        summary = (result.content or "").strip()
        if not summary:
            raise ValueError("summarizer returned empty content")

        if result.usage:
            prompt_tokens = result.input_tokens
            completion_tokens = result.output_tokens
        else:
            prompt_tokens = len(content) // 4
            completion_tokens = len(summary) // 4
        cost = get_chat_cost(prompt_tokens, completion_tokens, settings.CHAT_MODEL_NAME)
        track_cost("summarization", cost)

        pipeline_state.global_summary = summary
        summary_metadata.update(
            status="generated",
            model=settings.CHAT_MODEL_NAME,
        )
        pipeline_state.summary_metadata = summary_metadata

        logger.info(f"Generated summary for document {document_id}")

    except LLMError as exc:
        # Structured gateway failures: never leak provider details downstream.
        logger.error(
            "Document summary generation failed code=%s",
            exc.code.value,
            extra={"document_id": str(document_id), "error_type": type(exc).__name__},
        )
        pipeline_state.global_summary = None
        summary_metadata.update(
            status="failed",
            reason="generation_failed",
        )
        pipeline_state.summary_metadata = summary_metadata
    except Exception as exc:
        logger.error(
            "Document summary generation failed",
            extra={"document_id": str(document_id), "error_type": type(exc).__name__},
        )
        pipeline_state.global_summary = None
        summary_metadata.update(
            status="failed",
            reason="generation_failed",
        )
        pipeline_state.summary_metadata = summary_metadata

    return {
        "global_summary": pipeline_state.global_summary,
        "summary_metadata": pipeline_state.summary_metadata,
    }
