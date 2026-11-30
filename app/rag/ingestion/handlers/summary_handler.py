from uuid import UUID
from typing import Dict, Any
import logging
from openai import AsyncOpenAI

from app.config.settings import settings
from app.observability.metrics import track_cost, track_step_duration
from app.core.utils import get_chat_cost
from app.core.retry import retry_with_backoff

logger = logging.getLogger(__name__)


@retry_with_backoff(max_retries=2, base_delay=1.0, timeout_seconds=25.0)
async def _call_summarizer_api(client: AsyncOpenAI, model: str, messages: list, max_tokens: int, temperature: float):
    return await client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature
    )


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

    if not settings.LITELLM_PROXY_KEY:
        logger.warning("Summary generation skipped because the LLM proxy is not configured")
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
        client = AsyncOpenAI(
            api_key=settings.LITELLM_PROXY_KEY,
            base_url=settings.LITELLM_PROXY_URL
        )
        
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
        
        response = await _call_summarizer_api(
            client=client,
            model=settings.CHAT_MODEL_NAME,
            messages=messages,
            max_tokens=300,
            temperature=0.3
        )
        
        response_content = response.choices[0].message.content
        summary = response_content.strip() if isinstance(response_content, str) else ""
        if not summary:
            raise ValueError("summarizer returned empty content")
        
        if response.usage:
            prompt_tokens = response.usage.prompt_tokens
            completion_tokens = response.usage.completion_tokens
            cost = get_chat_cost(prompt_tokens, completion_tokens, settings.CHAT_MODEL_NAME)
            track_cost("summarization", cost)
        else:
            input_tokens = len(content) // 4
            output_tokens = len(summary) // 4
            cost = get_chat_cost(input_tokens, output_tokens, settings.CHAT_MODEL_NAME)
            track_cost("summarization", cost)
        
        pipeline_state.global_summary = summary
        summary_metadata.update(
            status="generated",
            model=settings.CHAT_MODEL_NAME,
        )
        pipeline_state.summary_metadata = summary_metadata
        
        logger.info(f"Generated OpenAI summary for document {document_id}")
        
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
