from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.core.database import SessionLocal, get_db
from app.core.internal_sdk_auth import SDKTaskContext, get_sdk_task_context
from app.core.llm.pricing import estimate_cost_usd
from app.core.unit_of_work import UnitOfWork
from app.services.llm.gateway import get_llm_gateway
from app.sdk.low_level.retrieval import (
    document_outline as backend_document_outline,
    log_sdk_operation_async, retrieve as backend_retrieve,
    fanout_detailed as backend_fanout_detailed,
    list_document_summaries as backend_list_summaries, sdk_task_context,
)
from app.models.chat_stream_run import ChatStreamRun
from app.models.sac_task import SACTask
from app.sdk.low_level.spill import read_spill_slice, resolve_spill_path
from app.observability.metrics import SDK_FANOUT_ENDPOINT_CONCURRENCY_CLAMPED_TOTAL
from app.shared.enums import TaskStatus
from app.shared.language import detect_response_language
from app.services.agent.budget_service import (
    mark_task_budget_exceeded_async,
    record_platform_daily_usage_async,
    record_task_usage_async,
)
from app.services.user.llm_key_resolver import resolve_user_llm_config

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/internal/sdk", tags=["Internal SDK"])
_translated_query_cache: OrderedDict[tuple[str, str], str] = OrderedDict()
_translated_query_cache_lock = asyncio.Lock()
_TRANSLATED_QUERY_CACHE_LIMIT = 512
_CROSS_LANGUAGE_FALLBACK_SCORE = 0.42


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=12_000)
    source: str = Field(default="index", max_length=30)
    limit: int = Field(default=10, ge=1, le=100)
    filters: dict[str, Any] | None = None


class FanoutRequest(BaseModel):
    base_query: str = Field(min_length=1, max_length=12_000)
    variants: list[str] = Field(min_length=1, max_length=64)
    concurrency: int = Field(
        default=settings.SDK_FANOUT_MAX_CONCURRENCY,
        ge=1,
        le=settings.SDK_FANOUT_REQUEST_MAX_CONCURRENCY,
    )
    timeout_s: float | None = Field(default=None, gt=0, le=120)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=100)
    model: str = Field(default="default", max_length=100)


class LLMQueryRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=30_000)


class ReadSpillRequest(BaseModel):
    locator: str = Field(min_length=1, max_length=128)
    offset_chars: int = Field(default=0, ge=0)
    limit_chars: int = Field(default=8000, ge=1, le=8000)


class ExtractManyRequest(BaseModel):
    items: list[dict[str, Any]] = Field(min_length=1, max_length=50)
    instruction: str = Field(min_length=1, max_length=8_000)
    response_schema: dict[str, Any] = Field(alias="schema")
    concurrency: int = Field(default=5, ge=1, le=16)


def _context_manager(context: SDKTaskContext):
    evidence_dir = Path(settings.EVIDENCE_STORAGE_ROOT) / str(context.task_id)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    return sdk_task_context(
        task_id=str(context.task_id), user_id=str(context.user_id),
        project_id=str(context.project_id), turn_number=context.turn_number,
        evidence_dir=str(evidence_dir),
    )


def _resolve_user_keys(db: Session, context: SDKTaskContext) -> dict[str, Any]:
    with UnitOfWork(db, read_only=True) as uow:
        resolved = resolve_user_llm_config(uow, context.user_id)
        return {
            "user_api_keys": resolved.api_keys,
            "user_llm_config": resolved.personal_config,
        }


async def _record_embedding_usage(context: SDKTaskContext, token_estimate: int) -> float:
    """Charge the embedding usage without blocking the event loop."""
    cost = max(0, token_estimate) * settings.ESTIMATED_EMBEDDING_COST_PER_1K_TOKENS_USD / 1000
    exceeded = await record_task_usage_async(context.task_id, token_estimate, cost)
    if await record_platform_daily_usage_async(context.user_id, token_estimate, cost):
        await mark_task_budget_exceeded_async(context.task_id)
        exceeded = True
    if exceeded:
        raise HTTPException(status_code=429, detail="Task usage budget exceeded")
    return cost


@router.post("/retrieve")
async def retrieve(
    payload: RetrieveRequest,
    context: SDKTaskContext = Depends(get_sdk_task_context),
    db: Session = Depends(get_db),
):
    with _context_manager(context):
        hits = await backend_retrieve(
            payload.query, source=payload.source, limit=payload.limit, filters=payload.filters,
        )
    estimated_tokens = max(1, len(payload.query) // 4)
    await _record_embedding_usage(context, estimated_tokens)

    # Multilingual embedding search can miss English passages for Vietnamese
    # queries. Keep the original results and add an English query only when
    # the first pass has no strong match. The translation contains no document
    # content and uses the same configured provider/BYOK path as other SDK LLM calls.
    best_score = max((hit.score for hit in hits), default=0.0)
    if (
        payload.source in {"index", "embedding_store"}
        and detect_response_language(payload.query) == "vi"
        and best_score < _CROSS_LANGUAGE_FALLBACK_SCORE
    ):
        cache_key = (str(context.project_id), payload.query.strip().casefold())
        async with _translated_query_cache_lock:
            english_query = _translated_query_cache.get(cache_key)
            if english_query:
                _translated_query_cache.move_to_end(cache_key)
        if not english_query:
            resolved_keys = _resolve_user_keys(db, context)
            translation_prompt = (
                "Translate the following Vietnamese information-retrieval query into concise English. "
                "Preserve names, code identifiers, and technical terms. Return only the English query, "
                "with no explanation or quotation marks.\n\n"
                f"Query: {payload.query}"
            )
            try:
                english_query, input_tokens, output_tokens = await _llm_response(
                    resolved_keys, translation_prompt
                )
                english_query = english_query.strip().strip('"`')
            except Exception:
                logger.warning("Cross-language retrieval query translation failed", exc_info=True)
                english_query = ""
            if english_query:
                await _record_llm_usage(
                    context,
                    input_tokens,
                    output_tokens,
                    platform_key=not bool(
                        resolved_keys.get("user_llm_config")
                        or any(resolved_keys.get("user_api_keys", {}).values())
                    ),
                )
                async with _translated_query_cache_lock:
                    _translated_query_cache[cache_key] = english_query
                    _translated_query_cache.move_to_end(cache_key)
                    while len(_translated_query_cache) > _TRANSLATED_QUERY_CACHE_LIMIT:
                        _translated_query_cache.popitem(last=False)

        if english_query and english_query.casefold() != payload.query.strip().casefold():
            with _context_manager(context):
                translated_hits = await backend_retrieve(
                    english_query,
                    source=payload.source,
                    limit=payload.limit,
                    filters=payload.filters,
                )
            translated_tokens = max(1, len(english_query) // 4)
            await _record_embedding_usage(context, translated_tokens)
            by_id = {hit.id: hit for hit in hits}
            for hit in translated_hits:
                previous = by_id.get(hit.id)
                if previous is None or hit.score > previous.score:
                    by_id[hit.id] = hit
            hits = sorted(by_id.values(), key=lambda hit: hit.score, reverse=True)[:payload.limit]
    return [hit.model_dump(mode="json") for hit in hits]


@router.post("/fanout")
async def fanout(
    payload: FanoutRequest,
    context: SDKTaskContext = Depends(get_sdk_task_context),
):
    """Run fanout in the backend process so local and runner share semantics."""
    # Retrieval runs in this API process, so the request's concurrency is
    # clamped to the endpoint limit; the sandbox SDK keeps its own default.
    effective_concurrency = max(
        1, min(payload.concurrency, settings.SDK_FANOUT_ENDPOINT_MAX_CONCURRENCY)
    )
    if effective_concurrency != payload.concurrency:
        SDK_FANOUT_ENDPOINT_CONCURRENCY_CLAMPED_TOTAL.inc()
        logger.warning(
            "Clamping internal fanout concurrency task_id=%s requested=%s effective=%s",
            context.task_id,
            payload.concurrency,
            effective_concurrency,
        )
    with _context_manager(context):
        outcome = await backend_fanout_detailed(
            payload.base_query,
            payload.variants,
            concurrency=effective_concurrency,
            timeout_s=payload.timeout_s,
        )
    return {
        "hits": [hit.model_dump(mode="json") for hit in outcome.hits],
        "variant_status": outcome.variant_status,
        "degraded": outcome.degraded,
        "total_before_dedup": outcome.total_before_dedup,
        "status": outcome.status,
    }


@router.get("/document-summaries")
def document_summaries(context: SDKTaskContext = Depends(get_sdk_task_context)):
    with _context_manager(context):
        return backend_list_summaries()


@router.get("/document-outline")
def document_outline(
    document_id: str | None = None,
    limit: int = 200,
    context: SDKTaskContext = Depends(get_sdk_task_context),
):
    with _context_manager(context):
        return backend_document_outline(document_id=document_id, limit=limit)


def _resolve_run_spill_dir(db: Session, context: SDKTaskContext, locator: str) -> Path:
    """Resolve the current run's spill dir for ``locator``.

    The executor writes spill files under ``SANDBOX_WORKSPACE_ROOT/<run_id>``
    while the SDK token carries the SACTask id, so resolve run_id through
    ``chat_stream_runs.sac_task_id`` (ownership re-checked against the token
    user). Falls back to a workspace dir named by the task id (runs without a
    linked SACTask row use ``task_id == run_id``). No directory scan: a spill
    locator from another run must never resolve here.
    """
    workspace_root = Path(settings.SANDBOX_WORKSPACE_ROOT)
    candidates: list[Path] = []
    run = (
        db.query(ChatStreamRun)
        .filter(
            ChatStreamRun.sac_task_id == context.task_id,
            ChatStreamRun.is_deleted.is_(False),
        )
        .order_by(ChatStreamRun.created_at.desc())
        .first()
    )
    if run is not None and run.user_id == context.user_id:
        candidates.append(workspace_root / str(run.id))
    candidates.append(workspace_root / str(context.task_id))
    for candidate in candidates:
        path = resolve_spill_path(candidate / "spill", locator)
        if path.is_file():
            return path.parent
    raise HTTPException(status_code=404, detail="Spill file not found for this run")


@router.post("/read-spill")
def read_spill(
    payload: ReadSpillRequest,
    context: SDKTaskContext = Depends(get_sdk_task_context),
    db: Session = Depends(get_db),
):
    """Serve a bounded slice of a spilled sandbox output for this run only."""
    try:
        spill_dir = _resolve_run_spill_dir(db, context, payload.locator)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        return read_spill_slice(
            spill_dir, payload.locator,
            offset_chars=payload.offset_chars, limit_chars=payload.limit_chars,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/embed")
async def embed(
    payload: EmbedRequest,
    context: SDKTaskContext = Depends(get_sdk_task_context),
):
    started = time.perf_counter()
    # Phase 1: embeddings go through LLMGateway (shared route resolution,
    # platform-key rotation, client pool and step-boundary retry).
    vectors = await get_llm_gateway().embed(
        payload.texts,
        model=settings.EMBEDDING_MODEL_NAME,
        caller="internal_sdk.embed",
    )
    token_estimate = sum(max(1, len(text) // 4) for text in payload.texts)
    embedding_cost = await _record_embedding_usage(context, token_estimate)
    with _context_manager(context):
        await log_sdk_operation_async(
            "embed", {"text_count": len(payload.texts), "model": payload.model},
            len(vectors), int((time.perf_counter() - started) * 1000), embedding_cost,
        )
    return vectors


async def _llm_response(resolved_keys: dict[str, Any], prompt: str) -> tuple[str, int, int]:
    # Every internal-SDK LLM call (query, extract-many and the
    # cross-language retrieval translation) goes through LLMGateway with the
    # shared resolver precedence; every provider is served by its native
    # gateway adapter.
    gateway = get_llm_gateway()
    prepared = gateway.prepare_call(
        user_llm_config=resolved_keys.get("user_llm_config"),
        legacy_api_keys=resolved_keys.get("user_api_keys"),
        model_override=settings.CHAT_MODEL_NAME,
        caller="internal_sdk.llm",
    )
    result = await gateway.complete(prepared, [{"role": "user", "content": prompt}])
    content = str(result.content or "")
    input_tokens = result.input_tokens or max(1, len(prompt) // 4)
    output_tokens = result.output_tokens or max(1, len(content) // 4)
    return content, int(input_tokens), int(output_tokens)


async def _record_llm_usage(
    context: SDKTaskContext,
    input_tokens: int,
    output_tokens: int,
    *,
    platform_key: bool,
) -> float:
    """Charge the LLM usage without blocking the event loop."""
    token_count = max(0, input_tokens) + max(0, output_tokens)
    cost = estimate_cost_usd(
        settings.CHAT_MODEL_NAME,
        max(0, input_tokens),
        max(0, output_tokens),
        fallback_input_per_1k=settings.ESTIMATED_INPUT_COST_PER_1K_TOKENS_USD,
        fallback_output_per_1k=settings.ESTIMATED_OUTPUT_COST_PER_1K_TOKENS_USD,
    )
    exceeded = await record_task_usage_async(context.task_id, token_count, cost)
    if platform_key and await record_platform_daily_usage_async(
        context.user_id, token_count, cost
    ):
        await mark_task_budget_exceeded_async(context.task_id)
        exceeded = True
    if exceeded:
        raise HTTPException(status_code=429, detail="Task usage budget exceeded")
    return cost


@router.post("/llm/query")
async def query_llm(
    payload: LLMQueryRequest,
    context: SDKTaskContext = Depends(get_sdk_task_context),
    db: Session = Depends(get_db),
):
    started = time.perf_counter()
    resolved_keys = _resolve_user_keys(db, context)
    content, input_tokens, output_tokens = await _llm_response(resolved_keys, payload.prompt)
    cost = await _record_llm_usage(
        context, input_tokens, output_tokens,
        platform_key=not bool(
            resolved_keys.get("user_llm_config")
            or any(resolved_keys.get("user_api_keys", {}).values())
        ),
    )
    with _context_manager(context):
        await log_sdk_operation_async(
            "query_llm", {"prompt_length": len(payload.prompt)}, 1,
            int((time.perf_counter() - started) * 1000), cost,
        )
    return {"content": content, "input_tokens": input_tokens, "output_tokens": output_tokens, "cost_usd": cost}


@router.post("/llm/extract-many")
async def extract_many(
    payload: ExtractManyRequest,
    context: SDKTaskContext = Depends(get_sdk_task_context),
    db: Session = Depends(get_db),
):
    started = time.perf_counter()
    user_keys = _resolve_user_keys(db, context)
    semaphore = asyncio.Semaphore(payload.concurrency)
    async def extract(item):
        prompt = (
            f"{payload.instruction}\n\nItem:\n{json.dumps(item, ensure_ascii=False)}\n\n"
            f"Return only one JSON object matching this schema:\n{json.dumps(payload.response_schema, ensure_ascii=False)}"
        )
        async with semaphore:
            try:
                content, input_tokens, output_tokens = await _llm_response(user_keys, prompt)
                cost = await _record_llm_usage(
                    context, input_tokens, output_tokens,
                    platform_key=not bool(
                        user_keys.get("user_llm_config")
                        or any(user_keys.get("user_api_keys", {}).values())
                    ),
                )
                with _context_manager(context):
                    await log_sdk_operation_async(
                        "llm_extract_item", {"input_tokens": input_tokens, "output_tokens": output_tokens},
                        1, None, cost,
                    )
                return {"matches": True, "data": json.loads(content), "confidence": 1.0}
            except Exception:
                logger.exception("SDK structured extraction failed task_id=%s", context.task_id)
                return {"matches": False, "error": "Extraction failed", "confidence": 0.0}
    results = await asyncio.gather(*(extract(item) for item in payload.items))
    with _context_manager(context):
        await log_sdk_operation_async(
            "extract_many", {"instruction": payload.instruction, "items_count": len(payload.items)},
            len(results), int((time.perf_counter() - started) * 1000),
        )
    return results
