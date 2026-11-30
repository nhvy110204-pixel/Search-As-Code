from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import logging
import math
import os
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Sequence

from app.config.settings import settings
from app.core.logger import service_boundary

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchHit:
    embedding_id: str
    document_id: str
    project_id: str
    chunk_id: str | None
    content: str
    retrieval_score: float
    rerank_score: float | None = None
    page_index: int | None = None
    page_number: int | None = None
    crop: tuple[float, float, float, float] | None = None
    asset_type: str = "text"
    image_refs: tuple[str, ...] = ()
    source_digest: str | None = None
    parser_signature: str | None = None
    source_schema_version: int = 1


_MODEL_CACHE: OrderedDict[str, Any] = OrderedDict()
_MODEL_LOCK = Lock()


def clear_reranker_cache() -> None:
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()


def _sigmoid(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("reranker score must be finite")
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def _load_model(model_name: str) -> Any:
    cache_dir = Path(settings.RERANKER_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_dir))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_dir / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_dir / "transformers"))

    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, cache_folder=str(cache_dir))


def warmup_reranker(model_name: str | None = None) -> bool:
    """Load the configured reranker once so the first search avoids model startup latency."""
    configured_model = model_name if model_name is not None else settings.RERANKER_MODEL_NAME
    if not configured_model:
        logger.info("Reranker preload skipped because no model is configured")
        return False
    model = _get_model(configured_model)
    if model is None:
        logger.warning(
            "Reranker preload did not complete; searches will use retrieval-order fallback",
            extra={"model": configured_model},
        )
        return False
    logger.info(
        "Reranker model is ready",
        extra={"model": configured_model, "cache_dir": settings.RERANKER_CACHE_DIR},
    )
    return True


def _get_model(
    model_name: str,
    loader: Callable[[str], Any] | None = None,
) -> Any | None:
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(model_name)
        if cached is not None:
            _MODEL_CACHE.move_to_end(model_name)
            return cached
        try:
            model = (loader or _load_model)(model_name)
        except ImportError as exc:
            logger.warning(
                "Reranker dependency unavailable; keeping Qdrant order",
                extra={"model": model_name, "error": str(exc)},
            )
            return None
        except Exception as exc:
            logger.warning(
                "Reranker model load failed; keeping Qdrant order",
                extra={"model": model_name, "error": str(exc)},
            )
            return None
        _MODEL_CACHE[model_name] = model
        _MODEL_CACHE.move_to_end(model_name)
        while len(_MODEL_CACHE) > max(1, settings.RERANKER_CACHE_SIZE):
            _MODEL_CACHE.popitem(last=False)
    return model


@service_boundary("Rerank Search Candidates")
def rerank_hits(
    query: str,
    candidates: Sequence[SearchHit],
    *,
    top_k: int,
    model_name: str | None = None,
    loader: Callable[[str], Any] | None = None,
) -> list[SearchHit]:
    requested = max(1, int(top_k))
    unique: list[SearchHit] = []
    seen: set[str] = set()
    for candidate in candidates[: max(1, settings.RERANKER_MAX_CANDIDATES)]:
        identity = candidate.chunk_id or candidate.embedding_id
        if identity in seen:
            continue
        seen.add(identity)
        unique.append(candidate)
    if not query.strip() or not unique:
        return unique[:requested]
    configured_model = model_name if model_name is not None else settings.RERANKER_MODEL_NAME
    if not configured_model:
        return unique[:requested]
    model = _get_model(configured_model, loader)
    if model is None:
        return unique[:requested]
    try:
        pairs = [(query, candidate.content) for candidate in unique]
        raw_scores = model.predict(
            pairs,
            batch_size=max(1, settings.RERANKER_BATCH_SIZE),
        )
        scores = list(raw_scores)
        if len(scores) != len(unique):
            raise ValueError(
                f"reranker returned {len(scores)} scores for {len(unique)} candidates"
            )
        ranked: list[SearchHit] = []
        for candidate, raw_score in zip(unique, scores):
            score = float(raw_score)
            if not math.isfinite(score):
                continue
            ranked.append(replace(candidate, rerank_score=_sigmoid(score)))
        if not ranked:
            raise ValueError("reranker returned no finite scores")
        ranked.sort(key=lambda hit: hit.rerank_score or 0.0, reverse=True)
        return ranked[:requested]
    except Exception as exc:
        logger.warning(
            "Reranker scoring failed; keeping Qdrant order",
            extra={"model": configured_model, "candidate_count": len(unique), "error": str(exc)},
        )
        return unique[:requested]
