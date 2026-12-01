"""Evaluate dense, hybrid, and hybrid+cross-encoder retrieval on a project corpus.

Example:
  python scripts/evaluate_rag.py --project-id <uuid> --document-id <uuid>
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any

from qdrant_client.http.models import FieldCondition, Filter, MatchValue

from app.config.settings import settings
from app.core.qdrant import qdrant_manager
from app.rag.embeddings.manager import EmbeddingManager
from app.services.rag.hybrid_retrieval import lexical_search, reciprocal_rank_fusion
from app.services.rag.reranker import SearchHit as RerankHit, rerank_hits

logging.disable(logging.WARNING)
DEFAULT_DATASET = Path(__file__).parents[1] / "tests" / "fixtures" / "rag_eval" / "python_programming.jsonl"


def read_dataset(path: Path) -> list[dict[str, Any]]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases:
        raise ValueError(f"No evaluation cases found in {path}")
    return cases


def _page(hit: dict[str, Any]) -> int | None:
    payload = hit.get("payload") or {}
    value = payload.get("page_index")
    if type(value) is int and value >= 0:
        return value + 1
    value = payload.get("page_number")
    return value if type(value) is int else None


def _to_rerank_hits(hits: list[dict[str, Any]]) -> list[RerankHit]:
    result = []
    for hit in hits:
        payload = hit.get("payload") or {}
        result.append(RerankHit(
            embedding_id=str(hit.get("embedding_id") or ""),
            document_id=str(payload.get("document_id") or ""),
            project_id=str(payload.get("project_id") or ""),
            chunk_id=str(payload.get("chunk_id")) if payload.get("chunk_id") else None,
            content=str(payload.get("content") or ""),
            retrieval_score=float(hit.get("score") or 0.0),
            page_index=payload.get("page_index"),
            page_number=payload.get("page_number"),
            crop=tuple(payload["crop"]) if payload.get("crop") else None,
            asset_type=str(payload.get("asset_type") or "text"),
            image_refs=tuple(payload.get("image_refs") or []),
            source_digest=payload.get("source_digest"),
            parser_signature=payload.get("parser_signature"),
            source_schema_version=int(payload.get("source_schema_version") or 1),
        ))
    return result


def _from_rerank_hit(hit: RerankHit) -> dict[str, Any]:
    return {
        "embedding_id": hit.embedding_id,
        "score": hit.rerank_score if hit.rerank_score is not None else hit.retrieval_score,
        "payload": {
            "document_id": hit.document_id,
            "project_id": hit.project_id,
            "chunk_id": hit.chunk_id,
            "content": hit.content,
            "page_index": hit.page_index,
            "page_number": hit.page_number,
            "asset_type": hit.asset_type,
        },
    }


def _measure(hits: list[dict[str, Any]], case: dict[str, Any], k: int = 5) -> tuple[bool | None, float | None]:
    if not case["answerable"]:
        return None, None
    gold_pages = set(case["gold_pages"])
    pages = [_page(hit) for hit in hits[:k]]
    ranks = [index for index, page in enumerate(pages, start=1) if page in gold_pages]
    return bool(ranks), 1.0 / min(ranks) if ranks else 0.0


def evaluate(project_id: str, document_id: str, dataset: list[dict[str, Any]], reranker_model: str | None) -> dict[str, Any]:
    provider = EmbeddingManager.get_provider(async_mode=False)
    project_filter = Filter(must=[
        FieldCondition(key="project_id", match=MatchValue(value=project_id)),
        FieldCondition(key="document_id", match=MatchValue(value=document_id)),
    ])
    modes = ("dense_vi", "hybrid_vi", "hybrid_en", "hybrid_en_rerank")
    per_mode: dict[str, list[dict[str, Any]]] = {key: [] for key in modes}
    case_results = []
    for case in dataset:
        started = time.perf_counter()
        vector = provider.embed_text(case["question"])
        dense_vi = qdrant_manager.search_vectors(
            collection_name=settings.QDRANT_COLLECTION_CHUNKS,
            query_vector=vector,
            limit=50,
            score_threshold=0.0,
            query_filter=project_filter,
        )
        dense_vi_ms = (time.perf_counter() - started) * 1000
        fts_started = time.perf_counter()
        lexical_vi = lexical_search(
            case["question"],
            project_ids=[project_id],
            document_id=document_id,
            limit=50,
        )
        hybrid_vi = reciprocal_rank_fusion(dense_vi, lexical_vi, limit=50)
        hybrid_vi_extra_ms = (time.perf_counter() - fts_started) * 1000

        # The English query is a human-curated retrieval paraphrase. This isolates
        # retrieval quality from variability in an LLM translation call.
        english_query = case["retrieval_query_en"]
        en_started = time.perf_counter()
        en_vector = provider.embed_text(english_query)
        dense_en = qdrant_manager.search_vectors(
            collection_name=settings.QDRANT_COLLECTION_CHUNKS,
            query_vector=en_vector,
            limit=50,
            score_threshold=0.0,
            query_filter=project_filter,
        )
        lexical_en = lexical_search(
            english_query,
            project_ids=[project_id],
            document_id=document_id,
            limit=50,
        )
        hybrid_en = reciprocal_rank_fusion(dense_en, lexical_en, limit=50)
        hybrid_en_ms = (time.perf_counter() - en_started) * 1000
        rerank_started = time.perf_counter()
        reranked = rerank_hits(
            english_query,
            _to_rerank_hits(hybrid_en),
            top_k=50,
            model_name=reranker_model,
        )
        rerank_ms = (time.perf_counter() - rerank_started) * 1000
        mode_hits = {
            "dense_vi": dense_vi,
            "hybrid_vi": hybrid_vi,
            "hybrid_en": hybrid_en,
            "hybrid_en_rerank": [_from_rerank_hit(hit) for hit in reranked],
        }
        for mode, hits in mode_hits.items():
            hit, reciprocal_rank = _measure(hits, case)
            per_mode[mode].append({
                "hit_at_5": hit,
                "reciprocal_rank": reciprocal_rank,
                "latency_ms": (
                    dense_vi_ms if mode == "dense_vi"
                    else dense_vi_ms + hybrid_vi_extra_ms if mode == "hybrid_vi"
                    else hybrid_en_ms if mode == "hybrid_en"
                    else hybrid_en_ms + rerank_ms
                ),
            })
        case_results.append({
            "id": case["id"],
            "answerable": case["answerable"],
            "dense_vi_top5_pages": [_page(hit) for hit in dense_vi[:5]],
            "hybrid_vi_top5_pages": [_page(hit) for hit in hybrid_vi[:5]],
            "hybrid_en_top5_pages": [_page(hit) for hit in hybrid_en[:5]],
            "hybrid_en_rerank_top5_pages": [_page(hit) for hit in mode_hits["hybrid_en_rerank"][:5]],
        })

    summary = {}
    for mode, rows in per_mode.items():
        answerable = [row for row in rows if row["hit_at_5"] is not None]
        summary[mode] = {
            "answerable_cases": len(answerable),
            "hit_rate_at_5": round(statistics.mean(float(row["hit_at_5"]) for row in answerable), 4) if answerable else None,
            "mrr_at_5": round(statistics.mean(row["reciprocal_rank"] for row in answerable), 4) if answerable else None,
            "mean_latency_ms": round(statistics.mean(row["latency_ms"] for row in rows), 1) if rows else None,
        }
    return {
        "dataset": str(DEFAULT_DATASET.name),
        "cases": len(dataset),
        "answerable_cases": sum(bool(case["answerable"]) for case in dataset),
        "unanswerable_cases": sum(not case["answerable"] for case in dataset),
        "reranker_model": reranker_model,
        "summary": summary,
        "cases_detail": case_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--reranker-model", default=settings.RERANKER_MODEL_NAME)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.project_id, args.document_id, read_dataset(args.dataset), args.reranker_model)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
