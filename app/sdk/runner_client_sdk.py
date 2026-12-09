"""Dependency-light SDK loaded only inside the isolated runner process."""
from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx

from app.sdk.types import FanoutOutcome, RetrievalFilters, SearchHit
from app.sdk.utils import (
    flatten, infer_vendor, join_result_fields, official_vendor_advisory,
    summarize, unique,
)
from app.sdk.low_level.transform import chunk, cluster, parse_field


def _unique_by(items, key: str):
    seen, result = set(), []
    for item in items:
        value = item.get(key) if isinstance(item, dict) else getattr(item, key, None)
        if value not in seen:
            seen.add(value)
            result.append(item)
    return result


class _RPC:
    @staticmethod
    def _base() -> tuple[str, dict[str, str]]:
        url, token = os.getenv("SAC_SDK_URL"), os.getenv("SAC_SDK_TOKEN")
        if not url or not token:
            raise RuntimeError("Search-as-Code SDK credentials are unavailable")
        return url.rstrip("/"), {"Authorization": f"Bearer {token}"}

    @classmethod
    async def call(cls, method: str, path: str, payload: dict[str, Any] | None = None):
        base, headers = cls._base()
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.request(method, f"{base}{path}", headers=headers, json=payload)
            response.raise_for_status()
            return response.json()

    @classmethod
    def call_sync(cls, method: str, path: str, payload: dict[str, Any] | None = None):
        base, headers = cls._base()
        response = httpx.request(method, f"{base}{path}", headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        return response.json()


async def retrieve(query: str, source: str = "index", limit: int = 10, filters=None) -> list[SearchHit]:
    result = await _RPC.call("POST", "/retrieve", {
        "query": query, "source": source, "limit": limit,
        "filters": filters.model_dump(exclude_none=True) if isinstance(filters, RetrievalFilters) else filters,
    })
    return [SearchHit.model_validate(hit) for hit in result]


def list_document_summaries() -> list[dict[str, Any]]:
    return _RPC.call_sync("GET", "/document-summaries")


async def fanout_detailed(
    base_query: str,
    variants: list[str],
    concurrency: int | None = None,
    timeout_s: float | None = None,
) -> FanoutOutcome:
    """Delegate fanout to the backend so runner and local SDK share semantics."""
    if not variants:
        raise ValueError("variants must not be empty")
    from app.config.settings import settings

    requested = (
        settings.SDK_FANOUT_MAX_CONCURRENCY if concurrency is None else int(concurrency)
    )
    result = await _RPC.call("POST", "/fanout", {
        "base_query": base_query,
        "variants": variants,
        "concurrency": max(
            1, min(requested, settings.SDK_FANOUT_REQUEST_MAX_CONCURRENCY)
        ),
        "timeout_s": timeout_s,
    })
    return FanoutOutcome(
        hits=[SearchHit.model_validate(hit) for hit in result.get("hits", [])],
        variant_status=dict(result.get("variant_status") or {}),
        degraded=bool(result.get("degraded")),
        total_before_dedup=int(result.get("total_before_dedup", 0) or 0),
    )


async def fanout(
    base_query: str, variants: list[str], concurrency: int | None = None
) -> list[SearchHit]:
    outcome = await fanout_detailed(base_query, variants, concurrency=concurrency)
    return outcome.hits


async def embed(texts: list[str], model: str = "default") -> list[list[float]]:
    return await _RPC.call("POST", "/embed", {"texts": texts, "model": model})


class _LLM:
    async def query_llm(self, prompt: str) -> str:
        result = await _RPC.call("POST", "/llm/query", {"prompt": prompt})
        return str(result.get("content", ""))

    async def extract_many(self, items, instruction, schema, concurrency: int = 5):
        result = await _RPC.call("POST", "/llm/extract-many", {
            "items": items, "instruction": instruction, "schema": schema,
            "concurrency": max(1, min(concurrency, 16)),
        })
        return result

    @staticmethod
    def parse_jsonl(text: str) -> list:
        import json
        parsed = []
        for line in text.splitlines():
            clean = line.strip().removeprefix("```json").removesuffix("```").strip()
            if clean:
                try:
                    parsed.append(json.loads(clean))
                except json.JSONDecodeError:
                    continue
        return parsed


class _Search:
    async def web_many(self, queries, limit_per_query: int = 8, concurrency: int = 12):
        semaphore = asyncio.Semaphore(max(1, min(concurrency, 32)))
        async def one(item):
            async with semaphore:
                query = item.get("query", "") if isinstance(item, dict) else str(item)
                return await retrieve(query, limit=limit_per_query)
        return await asyncio.gather(*(one(query) for query in queries))

    async def deep_search(self, query: str, depth: int = 3, strategy: str = "breadth_first"):
        hits, current = [], query
        llm = _LLM()
        for turn in range(max(1, min(depth, 8))):
            current_hits = await retrieve(current, limit=5)
            hits.extend(current_hits)
            if turn + 1 >= depth:
                break
            context = "\n".join(f"- {hit.title}: {hit.content[:150]}" for hit in current_hits)
            current = (await llm.query_llm(f"Refine this search query: {query}\nResults:\n{context}\nReturn one query only.")).strip()
            if not current:
                break
        return _unique_by(hits, "id")


class SDK:
    def __init__(self, config=None):
        self.search, self.llm = _Search(), _LLM()

    retrieve = staticmethod(retrieve)
    list_document_summaries = staticmethod(list_document_summaries)
    fanout = staticmethod(fanout)
    fanout_detailed = staticmethod(fanout_detailed)
    embed = staticmethod(embed)
    rank = staticmethod(lambda hits, method="hybrid", top_k=20: sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k])
    dedupe = staticmethod(lambda items, key="url": _unique_by(items, key))
    cluster = staticmethod(cluster)
    chunk = staticmethod(chunk)
    parse_field = staticmethod(parse_field)
    join_result_fields = staticmethod(join_result_fields)
    flatten = staticmethod(flatten)
    unique = staticmethod(unique)
    summarize = staticmethod(summarize)
    infer_vendor = staticmethod(infer_vendor)
    official_vendor_advisory = staticmethod(official_vendor_advisory)


sdk = SDK()
