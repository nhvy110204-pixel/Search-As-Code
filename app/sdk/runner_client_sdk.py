"""Dependency-light SDK loaded only inside the isolated runner process."""
from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx

from app.sdk.types import FanoutOutcome, RetrievalFilters, SearchHit
from app.sdk.utils import (
    check_facets, flatten, infer_vendor, join_result_fields, official_vendor_advisory,
    summarize, unique,
)
from app.sdk.low_level.spill import READ_MAX_CHARS, validate_locator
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


def document_outline(document_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
    from urllib.parse import urlencode

    params = {"limit": max(1, min(int(limit or 200), 1000))}
    if document_id:
        params["document_id"] = str(document_id)
    return _RPC.call_sync("GET", f"/document-outline?{urlencode(params)}")


async def fanout_detailed(
    base_query: str,
    variants: list[str],
    concurrency: int | None = None,
    timeout_s: float | None = None,
) -> FanoutOutcome:
    """Delegate fanout to the backend so runner and local SDK share semantics."""
    if not variants:
        raise ValueError("variants must not be empty")

    # NOTE: do not import app.config.settings here. The sandbox subprocess
    # runs with a restricted environment (no DB/JWT vars), so Settings()
    # instantiation fails even though the client only needs a local clamp;
    # the backend endpoint re-clamps concurrency to its own limits anyway.
    requested = 4 if concurrency is None else int(concurrency)
    # Generated code sometimes passes outline headings / hit dicts as
    # variants; coerce defensively instead of failing request validation.
    clean_variants: list[str] = []
    for variant in variants:
        if isinstance(variant, str):
            text = variant
        elif isinstance(variant, dict):
            text = str(
                variant.get("title")
                or variant.get("query")
                or variant.get("content")
                or ""
            )
        else:
            text = str(variant)
        if text.strip():
            clean_variants.append(text)
    if not clean_variants:
        raise ValueError("variants must contain at least one non-empty query")
    result = await _RPC.call("POST", "/fanout", {
        "base_query": str(base_query),
        "variants": clean_variants,
        "concurrency": max(1, min(requested, 16)),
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


def read_spill(
    locator: str,
    offset_chars: int = 0,
    limit_chars: int = READ_MAX_CHARS,
) -> dict[str, Any]:
    """Runner-mode ``sdk.read_spill``: the spill file lives on the backend
    side (written by the executor into the run's state_dir), so the slice is
    fetched from the internal SDK endpoint, which resolves the locator
    strictly inside the current run's spill directory."""
    validate_locator(locator)
    limit = max(1, min(int(limit_chars or READ_MAX_CHARS), READ_MAX_CHARS))
    return _RPC.call_sync("POST", "/read-spill", {
        "locator": locator,
        "offset_chars": max(0, int(offset_chars or 0)),
        "limit_chars": limit,
    })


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
    document_outline = staticmethod(document_outline)
    check_facets = staticmethod(check_facets)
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
    read_spill = staticmethod(read_spill)


sdk = SDK()
