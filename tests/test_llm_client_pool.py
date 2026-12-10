"""Phase 1 contract tests: event-loop-local LRU client pool.

Locks: client reuse per pool key, LRU eviction with ``aclose()``, a different
client on a different event loop, close-all on shutdown, and the documented
pool-key shape ``(loop_id, provider, base_url, key_fingerprint,
timeout_profile)``.
"""
from __future__ import annotations

import asyncio
import threading

import pytest

from app.services.llm.client_pool import AsyncClientPool, pool_key_for
from app.services.llm.types import LLMRouteConfig


class FakeClient:
    def __init__(self, route: LLMRouteConfig) -> None:
        self.route = route
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


def _route(key: str, **overrides) -> LLMRouteConfig:
    values = {"provider": "openai", "model": "gpt-4o-mini", "api_key": key}
    values.update(overrides)
    return LLMRouteConfig(**values)


@pytest.mark.anyio
async def test_same_route_reuses_the_same_client():
    created: list[LLMRouteConfig] = []

    def factory(route):
        created.append(route)
        return FakeClient(route)

    pool = AsyncClientPool(maxsize=8, client_factory=factory)
    route = _route("key-a")
    first = await pool.get(route)
    second = await pool.get(route)
    assert first is second
    assert len(created) == 1


@pytest.mark.anyio
async def test_different_key_base_url_or_profile_get_different_clients():
    pool = AsyncClientPool(maxsize=8, client_factory=FakeClient)
    base = _route("key-a")
    others = [
        _route("key-b"),
        _route("key-a", base_url="https://alt.example/v1"),
        _route("key-a", timeout_profile="short"),
        _route("key-a", provider="deepseek"),
    ]
    clients = {await pool.get(base)}
    for other in others:
        clients.add(await pool.get(other))
    assert len(clients) == 5


@pytest.mark.anyio
async def test_pool_key_shape_matches_the_specification():
    route = _route("key-a", base_url="https://x.example/v1", timeout_profile="short")
    loop_id, provider, base_url, fingerprint, profile = pool_key_for(route)
    assert loop_id == id(asyncio.get_running_loop())
    assert provider == "openai"
    assert base_url == "https://x.example/v1"
    assert fingerprint == route.key_fingerprint
    assert profile == "short"
    assert "key-a" not in fingerprint


@pytest.mark.anyio
async def test_lru_eviction_closes_the_least_recently_used_client():
    pool = AsyncClientPool(maxsize=2, client_factory=FakeClient)
    client_a = await pool.get(_route("key-a"))
    client_b = await pool.get(_route("key-b"))
    # Touch A so B becomes the least recently used.
    assert await pool.get(_route("key-a")) is client_a
    client_c = await pool.get(_route("key-c"))

    assert client_b.closed is True
    assert client_a.closed is False
    assert client_c.closed is False
    assert len(pool) == 2
    await pool.close_all()


@pytest.mark.anyio
async def test_close_all_closes_every_pooled_client():
    pool = AsyncClientPool(maxsize=8, client_factory=FakeClient)
    clients = [await pool.get(_route(f"key-{i}")) for i in range(3)]
    await pool.close_all()
    assert all(client.closed for client in clients)
    assert len(pool) == 0


def test_a_different_event_loop_gets_a_different_client():
    created: list[FakeClient] = []

    def factory(route):
        client = FakeClient(route)
        created.append(client)
        return client

    pool = AsyncClientPool(maxsize=8, client_factory=factory)
    route = _route("key-a")

    async def grab():
        return await pool.get(route)

    # Loop 1 (this thread's fresh loop via asyncio.run in a worker thread).
    results: list[FakeClient] = []

    def run_in_thread() -> None:
        results.append(asyncio.run(grab()))

    thread = threading.Thread(target=run_in_thread)
    thread.start()
    thread.join(timeout=10)
    first_loop_client = results[0]

    second = asyncio.run(grab())
    assert second is not first_loop_client
    assert len(created) == 2
    # Both loops' clients are still pooled (loop-partitioned buckets).
    assert len(pool) == 2


@pytest.mark.anyio
async def test_default_factory_builds_a_real_async_openai_client():
    from openai import AsyncOpenAI

    pool = AsyncClientPool(maxsize=4)
    try:
        client = await pool.get(_route("sk-test-pool-key-1234567890"))
        assert isinstance(client, AsyncOpenAI)
        assert await pool.get(_route("sk-test-pool-key-1234567890")) is client
    finally:
        await pool.close_all()
    assert len(pool) == 0
