"""Phase 1 contract tests: idle watchdog + retry taxonomy/fallback policy."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from app.services.llm.retry import (
    compute_backoff_delay,
    is_retryable,
    map_provider_error,
    run_with_retry,
    RetryPolicy,
    call_with_fallback_routes,
)
from app.services.llm.types import LLMError, LLMFailureCode, LLMStreamChunk
from app.services.llm.watchdog import watch_stream


def _chunk(text: str = "", *, finish: str | None = None, usage=None) -> LLMStreamChunk:
    return LLMStreamChunk(
        delta_text=text,
        finish_reason=finish,
        usage=usage,
    )


class FakeHttpError(Exception):
    def __init__(self, status_code: int, headers=None, message="provider error"):
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers or {}


# -- watchdog ------------------------------------------------------------------

@pytest.mark.anyio
async def test_watchdog_cuts_a_stalled_stream():
    async def hanging():
        yield _chunk("first")
        await asyncio.sleep(30)
        yield _chunk("never")

    seen: list[str] = []
    with pytest.raises(LLMError) as excinfo:
        async for chunk in watch_stream(hanging(), idle_timeout_s=0.05):
            seen.append(chunk.delta_text)
    assert excinfo.value.code == LLMFailureCode.TIMEOUT
    assert excinfo.value.is_retryable is True
    assert seen == ["first"]


@pytest.mark.anyio
async def test_watchdog_waits_for_usage_trailer_within_grace():
    async def stream():
        yield _chunk("hello", finish="stop")
        await asyncio.sleep(0.02)
        yield _chunk(usage={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5})

    chunks = [
        chunk
        async for chunk in watch_stream(
            stream(), idle_timeout_s=5.0, grace_after_finish_s=1.0
        )
    ]
    assert chunks[0].finish_reason == "stop"
    assert chunks[-1].usage["total_tokens"] == 5


@pytest.mark.anyio
async def test_watchdog_ends_after_finish_without_trailer():
    async def stream():
        yield _chunk("hello", finish="stop")
        await asyncio.sleep(30)
        yield _chunk("never")

    started = time.perf_counter()
    chunks = [
        chunk
        async for chunk in watch_stream(
            stream(), idle_timeout_s=30.0, grace_after_finish_s=0.05
        )
    ]
    elapsed = time.perf_counter() - started
    assert [c.delta_text for c in chunks] == ["hello"]
    # Ended via the grace timer, not the 30s idle timeout.
    assert elapsed < 5


# -- error mapping ---------------------------------------------------------------

def test_map_429_honours_retry_after():
    err = map_provider_error(
        FakeHttpError(429, headers={"retry-after": "7"}), provider="openai"
    )
    assert err.code == LLMFailureCode.RATE_LIMITED
    assert err.retry_after_seconds == 7.0
    assert err.is_retryable is True


@pytest.mark.parametrize(
    "exc,code,retryable",
    [
        (FakeHttpError(401), LLMFailureCode.AUTH_FAILED, False),
        (FakeHttpError(403), LLMFailureCode.AUTH_FAILED, False),
        (FakeHttpError(400), LLMFailureCode.INVALID_REQUEST, False),
        (FakeHttpError(422), LLMFailureCode.INVALID_REQUEST, False),
        (FakeHttpError(500), LLMFailureCode.SERVER_ERROR, True),
        (FakeHttpError(503), LLMFailureCode.SERVER_ERROR, True),
        (TimeoutError("timed out"), LLMFailureCode.TIMEOUT, True),
        (ConnectionError("refused"), LLMFailureCode.CONNECTION_ERROR, True),
    ],
)
def test_map_provider_error_taxonomy(exc, code, retryable):
    err = map_provider_error(exc)
    assert err.code == code
    assert err.is_retryable is retryable
    assert is_retryable(err) is retryable


def test_map_provider_error_redacts_keys():
    err = map_provider_error(
        FakeHttpError(401, message="invalid key sk-supersecret123456789")
    )
    assert "sk-supersecret" not in str(err)
    assert err.code == LLMFailureCode.AUTH_FAILED


def test_backoff_respects_retry_after_verbatim():
    delay = compute_backoff_delay(
        0, retry_after_seconds=7.0, base_delay_s=0.5, max_delay_s=30.0
    )
    assert delay == 7.0


def test_backoff_is_exponential_and_capped_without_jitter():
    assert compute_backoff_delay(0, base_delay_s=0.5, max_delay_s=30.0, jitter=False) == 0.5
    assert compute_backoff_delay(1, base_delay_s=0.5, max_delay_s=30.0, jitter=False) == 1.0
    assert compute_backoff_delay(2, base_delay_s=0.5, max_delay_s=30.0, jitter=False) == 2.0
    assert compute_backoff_delay(20, base_delay_s=0.5, max_delay_s=30.0, jitter=False) == 30.0


# -- run_with_retry ----------------------------------------------------------------

@pytest.mark.anyio
async def test_run_with_retry_recovers_from_retryable_failures():
    calls = {"n": 0}
    delays: list[float] = []

    async def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise LLMError(LLMFailureCode.SERVER_ERROR, "boom")
        return "ok"

    async def fake_sleep(delay):
        delays.append(delay)

    result = await run_with_retry(
        flaky,
        policy=RetryPolicy(max_attempts=3, base_delay_s=0.01, jitter=False),
        sleep=fake_sleep,
    )
    assert result == "ok"
    assert calls["n"] == 3
    assert delays == [0.01, 0.02]


@pytest.mark.anyio
async def test_run_with_retry_does_not_retry_auth_failures():
    calls = {"n": 0}

    async def unauthorized():
        calls["n"] += 1
        raise LLMError(LLMFailureCode.AUTH_FAILED, "bad key", status_code=401)

    with pytest.raises(LLMError) as excinfo:
        await run_with_retry(
            unauthorized,
            policy=RetryPolicy(max_attempts=3, base_delay_s=0.01, jitter=False),
            sleep=lambda d: asyncio.sleep(0),
        )
    assert excinfo.value.code == LLMFailureCode.AUTH_FAILED
    assert calls["n"] == 1


@pytest.mark.anyio
async def test_run_with_retry_maps_raw_provider_exceptions():
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise FakeHttpError(503)
        return "recovered"

    result = await run_with_retry(
        flaky,
        policy=RetryPolicy(max_attempts=2, base_delay_s=0.01, jitter=False),
        sleep=lambda d: asyncio.sleep(0),
    )
    assert result == "recovered"


# -- route fallback is platform-only ------------------------------------------------

@pytest.mark.anyio
async def test_fallback_route_used_for_platform_calls():
    attempted: list[str] = []

    async def operation(route):
        attempted.append(route)
        if route == "primary":
            raise LLMError(LLMFailureCode.SERVER_ERROR, "primary down")
        return f"ok-{route}"

    result = await call_with_fallback_routes(
        operation,
        primary_route="primary",
        fallback_routes=("fallback",),
        is_platform=True,
        policy=RetryPolicy(max_attempts=1),
        sleep=lambda d: asyncio.sleep(0),
    )
    assert result == "ok-fallback"
    assert attempted == ["primary", "fallback"]


@pytest.mark.anyio
async def test_fallback_route_never_used_for_byok_calls():
    attempted: list[str] = []

    async def operation(route):
        attempted.append(route)
        raise LLMError(LLMFailureCode.SERVER_ERROR, "user key route down")

    with pytest.raises(LLMError) as excinfo:
        await call_with_fallback_routes(
            operation,
            primary_route="user-route",
            fallback_routes=("fallback",),
            is_platform=False,
            policy=RetryPolicy(max_attempts=1),
            sleep=lambda d: asyncio.sleep(0),
        )
    assert excinfo.value.code == LLMFailureCode.SERVER_ERROR
    assert attempted == ["user-route"]


def test_cancelled_token_blocks_retries():
    from app.services.llm.retry import CancellationToken

    token = CancellationToken()
    token.cancel()
    with pytest.raises(LLMError) as excinfo:
        token.throw_if_cancelled()
    assert excinfo.value.code == LLMFailureCode.CANCELLED
    assert excinfo.value.is_retryable is False


# keep linters quiet about intentionally used imports
_ = SimpleNamespace
