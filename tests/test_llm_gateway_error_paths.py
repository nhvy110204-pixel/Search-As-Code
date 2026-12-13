"""Phase 1 error-path contract tests (review follow-ups).

Covers the branches added after review: cancellation (complete/stream),
stream retry before the first chunk, empty streams, embed retry/failure
taxonomy, fallback exhaustion, Anthropic bridge streaming, the chat
streamer timeout-code mapping, wider secret redaction, and lenient
PLATFORM_API_KEYS env parsing.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace

import pytest

from app.core.llm.types import LLMError, LLMFailureCode, LLMRouteConfig, LLMStreamChunk, PreparedLLMCall, redact_secrets
from app.services.chat.streamer import ChatStreamer
from app.services.llm.adapters.openai_compat import OpenAICompatAdapter
from app.services.llm.gateway import LLMGateway
from app.services.llm.key_pool import InMemoryKeyPool
from app.services.llm.retry import RetryPolicy


def _route(**overrides) -> LLMRouteConfig:
    values = {
        "provider": "openai",
        "model": "fake-model",
        "api_key": "sk-test-key-1234567890",
        "is_platform": True,
    }
    values.update(overrides)
    return LLMRouteConfig(**values)


def _gateway(client, *, factory=None, key_pool=None, **kwargs) -> LLMGateway:
    adapter = OpenAICompatAdapter(client_factory=factory or (lambda route: client))
    return LLMGateway(
        key_pool=key_pool or InMemoryKeyPool(),
        adapter=adapter,
        retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0.01, jitter=False),
        **kwargs,
    )


def _status_error(status: int):
    exc = Exception(f"provider HTTP {status}")
    exc.status_code = status  # type: ignore[attr-defined]
    exc.headers = {}  # type: ignore[attr-defined]
    return exc


def _text_chunk(text: str, *, finish=None):
    return SimpleNamespace(
        model="fake-model",
        usage=None,
        choices=[
            SimpleNamespace(
                finish_reason=finish,
                delta=SimpleNamespace(content=text, reasoning_content="", tool_calls=None),
            )
        ],
    )


# -- cancellation ---------------------------------------------------------------

class _HangingCompletions:
    def __init__(self):
        self.calls = 0
        self.stream_closed = False

    async def create(self, **kwargs):
        self.calls += 1
        if kwargs.get("stream"):
            return self._stream()
        await asyncio.sleep(30)
        raise AssertionError("cancelled before completion")

    async def _stream(self):
        try:
            yield _text_chunk("first")
            await asyncio.sleep(30)
            yield _text_chunk("never")
        finally:
            self.stream_closed = True


@pytest.mark.anyio
async def test_cancelled_complete_is_not_retried_and_records_no_strike():
    completions = _HangingCompletions()
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
        embeddings=SimpleNamespace(create=None),
    )
    pool = InMemoryKeyPool(max_strikes=2)
    gateway = _gateway(client, key_pool=pool)
    route = _route(api_key="key-a", platform_keys=("key-b",))

    task = asyncio.create_task(
        gateway.complete(PreparedLLMCall(route=route), [{"role": "user", "content": "hi"}])
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert completions.calls == 1  # no retry after cancellation
    for key in route.api_keys:
        strikes, _ = pool.state_for(route.pool_id, key)
        assert strikes == 0


@pytest.mark.anyio
async def test_cancelled_stream_closes_the_underlying_iterator():
    completions = _HangingCompletions()
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
        embeddings=SimpleNamespace(create=None),
    )
    gateway = _gateway(client)

    seen: list[str] = []

    async def consume():
        async for chunk in gateway.stream(
            PreparedLLMCall(route=_route()),
            [{"role": "user", "content": "hi"}],
        ):
            seen.append(chunk.delta_text)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert seen == ["first"]
    assert completions.stream_closed is True


# -- stream retry before first chunk / empty stream -----------------------------

@pytest.mark.anyio
async def test_stream_retries_before_first_chunk_then_succeeds():
    attempts = {"n": 0}

    class FlakyStreamCompletions:
        async def create(self, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise _status_error(503)
            return self._stream()

        async def _stream(self):
            yield _text_chunk("recovered", finish="stop")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=FlakyStreamCompletions()),
        embeddings=SimpleNamespace(create=None),
    )
    gateway = _gateway(client)
    chunks = [
        chunk
        async for chunk in gateway.stream(
            PreparedLLMCall(route=_route()), [{"role": "user", "content": "hi"}]
        )
    ]
    assert "".join(c.delta_text for c in chunks) == "recovered"
    assert attempts["n"] == 2


@pytest.mark.anyio
async def test_empty_stream_is_an_empty_response_error():
    calls = {"n": 0}

    class EmptyCompletions:
        async def create(self, **kwargs):
            calls["n"] += 1
            return self._stream()

        async def _stream(self):
            if False:
                yield  # pragma: no cover

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=EmptyCompletions()),
        embeddings=SimpleNamespace(create=None),
    )
    adapter = OpenAICompatAdapter(client_factory=lambda route: client)
    gateway = LLMGateway(
        key_pool=InMemoryKeyPool(),
        adapter=adapter,
        retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0.01, jitter=False),
    )
    with pytest.raises(LLMError) as excinfo:
        async for _chunk in gateway.stream(
            PreparedLLMCall(route=_route()), [{"role": "user", "content": "hi"}]
        ):
            pass
    assert excinfo.value.code == LLMFailureCode.EMPTY_RESPONSE
    assert calls["n"] == 2  # retried once, then surfaced


# -- embed failure taxonomy -------------------------------------------------------

@pytest.mark.anyio
async def test_embed_retries_429_then_succeeds():
    attempts = {"n": 0}

    class FlakyEmbeddings:
        async def create(self, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise _status_error(429)
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[1.0, 2.0])]
            )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=None),
        embeddings=FlakyEmbeddings(),
    )
    gateway = _gateway(client)
    vectors = await gateway.embed(["only-text"], prepared=PreparedLLMCall(route=_route()))
    assert vectors == [[1.0, 2.0]]
    assert attempts["n"] == 2


@pytest.mark.anyio
async def test_gateway_tries_every_configured_key_before_giving_up():
    """DeepTutor parity: attempts >= number of keys in the pool.

    With a policy of a single attempt, a 3-key route must still rotate
    through all three keys before surfacing the 429.
    """
    attempted: list[str] = []

    class KeyedCompletions:
        def __init__(self, api_key: str, *, succeed: bool):
            self.api_key = api_key
            self.succeed = succeed

        async def create(self, **kwargs):
            attempted.append(self.api_key)
            if not self.succeed:
                raise _status_error(429)
            return SimpleNamespace(
                model="fake-model",
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content="rotated-ok", reasoning_content="", tool_calls=[]
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )

    clients = {
        "key-1": SimpleNamespace(chat=SimpleNamespace(completions=KeyedCompletions("key-1", succeed=False)), embeddings=SimpleNamespace(create=None)),
        "key-2": SimpleNamespace(chat=SimpleNamespace(completions=KeyedCompletions("key-2", succeed=False)), embeddings=SimpleNamespace(create=None)),
        "key-3": SimpleNamespace(chat=SimpleNamespace(completions=KeyedCompletions("key-3", succeed=True)), embeddings=SimpleNamespace(create=None)),
    }
    adapter = OpenAICompatAdapter(client_factory=lambda route: clients[route.api_key])
    gateway = LLMGateway(
        key_pool=InMemoryKeyPool(),
        adapter=adapter,
        retry_policy=RetryPolicy(max_attempts=1, base_delay_s=0.0, jitter=False),
    )
    route = _route(api_key="key-1", platform_keys=("key-2", "key-3"))
    result = await gateway.complete(
        PreparedLLMCall(route=route), [{"role": "user", "content": "hi"}]
    )
    assert result.content == "rotated-ok"
    assert attempted == ["key-1", "key-2", "key-3"]


@pytest.mark.anyio
async def test_embed_wrong_vector_count_is_not_retryable():
    attempts = {"n": 0}

    class ShortEmbeddings:
        async def create(self, **kwargs):
            attempts["n"] += 1
            return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0])])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=None),
        embeddings=ShortEmbeddings(),
    )
    gateway = _gateway(client)
    with pytest.raises(LLMError) as excinfo:
        await gateway.embed(
            ["a", "b", "c"], prepared=PreparedLLMCall(route=_route())
        )
    assert excinfo.value.code == LLMFailureCode.PROVIDER_ERROR
    assert attempts["n"] == 1


# -- fallback exhaustion --------------------------------------------------------------

@pytest.mark.anyio
async def test_fallback_exhaustion_surfaces_the_last_error():
    failing = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: (_ for _ in ()).throw(_status_error(503))
            )
        ),
        embeddings=SimpleNamespace(create=None),
    )
    attempted: list[str] = []

    def factory(route):
        attempted.append(route.api_key)
        return failing

    from app.core.llm.circuit_breaker import CircuitBreakerRegistry

    # Isolate fallback semantics from the circuit breaker: both routes share
    # one platform pool breaker key, and 5+ counted failures would trip it
    # and surface the breaker error instead of the last provider error.
    gateway = _gateway(
        failing,
        factory=factory,
        circuit_breakers=CircuitBreakerRegistry(failure_threshold=1000),
    )
    primary = _route(api_key="primary-key")
    fallback = _route(api_key="fallback-key")
    prepared = PreparedLLMCall(
        route=LLMRouteConfig(**{**primary.__dict__, "fallback_routes": (fallback,)})
    )
    with pytest.raises(LLMError) as excinfo:
        await gateway.complete(prepared, [{"role": "user", "content": "hi"}])
    assert excinfo.value.code == LLMFailureCode.SERVER_ERROR
    assert attempted[0] == "primary-key"
    assert "fallback-key" in attempted


# -- Anthropic native-adapter streaming ---------------------------------------------------

@pytest.mark.anyio
async def test_byok_anthropic_stream_uses_native_adapter():
    class FakeAnthropicAdapter:
        async def stream(self, route, messages, **kwargs):
            yield LLMStreamChunk(delta_text="native-", model=route.model, provider=route.provider)
            yield LLMStreamChunk(
                delta_text="stream",
                usage={"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
                finish_reason="stop",
                model=route.model,
                provider=route.provider,
            )

    dummy_client = SimpleNamespace(
        chat=SimpleNamespace(completions=None), embeddings=SimpleNamespace(create=None)
    )
    gateway = _gateway(dummy_client, anthropic_adapter=FakeAnthropicAdapter())
    route = LLMRouteConfig(
        provider="anthropic",
        model="claude-3-5-sonnet-latest",
        api_key="sk-ant-test123456789",
        is_platform=False,
    )
    chunks = [
        chunk
        async for chunk in gateway.stream(
            PreparedLLMCall(route=route), [{"role": "user", "content": "hi"}]
        )
    ]
    assert "".join(c.delta_text for c in chunks) == "native-stream"
    assert chunks[-1].finish_reason == "stop"


# -- chat streamer timeout-code mapping ---------------------------------------------------

class _TimeoutProvider:
    async def stream_chat(self, messages):
        raise LLMError(LLMFailureCode.TIMEOUT, "gateway idle timeout exceeded")
        yield  # pragma: no cover - async generator marker


@pytest.mark.anyio
async def test_chat_streamer_maps_gateway_timeout_to_provider_timeout():
    streamer = ChatStreamer(_TimeoutProvider())
    timed_out: list = []

    async def is_disconnected():
        return False

    def on_timeout(content, started_at, first_delta_at):
        timed_out.append(content)

    events = [
        event
        async for event in streamer.stream_events(
            messages=[{"role": "user", "content": "hi"}],
            assistant_message_id=uuid.uuid4(),
            is_disconnected=is_disconnected,
            on_chunk=lambda content: None,
            on_complete=lambda *args: None,
            on_error=lambda *args: None,
            on_timeout=on_timeout,
        )
    ]
    error_events = [e for e in events if e["event"] == "error"]
    assert error_events
    assert json.loads(error_events[-1]["data"])["code"] == "provider_timeout"
    assert timed_out == [""]


# -- redaction / settings parsing -----------------------------------------------------------

def test_redact_secrets_covers_google_keys_and_bearer_tokens():
    message = (
        "failed: AIzaSyD1234567890abcdefghij "
        "Authorization: Bearer abcdef0123456789XYZ "
        "and sk-supersecret99"
    )
    redacted = redact_secrets(message)
    assert "AIzaSy" not in redacted
    assert "abcdef0123456789XYZ" not in redacted
    assert "sk-supersecret99" not in redacted


def test_platform_api_keys_accept_comma_separated_env_string():
    from app.config.settings import Settings

    required = {
        "APP_ENV": "test",
        "SANDBOX_ALLOW_LOCAL_SUBPROCESS": True,
        "DB_USER": "u",
        "DB_PASSWORD": "p",
        "DB_HOST": "localhost",
        "DB_PORT": 5432,
        "DB_NAME": "db",
        "FRONTEND_URL": "http://localhost:3000",
        "DOMAIN_URL": "http://localhost:8000",
        "ALLOWED_ORIGIN_REGEX": ".*",
        "JWT_SECRET_KEY": "jwt-secret-key-for-test-only-32chars",
        "JWT_REFRESH_SECRET_KEY": "jwt-refresh-secret-for-test-only-32c",
        "JWT_ALGORITHM": "HS256",
        "JWT_ACCESS_TOKEN_EXPIRE_WEEKS": 1,
        "JWT_REFRESH_TOKEN_EXPIRE_WEEKS": 4,
    }
    parsed = Settings(
        _env_file=None,
        **required,
        PLATFORM_API_KEYS="key-one, key-two ,key-three",
    )
    assert parsed.PLATFORM_API_KEYS == ["key-one", "key-two", "key-three"]

    parsed_json = Settings(
        _env_file=None,
        **required,
        PLATFORM_API_KEYS='["json-one", "json-two"]',
    )
    assert parsed_json.PLATFORM_API_KEYS == ["json-one", "json-two"]
