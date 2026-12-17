"""Live model-discovery tests (no real network).

The provider boundary is an ``httpx.MockTransport`` handler, so each
provider's URL/headers/query shape and response parsing are asserted
exactly, and error mapping is checked for key leakage.
"""
from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi import HTTPException

from app.schemas.dto.llm_discovery import LlmModelDiscoveryRequest
from app.services.llm.model_discovery_service import ModelDiscoveryService

SECRET = "sk-testSECRETvalue123456"


class RecordingHandler:
    def __init__(self, response: httpx.Response | None = None, exc: Exception | None = None):
        self.response = response or httpx.Response(200, json={"data": []})
        self.exc = exc
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.exc is not None:
            raise self.exc
        return self.response


def _service(handler: RecordingHandler) -> ModelDiscoveryService:
    return ModelDiscoveryService(transport=httpx.MockTransport(handler))


def _discover(service: ModelDiscoveryService, **kwargs):
    return asyncio.run(service.list_models(LlmModelDiscoveryRequest(**kwargs)))


def test_openai_default_base_url_and_bearer_parsing():
    handler = RecordingHandler(
        httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}, {"id": "gpt-5"}]})
    )
    result = _discover(_service(handler), provider="openai", api_key=SECRET)
    assert result.provider == "openai"
    assert result.source == "live"
    assert result.models == ["gpt-4o-mini", "gpt-5"]
    request = handler.requests[0]
    assert str(request.url) == "https://api.openai.com/v1/models"
    assert request.headers["authorization"] == f"Bearer {SECRET}"


def test_deepseek_uses_provider_default_base_url():
    handler = RecordingHandler(
        httpx.Response(200, json={"data": [{"id": "deepseek-chat"}, {"id": "deepseek-reasoner"}]})
    )
    result = _discover(_service(handler), provider="deepseek", api_key=SECRET)
    assert result.models == ["deepseek-chat", "deepseek-reasoner"]
    assert str(handler.requests[0].url) == "https://api.deepseek.com/models"


def test_nvidia_uses_provider_default_base_url():
    handler = RecordingHandler(
        httpx.Response(200, json={"data": [{"id": "meta/llama-3.3-70b-instruct"}]})
    )
    result = _discover(_service(handler), provider="nvidia", api_key="nvapi-testSECRETvalue123456")
    assert result.provider == "nvidia"
    assert result.models == ["meta/llama-3.3-70b-instruct"]
    assert str(handler.requests[0].url) == "https://integrate.api.nvidia.com/v1/models"


def test_user_base_url_wins_and_trailing_slash_is_trimmed():
    handler = RecordingHandler(httpx.Response(200, json={"data": [{"id": "m1"}]}))
    result = _discover(
        _service(handler),
        provider="openai",
        api_key=SECRET,
        base_url="https://proxy.example.com/v1/",
    )
    assert result.models == ["m1"]
    assert str(handler.requests[0].url) == "https://proxy.example.com/v1/models"


def test_compat_parsing_dedupes_and_skips_empty_ids():
    handler = RecordingHandler(
        httpx.Response(
            200,
            json={"data": [{"id": "a"}, {"id": "a"}, {"id": ""}, {"id": " b "}, {"name": "x"}]},
        )
    )
    result = _discover(_service(handler), provider="openai", api_key=SECRET)
    assert result.models == ["a", "b"]


def test_anthropic_headers_and_parsing():
    handler = RecordingHandler(
        httpx.Response(200, json={"data": [{"id": "claude-sonnet-4-5"}, {"id": "claude-opus-4-7"}]})
    )
    result = _discover(_service(handler), provider="anthropic", api_key=SECRET)
    assert result.models == ["claude-sonnet-4-5", "claude-opus-4-7"]
    request = handler.requests[0]
    assert str(request.url) == "https://api.anthropic.com/v1/models"
    assert request.headers["x-api-key"] == SECRET
    assert request.headers["anthropic-version"] == "2023-06-01"


def test_google_prefix_strip_method_filter_and_key_param():
    handler = RecordingHandler(
        httpx.Response(
            200,
            json={
                "models": [
                    {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-embedding-001", "supportedGenerationMethods": ["embedContent"]},
                    {"name": "models/gemini-2.5-pro"},
                ]
            },
        )
    )
    result = _discover(_service(handler), provider="google", api_key=SECRET)
    # Embedding-only model filtered out; entry without the methods field kept.
    assert result.models == ["gemini-2.5-flash", "gemini-2.5-pro"]
    request = handler.requests[0]
    assert request.url.host == "generativelanguage.googleapis.com"
    assert request.url.path == "/v1beta/models"
    assert request.url.params["key"] == SECRET


def test_unsupported_provider_rejected_before_any_request():
    handler = RecordingHandler()
    with pytest.raises(HTTPException) as exc_info:
        _discover(_service(handler), provider="not-a-provider", api_key=SECRET)
    assert exc_info.value.status_code == 400
    assert handler.requests == []


def test_non_http_base_url_rejected_before_any_request():
    handler = RecordingHandler()
    for bad in ("ftp://example.com/v1", "example.com/v1", "javascript:alert(1)"):
        with pytest.raises(HTTPException) as exc_info:
            _discover(_service(handler), provider="openai", api_key=SECRET, base_url=bad)
        assert exc_info.value.status_code == 400
    assert handler.requests == []


def test_provider_error_maps_to_502_without_key_leakage():
    handler = RecordingHandler(
        httpx.Response(
            401,
            json={"error": {"message": f"Incorrect API key provided: {SECRET}"}},
        )
    )
    with pytest.raises(HTTPException) as exc_info:
        _discover(_service(handler), provider="openai", api_key=SECRET)
    assert exc_info.value.status_code == 502
    assert "401" in str(exc_info.value.detail)
    assert SECRET not in str(exc_info.value.detail)
    assert SECRET not in repr(exc_info.value)


def test_non_json_provider_error_maps_to_502_without_key_leakage():
    handler = RecordingHandler(httpx.Response(500, text="boom"))
    with pytest.raises(HTTPException) as exc_info:
        _discover(_service(handler), provider="deepseek", api_key=SECRET)
    assert exc_info.value.status_code == 502
    assert "500" in str(exc_info.value.detail)
    assert SECRET not in str(exc_info.value.detail)


def test_timeout_maps_to_502_without_key_leakage():
    handler = RecordingHandler(exc=httpx.ReadTimeout("timed out"))
    with pytest.raises(HTTPException) as exc_info:
        _discover(_service(handler), provider="openai", api_key=SECRET)
    assert exc_info.value.status_code == 502
    assert SECRET not in str(exc_info.value.detail)


def test_connect_error_with_key_in_url_is_scrubbed():
    google_key = "AIzaSySECRETvalue1234567890"
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={google_key}"
    handler = RecordingHandler(
        exc=httpx.ConnectError(f"connect failed for {url}", request=httpx.Request("GET", url))
    )
    with pytest.raises(HTTPException) as exc_info:
        _discover(_service(handler), provider="google", api_key=google_key)
    assert exc_info.value.status_code == 502
    assert google_key not in str(exc_info.value.detail)
    assert "[REDACTED]" in str(exc_info.value.detail)


def test_malformed_success_payload_maps_to_502():
    handler = RecordingHandler(httpx.Response(200, json={"unexpected": []}))
    with pytest.raises(HTTPException) as exc_info:
        _discover(_service(handler), provider="openai", api_key=SECRET)
    assert exc_info.value.status_code == 502
    assert SECRET not in str(exc_info.value.detail)


def test_request_repr_never_contains_the_key():
    request = LlmModelDiscoveryRequest(provider="openai", api_key=SECRET)
    assert SECRET not in repr(request)
