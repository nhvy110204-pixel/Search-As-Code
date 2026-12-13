"""Native Anthropic Messages adapter.

Mirrors ``OpenAICompatAdapter``'s contract exactly (``complete`` /
``stream`` returning ``LLMResult`` / ``LLMStreamChunk``) but talks to the
official Anthropic async SDK (``AsyncAnthropic``) instead of the LangChain
bridge. SDK exceptions propagate untouched — ``gateway.py`` maps them onto
the structured ``LLMError`` taxonomy via ``retry.map_provider_error``.
The SDK is constructed with ``max_retries=0``; all retry policy lives in
the gateway.

Reasoning-effort mapping (validated defensively against
``catalog.supported_reasoning_efforts``; an unsupported level sends no
thinking params at all):

==========  ==========================================================
level       wire form
==========  ==========================================================
``none``    ``thinking={"type": "disabled"}`` (both families)
``adaptive``  ``thinking={"type": "adaptive"}`` (effort-based family:
              opus-4-7/4-8, opus-5, sonnet-5, fable-5)
``low/med/high``  ``thinking={"type": "enabled", "budget_tokens": N}``
              with N = 1024 / 4096 / 8192 (budget-based family)
==========  ==========================================================

Extended thinking forbids non-default temperature values, so temperature
is dropped whenever thinking is enabled/adaptive. ``max_tokens`` is
required by the Messages API, so a ``None`` caller value defaults to
4096, and a caller value that would not exceed the thinking budget is
raised to ``budget + 1024`` (the API rejects ``max_tokens <= budget``).

``response_format`` is ignored: the Messages API has no JSON mode, and
callers that need JSON extract it from ``LLMResult.content`` themselves
(the same extraction the OpenAI path's ``response_format`` feeds).
"""
from __future__ import annotations

import inspect
import json
import logging
from collections.abc import AsyncIterator, Mapping
from typing import Any

from app.core.llm.adapters.openai_compat import _content_to_text, normalize_messages
from app.core.llm.catalog import supported_reasoning_efforts
from app.core.llm.types import (
    LLMError,
    LLMFailureCode,
    LLMResult,
    LLMRouteConfig,
    LLMStreamChunk,
    key_fingerprint,
    normalize_usage,
)

logger = logging.getLogger(__name__)

_DEFAULT_MAX_TOKENS = 4096
_BUDGET_TOKENS = {"low": 1024, "medium": 4096, "high": 8192}


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Attribute-or-key access (SDK objects, dicts and test fakes alike)."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _thinking_kwargs(route: LLMRouteConfig, effort: str | None) -> tuple[dict[str, Any], bool, int]:
    """Map a validated reasoning level to Messages ``thinking`` kwargs.

    Returns ``(kwargs, thinking_enabled, budget_tokens)``. Unsupported
    levels (per the catalog) produce no kwargs and are never forwarded.
    """
    if not effort:
        return {}, False, 0
    supported = supported_reasoning_efforts(route.provider, route.model)
    if effort not in supported:
        return {}, False, 0
    if effort == "none":
        return {"thinking": {"type": "disabled"}}, False, 0
    if effort == "adaptive":
        return {"thinking": {"type": "adaptive"}}, True, 0
    budget = _BUDGET_TOKENS.get(effort)
    if budget is None:  # defensive: catalog levels for Anthropic are covered
        return {}, False, 0
    return {"thinking": {"type": "enabled", "budget_tokens": budget}}, True, budget


def _split_messages(messages: Any) -> tuple[str | None, list[dict[str, Any]]]:
    """Split system messages out; Anthropic takes ``system`` separately."""
    system_parts: list[str] = []
    converted: list[dict[str, Any]] = []
    for message in normalize_messages(messages):
        role = str(message.get("role") or "user")
        content = _content_to_text(message.get("content"))
        if role == "system":
            if content:
                system_parts.append(content)
            continue
        if role == "tool":
            # No tool definitions are negotiated through this adapter, so a
            # tool result degrades to plain user text rather than a
            # tool_result block referencing an unknown tool_use_id.
            converted.append({"role": "user", "content": content})
            continue
        converted.append({"role": "assistant" if role == "assistant" else "user", "content": content})
    return ("\n\n".join(system_parts) if system_parts else None), converted


def _usage(raw: Any) -> dict[str, int] | None:
    usage = normalize_usage(raw)
    if usage is None:
        return None
    cached = _get(raw, "cache_read_input_tokens") or _get(raw, "cache_creation_input_tokens")
    if cached:
        usage["cached_tokens"] = int(cached)
    return usage


def _tool_call(index: int, call_id: Any, name: Any, arguments: Any) -> dict[str, Any]:
    """Same dict shape as ``openai_compat._normalize_tool_calls``."""
    if isinstance(arguments, Mapping):
        arguments = json.dumps(arguments)
    return {
        "index": index,
        "id": call_id,
        "name": name,
        "arguments": arguments or "",
    }


class AnthropicAdapter:
    """Native Anthropic adapter; same contract as ``OpenAICompatAdapter``."""

    def __init__(self, client_factory: Any = None, *, client_pool: Any = None) -> None:
        # ``client_pool`` is accepted (and ignored) so callers that pass the
        # gateway's OpenAI pool uniformly do not break; Anthropic clients
        # are cached per (key fingerprint, base_url) instead.
        _ = client_pool
        self._client_factory = client_factory
        self._clients: dict[tuple[str, str | None], Any] = {}

    async def _client(self, route: LLMRouteConfig) -> Any:
        if not route.api_key:
            raise LLMError(
                LLMFailureCode.NOT_CONFIGURED,
                "No API key configured for this LLM route",
                provider=route.provider,
                model=route.model,
                is_retryable=False,
            )
        if self._client_factory is not None:
            client = self._client_factory(route)
            if inspect.isawaitable(client):
                client = await client
            return client
        cache_key = (key_fingerprint(route.api_key), route.base_url)
        client = self._clients.get(cache_key)
        if client is None:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(
                api_key=route.api_key,
                base_url=route.base_url or None,
                max_retries=0,
            )
            self._clients[cache_key] = client
        return client

    def _build_kwargs(
        self,
        route: LLMRouteConfig,
        messages: Any,
        *,
        temperature: float | None,
        max_tokens: int | None,
        reasoning_effort: str | None,
        stream: bool,
    ) -> dict[str, Any]:
        system, converted = _split_messages(messages)
        thinking_kwargs, thinking_enabled, budget = _thinking_kwargs(route, reasoning_effort)
        effective_max_tokens = max_tokens or _DEFAULT_MAX_TOKENS
        if budget and effective_max_tokens <= budget:
            effective_max_tokens = budget + 1024
        kwargs: dict[str, Any] = {
            "model": route.model,
            "max_tokens": effective_max_tokens,
            "messages": converted,
        }
        if system is not None:
            kwargs["system"] = system
        if temperature is not None and not thinking_enabled:
            kwargs["temperature"] = temperature
        kwargs.update(thinking_kwargs)
        if stream:
            kwargs["stream"] = True
        return kwargs

    async def complete(
        self,
        route: LLMRouteConfig,
        messages: Any,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResult:
        _ = response_format  # Messages API has no JSON mode; see module docstring.
        client = await self._client(route)
        kwargs = self._build_kwargs(
            route,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            stream=False,
        )
        response = client.messages.create(**kwargs)
        if inspect.isawaitable(response):
            response = await response

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for index, block in enumerate(_get(response, "content") or []):
            block_type = _get(block, "type")
            if block_type == "thinking":
                reasoning_parts.append(str(_get(block, "thinking") or ""))
            elif block_type == "tool_use":
                tool_calls.append(
                    _tool_call(
                        index,
                        _get(block, "id"),
                        _get(block, "name"),
                        _get(block, "input"),
                    )
                )
            elif block_type == "text":
                content_parts.append(str(_get(block, "text") or ""))
            else:  # redacted_thinking / server tools etc.: keep any text-ish field
                text = _get(block, "text")
                if text:
                    content_parts.append(str(text))

        result = LLMResult(
            content="".join(content_parts),
            reasoning="".join(reasoning_parts),
            tool_calls=tuple(tool_calls),
            usage=_usage(_get(response, "usage")) or {},
            finish_reason=_get(response, "stop_reason"),
            model=_get(response, "model") or route.model,
            provider=route.provider,
        )
        if not (result.content or result.reasoning or result.tool_calls):
            raise LLMError(
                LLMFailureCode.EMPTY_RESPONSE,
                "Provider returned an empty response",
                provider=route.provider,
                model=route.model,
            )
        return result

    async def stream(
        self,
        route: LLMRouteConfig,
        messages: Any,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        _ = response_format  # Messages API has no JSON mode; see module docstring.
        client = await self._client(route)
        kwargs = self._build_kwargs(
            route,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            stream=True,
        )
        stream = client.messages.create(**kwargs)
        if inspect.isawaitable(stream):
            stream = await stream

        tool_blocks: dict[int, tuple[Any, Any]] = {}  # block index -> (id, name)
        input_tokens = 0
        output_tokens = 0
        stop_reason: str | None = None
        finish_emitted = False
        model_name = route.model

        def combined_usage() -> dict[str, int] | None:
            if not (input_tokens or output_tokens):
                return None
            return normalize_usage(
                {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                }
            )

        async for event in stream:
            event_type = _get(event, "type") or ""
            if event_type == "message_start":
                message = _get(event, "message")
                model_name = _get(message, "model") or model_name
                usage = _usage(_get(message, "usage"))
                if usage is not None:
                    input_tokens = usage.get("input_tokens", input_tokens)
                    output_tokens = usage.get("output_tokens", output_tokens)
                    yield LLMStreamChunk(
                        usage=combined_usage(),
                        model=model_name,
                        provider=route.provider,
                    )
                continue
            if event_type == "content_block_start":
                block = _get(event, "content_block")
                if _get(block, "type") == "tool_use":
                    block_index = int(_get(event, "index", len(tool_blocks)) or 0)
                    call_id, name = _get(block, "id"), _get(block, "name")
                    tool_blocks[block_index] = (call_id, name)
                    yield LLMStreamChunk(
                        tool_calls=(_tool_call(block_index, call_id, name, ""),),
                        model=model_name,
                        provider=route.provider,
                    )
                continue
            if event_type == "content_block_delta":
                delta = _get(event, "delta")
                delta_type = _get(delta, "type") or ""
                block_index = int(_get(event, "index", 0) or 0)
                if delta_type == "text_delta":
                    yield LLMStreamChunk(
                        delta_text=str(_get(delta, "text") or ""),
                        model=model_name,
                        provider=route.provider,
                    )
                elif delta_type == "thinking_delta":
                    yield LLMStreamChunk(
                        delta_reasoning=str(_get(delta, "thinking") or ""),
                        model=model_name,
                        provider=route.provider,
                    )
                elif delta_type == "input_json_delta":
                    call_id, name = tool_blocks.get(block_index, (None, None))
                    yield LLMStreamChunk(
                        tool_calls=(
                            _tool_call(
                                block_index,
                                call_id,
                                name,
                                str(_get(delta, "partial_json") or ""),
                            ),
                        ),
                        model=model_name,
                        provider=route.provider,
                    )
                continue
            if event_type == "message_delta":
                delta = _get(event, "delta")
                stop_reason = _get(delta, "stop_reason") or stop_reason
                usage = _usage(_get(event, "usage"))
                if usage is not None:
                    output_tokens = usage.get("output_tokens", output_tokens)
                    input_tokens = usage.get("input_tokens", input_tokens) or input_tokens
                finish_emitted = True
                yield LLMStreamChunk(
                    usage=combined_usage(),
                    finish_reason=stop_reason,
                    model=model_name,
                    provider=route.provider,
                )
                continue
            if event_type == "message_stop":
                if not finish_emitted:
                    yield LLMStreamChunk(
                        usage=combined_usage(),
                        finish_reason=stop_reason,
                        model=model_name,
                        provider=route.provider,
                    )
                continue
            # Unknown/other events (ping, content_block_stop, ...): no delta.


__all__ = ["AnthropicAdapter"]
