"""Native OpenAI-compatible adapter (Phase 1).

Normalizes OpenAI, Azure OpenAI, OpenRouter, DeepSeek, vLLM and Ollama
(``/v1``) chat-completions + embeddings streams into ``LLMStreamChunk`` /
``LLMResult`` — including reasoning deltas, tool-call fragments and the
optional usage trailer. The provider SDK is created with ``max_retries=0``;
all retry/rotation policy lives in ``gateway.py``/``retry.py``.
"""
from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Mapping
from typing import Any

from app.core.llm.client_pool import AsyncClientPool, get_default_client_pool
from app.core.llm.types import (
    LLMError,
    LLMFailureCode,
    LLMResult,
    LLMStreamChunk,
    LLMRouteConfig,
    normalize_provider,
    normalize_usage,
)

logger = logging.getLogger(__name__)


def _content_to_text(content: Any) -> str:
    """Flatten message/chunk content (str or Anthropic-style parts) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        parts = [content]
    elif isinstance(content, (list, tuple)):
        parts = list(content)
    else:
        return str(content)
    texts: list[str] = []
    for part in parts:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, Mapping):
            if part.get("type") in {"text", None} and part.get("text") is not None:
                texts.append(str(part["text"]))
        else:
            text = getattr(part, "text", None)
            if text is not None:
                texts.append(str(text))
    return "".join(texts)


def reasoning_kwargs(provider: str, effort: str | None) -> dict[str, Any]:
    """Wire mapping for one validated reasoning level.

    OpenAI-family providers take the top-level ``reasoning_effort`` field.
    DeepSeek reasoners expose only a binary thinking switch, so ``minimal``
    maps to ``thinking.type=disabled`` (no top-level field) and ``high`` to
    thinking enabled plus ``reasoning_effort=high`` — the same split
    DeepTutor's ``build_openai_compatible_reasoning_kwargs`` applies.
    """
    if not effort:
        return {}
    if normalize_provider(provider) == "deepseek":
        if effort == "minimal":
            return {"extra_body": {"thinking": {"type": "disabled"}}}
        return {
            "reasoning_effort": effort,
            "extra_body": {"thinking": {"type": "enabled"}},
        }
    return {"reasoning_effort": effort}


def normalize_messages(messages: Any) -> list[dict[str, Any]]:
    """Accept OpenAI dicts or LangChain messages; return OpenAI dicts."""
    normalized: list[dict[str, Any]] = []
    role_map = {"human": "user", "ai": "assistant", "assistant": "assistant",
                "system": "system", "user": "user", "tool": "tool"}
    for message in messages or []:
        if isinstance(message, Mapping):
            normalized.append(dict(message))
            continue
        role = role_map.get(str(getattr(message, "type", "user")), "user")
        content = _content_to_text(getattr(message, "content", message))
        normalized.append({"role": role, "content": content})
    return normalized


def _normalize_tool_calls(raw_calls: Any) -> tuple[dict[str, Any], ...]:
    calls: list[dict[str, Any]] = []
    for index, call in enumerate(raw_calls or []):
        if isinstance(call, Mapping):
            fn = call.get("function") or {}
            calls.append(
                {
                    "index": call.get("index", index),
                    "id": call.get("id"),
                    "name": call.get("name") or (fn.get("name") if isinstance(fn, Mapping) else None),
                    "arguments": call.get("arguments")
                    or (fn.get("arguments") if isinstance(fn, Mapping) else None),
                }
            )
            continue
        fn = getattr(call, "function", None)
        calls.append(
            {
                "index": getattr(call, "index", index),
                "id": getattr(call, "id", None),
                "name": getattr(call, "name", None) or getattr(fn, "name", None),
                "arguments": getattr(call, "arguments", None)
                or getattr(fn, "arguments", None),
            }
        )
    return tuple(calls)


class OpenAICompatAdapter:
    """One normalized implementation for every OpenAI-compatible provider."""

    def __init__(
        self,
        client_pool: AsyncClientPool | None = None,
        *,
        client_factory: Any = None,
    ) -> None:
        self._pool = client_pool or get_default_client_pool()
        self._client_factory = client_factory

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
            return self._client_factory(route)
        return await self._pool.get(route)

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
        client = await self._client(route)
        kwargs: dict[str, Any] = {
            "model": route.model,
            "messages": normalize_messages(messages),
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if response_format is not None:
            kwargs["response_format"] = response_format
        kwargs.update(reasoning_kwargs(route.provider, reasoning_effort))
        response = await client.chat.completions.create(**kwargs)

        choices = list(getattr(response, "choices", None) or [])
        if not choices:
            raise LLMError(
                LLMFailureCode.EMPTY_RESPONSE,
                "Provider returned no choices",
                provider=route.provider,
                model=route.model,
            )
        message = choices[0].message
        content = _content_to_text(getattr(message, "content", ""))
        reasoning = _content_to_text(
            getattr(message, "reasoning_content", None)
            or getattr(message, "reasoning", "")
        )
        return LLMResult(
            content=content,
            reasoning=reasoning,
            tool_calls=_normalize_tool_calls(getattr(message, "tool_calls", None)),
            usage=normalize_usage(getattr(response, "usage", None)) or {},
            finish_reason=getattr(choices[0], "finish_reason", None),
            model=getattr(response, "model", None) or route.model,
            provider=route.provider,
        )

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
        client = await self._client(route)
        kwargs: dict[str, Any] = {
            "model": route.model,
            "messages": normalize_messages(messages),
            "stream": True,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if response_format is not None:
            kwargs["response_format"] = response_format
        kwargs.update(reasoning_kwargs(route.provider, reasoning_effort))

        try:
            stream = await client.chat.completions.create(
                **kwargs, stream_options={"include_usage": True}
            )
        except TypeError:
            # Some OpenAI-compatible endpoints reject stream_options.
            stream = await client.chat.completions.create(**kwargs)

        async for chunk in stream:
            usage = normalize_usage(getattr(chunk, "usage", None))
            choices = list(getattr(chunk, "choices", None) or [])
            if not choices:
                if usage is not None:
                    yield LLMStreamChunk(
                        usage=usage,
                        model=getattr(chunk, "model", None) or route.model,
                        provider=route.provider,
                    )
                continue
            choice = choices[0]
            delta = getattr(choice, "delta", None)
            delta_text = _content_to_text(getattr(delta, "content", "")) if delta else ""
            delta_reasoning = ""
            if delta is not None:
                delta_reasoning = _content_to_text(
                    getattr(delta, "reasoning_content", None)
                    or getattr(delta, "reasoning", "")
                )
            yield LLMStreamChunk(
                delta_text=delta_text,
                delta_reasoning=delta_reasoning,
                tool_calls=_normalize_tool_calls(
                    getattr(delta, "tool_calls", None) if delta else None
                ),
                usage=usage,
                finish_reason=getattr(choice, "finish_reason", None),
                model=getattr(chunk, "model", None) or route.model,
                provider=route.provider,
            )

    async def embed(
        self,
        route: LLMRouteConfig,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        if not texts:
            raise ValueError("Texts list cannot be empty")
        client = await self._client(route)
        sanitized = [t if (t and t.strip()) else " " for t in texts]
        response = await client.embeddings.create(
            model=model or route.model,
            input=sanitized,
        )
        vectors = [list(item.embedding) for item in response.data]
        if len(vectors) != len(texts):
            raise LLMError(
                LLMFailureCode.PROVIDER_ERROR,
                f"Embedding provider returned {len(vectors)} vectors for {len(texts)} texts",
                provider=route.provider,
                model=model or route.model,
            )
        return vectors


__all__ = ["OpenAICompatAdapter", "normalize_messages"]
