"""Native OpenAI-compatible adapter (Phase 1).

Normalizes OpenAI, Azure OpenAI, OpenRouter, DeepSeek, vLLM and Ollama
(``/v1``) chat-completions + embeddings streams into ``LLMStreamChunk`` /
``LLMResult`` — including reasoning deltas, tool-call fragments and the
optional usage trailer. The provider SDK is created with ``max_retries=0``;
all retry/rotation policy lives in ``gateway.py``/``retry.py``.
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator, Mapping
from typing import Any

from app.core.llm.client_pool import AsyncClientPool, get_default_client_pool
from app.core.llm.usage_tracking import record_usage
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


def _arguments_to_wire_str(value: Any) -> str:
    finalized = _finalize_arguments(value)
    return finalized if isinstance(finalized, str) else json.dumps(finalized)


def _openai_tool_call(call: Any) -> dict[str, Any] | None:
    """One call -> OpenAI wire ``{id?, type, function:{name, arguments}}``.

    Accepts the OpenAI wire form (kept, with ``arguments`` stringified),
    the adapters' normalized form (``{id, name, arguments}``) and the
    LangChain ``AIMessage.tool_calls`` form (``{name, args, id, type}``),
    as dicts or SDK objects. Calls without a usable name are dropped.
    """
    if isinstance(call, Mapping):
        fn = call.get("function")
        if isinstance(fn, Mapping):
            name = fn.get("name")
            if not name:
                return None
            wire: dict[str, Any] = {}
            call_id = call.get("id") or call.get("tool_call_id")
            if call_id:
                wire["id"] = call_id
            wire["type"] = call.get("type") or "function"
            fn_copy = dict(fn)
            fn_copy["arguments"] = _arguments_to_wire_str(fn.get("arguments"))
            wire["function"] = fn_copy
            return wire
        name = call.get("name")
        if not name:
            return None
        raw_args: Any = None
        for key in ("arguments", "args", "input"):
            if call.get(key) is not None:
                raw_args = call.get(key)
                break
        wire = {}
        call_id = call.get("id") or call.get("tool_call_id")
        if call_id:
            wire["id"] = call_id
        wire["type"] = "function"
        wire["function"] = {
            "name": name,
            "arguments": _arguments_to_wire_str(raw_args),
        }
        return wire
    fn_obj = getattr(call, "function", None)
    name = getattr(call, "name", None) or getattr(fn_obj, "name", None)
    if not name:
        return None
    raw_args = (
        getattr(call, "arguments", None)
        or getattr(fn_obj, "arguments", None)
        or getattr(call, "args", None)
        or getattr(call, "input", None)
    )
    wire = {}
    call_id = getattr(call, "id", None) or getattr(call, "tool_call_id", None)
    if call_id:
        wire["id"] = call_id
    wire["type"] = getattr(call, "type", None) or "function"
    if wire["type"] != "function":
        wire["type"] = "function"
    wire["function"] = {"name": name, "arguments": _arguments_to_wire_str(raw_args)}
    return wire


def _openai_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for call in raw_calls or []:
        wire = _openai_tool_call(call)
        if wire is not None:
            converted.append(wire)
    return converted


def _tool_wire_message(tool_call_id: Any, content_text: str, name: Any = None) -> dict[str, Any]:
    out: dict[str, Any] = {"role": "tool"}
    if tool_call_id:
        out["tool_call_id"] = tool_call_id
    out["content"] = content_text
    if name:
        out["name"] = name
    return out


def normalize_messages(messages: Any) -> list[dict[str, Any]]:
    """Accept OpenAI dicts or LangChain messages; return OpenAI dicts.

    Tool-channel shaping (the only deviation from plain passthrough):
    ``tool`` messages become ``{"role": "tool", "tool_call_id": <id>,
    "content": <text>}`` (``name`` kept only when the source carried one,
    which the Anthropic/Google adapters need) and assistant messages
    carrying ``tool_calls`` keep them in OpenAI wire form instead of
    being flattened to text. Every other role keeps its legacy shape:
    dicts pass through verbatim, LangChain objects become
    ``{"role": ..., "content": <text>}``.
    """
    normalized: list[dict[str, Any]] = []
    role_map = {"human": "user", "ai": "assistant", "assistant": "assistant",
                "system": "system", "user": "user", "tool": "tool"}
    for message in messages or []:
        if isinstance(message, Mapping):
            dict_role = str(message.get("role") or message.get("type") or "")
            if dict_role == "tool":
                normalized.append(
                    _tool_wire_message(
                        message.get("tool_call_id") or message.get("toolCallId") or message.get("id"),
                        _content_to_text(message.get("content")),
                        message.get("name"),
                    )
                )
                continue
            if dict_role in {"assistant", "ai"} and message.get("tool_calls"):
                converted = _openai_tool_calls(message.get("tool_calls"))
                if converted:
                    out = dict(message)
                    out["role"] = "assistant"
                    out.pop("type", None)
                    out["content"] = _content_to_text(message.get("content"))
                    out["tool_calls"] = converted
                    normalized.append(out)
                    continue
            normalized.append(dict(message))
            continue
        role = role_map.get(str(getattr(message, "type", "user")), "user")
        content = _content_to_text(getattr(message, "content", message))
        if role == "tool":
            normalized.append(
                _tool_wire_message(
                    getattr(message, "tool_call_id", None)
                    or getattr(message, "toolCallId", None),
                    content,
                    getattr(message, "name", None),
                )
            )
            continue
        if role == "assistant":
            raw_calls = getattr(message, "tool_calls", None) or (
                getattr(message, "additional_kwargs", None) or {}
            ).get("tool_calls")
            converted = _openai_tool_calls(raw_calls)
            if converted:
                normalized.append(
                    {"role": "assistant", "content": content, "tool_calls": converted}
                )
                continue
        normalized.append({"role": role, "content": content})
    return normalized


def _finalize_arguments(raw: Any) -> str | dict[str, Any]:
    """Canonical ``arguments`` value for one completed tool call.

    Valid calls keep the established JSON-string form (parsed then
    re-dumped, so dict inputs and string inputs agree). Unparseable or
    non-object JSON becomes ``{"_raw": <original text>}`` instead of being
    dropped: the consumer passes it through as the args dict, so the
    tool's args model validates it and reports a clear per-call error.
    Empty/missing arguments canonicalize to ``"{}"``.
    """
    if isinstance(raw, Mapping):
        return json.dumps(dict(raw))
    if raw is None:
        return "{}"
    if isinstance(raw, str):
        if not raw.strip():
            return "{}"
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {"_raw": raw}
        if isinstance(parsed, dict):
            return json.dumps(parsed)
        return {"_raw": raw}
    return {"_raw": str(raw)}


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
                    "arguments": _finalize_arguments(
                        call.get("arguments")
                        or (fn.get("arguments") if isinstance(fn, Mapping) else None)
                    ),
                }
            )
            continue
        fn = getattr(call, "function", None)
        calls.append(
            {
                "index": getattr(call, "index", index),
                "id": getattr(call, "id", None),
                "name": getattr(call, "name", None) or getattr(fn, "name", None),
                "arguments": _finalize_arguments(
                    getattr(call, "arguments", None) or getattr(fn, "arguments", None)
                ),
            }
        )
    return tuple(calls)


def _accumulate_tool_fragments(pending: dict[int, dict[str, Any]], raw_calls: Any) -> None:
    """Fold streaming ``delta.tool_calls`` fragments into ``pending`` by index.

    Only the first fragment of a call carries ``id``/``function.name``;
    ``function.arguments`` arrives as string pieces to concatenate. The
    consumer (``tool_calling._native_action``) reads completed calls, so
    fragments themselves are never emitted on stream chunks.
    """
    for position, call in enumerate(raw_calls or []):
        if isinstance(call, Mapping):
            fn = call.get("function") or {}
            index = call.get("index", position)
            call_id = call.get("id")
            name = call.get("name") or (fn.get("name") if isinstance(fn, Mapping) else None)
            piece = call.get("arguments") or (fn.get("arguments") if isinstance(fn, Mapping) else None)
        else:
            fn = getattr(call, "function", None)
            index = getattr(call, "index", position)
            call_id = getattr(call, "id", None)
            name = getattr(call, "name", None) or getattr(fn, "name", None)
            piece = getattr(call, "arguments", None) or getattr(fn, "arguments", None)
        try:
            index = int(index)
        except (TypeError, ValueError):
            index = position
        entry = pending.setdefault(index, {"id": None, "name": None, "arguments": ""})
        if call_id:
            entry["id"] = call_id
        if name:
            entry["name"] = name
        if piece:
            entry["arguments"] += piece if isinstance(piece, str) else (
                json.dumps(piece) if isinstance(piece, Mapping) else str(piece)
            )


def _completed_tool_calls(pending: dict[int, dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Finalize accumulated fragments into complete normalized calls."""
    return tuple(
        {
            "index": index,
            "id": entry.get("id"),
            "name": entry.get("name"),
            "arguments": _finalize_arguments(entry.get("arguments")),
        }
        for index, entry in sorted(pending.items())
    )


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
        tools: Any = None,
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
        if tools:
            # Neutral form is already the OpenAI function schema: send as-is.
            kwargs["tools"] = list(tools)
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
        tools: Any = None,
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
        if tools:
            kwargs["tools"] = list(tools)
        kwargs.update(reasoning_kwargs(route.provider, reasoning_effort))

        try:
            stream = await client.chat.completions.create(
                **kwargs, stream_options={"include_usage": True}
            )
        except TypeError:
            # Some OpenAI-compatible endpoints reject stream_options.
            stream = await client.chat.completions.create(**kwargs)

        pending_tool_calls: dict[int, dict[str, Any]] = {}
        tool_calls_emitted = False
        last_model = route.model
        async for chunk in stream:
            usage = normalize_usage(getattr(chunk, "usage", None))
            last_model = getattr(chunk, "model", None) or last_model
            choices = list(getattr(chunk, "choices", None) or [])
            if not choices:
                if usage is not None:
                    yield LLMStreamChunk(
                        usage=usage,
                        model=last_model,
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
                _accumulate_tool_fragments(
                    pending_tool_calls, getattr(delta, "tool_calls", None)
                )
            finish_reason = getattr(choice, "finish_reason", None)
            chunk_tool_calls: tuple[dict[str, Any], ...] = ()
            if pending_tool_calls and finish_reason and not tool_calls_emitted:
                # Emit completed calls on the finishing chunk itself: the
                # gateway watchdog starts its usage-trailer grace as soon
                # as finish_reason is seen, so a later chunk could race it.
                chunk_tool_calls = _completed_tool_calls(pending_tool_calls)
                tool_calls_emitted = True
            yield LLMStreamChunk(
                delta_text=delta_text,
                delta_reasoning=delta_reasoning,
                tool_calls=chunk_tool_calls,
                usage=usage,
                finish_reason=finish_reason,
                model=last_model,
                provider=route.provider,
            )
        if pending_tool_calls and not tool_calls_emitted:
            # Stream ended without a finish_reason chunk (some compat
            # endpoints): still surface the completed calls.
            yield LLMStreamChunk(
                tool_calls=_completed_tool_calls(pending_tool_calls),
                model=last_model,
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
        embed_model = model or route.model
        _started = time.perf_counter()
        response = await client.embeddings.create(
            model=embed_model,
            input=sanitized,
        )
        _usage = getattr(response, "usage", None)
        if _usage is not None:
            record_usage(
                route.provider,
                embed_model,
                normalize_usage(_usage) or {},
                duration_ms=(time.perf_counter() - _started) * 1000,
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
