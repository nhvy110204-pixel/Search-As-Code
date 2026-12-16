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
import re
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx

from app.core.llm.adapters.openai_compat import (
    _content_to_text,
    _finalize_arguments,
    normalize_messages,
)
from app.core.llm.catalog import supported_reasoning_efforts
from app.core.llm.client_pool import timeout_for_profile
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


def _tool_use_input(raw_arguments: Any) -> dict[str, Any]:
    """Parse wire ``arguments`` (JSON string/dict) into a tool_use input dict."""
    finalized = _finalize_arguments(raw_arguments)
    if isinstance(finalized, str):
        try:
            parsed = json.loads(finalized)
        except ValueError:
            return {"_raw": finalized}
        return dict(parsed) if isinstance(parsed, dict) else {"_raw": finalized}
    return dict(finalized)


def _assistant_blocks(message: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """Anthropic content blocks for an assistant message carrying tool calls.

    Accepts the normalized OpenAI form (``tool_calls`` with
    ``function.{name,arguments}``) and pre-shaped Anthropic blocks
    (``content`` list already containing ``tool_use`` parts, kept as-is
    apart from text coercion). Returns ``None`` when the message carries
    no tool calls, so plain assistant turns keep the legacy string shape.
    """
    tool_blocks: list[dict[str, Any]] = []
    content = message.get("content")
    content_blocks: list[Any] = []
    if isinstance(content, (list, tuple)):
        content_blocks = list(content)
    text = _content_to_text(content)
    for part in content_blocks:
        if isinstance(part, Mapping) and part.get("type") == "tool_use":
            tool_blocks.append(
                {
                    "type": "tool_use",
                    "id": part.get("id"),
                    "name": part.get("name"),
                    "input": part.get("input") if isinstance(part.get("input"), Mapping) else _tool_use_input(part.get("input")),
                }
            )
    for call in message.get("tool_calls") or []:
        if not isinstance(call, Mapping):
            continue
        fn = call.get("function")
        if isinstance(fn, Mapping):
            name, raw_args = fn.get("name"), fn.get("arguments")
        else:
            name = call.get("name")
            raw_args = call.get("arguments", call.get("args", call.get("input")))
        if not name:
            continue
        tool_blocks.append(
            {
                "type": "tool_use",
                "id": call.get("id") or call.get("tool_call_id"),
                "name": name,
                "input": _tool_use_input(raw_args),
            }
        )
    if not tool_blocks:
        return None
    blocks: list[dict[str, Any]] = []
    if text:
        blocks.append({"type": "text", "text": text})
    blocks.extend(tool_blocks)
    return blocks


def _split_messages(messages: Any) -> tuple[str | None, list[dict[str, Any]]]:
    """Split system messages out; Anthropic takes ``system`` separately.

    Tool shaping: a run of consecutive ``tool`` messages becomes ONE
    user message of ``tool_result`` blocks (``tool_use_id`` taken from
    the normalized ``tool_call_id``), so it directly follows the
    assistant turn whose ``tool_calls`` became ``tool_use`` blocks. Tool
    messages without an id keep the legacy plain-user-text degradation.
    Messages with no tool channel convert exactly as before.
    """
    system_parts: list[str] = []
    converted: list[dict[str, Any]] = []
    pending_results: list[dict[str, Any]] = []

    def _flush_results() -> None:
        if pending_results:
            converted.append({"role": "user", "content": list(pending_results)})
            pending_results.clear()

    for message in normalize_messages(messages):
        role = str(message.get("role") or "user")
        content = _content_to_text(message.get("content"))
        if role == "system":
            _flush_results()
            if content:
                system_parts.append(content)
            continue
        if role == "tool":
            tool_call_id = message.get("tool_call_id")
            if tool_call_id:
                pending_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_call_id,
                        "content": content,
                    }
                )
            else:
                _flush_results()
                converted.append({"role": "user", "content": content})
            continue
        _flush_results()
        if role == "assistant":
            blocks = _assistant_blocks(message)
            if blocks is not None:
                converted.append({"role": "assistant", "content": blocks})
            else:
                converted.append({"role": "assistant", "content": content})
            continue
        converted.append({"role": "user", "content": content})
    _flush_results()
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
    return {
        "index": index,
        "id": call_id,
        "name": name,
        "arguments": _finalize_arguments(arguments),
    }


def _map_finish_reason(stop_reason: Any) -> str | None:
    """Map the Messages stop label onto the shared finish vocabulary.

    Only ``tool_use`` is renamed (to the OpenAI-style ``tool_calls``);
    every other label passes through untouched.
    """
    if stop_reason is None:
        return None
    reason = str(getattr(stop_reason, "value", stop_reason))
    return "tool_calls" if reason == "tool_use" else (reason or None)


def _neutral_parts(tool: Any) -> tuple[Any, Any, Any] | None:
    """Extract (name, description, parameters) from a neutral tool schema.

    Accepts the OpenAI function form this codebase produces
    (``{"type": "function", "function": {...}}``) and the bare neutral
    ``{name, description, parameters}`` form alike.
    """
    if not isinstance(tool, Mapping):
        return None
    fn = tool.get("function")
    source = fn if isinstance(fn, Mapping) else tool
    name = source.get("name")
    if not name:
        return None
    return (
        re.sub(r"[^A-Za-z0-9_-]", "_", str(name)),
        source.get("description") or "",
        source.get("parameters"),
    )


def _anthropic_tools(tools: Any) -> list[dict[str, Any]]:
    """Translate neutral schemas to Messages ``tools`` entries.

    ``parameters`` is kept as the ``input_schema`` verbatim except for the
    top-level ``$schema`` keyword the Messages API does not accept.
    """
    declarations: list[dict[str, Any]] = []
    for tool in tools or []:
        parts = _neutral_parts(tool)
        if parts is None:
            continue
        name, description, parameters = parts
        schema = dict(parameters) if isinstance(parameters, Mapping) else {}
        schema.pop("$schema", None)
        if not schema:
            schema = {"type": "object", "properties": {}}
        declarations.append(
            {"name": name, "description": description, "input_schema": schema}
        )
    return declarations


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
        cache_key = (key_fingerprint(route.api_key), route.base_url, route.timeout_profile)
        client = self._clients.get(cache_key)
        if client is None:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(
                api_key=route.api_key,
                base_url=route.base_url or None,
                max_retries=0,
                timeout=httpx.Timeout(
                    timeout_for_profile(route.timeout_profile), connect=10.0
                ),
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
        tools: Any = None,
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
        declarations = _anthropic_tools(tools)
        if declarations:
            kwargs["tools"] = declarations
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
        tools: Any = None,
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
            tools=tools,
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
            finish_reason=_map_finish_reason(_get(response, "stop_reason")),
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
        tools: Any = None,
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
            tools=tools,
        )
        stream = client.messages.create(**kwargs)
        if inspect.isawaitable(stream):
            stream = await stream

        # block index -> {"id", "name", "json_parts"}: tool_use blocks are
        # accumulated and only emitted complete, on the finishing chunk.
        tool_blocks: dict[int, dict[str, Any]] = {}
        input_tokens = 0
        output_tokens = 0
        stop_reason: str | None = None
        finish_emitted = False
        tool_calls_emitted = False
        model_name = route.model

        def completed_tool_calls() -> tuple[dict[str, Any], ...]:
            return tuple(
                _tool_call(
                    index,
                    block.get("id"),
                    block.get("name"),
                    "".join(block.get("json_parts") or []),
                )
                for index, block in sorted(tool_blocks.items())
            )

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
                    try:
                        block_index = int(_get(event, "index", len(tool_blocks)) or 0)
                    except (TypeError, ValueError):
                        block_index = len(tool_blocks)
                    entry: dict[str, Any] = {
                        "id": _get(block, "id"),
                        "name": _get(block, "name"),
                        "json_parts": [],
                    }
                    initial_input = _get(block, "input")
                    if isinstance(initial_input, Mapping) and initial_input:
                        entry["json_parts"].append(json.dumps(dict(initial_input)))
                    elif isinstance(initial_input, str) and initial_input:
                        entry["json_parts"].append(initial_input)
                    tool_blocks[block_index] = entry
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
                    entry = tool_blocks.setdefault(
                        block_index, {"id": None, "name": None, "json_parts": []}
                    )
                    entry["json_parts"].append(str(_get(delta, "partial_json") or ""))
                continue
            if event_type == "message_delta":
                delta = _get(event, "delta")
                stop_reason = _get(delta, "stop_reason") or stop_reason
                usage = _usage(_get(event, "usage"))
                if usage is not None:
                    output_tokens = usage.get("output_tokens", output_tokens)
                    input_tokens = usage.get("input_tokens", input_tokens) or input_tokens
                finish_emitted = True
                chunk_tool_calls: tuple[dict[str, Any], ...] = ()
                if tool_blocks and not tool_calls_emitted:
                    chunk_tool_calls = completed_tool_calls()
                    tool_calls_emitted = True
                yield LLMStreamChunk(
                    usage=combined_usage(),
                    tool_calls=chunk_tool_calls,
                    finish_reason=_map_finish_reason(stop_reason),
                    model=model_name,
                    provider=route.provider,
                )
                continue
            if event_type == "message_stop":
                if not finish_emitted:
                    chunk_tool_calls = ()
                    if tool_blocks and not tool_calls_emitted:
                        chunk_tool_calls = completed_tool_calls()
                        tool_calls_emitted = True
                    yield LLMStreamChunk(
                        usage=combined_usage(),
                        tool_calls=chunk_tool_calls,
                        finish_reason=_map_finish_reason(stop_reason),
                        model=model_name,
                        provider=route.provider,
                    )
                continue
            # Unknown/other events (ping, content_block_stop, ...): no delta.
        if tool_blocks and not tool_calls_emitted:
            yield LLMStreamChunk(
                tool_calls=completed_tool_calls(),
                model=model_name,
                provider=route.provider,
            )


__all__ = ["AnthropicAdapter"]
