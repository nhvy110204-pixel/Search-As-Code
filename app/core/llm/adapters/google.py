"""Native Google Gemini adapter.

Mirrors ``OpenAICompatAdapter``'s contract exactly (``complete`` /
``stream`` returning ``LLMResult`` / ``LLMStreamChunk``) via the official
``google.genai`` SDK async surface (``Client.aio.models``). SDK exceptions
propagate untouched — ``gateway.py`` maps them via ``retry``.

Reasoning-effort mapping (validated defensively against
``catalog.supported_reasoning_efforts``; unsupported levels send no
thinking config at all):

===================  =====================================================
level                wire form (``thinking_config``)
===================  =====================================================
``none``             ``{"thinking_budget": 0}`` (thinking off; Gemini 2.5)
``minimal..high``    ``{"thinking_level": <level>}`` on the Gemini 3
                     family; ``{"thinking_budget": N}`` on 2.5 with
                     N = minimal 1024 / low 2048 / medium 4096 / high 8192
===================  =====================================================

Enabled thinking also sets ``include_thoughts=True`` so thought parts
surface as ``delta_reasoning`` / ``LLMResult.reasoning`` instead of being
discarded by the SDK.

``response_format``: a JSON-mode request (``{"type": "json_object"}`` or
OpenAI-style ``json_schema``) maps to ``response_mime_type=
"application/json"``; anything else is ignored.

Config/contents are passed as plain dicts (the SDK accepts
``GenerateContentConfigDict`` / ``ContentDict``), which keeps the wire
shape explicit and trivially recordable by test fakes.
"""
from __future__ import annotations

import inspect
import json
import logging
import re
from collections.abc import AsyncIterator, Mapping
from typing import Any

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

_BUDGETS = {"minimal": 1024, "low": 2048, "medium": 4096, "high": 8192}


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _contains_awaitable(value: Any) -> bool:
    return inspect.isawaitable(value)


def _thinking_config(route: LLMRouteConfig, effort: str | None) -> dict[str, Any] | None:
    """Map a validated reasoning level to a Gemini ``thinking_config`` dict."""
    if not effort:
        return None
    if effort not in supported_reasoning_efforts(route.provider, route.model):
        return None
    if effort == "none":
        return {"thinking_budget": 0}
    if "gemini-3" in (route.model or "").lower():
        return {"thinking_level": effort, "include_thoughts": True}
    budget = _BUDGETS.get(effort)
    if budget is None:
        return None
    return {"thinking_budget": budget, "include_thoughts": True}


def _function_call_args(raw_arguments: Any) -> dict[str, Any]:
    finalized = _finalize_arguments(raw_arguments)
    if isinstance(finalized, str):
        try:
            parsed = json.loads(finalized)
        except ValueError:
            return {"_raw": finalized}
        return dict(parsed) if isinstance(parsed, dict) else {"_raw": finalized}
    return dict(finalized)


def _assistant_parts(message: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """Gemini parts for an assistant message carrying tool calls.

    Each normalized call becomes ``{"function_call": {"name": ..., "args": {...}}}``
    (the id->name pairing is recorded by the caller for any following
    ``function_response``). Returns ``None`` for plain assistant turns so
    they keep the legacy ``[{"text": ...}]`` shape.
    """
    parts: list[dict[str, Any]] = []
    text = _content_to_text(message.get("content"))
    calls: list[dict[str, Any]] = []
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
        calls.append(
            {
                "part": {"function_call": {"name": name, "args": _function_call_args(raw_args)}},
                "id": call.get("id") or call.get("tool_call_id"),
                "name": name,
            }
        )
    # Pre-shaped Gemini parts in a content list (function_call parts) pass through.
    shaped: list[dict[str, Any]] = []
    content = message.get("content")
    if isinstance(content, (list, tuple)):
        for part in content:
            if isinstance(part, Mapping) and isinstance(part.get("function_call"), Mapping):
                fc = part["function_call"]
                if fc.get("name"):
                    args = fc.get("args")
                    shaped.append(
                        {
                            "part": {"function_call": {"name": fc["name"], "args": dict(args) if isinstance(args, Mapping) else _function_call_args(args)}},
                            "id": fc.get("id"),
                            "name": fc["name"],
                        }
                    )
    all_calls = shaped or calls
    if not all_calls:
        return None
    if text:
        parts.append({"text": text})
    parts.extend(entry["part"] for entry in all_calls)
    return parts


def _split_contents(messages: Any) -> tuple[str | None, list[dict[str, Any]]]:
    """Split system messages into ``system_instruction``; map roles to Gemini.

    Tool shaping: ``tool`` messages become ``function_response`` parts
    (``{"name": <tool>, "response": {"result": <text>}}``) in a user
    content; consecutive tool messages group into ONE user content.
    The name comes from the tool message itself when present, else from
    the preceding assistant ``tool_calls`` entry with the matching id.
    Assistant ``tool_calls`` become ``function_call`` parts in a model
    content. Messages with no tool channel convert exactly as before.
    """
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    pending_responses: list[dict[str, Any]] = []
    id_to_name: dict[str, str] = {}

    def _flush_responses() -> None:
        if pending_responses:
            contents.append({"role": "user", "parts": list(pending_responses)})
            pending_responses.clear()

    for message in normalize_messages(messages):
        role = str(message.get("role") or "user")
        text = _content_to_text(message.get("content"))
        if role == "system":
            _flush_responses()
            if text:
                system_parts.append(text)
            continue
        if role == "tool":
            tool_call_id = message.get("tool_call_id")
            name = message.get("name") or (id_to_name.get(str(tool_call_id)) if tool_call_id else None) or ""
            pending_responses.append(
                {
                    "function_response": {
                        "name": name,
                        "response": {"result": text},
                    }
                }
            )
            continue
        _flush_responses()
        if role == "assistant":
            # Record id -> name before emitting so a following tool
            # message can resolve its function_response name.
            for call in message.get("tool_calls") or []:
                if isinstance(call, Mapping):
                    fn = call.get("function")
                    call_name = (fn.get("name") if isinstance(fn, Mapping) else None) or call.get("name")
                    call_id = call.get("id") or call.get("tool_call_id")
                    if call_id and call_name:
                        id_to_name[str(call_id)] = str(call_name)
            content = message.get("content")
            if isinstance(content, (list, tuple)):
                for part in content:
                    if isinstance(part, Mapping) and isinstance(part.get("function_call"), Mapping):
                        fc = part["function_call"]
                        if fc.get("id") and fc.get("name"):
                            id_to_name[str(fc["id"])] = str(fc["name"])
            parts = _assistant_parts(message)
            if parts is not None:
                contents.append({"role": "model", "parts": parts})
            else:
                contents.append({"role": "model", "parts": [{"text": text}]})
            continue
        if contents and contents[-1]["role"] == "user":
            contents[-1]["parts"].append({"text": text})
        else:
            contents.append({"role": "user", "parts": [{"text": text}]})
    _flush_responses()
    return ("\n\n".join(system_parts) if system_parts else None), contents


def _usage(raw: Any) -> dict[str, int] | None:
    """Map ``GenerateContentResponseUsageMetadata`` onto ``normalize_usage``."""
    if raw is None:
        return None
    mapped = {
        "input_tokens": _get(raw, "prompt_token_count") or _get(raw, "input_tokens") or 0,
        "output_tokens": _get(raw, "candidates_token_count") or _get(raw, "output_tokens") or 0,
        "total_tokens": _get(raw, "total_token_count") or _get(raw, "total_tokens") or 0,
    }
    usage = normalize_usage(mapped)
    if usage is None:
        return None
    cached = _get(raw, "cached_content_token_count") or _get(raw, "cached_tokens")
    if cached:
        usage["cached_tokens"] = int(cached)
    return usage


def _is_json_response_format(response_format: dict[str, Any] | None) -> bool:
    if not isinstance(response_format, Mapping):
        return False
    fmt_type = str(response_format.get("type") or "")
    return fmt_type in {"json_object", "json_schema"} or "json_schema" in response_format


def _tool_call(index: int, function_call: Any) -> dict[str, Any]:
    """Same dict shape as ``openai_compat._normalize_tool_calls``."""
    return {
        "index": index,
        "id": _get(function_call, "id"),
        "name": _get(function_call, "name"),
        "arguments": _finalize_arguments(_get(function_call, "args")),
    }


def _google_tools(tools: Any) -> list[dict[str, Any]]:
    """Translate neutral schemas to a Gemini ``tools`` config value.

    Produces ``[{"function_declarations": [{name, description,
    parameters}]}]``. ``parameters`` is kept nearly verbatim; only the
    top-level ``$schema`` keyword (which Gemini rejects) is dropped.
    Accepts both the OpenAI function form and the bare neutral form.
    """
    declarations: list[dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, Mapping):
            continue
        fn = tool.get("function")
        source = fn if isinstance(fn, Mapping) else tool
        name = source.get("name")
        if not name:
            continue
        name = re.sub(r"[^A-Za-z0-9_-]", "_", str(name))
        parameters = source.get("parameters")
        schema = dict(parameters) if isinstance(parameters, Mapping) else {}
        schema.pop("$schema", None)
        declarations.append(
            {
                "name": name,
                "description": source.get("description") or "",
                "parameters": schema,
            }
        )
    return [{"function_declarations": declarations}] if declarations else []


def _parts_of(response: Any) -> list[Any]:
    candidates = list(_get(response, "candidates") or [])
    if not candidates:
        return []
    content = _get(candidates[0], "content")
    return list(_get(content, "parts") or [])


def _finish_reason(response: Any) -> str | None:
    candidates = list(_get(response, "candidates") or [])
    if not candidates:
        return None
    reason = _get(candidates[0], "finish_reason")
    if reason is None:
        return None
    # SDK enum (FinishReason.STOP) or plain string from a fake.
    return str(getattr(reason, "value", reason)).lower() or None


class GoogleAdapter:
    """Native Google Gemini adapter; same contract as the OpenAI adapter."""

    def __init__(self, client_factory: Any = None, *, client_pool: Any = None) -> None:
        _ = client_pool  # accepted for uniform gateway wiring; see anthropic.py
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
            from google.genai import Client as GenAIClient
            from google.genai import types as genai_types

            client = GenAIClient(
                api_key=route.api_key,
                http_options=genai_types.HttpOptions(
                    timeout=int(timeout_for_profile(route.timeout_profile) * 1000)
                ),
            )
            self._clients[cache_key] = client
        return client

    @staticmethod
    def _models(client: Any) -> Any:
        """Async models surface: ``client.aio.models`` (fallback ``.models``)."""
        aio = _get(client, "aio")
        if aio is not None:
            models = _get(aio, "models")
            if models is not None:
                return models
        models = _get(client, "models")
        if models is not None:
            return models
        return client

    def _build_call(
        self,
        route: LLMRouteConfig,
        messages: Any,
        *,
        temperature: float | None,
        max_tokens: int | None,
        response_format: dict[str, Any] | None,
        reasoning_effort: str | None,
        tools: Any = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        system, contents = _split_contents(messages)
        config: dict[str, Any] = {}
        if system is not None:
            config["system_instruction"] = system
        if temperature is not None:
            config["temperature"] = temperature
        if max_tokens is not None:
            config["max_output_tokens"] = max_tokens
        if _is_json_response_format(response_format):
            config["response_mime_type"] = "application/json"
        thinking = _thinking_config(route, reasoning_effort)
        if thinking is not None:
            config["thinking_config"] = thinking
        declarations = _google_tools(tools)
        if declarations:
            config["tools"] = declarations
        return contents, config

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
        contents, config = self._build_call(
            route,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
            tools=tools,
        )
        models = self._models(client)
        response = models.generate_content(model=route.model, contents=contents, config=config)
        if _contains_awaitable(response):
            response = await response

        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for index, part in enumerate(_parts_of(response)):
            function_call = _get(part, "function_call")
            if function_call is not None:
                tool_calls.append(_tool_call(index, function_call))
                continue
            text = _get(part, "text")
            if text is None:
                continue
            if _get(part, "thought"):
                reasoning_parts.append(str(text))
            else:
                text_parts.append(str(text))
        if not text_parts and not tool_calls:
            # ``response.text`` is a convenience accessor over the same parts
            # (it warns on non-text parts, so only consult it as a fallback).
            fallback_text = _get(response, "text")
            if isinstance(fallback_text, str) and fallback_text:
                text_parts.append(fallback_text)

        result = LLMResult(
            content="".join(text_parts),
            reasoning="".join(reasoning_parts),
            tool_calls=tuple(tool_calls),
            usage=_usage(_get(response, "usage_metadata")) or {},
            finish_reason=_finish_reason(response),
            model=_get(response, "model_version") or route.model,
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
        client = await self._client(route)
        contents, config = self._build_call(
            route,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
            tools=tools,
        )
        models = self._models(client)
        stream = models.generate_content_stream(model=route.model, contents=contents, config=config)
        if _contains_awaitable(stream):
            stream = await stream

        # Each functionCall part is already complete, but all calls are
        # buffered and emitted together on the finishing chunk so every
        # adapter surfaces tool_calls in exactly one place (see openai).
        pending_tool_calls: list[dict[str, Any]] = []
        tool_calls_emitted = False
        last_model = route.model
        async for chunk_response in stream:
            delta_text_parts: list[str] = []
            delta_reasoning_parts: list[str] = []
            for index, part in enumerate(_parts_of(chunk_response)):
                function_call = _get(part, "function_call")
                if function_call is not None:
                    pending_tool_calls.append(_tool_call(index, function_call))
                    continue
                text = _get(part, "text")
                if text is None:
                    continue
                if _get(part, "thought"):
                    delta_reasoning_parts.append(str(text))
                else:
                    delta_text_parts.append(str(text))
            finish_reason = _finish_reason(chunk_response)
            last_model = _get(chunk_response, "model_version") or last_model
            chunk_tool_calls: tuple[dict[str, Any], ...] = ()
            if pending_tool_calls and finish_reason and not tool_calls_emitted:
                chunk_tool_calls = tuple(pending_tool_calls)
                tool_calls_emitted = True
            yield LLMStreamChunk(
                delta_text="".join(delta_text_parts),
                delta_reasoning="".join(delta_reasoning_parts),
                tool_calls=chunk_tool_calls,
                usage=_usage(_get(chunk_response, "usage_metadata")),
                finish_reason=finish_reason,
                model=last_model,
                provider=route.provider,
            )
        if pending_tool_calls and not tool_calls_emitted:
            yield LLMStreamChunk(
                tool_calls=tuple(pending_tool_calls),
                model=last_model,
                provider=route.provider,
            )


__all__ = ["GoogleAdapter"]
