"""LLMGateway — the single entry point for every LLM call (Phase 1).

Callers never construct provider clients themselves any more::

    prepared = gateway.prepare_call(user_llm_config=..., legacy_api_keys=...)
    result   = await gateway.complete(prepared, messages)
    async for chunk in gateway.stream(prepared, messages): ...
    vectors  = await gateway.embed(texts)

Guarantees:
* one precedence everywhere (``resolver.resolve_llm_route``);
* platform-key rotation + 2-strike cooldown (``RedisKeyPool``);
* step-boundary retry with backoff honouring ``Retry-After``, and route
  fallback to ``PLATFORM_FALLBACK_ROUTES`` for platform calls only;
* idle watchdog (per-chunk timeout + usage-trailer grace) on streams;
* overall time budgets: one ``complete()`` call (attempts + backoff
  included) is bounded by ``LLM_COMPLETE_TIMEOUT_SECONDS``, each
  ``complete()`` attempt by ``LLM_COMPLETE_ATTEMPT_TIMEOUT_SECONDS`` and each
  stream attempt by ``LLM_STREAM_ATTEMPT_TIMEOUT_SECONDS``, so a stalled or
  slow-dripping provider fails fast instead of hanging the turn;
* per-route circuit breaker (``core.llm.circuit_breaker``): counted
  provider-health failures fast-fail the route for a cool-down instead of
  hammering a sick provider; auth/config failures never trip it;
* normalized streaming/non-streaming results (``LLMStreamChunk`` /
  ``LLMResult``) with structured ``LLMError`` failures;
* runtime tool-capability probing per route: a 400/invalid-request that
  names ``tools`` marks just that (provider, model, base_url) route as
  tools-unsupported in this process, retries the current call plain
  (no tools, no attempt consumed, no circuit-breaker strike), and drops
  tools up front on later calls to the same route;
* **no** ``as_langchain_model()`` and no custom ``BaseChatModel``: every
  provider is served by a native adapter (OpenAI-compatible, Anthropic,
  Google), and every production caller (chat stream, agent steps, SDK)
  goes through this gateway. ``llm_factory`` remains only as a legacy
  LangChain construction helper for tests/offline parity checks.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from typing import Any, Callable

from app.config.settings import settings
from app.core.llm.adapters.anthropic import AnthropicAdapter
from app.core.llm.adapters.google import GoogleAdapter
from app.core.llm.adapters.openai_compat import OpenAICompatAdapter, normalize_messages
from app.core.llm.catalog import supported_reasoning_efforts, supports_tool_calling
from app.core.llm.circuit_breaker import CircuitBreakerRegistry, breaker_key_for_route
from app.core.llm.client_pool import AsyncClientPool, get_default_client_pool
from app.core.llm.key_pool import get_default_key_pool
from app.core.llm.resolver import resolve_llm_route
from app.core.llm.retry import (
    CancellationToken,
    RetryPolicy,
    compute_backoff_delay,
    is_retryable,
    map_provider_error,
)
from app.core.llm.types import (
    LLMError,
    LLMFailureCode,
    LLMResult,
    LLMRouteConfig,
    LLMStreamChunk,
    PreparedLLMCall,
    normalize_provider,
)
from app.core.llm.usage_tracking import record_usage
from app.core.llm.watchdog import watch_stream
from app.core.logger import service_boundary
from app.observability.metrics import LLM_GATEWAY_CALLS_TOTAL, LLM_GATEWAY_ERRORS_TOTAL

logger = logging.getLogger(__name__)


def _provider_safe_name(value: Any) -> str:
    """Provider tool/function names must match ``^[A-Za-z0-9_-]+$``."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(value or ""))


def _bounded_timeout(value: Any, default: float) -> float:
    """Positive finite timeout budget; invalid/non-positive falls back.

    Mirrors the harness ``clampTimeout`` discipline (supplied values must be
    positive) without failing the process on a misconfigured env value:
    the gateway falls back to the documented default instead.
    """
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _normalize_tools(tools: Sequence[Mapping[str, Any]] | None) -> tuple[dict[str, Any], ...]:
    """Copy caller-supplied neutral (OpenAI function) schemas into a tuple.

    Defensive: rewrite any tool/function name to the provider-safe wire
    form (canonical catalog names use dots, e.g. ``retrieval.fanout``,
    which every provider rejects). ``ToolDefinition.openai_schema()``
    already emits wire names; this guards other callers.
    """
    if not tools:
        return ()
    normalized: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        copied = dict(tool)
        fn = copied.get("function")
        if isinstance(fn, Mapping):
            fn_copy = dict(fn)
            if fn_copy.get("name"):
                fn_copy["name"] = _provider_safe_name(fn_copy["name"])
            copied["function"] = fn_copy
        elif copied.get("name"):
            copied["name"] = _provider_safe_name(copied["name"])
        normalized.append(copied)
    return tuple(normalized)


def _tool_route_key(route: LLMRouteConfig) -> tuple[str, str, str]:
    """Identity of one runtime-probed route: provider + model + base URL.

    ``base_url`` is part of the key so one failing custom endpoint does
    not condemn the whole provider (a second endpoint serving the same
    model is probed on its own). The API key is deliberately excluded:
    key rotation must share the verdict, and keys never belong in logs
    or process-memory keys. Empty base URL = the provider default.
    """
    return (
        normalize_provider(route.provider),
        (route.model or "").strip().lower(),
        (route.base_url or "").strip().rstrip("/"),
    )


def _error_is_tools_rejection(exc: BaseException, mapped: LLMError) -> bool:
    """True when a mapped failure is the provider rejecting ``tools``.

    Signal, deliberately narrow: the structured error ``map_provider_error``
    produced must be ``INVALID_REQUEST`` (HTTP 400/422 family) *and* the
    error payload it carries must mention tools — the mapped message
    (``str(exc)`` for SDK errors, which embeds the provider body such as
    ``{"param": "tools", ...}``), the SDK ``param`` attribute when present,
    or the SDK ``body`` attribute. Other 400s (bad ``max_tokens``, invalid
    message shape, ...) have no ``tool`` mention and never mark a route.
    """
    if mapped.code != LLMFailureCode.INVALID_REQUEST:
        return False
    parts = [mapped.message]
    param = getattr(exc, "param", None)
    if param:
        parts.append(str(param))
    body = getattr(exc, "body", None)
    if body:
        parts.append(str(body))
    return "tool" in " ".join(parts).lower()


class LLMGateway:
    """Unified LLM entry point (see module docstring)."""

    def __init__(
        self,
        *,
        key_pool: Any = None,
        client_pool: AsyncClientPool | None = None,
        adapter: OpenAICompatAdapter | None = None,
        anthropic_adapter: AnthropicAdapter | None = None,
        google_adapter: GoogleAdapter | None = None,
        retry_policy: RetryPolicy | None = None,
        circuit_breakers: CircuitBreakerRegistry | None = None,
        langchain_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._key_pool = key_pool if key_pool is not None else get_default_key_pool()
        self._client_pool = client_pool if client_pool is not None else get_default_client_pool()
        self._adapter = adapter or OpenAICompatAdapter(self._client_pool)
        self._anthropic_adapter = anthropic_adapter or AnthropicAdapter()
        self._google_adapter = google_adapter or GoogleAdapter()
        self._retry_policy = retry_policy or RetryPolicy.from_settings()
        # Per-instance registry by default: the process-wide singleton
        # gateway shares one breaker set, while test/fake gateways stay
        # isolated from each other's failure history. Explicit None check:
        # an empty registry is falsy via __len__.
        self._circuit_breakers = (
            circuit_breakers if circuit_breakers is not None else CircuitBreakerRegistry()
        )
        # Runtime-probed tool capability per route (see ``_route_tools``):
        # (provider, model, base_url) keys whose endpoint rejected a
        # ``tools`` payload with a tools-related 400. Process memory only
        # (lost on restart, like the breaker registry above); per-instance
        # so the shared singleton remembers while test/fake gateways stay
        # isolated. The warned set keeps the drop warning to once per route.
        self._tool_unsupported_routes: set[tuple[str, str, str]] = set()
        self._tool_probe_warned_routes: set[tuple[str, str, str]] = set()
        # Deprecated no-op: Anthropic/Google routes use the native adapters
        # now; the parameter is retained so existing constructions (and the
        # old bridge tests) keep working until they are updated.
        self._langchain_factory = langchain_factory
        _ = langchain_factory

    # -- preparation -------------------------------------------------------
    @service_boundary("LLM Gateway")
    def prepare_call(
        self,
        user_llm_config: dict[str, Any] | None = None,
        legacy_api_keys: dict[str, Any] | None = None,
        messages: Any = (),
        *,
        model_override: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        stream: bool = False,
        idle_timeout_s: float | None = None,
        usage_grace_s: float = 1.0,
        caller: str = "",
        reasoning_effort: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> PreparedLLMCall:
        # Resolver ValueErrors (invalid BYOK provider/config) reach callers
        # typed: service_boundary preserves exact-type ValueError.
        route = resolve_llm_route(
            user_llm_config=user_llm_config,
            legacy_api_keys=legacy_api_keys,
            model_override=model_override,
        )
        # A level the resolved model does not accept would 400 at the
        # provider; drop it to the provider default instead of failing.
        effort = reasoning_effort or None
        if effort is not None and effort not in supported_reasoning_efforts(route.provider, route.model):
            effort = None
        normalized = tuple(normalize_messages(messages)) if messages else ()
        normalized_tools = _normalize_tools(tools)
        if normalized_tools and not supports_tool_calling(route.provider, route.model):
            logger.warning(
                "Dropping tools for route provider=%s model=%s: model does not support tool calling",
                route.provider,
                route.model,
            )
            normalized_tools = ()
        return PreparedLLMCall(
            route=route,
            messages=normalized,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=effort,
            response_format=response_format,
            tools=normalized_tools,
            stream=stream,
            idle_timeout_s=idle_timeout_s,
            usage_grace_s=usage_grace_s,
            caller=caller,
        )

    # -- internal helpers --------------------------------------------------
    def _record(self, operation: str, provider: str, ok: bool, error: LLMError | None = None) -> None:
        try:
            LLM_GATEWAY_CALLS_TOTAL.labels(
                provider=provider or "unknown",
                operation=operation,
                status="success" if ok else "error",
            ).inc()
            if error is not None:
                LLM_GATEWAY_ERRORS_TOTAL.labels(
                    provider=provider or "unknown", code=error.code.value
                ).inc()
        except Exception:
            logger.debug("Failed to record LLM gateway metrics", exc_info=True)

    async def _rotate(self, route: LLMRouteConfig) -> LLMRouteConfig:
        keys = route.api_keys
        if len(keys) <= 1:
            return route
        try:
            key = await self._key_pool.acquire_async(route.pool_id, keys)
        except Exception:
            logger.debug("LLM key pool acquire failed; using primary key", exc_info=True)
            return route
        return route.with_api_key(key) if key else route

    async def _record_failure(self, route: LLMRouteConfig, error: LLMError) -> None:
        if error.code == LLMFailureCode.RATE_LIMITED and route.api_key:
            try:
                await self._key_pool.record_failure_async(
                    route.pool_id,
                    route.api_key,
                    retry_after_seconds=error.retry_after_seconds,
                )
            except Exception:
                logger.debug("LLM key pool failure recording failed", exc_info=True)

    async def _record_success(self, route: LLMRouteConfig) -> None:
        if len(route.api_keys) > 1 and route.api_key:
            try:
                await self._key_pool.record_success_async(route.pool_id, route.api_key)
            except Exception:
                logger.debug("LLM key pool success recording failed", exc_info=True)

    def _breaker_open_error(self, route: LLMRouteConfig) -> LLMError | None:
        """Fast-fail error when this route's circuit breaker is OPEN.

        Checked before each attempt (outside the try, so the rejection
        itself is never recorded as a breaker failure). The error is
        retryable so platform route fallback can still proceed to the
        next route; for BYOK (single route) it surfaces after the loop.
        """
        breaker = self._circuit_breakers.get_or_create(breaker_key_for_route(route))
        if breaker.allow():
            return None
        return LLMError(
            LLMFailureCode.PROVIDER_ERROR,
            "Circuit breaker open for this provider route; cooling down",
            provider=route.provider,
            model=route.model,
            retry_after_seconds=breaker.retry_after_s(),
            is_retryable=True,
        )

    def _routes_for(self, prepared: PreparedLLMCall) -> tuple[LLMRouteConfig, ...]:
        return (prepared.route, *prepared.fallback_routes)

    def _attempts_for(self, route: LLMRouteConfig) -> int:
        """Attempts budget for one route (DeepTutor rotation parity).

        DeepTutor's rotating client tries ``max(2, len(pool))`` keys; here
        the retry policy is the floor and every configured key gets at
        least one attempt, capped so a very large key list cannot turn one
        call into an unbounded retry storm.
        """
        return max(
            1,
            self._retry_policy.max_attempts,
            min(len(route.api_keys), 10),
        )

    def _effective_messages(self, prepared: PreparedLLMCall, messages: Any) -> Any:
        return messages if messages is not None else list(prepared.messages)

    def _route_tools(
        self,
        tools: tuple[dict[str, Any], ...],
        route: LLMRouteConfig,
    ) -> tuple[dict[str, Any], ...]:
        """Tools negotiable on one route (capability gate, per attempt).

        Re-checked per route because fallback attempts may land on a
        different provider/model than the prepared route. Static catalog
        capability and runtime-probed routes both degrade to a plain call
        (callers keep their text-protocol fallback) instead of sending a
        ``tools=`` payload the provider would reject. The probed-route
        drop logs one warning per route key, however often it recurs.
        Empty ``tools`` short-circuits: the no-tool path is untouched.
        """
        if not tools:
            return tools
        if not supports_tool_calling(route.provider, route.model):
            return ()
        key = _tool_route_key(route)
        if key in self._tool_unsupported_routes:
            if key not in self._tool_probe_warned_routes:
                self._tool_probe_warned_routes.add(key)
                logger.warning(
                    "Dropping tools for probed route provider=%s model=%s "
                    "base_url=%s: route previously rejected tools",
                    route.provider,
                    route.model,
                    route.base_url or "",
                )
            return ()
        return tools

    def _mark_route_tools_unsupported(self, route: LLMRouteConfig) -> None:
        """Remember (in-process) that this route rejects ``tools``."""
        key = _tool_route_key(route)
        if key in self._tool_unsupported_routes:
            return
        self._tool_unsupported_routes.add(key)
        logger.warning(
            "Route rejected tools; marking route as tools-unsupported "
            "provider=%s model=%s base_url=%s",
            route.provider,
            route.model,
            route.base_url or "",
        )

    def _adapter_for(self, route: LLMRouteConfig):
        """Native adapter for a route, or ``None`` for unsupported providers."""
        provider = normalize_provider(route.provider)
        if provider == "anthropic":
            return self._anthropic_adapter
        if provider == "google":
            return self._google_adapter
        if route.is_openai_compat:
            return self._adapter
        return None

    # -- complete ------------------------------------------------------------
    @service_boundary("LLM Gateway")
    async def complete(
        self,
        prepared: PreparedLLMCall,
        messages: Any = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        token: CancellationToken | None = None,
        reasoning_effort: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResult:
        # Overall budget for the whole call — every route attempt and every
        # backoff sleep included — so a provider that stalls mid-answer or
        # trickles slowly cannot stretch one complete() without bound
        # (attempts multiplied by SDK read timeouts did exactly that).
        budget = _bounded_timeout(settings.LLM_COMPLETE_TIMEOUT_SECONDS, 120.0)
        try:
            return await asyncio.wait_for(
                self._complete_with_retries(
                    prepared,
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                    token=token,
                    reasoning_effort=reasoning_effort,
                    tools=tools,
                ),
                timeout=budget,
            )
        except (asyncio.TimeoutError, TimeoutError):
            error = LLMError(
                LLMFailureCode.TIMEOUT,
                f"LLM complete exceeded overall budget of {budget:g}s "
                "(attempts and backoff included)",
                provider=prepared.provider,
                model=prepared.route.model,
                is_retryable=False,
            )
            self._record("complete", prepared.provider, False, error)
            raise error

    async def _complete_with_retries(
        self,
        prepared: PreparedLLMCall,
        messages: Any = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        token: CancellationToken | None = None,
        reasoning_effort: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResult:
        started = time.perf_counter()
        effective_messages = self._effective_messages(prepared, messages)
        eff_temperature = prepared.temperature if temperature is None else temperature
        eff_max_tokens = prepared.max_tokens if max_tokens is None else max_tokens
        eff_effort = prepared.reasoning_effort if reasoning_effort is None else reasoning_effort
        eff_format = prepared.response_format if response_format is None else response_format
        eff_tools = prepared.tools if tools is None else _normalize_tools(tools)
        routes = self._routes_for(prepared)
        last_error: LLMError | None = None

        for route_index, base_route in enumerate(routes):
            if token is not None:
                token.throw_if_cancelled()
            attempts = self._attempts_for(base_route)
            attempt = 0
            while attempt < attempts:
                route = await self._rotate(base_route)
                breaker_error = self._breaker_open_error(route)
                if breaker_error is not None:
                    last_error = breaker_error
                    break
                attempt_tools: tuple[dict[str, Any], ...] = ()
                try:
                    if not route.api_key:
                        raise LLMError(
                            LLMFailureCode.NOT_CONFIGURED,
                            "No API key configured for this LLM route",
                            provider=route.provider,
                            model=route.model,
                            is_retryable=False,
                        )
                    adapter = self._adapter_for(route)
                    if adapter is None:
                        raise LLMError(
                            LLMFailureCode.UNSUPPORTED_PROVIDER,
                            f"Unsupported LLM provider: {route.provider}",
                            provider=route.provider,
                            model=route.model,
                            is_retryable=False,
                        )
                    attempt_tools = self._route_tools(eff_tools, route)
                    # Per-attempt bound: even if an SDK ignores its own
                    # request timeout, one stalled provider call cannot
                    # consume the whole overall budget (attempts + backoff).
                    attempt_budget = _bounded_timeout(
                        settings.LLM_COMPLETE_ATTEMPT_TIMEOUT_SECONDS, 90.0
                    )
                    result = await asyncio.wait_for(
                        adapter.complete(
                            route,
                            effective_messages,
                            temperature=eff_temperature,
                            max_tokens=eff_max_tokens,
                            response_format=eff_format,
                            reasoning_effort=eff_effort,
                            tools=attempt_tools,
                        ),
                        timeout=attempt_budget,
                    )
                    if not (result.content or result.reasoning or result.tool_calls):
                        raise LLMError(
                            LLMFailureCode.EMPTY_RESPONSE,
                            "Provider returned an empty response",
                            provider=route.provider,
                            model=route.model,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    mapped = map_provider_error(
                        exc, provider=route.provider, model=route.model
                    )
                    if attempt_tools and _error_is_tools_rejection(exc, mapped):
                        # Runtime probe: this endpoint rejects ``tools``
                        # itself. Remember the route and retry the same
                        # attempt plain — ``attempt`` is NOT consumed (the
                        # plain retry re-enters with ``attempt_tools == ()``
                        # via ``_route_tools``, so this cannot loop), and
                        # the rejection counts neither as a key-pool failure
                        # nor as a circuit-breaker failure.
                        self._mark_route_tools_unsupported(route)
                        continue
                    last_error = mapped
                    await self._record_failure(route, mapped)
                    self._circuit_breakers.record_failure(
                        breaker_key_for_route(route), mapped.code
                    )
                    if not is_retryable(mapped) or attempt == attempts - 1:
                        break
                    delay = compute_backoff_delay(
                        attempt,
                        retry_after_seconds=mapped.retry_after_seconds,
                        base_delay_s=self._retry_policy.base_delay_s,
                        max_delay_s=self._retry_policy.max_delay_s,
                        jitter=self._retry_policy.jitter,
                    )
                    logger.warning(
                        "LLM complete failed caller=%s code=%s attempt=%s delay_s=%.2f",
                        prepared.caller,
                        mapped.code.value,
                        attempt + 1,
                        delay,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
                    attempt += 1
                    continue
                await self._record_success(route)
                self._circuit_breakers.record_success(breaker_key_for_route(route))
                self._record("complete", route.provider, True)
                record_usage(
                    route.provider,
                    route.model,
                    result.usage,
                    duration_ms=(time.perf_counter() - started) * 1000,
                )
                return replace(
                    result,
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
            if last_error is not None and is_retryable(last_error) and route_index < len(routes) - 1:
                logger.warning(
                    "LLM route failed caller=%s code=%s; trying fallback route",
                    prepared.caller,
                    last_error.code.value,
                )
                continue
            break

        assert last_error is not None
        self._record("complete", prepared.provider, False, last_error)
        raise last_error

    @service_boundary("LLM Gateway")
    async def complete_once(
        self,
        messages: Any,
        *,
        user_llm_config: dict[str, Any] | None = None,
        legacy_api_keys: dict[str, Any] | None = None,
        model_override: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        caller: str = "",
        reasoning_effort: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResult:
        prepared = self.prepare_call(
            user_llm_config=user_llm_config,
            legacy_api_keys=legacy_api_keys,
            model_override=model_override,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            caller=caller,
            reasoning_effort=reasoning_effort,
            tools=tools,
        )
        return await self.complete(prepared, messages)

    # -- stream --------------------------------------------------------------
    @service_boundary("LLM Gateway")
    async def stream(
        self,
        prepared: PreparedLLMCall,
        messages: Any = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        token: CancellationToken | None = None,
        reasoning_effort: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        effective_messages = self._effective_messages(prepared, messages)
        eff_temperature = prepared.temperature if temperature is None else temperature
        eff_max_tokens = prepared.max_tokens if max_tokens is None else max_tokens
        eff_effort = prepared.reasoning_effort if reasoning_effort is None else reasoning_effort
        eff_tools = prepared.tools if tools is None else _normalize_tools(tools)
        idle_timeout = prepared.idle_timeout_s
        if idle_timeout is None:
            idle_timeout = float(settings.CHAT_PROVIDER_CHUNK_TIMEOUT_SECONDS)
        routes = self._routes_for(prepared)
        last_error: LLMError | None = None
        emitted_any = False

        for route_index, base_route in enumerate(routes):
            if token is not None:
                token.throw_if_cancelled()
            attempts = self._attempts_for(base_route)
            attempt = 0
            while attempt < attempts:
                route = await self._rotate(base_route)
                breaker_error = self._breaker_open_error(route)
                if breaker_error is not None:
                    last_error = breaker_error
                    break
                iterator = None
                attempt_started = time.perf_counter()
                attempt_usage: Any = None
                attempt_tools: tuple[dict[str, Any], ...] = ()
                try:
                    if not route.api_key:
                        raise LLMError(
                            LLMFailureCode.NOT_CONFIGURED,
                            "No API key configured for this LLM route",
                            provider=route.provider,
                            model=route.model,
                            is_retryable=False,
                        )
                    adapter = self._adapter_for(route)
                    if adapter is None:
                        raise LLMError(
                            LLMFailureCode.UNSUPPORTED_PROVIDER,
                            f"Unsupported LLM provider: {route.provider}",
                            provider=route.provider,
                            model=route.model,
                            is_retryable=False,
                        )
                    attempt_tools = self._route_tools(eff_tools, route)
                    raw = adapter.stream(
                        route,
                        effective_messages,
                        temperature=eff_temperature,
                        max_tokens=eff_max_tokens,
                        response_format=prepared.response_format,
                        reasoning_effort=eff_effort,
                        tools=attempt_tools,
                    )
                    iterator = watch_stream(
                        raw,
                        idle_timeout_s=idle_timeout,
                        grace_after_finish_s=prepared.usage_grace_s,
                        provider=route.provider,
                        model=route.model,
                        total_timeout_s=_bounded_timeout(
                            settings.LLM_STREAM_ATTEMPT_TIMEOUT_SECONDS, 300.0
                        ),
                    )
                    async for chunk in iterator:
                        emitted_any = True
                        if getattr(chunk, "usage", None):
                            attempt_usage = chunk.usage
                        # Stamp the route that actually served this attempt
                        # so callers can distinguish requested vs actual
                        # provider/model (adapters leave both empty).
                        if not getattr(chunk, "provider", "") or not getattr(chunk, "model", ""):
                            chunk = replace(
                                chunk,
                                provider=getattr(chunk, "provider", "") or route.provider,
                                model=getattr(chunk, "model", "") or route.model,
                            )
                        yield chunk
                    if not emitted_any:
                        raise LLMError(
                            LLMFailureCode.EMPTY_RESPONSE,
                            "Provider returned an empty stream",
                            provider=route.provider,
                            model=route.model,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    mapped = map_provider_error(
                        exc, provider=route.provider, model=route.model
                    )
                    if (
                        attempt_tools
                        and not emitted_any
                        and _error_is_tools_rejection(exc, mapped)
                    ):
                        # Same runtime probe as ``complete``: mark the
                        # route and re-enter this attempt plain without
                        # consuming it or tripping the breaker. Only
                        # before the first chunk — after content reached
                        # the caller a retry would duplicate it.
                        self._mark_route_tools_unsupported(route)
                        continue
                    last_error = mapped
                    await self._record_failure(route, mapped)
                    self._circuit_breakers.record_failure(
                        breaker_key_for_route(route), mapped.code
                    )
                    if emitted_any:
                        # Partial content already reached the caller: retrying
                        # would duplicate it, so surface the failure.
                        self._record("stream", route.provider, False, mapped)
                        record_usage(
                            route.provider,
                            route.model,
                            attempt_usage,
                            duration_ms=(time.perf_counter() - attempt_started) * 1000,
                            status="error",
                        )
                        raise mapped
                    if not is_retryable(mapped) or attempt == attempts - 1:
                        break
                    delay = compute_backoff_delay(
                        attempt,
                        retry_after_seconds=mapped.retry_after_seconds,
                        base_delay_s=self._retry_policy.base_delay_s,
                        max_delay_s=self._retry_policy.max_delay_s,
                        jitter=self._retry_policy.jitter,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
                    attempt += 1
                    continue
                finally:
                    if iterator is not None:
                        aclose = getattr(iterator, "aclose", None)
                        if callable(aclose):
                            try:
                                await aclose()
                            except Exception:
                                pass
                await self._record_success(route)
                self._circuit_breakers.record_success(breaker_key_for_route(route))
                self._record("stream", route.provider, True)
                record_usage(
                    route.provider,
                    route.model,
                    attempt_usage,
                    duration_ms=(time.perf_counter() - attempt_started) * 1000,
                )
                return
            if last_error is not None and is_retryable(last_error) and route_index < len(routes) - 1:
                continue
            break

        assert last_error is not None
        self._record("stream", prepared.provider, False, last_error)
        raise last_error

    # -- embed -----------------------------------------------------------------
    @service_boundary("LLM Gateway")
    async def embed(
        self,
        texts: list[str],
        *,
        route: LLMRouteConfig | None = None,
        prepared: PreparedLLMCall | None = None,
        model: str | None = None,
        user_llm_config: dict[str, Any] | None = None,
        legacy_api_keys: dict[str, Any] | None = None,
        caller: str = "",
    ) -> list[list[float]]:
        # Exact-type ValueError is preserved by service_boundary, matching
        # the embedding-provider interface contract.
        if not texts:
            raise ValueError("Texts list cannot be empty")
        base_route = route
        if base_route is None and prepared is not None:
            base_route = prepared.route
        if base_route is None:
            base_route = resolve_llm_route(
                user_llm_config=user_llm_config,
                legacy_api_keys=legacy_api_keys,
                model_override=model or settings.EMBEDDING_MODEL_NAME,
            )
        embed_model = model or settings.EMBEDDING_MODEL_NAME
        if normalize_provider(base_route.provider) in {"anthropic", "google"}:
            raise LLMError(
                LLMFailureCode.UNSUPPORTED_PROVIDER,
                f"Provider {base_route.provider} does not offer embeddings via the gateway",
                provider=base_route.provider,
                model=embed_model,
                is_retryable=False,
            )
        routes = (base_route, *base_route.fallback_routes) if base_route.is_platform else (base_route,)
        last_error: LLMError | None = None
        for route_index, candidate in enumerate(routes):
            attempts = self._attempts_for(candidate)
            for attempt in range(attempts):
                rotated = await self._rotate(candidate)
                try:
                    if not rotated.api_key:
                        raise LLMError(
                            LLMFailureCode.NOT_CONFIGURED,
                            "No API key configured for this LLM route",
                            provider=rotated.provider,
                            model=embed_model,
                            is_retryable=False,
                        )
                    vectors = await self._adapter.embed(rotated, texts, model=embed_model)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    mapped = map_provider_error(
                        exc, provider=rotated.provider, model=embed_model
                    )
                    last_error = mapped
                    await self._record_failure(rotated, mapped)
                    if not is_retryable(mapped) or attempt == attempts - 1:
                        break
                    delay = compute_backoff_delay(
                        attempt,
                        retry_after_seconds=mapped.retry_after_seconds,
                        base_delay_s=self._retry_policy.base_delay_s,
                        max_delay_s=self._retry_policy.max_delay_s,
                        jitter=self._retry_policy.jitter,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                await self._record_success(rotated)
                self._record("embed", rotated.provider, True)
                return vectors
            if last_error is not None and is_retryable(last_error) and route_index < len(routes) - 1:
                continue
            break
        assert last_error is not None
        self._record("embed", base_route.provider, False, last_error)
        raise last_error


_default_gateway: LLMGateway | None = None


def get_llm_gateway() -> LLMGateway:
    global _default_gateway
    if _default_gateway is None:
        _default_gateway = LLMGateway()
    return _default_gateway


async def close_llm_gateway() -> None:
    """Close the shared client pool (FastAPI shutdown)."""
    await get_default_client_pool().close_all()


def prepare_gateway_call(
    config: Any,
    *,
    stream: bool = False,
    caller: str = "",
    tools: Sequence[dict[str, Any]] | None = None,
) -> tuple["LLMGateway", PreparedLLMCall]:
    """Resolve ``(gateway, prepared)`` from an agent-step RunnableConfig.

    Steps receive ``{"configurable": {"user_api_keys": ..., "user_llm_config":
    ...}}``; this is the single extraction point so every step (and the
    direct-RAG fallback) resolves credentials, provider/model and the
    validated reasoning effort identically.
    """
    configurable: dict[str, Any] = {}
    if isinstance(config, dict):
        candidate = config.get("configurable")
        if isinstance(candidate, dict):
            configurable = candidate
    personal = configurable.get("user_llm_config")
    if not isinstance(personal, dict):
        personal = None
    gateway = get_llm_gateway()
    prepared = gateway.prepare_call(
        user_llm_config=personal,
        legacy_api_keys=configurable.get("user_api_keys"),
        reasoning_effort=(personal or {}).get("reasoning_effort"),
        stream=stream,
        caller=caller,
        tools=tools,
    )
    return gateway, prepared


__all__ = [
    "LLMGateway",
    "close_llm_gateway",
    "get_llm_gateway",
    "prepare_gateway_call",
]
