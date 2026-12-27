"""Error mapping + step-boundary retry policy for LLMGateway (Phase 1).

Mapping (single source of truth):
``429 -> RATE_LIMITED`` (honours ``Retry-After``), ``401/403 ->
AUTH_FAILED``, ``400/422 -> INVALID_REQUEST``, ``5xx -> SERVER_ERROR``,
timeouts -> ``TIMEOUT``, transport failures -> ``CONNECTION_ERROR``, empty
payloads -> ``EMPTY_RESPONSE``.

Retry happens at *step boundaries* only: the whole operation (one complete
call, one embed batch, or a stream before its first chunk) is retried with
exponential backoff + jitter. Route fallback to
``PLATFORM_FALLBACK_ROUTES`` is offered for platform calls only.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from app.config.settings import settings
from app.core.llm.types import LLMError, LLMFailureCode, redact_secrets

logger = logging.getLogger(__name__)

T = TypeVar("T")

_RETRYABLE_CODES = {
    LLMFailureCode.RATE_LIMITED,
    LLMFailureCode.SERVER_ERROR,
    LLMFailureCode.TIMEOUT,
    LLMFailureCode.CONNECTION_ERROR,
    LLMFailureCode.EMPTY_RESPONSE,
}


def is_retryable(error: LLMError) -> bool:
    return error.code in _RETRYABLE_CODES


#: Provider phrases for "input exceeds the model context window". Matched
#: case-insensitively against the (redacted) error message / provider body.
#: OpenAI/compat: "maximum context length" / code ``context_length_exceeded``;
#: Anthropic: "prompt is too long"; Google: "input token count exceeds the
#: maximum number of tokens"; plus common cross-provider variants.
_CONTEXT_OVERFLOW_PHRASES = (
    "maximum context length",
    "context_length_exceeded",
    "context length exceeded",
    "exceeds maximum context",
    "exceed context limit",
    "prompt is too long",
    "input token count exceeds",
    "exceeds the maximum number of tokens",
    "too many tokens",
    "maximum number of tokens that can be processed",
    "exceeds the maximum allowed input",
    "input exceeds the maximum",
)


def _error_text_of(exc: BaseException) -> str:
    parts: list[str] = []
    message = getattr(exc, "message", None)
    if isinstance(message, str) and message:
        parts.append(message)
    parts.append(str(exc))
    for attr in ("body", "param"):
        value = getattr(exc, attr, None)
        if value:
            parts.append(str(value))
    response = getattr(exc, "response", None)
    if response is not None:
        parts.append(str(response))
    return " ".join(parts).lower()


def _overflow_candidate(exc: BaseException) -> bool:
    """One exception in a chain: INVALID_REQUEST-family + overflow phrase."""
    if isinstance(exc, LLMError):
        # Structured errors must be the 400/422 family (or an explicit 413);
        # a phrase in some other code (e.g. a 500 quoting the words) is not
        # treated as a context overflow.
        if exc.code != LLMFailureCode.INVALID_REQUEST and exc.status_code != 413:
            return False
    else:
        status = _status_code_of(exc)
        if status is not None and status not in {400, 413, 422}:
            return False
        if status == 413:
            return True
    text = _error_text_of(exc)
    return any(phrase in text for phrase in _CONTEXT_OVERFLOW_PHRASES)


def is_context_overflow_error(exc: BaseException | None) -> bool:
    """True when ``exc`` (or anything it wraps) is a context-length overflow.

    Pure classifier: walks the ``__cause__``/``__context__`` chain (agent
    loop errors wrap the provider ``LLMError`` as their cause) and requires
    both the invalid-request family and a known provider overflow phrase.
    Ordinary 400s (bad tools, bad params, ...) return False.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if _overflow_candidate(current):
            return True
        nxt = current.__cause__ or current.__context__
        current = nxt if isinstance(nxt, BaseException) else None
    return False


def _status_code_of(exc: BaseException) -> int | None:
    for candidate in (exc, getattr(exc, "response", None), getattr(exc, "body", None)):
        if candidate is None:
            continue
        for attr in ("status_code", "status"):
            value = getattr(candidate, attr, None)
            if isinstance(value, int):
                return value
    return None


def _retry_after_of(exc: BaseException) -> float | None:
    headers = getattr(exc, "headers", None) or getattr(
        getattr(exc, "response", None), "headers", None
    )
    if headers is not None:
        try:
            raw = headers.get("retry-after") or headers.get("Retry-After")
        except Exception:
            raw = None
        if raw is not None:
            try:
                return max(0.0, float(raw))
            except (TypeError, ValueError):
                pass
    value = getattr(exc, "retry_after_seconds", None) or getattr(
        exc, "retry_after", None
    )
    if value is not None:
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            return None
    return None


def map_provider_error(
    exc: BaseException,
    *,
    provider: str = "",
    model: str = "",
) -> LLMError:
    """Map any provider/transport exception onto the structured taxonomy."""
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, asyncio.CancelledError):
        return LLMError(
            LLMFailureCode.CANCELLED,
            "LLM call cancelled",
            provider=provider,
            model=model,
            is_retryable=False,
        )

    status = _status_code_of(exc)
    retry_after = _retry_after_of(exc)
    name = type(exc).__name__
    message = redact_secrets(str(exc) or name)

    if status == 429 or name in {"RateLimitError", "TooManyRequestsError"}:
        code = LLMFailureCode.RATE_LIMITED
    elif status in {401, 403} or name in {
        "AuthenticationError",
        "PermissionDeniedError",
        "UnauthorizedError",
    }:
        code = LLMFailureCode.AUTH_FAILED
    elif status in {400, 422} or name in {
        "BadRequestError",
        "UnprocessableEntityError",
        "ValidationError",
    }:
        code = LLMFailureCode.INVALID_REQUEST
    elif status is not None and 500 <= status < 600:
        code = LLMFailureCode.SERVER_ERROR
    elif (
        isinstance(exc, (TimeoutError, asyncio.TimeoutError))
        or name
        in {"APITimeoutError", "ConnectTimeout", "ReadTimeout", "TimeoutException"}
    ):
        code = LLMFailureCode.TIMEOUT
    elif name in {
        "APIConnectionError",
        "ConnectError",
        "ConnectionError",
        "RemoteProtocolError",
        "ServerDisconnectedError",
        "BrokenPipeError",
    } or isinstance(exc, ConnectionError):
        code = LLMFailureCode.CONNECTION_ERROR
    elif name in {"EmptyResponse", "EmptyCompletionError"}:
        code = LLMFailureCode.EMPTY_RESPONSE
    elif status is not None and 400 <= status < 500:
        code = LLMFailureCode.INVALID_REQUEST
    else:
        code = LLMFailureCode.PROVIDER_ERROR

    return LLMError(
        code,
        message,
        status_code=status,
        retry_after_seconds=retry_after,
        provider=provider,
        model=model,
    )


def compute_backoff_delay(
    attempt: int,
    *,
    retry_after_seconds: float | None = None,
    base_delay_s: float | None = None,
    max_delay_s: float | None = None,
    jitter: bool = True,
    random_fn: Callable[[float, float], float] = random.uniform,
) -> float:
    """Delay before retrying ``attempt`` (0-based failure index).

    ``Retry-After`` wins verbatim (no jitter, no cap below the header value)
    so a 429 is always honoured; otherwise exponential backoff with jitter.
    """
    if retry_after_seconds is not None and retry_after_seconds > 0:
        return float(retry_after_seconds)
    base = (
        float(getattr(settings, "LLM_RETRY_BASE_DELAY_SECONDS", 0.5))
        if base_delay_s is None
        else float(base_delay_s)
    )
    cap = (
        float(getattr(settings, "LLM_RETRY_MAX_DELAY_SECONDS", 30.0))
        if max_delay_s is None
        else float(max_delay_s)
    )
    ceiling = min(cap, base * (2 ** max(0, attempt)))
    if ceiling <= 0:
        return 0.0
    return float(random_fn(0.0, ceiling)) if jitter else float(ceiling)


class CancellationToken:
    """Cooperative cancellation checked at retry/step boundaries."""

    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def throw_if_cancelled(self) -> None:
        if self._cancelled:
            raise LLMError(
                LLMFailureCode.CANCELLED,
                "LLM call cancelled",
                is_retryable=False,
            )


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 30.0
    jitter: bool = True

    @classmethod
    def from_settings(cls) -> "RetryPolicy":
        return cls(
            max_attempts=max(
                1, int(getattr(settings, "LLM_RETRY_MAX_ATTEMPTS", 3) or 3)
            ),
            base_delay_s=float(
                getattr(settings, "LLM_RETRY_BASE_DELAY_SECONDS", 0.5)
            ),
            max_delay_s=float(
                getattr(settings, "LLM_RETRY_MAX_DELAY_SECONDS", 30.0)
            ),
        )

    def delay_for(
        self, attempt: int, error: LLMError, *, random_fn=random.uniform
    ) -> float:
        return compute_backoff_delay(
            attempt,
            retry_after_seconds=error.retry_after_seconds,
            base_delay_s=self.base_delay_s,
            max_delay_s=self.max_delay_s,
            jitter=self.jitter,
            random_fn=random_fn,
        )


async def run_with_retry(
    operation: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy | None = None,
    token: CancellationToken | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    on_retryable_error: Callable[[LLMError, int], Awaitable[None] | None] | None = None,
    provider: str = "",
    model: str = "",
) -> T:
    """Run ``operation`` retrying retryable LLM failures at the step boundary."""
    effective = policy or RetryPolicy.from_settings()
    attempts = max(1, effective.max_attempts)
    last_error: LLMError | None = None
    for attempt in range(attempts):
        if token is not None:
            token.throw_if_cancelled()
        try:
            return await operation()
        except LLMError as err:
            mapped = err
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # provider/transport failure
            mapped = map_provider_error(exc, provider=provider, model=model)
        last_error = mapped
        if not is_retryable(mapped) or attempt == attempts - 1:
            raise mapped
        if on_retryable_error is not None:
            outcome = on_retryable_error(mapped, attempt)
            if asyncio.iscoroutine(outcome):
                await outcome
        delay = effective.delay_for(attempt, mapped)
        logger.warning(
            "LLM call failed (%s); retrying attempt=%s/%s delay_s=%.2f",
            mapped.code.value,
            attempt + 2,
            attempts,
            delay,
        )
        if delay > 0:
            await sleep(delay)
    assert last_error is not None  # pragma: no cover - loop always raises/returns
    raise last_error


async def call_with_fallback_routes(
    operation_for_route: Callable[[Any], Awaitable[T]],
    *,
    primary_route: Any,
    fallback_routes: tuple[Any, ...] = (),
    is_platform: bool = False,
    policy: RetryPolicy | None = None,
    token: CancellationToken | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    on_route_error: Callable[[Any, LLMError], Awaitable[None] | None] | None = None,
    provider: str = "",
    model: str = "",
) -> T:
    """Try the primary route (with retries), then platform fallback routes.

    Fallback routes are *only* consulted for platform calls; a BYOK route
    failure always surfaces to the caller.
    """
    routes = [primary_route]
    if is_platform:
        routes.extend(fallback_routes)
    last_error: LLMError | None = None
    for index, route in enumerate(routes):
        try:
            return await run_with_retry(
                lambda route=route: operation_for_route(route),
                policy=policy,
                token=token,
                sleep=sleep,
                provider=provider,
                model=model,
            )
        except LLMError as err:
            last_error = err
            if on_route_error is not None:
                outcome = on_route_error(route, err)
                if asyncio.iscoroutine(outcome):
                    await outcome
            if index == len(routes) - 1:
                raise
            logger.warning(
                "LLM primary route failed (%s); trying fallback route %s",
                err.code.value,
                index + 1,
            )
    assert last_error is not None  # pragma: no cover
    raise last_error


__all__ = [
    "CancellationToken",
    "RetryPolicy",
    "call_with_fallback_routes",
    "compute_backoff_delay",
    "is_context_overflow_error",
    "is_retryable",
    "map_provider_error",
    "run_with_retry",
]
