from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Callable

from app.core.llm.types import LLMError, LLMFailureCode

__all__ = [
    "COUNTED_FAILURE_CODES",
    "CircuitBreaker",
    "CircuitBreakerConfig",
    "CircuitBreakerRegistry",
    "CircuitState",
    "breaker_key_for_route",
    "counts_toward_breaker",
    "get_default_circuit_breaker_registry",
    "reset_default_circuit_breaker_registry",
]


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


COUNTED_FAILURE_CODES = frozenset(
    {
        LLMFailureCode.RATE_LIMITED,
        LLMFailureCode.SERVER_ERROR,
        LLMFailureCode.TIMEOUT,
        LLMFailureCode.CONNECTION_ERROR,
        LLMFailureCode.EMPTY_RESPONSE,
        LLMFailureCode.PROVIDER_ERROR,
    }
)


def _as_failure_code(error_code: "LLMFailureCode | str | LLMError") -> LLMFailureCode:
    if isinstance(error_code, LLMError):
        return error_code.code
    if isinstance(error_code, LLMFailureCode):
        return error_code
    return LLMFailureCode(str(error_code))


def counts_toward_breaker(error_code: "LLMFailureCode | str | LLMError") -> bool:
    try:
        return _as_failure_code(error_code) in COUNTED_FAILURE_CODES
    except ValueError:
        return True


@dataclass(frozen=True)
class CircuitBreakerConfig:
    failure_threshold: int = 5
    recovery_timeout_s: float = 60.0

    half_open_success_threshold: int = 1

    def __post_init__(self) -> None:
        if int(self.failure_threshold) < 1:
            raise ValueError("failure_threshold must be >= 1")
        if float(self.recovery_timeout_s) < 0:
            raise ValueError("recovery_timeout_s must be >= 0")
        if int(self.half_open_success_threshold) < 1:
            raise ValueError("half_open_success_threshold must be >= 1")


class CircuitBreaker:
    def __init__(
        self,
        key: str = "",
        *,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 60.0,
        half_open_success_threshold: int = 1,
        time_fn: Callable[[], float] = time.monotonic,
        config: CircuitBreakerConfig | None = None,
    ) -> None:
        if config is None:
            config = CircuitBreakerConfig(
                failure_threshold=failure_threshold,
                recovery_timeout_s=recovery_timeout_s,
                half_open_success_threshold=half_open_success_threshold,
            )
        self.key = str(key or "")
        self.config = config
        self._time_fn = time_fn
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._half_open_successes = 0
        self._opened_at: float | None = None
        self._last_failure_at: float | None = None
        self._last_error_code: str | None = None
        self._total_failures = 0
        self._total_successes = 0
        self._total_rejections = 0

    def _refresh_locked(self) -> None:
        if self._state is CircuitState.OPEN and self._opened_at is not None:
            if self._time_fn() - self._opened_at >= self.config.recovery_timeout_s:
                self._state = CircuitState.HALF_OPEN
                self._half_open_successes = 0

    def _open_locked(self, now: float) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = now
        self._half_open_successes = 0

    def _close_locked(self) -> None:
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._half_open_successes = 0
        self._opened_at = None

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._refresh_locked()
            return self._state

    def allow(self) -> bool:
        with self._lock:
            self._refresh_locked()
            if self._state is CircuitState.OPEN:
                self._total_rejections += 1
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            self._refresh_locked()
            self._total_successes += 1
            if self._state is CircuitState.HALF_OPEN:
                self._half_open_successes += 1
                if (
                    self._half_open_successes
                    >= self.config.half_open_success_threshold
                ):
                    self._close_locked()
            elif self._state is CircuitState.CLOSED:
                self._consecutive_failures = 0

    def record_failure(self, error_code: "LLMFailureCode | str | LLMError") -> bool:
        try:
            code = _as_failure_code(error_code)
        except ValueError:
            code = LLMFailureCode.PROVIDER_ERROR
        if code not in COUNTED_FAILURE_CODES:
            return False
        now = self._time_fn()
        with self._lock:
            self._refresh_locked()
            self._total_failures += 1
            self._last_failure_at = now
            self._last_error_code = code.value
            if self._state is CircuitState.HALF_OPEN:
                self._open_locked(now)
            elif self._state is CircuitState.CLOSED:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.config.failure_threshold:
                    self._open_locked(now)

        return True

    def retry_after_s(self) -> float:
        with self._lock:
            self._refresh_locked()
            if self._state is not CircuitState.OPEN or self._opened_at is None:
                return 0.0
            remaining = self.config.recovery_timeout_s - (
                self._time_fn() - self._opened_at
            )
            return max(0.0, float(remaining))

    def reset(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._consecutive_failures = 0
            self._half_open_successes = 0
            self._opened_at = None
            self._last_failure_at = None
            self._last_error_code = None
            self._total_failures = 0
            self._total_successes = 0
            self._total_rejections = 0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._refresh_locked()
            retry_after = 0.0
            if self._state is CircuitState.OPEN and self._opened_at is not None:
                retry_after = max(
                    0.0,
                    float(
                        self.config.recovery_timeout_s
                        - (self._time_fn() - self._opened_at)
                    ),
                )
            return {
                "key": self.key,
                "state": self._state.value,
                "consecutive_failures": self._consecutive_failures,
                "failure_threshold": self.config.failure_threshold,
                "half_open_successes": self._half_open_successes,
                "half_open_success_threshold": (
                    self.config.half_open_success_threshold
                ),
                "recovery_timeout_s": self.config.recovery_timeout_s,
                "opened_at": self._opened_at,
                "retry_after_s": retry_after,
                "last_failure_at": self._last_failure_at,
                "last_error_code": self._last_error_code,
                "total_failures": self._total_failures,
                "total_successes": self._total_successes,
                "total_rejections": self._total_rejections,
            }

    def __repr__(self) -> str:
        return (
            f"CircuitBreaker(key={self.key!r}, state={self.state.value!r}, "
            f"consecutive_failures={self._consecutive_failures})"
        )


def breaker_key_for_route(route: Any) -> str:
    pool_id = str(getattr(route, "pool_id", "") or "")
    provider = str(getattr(route, "provider", "") or "unknown")
    model = str(getattr(route, "model", "") or "default")
    scope = pool_id or f"{provider}:{getattr(route, 'key_fingerprint', 'unknown')}"
    return f"{scope}:{model}"


class CircuitBreakerRegistry:
    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 60.0,
        half_open_success_threshold: int = 1,
        time_fn: Callable[[], float] = time.monotonic,
        overrides: dict[str, CircuitBreakerConfig] | None = None,
    ) -> None:
        self._default_config = CircuitBreakerConfig(
            failure_threshold=failure_threshold,
            recovery_timeout_s=recovery_timeout_s,
            half_open_success_threshold=half_open_success_threshold,
        )
        self._time_fn = time_fn
        self._overrides = dict(overrides or {})
        self._breakers: dict[str, CircuitBreaker] = {}
        self._lock = threading.Lock()

    def get_or_create(
        self,
        key: str,
        *,
        config: CircuitBreakerConfig | None = None,
        failure_threshold: int | None = None,
        recovery_timeout_s: float | None = None,
        half_open_success_threshold: int | None = None,
    ) -> CircuitBreaker:
        key = str(key)
        with self._lock:
            existing = self._breakers.get(key)
            if existing is not None:
                return existing
            cfg = config or self._overrides.get(key)
            if cfg is None and any(
                v is not None
                for v in (
                    failure_threshold,
                    recovery_timeout_s,
                    half_open_success_threshold,
                )
            ):
                cfg = CircuitBreakerConfig(
                    failure_threshold=(
                        self._default_config.failure_threshold
                        if failure_threshold is None
                        else failure_threshold
                    ),
                    recovery_timeout_s=(
                        self._default_config.recovery_timeout_s
                        if recovery_timeout_s is None
                        else recovery_timeout_s
                    ),
                    half_open_success_threshold=(
                        self._default_config.half_open_success_threshold
                        if half_open_success_threshold is None
                        else half_open_success_threshold
                    ),
                )
            breaker = CircuitBreaker(
                key,
                config=cfg or self._default_config,
                time_fn=self._time_fn,
            )
            self._breakers[key] = breaker
            return breaker

    def allow(self, key: str) -> bool:
        return self.get_or_create(key).allow()

    def record_success(self, key: str) -> None:
        self.get_or_create(key).record_success()

    def record_failure(
        self, key: str, error_code: "LLMFailureCode | str | LLMError"
    ) -> bool:
        return self.get_or_create(key).record_failure(error_code)

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._breakers.clear()
                return
            breaker = self._breakers.get(str(key))
        if breaker is not None:
            breaker.reset()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            breakers = list(self._breakers.values())
        return {b.key: b.snapshot() for b in breakers}

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return str(key) in self._breakers

    def __len__(self) -> int:
        with self._lock:
            return len(self._breakers)


_default_registry: CircuitBreakerRegistry | None = None
_default_registry_lock = threading.Lock()


def get_default_circuit_breaker_registry() -> CircuitBreakerRegistry:
    global _default_registry
    with _default_registry_lock:
        if _default_registry is None:
            _default_registry = CircuitBreakerRegistry()
        return _default_registry


def reset_default_circuit_breaker_registry() -> None:
    global _default_registry
    with _default_registry_lock:
        _default_registry = None
