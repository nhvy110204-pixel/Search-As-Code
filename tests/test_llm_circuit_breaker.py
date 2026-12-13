"""Circuit breaker contract tests: states, counted-code policy, registry.

Policy under test (see ``app.core.llm.circuit_breaker``): retryable codes
plus ``provider_error`` count toward tripping; ``auth_failed`` /
``invalid_request`` / ``not_configured`` / ``unsupported_provider`` /
``cancelled`` never do.
"""
from __future__ import annotations

import pytest

from app.core.llm.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerRegistry,
    CircuitState,
    breaker_key_for_route,
    counts_toward_breaker,
)
from app.core.llm.types import LLMError, LLMFailureCode, LLMRouteConfig


class FakeClock:
    """Injectable monotonic clock for deterministic cool-down tests."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _breaker(clock: FakeClock, **kwargs) -> CircuitBreaker:
    kwargs.setdefault("failure_threshold", 3)
    kwargs.setdefault("recovery_timeout_s", 60.0)
    return CircuitBreaker("test-key", time_fn=clock, **kwargs)


def _fail(breaker: CircuitBreaker, code="server_error", times: int = 1) -> None:
    for _ in range(times):
        breaker.record_failure(code)


# -- counted-code policy -------------------------------------------------------

def test_counted_codes_are_retryable_plus_provider_error():
    for code in (
        "rate_limited",
        "server_error",
        "timeout",
        "connection_error",
        "empty_response",
        "provider_error",
    ):
        assert counts_toward_breaker(code) is True
    for code in (
        "auth_failed",
        "invalid_request",
        "not_configured",
        "unsupported_provider",
        "cancelled",
    ):
        assert counts_toward_breaker(code) is False
    # Enum and LLMError shapes are accepted too.
    assert counts_toward_breaker(LLMFailureCode.RATE_LIMITED) is True
    assert counts_toward_breaker(LLMError(LLMFailureCode.AUTH_FAILED)) is False


def test_auth_and_config_failures_never_trip():
    clock = FakeClock()
    breaker = _breaker(clock, failure_threshold=2)
    for code in ("auth_failed", "invalid_request", "not_configured", "cancelled"):
        for _ in range(5):
            assert breaker.record_failure(code) is False
    assert breaker.state is CircuitState.CLOSED
    assert breaker.allow() is True
    snap = breaker.snapshot()
    assert snap["consecutive_failures"] == 0
    assert snap["total_failures"] == 0


# -- closed -> open ------------------------------------------------------------

def test_closed_allows_and_opens_after_threshold():
    clock = FakeClock()
    breaker = _breaker(clock)  # threshold 3
    assert breaker.state is CircuitState.CLOSED
    assert breaker.allow() is True
    _fail(breaker, times=2)
    assert breaker.state is CircuitState.CLOSED
    _fail(breaker)
    assert breaker.state is CircuitState.OPEN


def test_default_threshold_is_five():
    clock = FakeClock()
    breaker = CircuitBreaker("k", time_fn=clock)
    _fail(breaker, times=4)
    assert breaker.state is CircuitState.CLOSED
    _fail(breaker)
    assert breaker.state is CircuitState.OPEN


def test_open_rejects_and_reports_retry_after():
    clock = FakeClock()
    breaker = _breaker(clock)
    _fail(breaker, times=3)
    assert breaker.allow() is False
    assert breaker.retry_after_s() == pytest.approx(60.0)
    clock.advance(25)
    assert breaker.allow() is False
    assert breaker.retry_after_s() == pytest.approx(35.0)
    assert breaker.snapshot()["total_rejections"] == 2


def test_success_in_closed_resets_consecutive_failures():
    clock = FakeClock()
    breaker = _breaker(clock)
    _fail(breaker, times=2)
    breaker.record_success()
    _fail(breaker, times=2)
    assert breaker.state is CircuitState.CLOSED
    _fail(breaker)
    assert breaker.state is CircuitState.OPEN


def test_provider_error_counts_and_enum_and_error_inputs_work():
    clock = FakeClock()
    breaker = _breaker(clock, failure_threshold=3)
    assert breaker.record_failure(LLMFailureCode.PROVIDER_ERROR) is True
    assert breaker.record_failure(LLMError(LLMFailureCode.SERVER_ERROR)) is True
    assert breaker.record_failure("timeout") is True
    assert breaker.state is CircuitState.OPEN
    assert breaker.snapshot()["last_error_code"] == "timeout"


# -- half-open -----------------------------------------------------------------

def test_half_open_after_recovery_timeout():
    clock = FakeClock()
    breaker = _breaker(clock)
    _fail(breaker, times=3)
    clock.advance(59)
    assert breaker.allow() is False
    assert breaker.state is CircuitState.OPEN
    clock.advance(1)  # exactly at the deadline
    assert breaker.state is CircuitState.HALF_OPEN
    assert breaker.allow() is True
    assert breaker.retry_after_s() == 0.0


def test_half_open_success_closes():
    clock = FakeClock()
    breaker = _breaker(clock)
    _fail(breaker, times=3)
    clock.advance(60)
    assert breaker.allow() is True
    breaker.record_success()
    assert breaker.state is CircuitState.CLOSED
    assert breaker.snapshot()["consecutive_failures"] == 0
    assert breaker.allow() is True


def test_half_open_two_success_threshold():
    clock = FakeClock()
    breaker = _breaker(clock, half_open_success_threshold=2)
    _fail(breaker, times=3)
    clock.advance(60)
    assert breaker.allow() is True
    breaker.record_success()
    assert breaker.state is CircuitState.HALF_OPEN
    breaker.record_success()
    assert breaker.state is CircuitState.CLOSED


def test_half_open_failure_reopens_and_restarts_cooldown():
    clock = FakeClock()
    breaker = _breaker(clock)
    _fail(breaker, times=3)
    clock.advance(60)
    assert breaker.allow() is True
    breaker.record_failure("server_error")
    assert breaker.state is CircuitState.OPEN
    # Cool-down restarts from the reopen moment.
    assert breaker.retry_after_s() == pytest.approx(60.0)
    clock.advance(59)
    assert breaker.allow() is False
    clock.advance(1)
    assert breaker.allow() is True
    assert breaker.state is CircuitState.HALF_OPEN


def test_half_open_auth_failure_neither_closes_nor_reopens():
    clock = FakeClock()
    breaker = _breaker(clock)
    _fail(breaker, times=3)
    clock.advance(60)
    assert breaker.allow() is True
    assert breaker.record_failure("auth_failed") is False
    assert breaker.state is CircuitState.HALF_OPEN
    breaker.record_success()
    assert breaker.state is CircuitState.CLOSED


def test_failure_while_open_does_not_extend_cooldown():
    clock = FakeClock()
    breaker = _breaker(clock)
    _fail(breaker, times=3)
    clock.advance(30)
    breaker.record_failure("server_error")  # stale in-flight failure
    assert breaker.retry_after_s() == pytest.approx(30.0)
    clock.advance(30)
    assert breaker.allow() is True


# -- config / reset ------------------------------------------------------------

def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        CircuitBreakerConfig(failure_threshold=0)
    with pytest.raises(ValueError):
        CircuitBreakerConfig(recovery_timeout_s=-1)
    with pytest.raises(ValueError):
        CircuitBreakerConfig(half_open_success_threshold=0)


def test_reset_restores_closed_and_zeroes_counters():
    clock = FakeClock()
    breaker = _breaker(clock)
    _fail(breaker, times=3)
    assert breaker.state is CircuitState.OPEN
    breaker.reset()
    assert breaker.state is CircuitState.CLOSED
    assert breaker.allow() is True
    snap = breaker.snapshot()
    assert snap["total_failures"] == 0
    assert snap["opened_at"] is None


# -- registry ------------------------------------------------------------------

def test_registry_isolation_per_key():
    clock = FakeClock()
    registry = CircuitBreakerRegistry(
        failure_threshold=2, recovery_timeout_s=30.0, time_fn=clock
    )
    assert registry.allow("a") is True
    assert registry.allow("b") is True
    registry.record_failure("a", "server_error")
    registry.record_failure("a", "server_error")
    assert registry.allow("a") is False
    assert registry.allow("b") is True  # unaffected neighbour
    clock.advance(30)
    assert registry.allow("a") is True
    assert registry.get_or_create("a").state is CircuitState.HALF_OPEN
    snap = registry.snapshot()
    assert set(snap) == {"a", "b"}
    assert snap["a"]["state"] == "half_open"
    assert snap["b"]["state"] == "closed"


def test_registry_get_or_create_identity_and_reset():
    clock = FakeClock()
    registry = CircuitBreakerRegistry(failure_threshold=1, time_fn=clock)
    first = registry.get_or_create("x")
    assert registry.get_or_create("x") is first
    assert "x" in registry
    assert len(registry) == 1
    registry.record_failure("x", "timeout")
    assert first.state is CircuitState.OPEN
    registry.reset("x")
    assert first.state is CircuitState.CLOSED
    registry.reset()
    assert len(registry) == 0
    assert registry.snapshot() == {}


def test_registry_per_key_override():
    clock = FakeClock()
    registry = CircuitBreakerRegistry(
        failure_threshold=5,
        time_fn=clock,
        overrides={"fragile": CircuitBreakerConfig(failure_threshold=1)},
    )
    registry.record_failure("fragile", "server_error")
    assert registry.get_or_create("fragile").state is CircuitState.OPEN
    registry.record_failure("other", "server_error")
    assert registry.get_or_create("other").state is CircuitState.CLOSED


# -- route key helper ----------------------------------------------------------

def test_breaker_key_for_route_scopes_by_pool_and_model():
    route = LLMRouteConfig(
        provider="openai", model="gpt-4o-mini", api_key="super-secret-value"
    )
    key = breaker_key_for_route(route)
    assert key == f"{route.pool_id}:gpt-4o-mini"
    assert "super-secret-value" not in key  # fingerprint only, via pool_id
    other_model = LLMRouteConfig(
        provider="openai", model="gpt-4o", api_key="super-secret-value"
    )
    assert breaker_key_for_route(other_model) != key
    platform = LLMRouteConfig(
        provider="openai", model="gpt-4o-mini", api_key="p1", is_platform=True
    )
    assert breaker_key_for_route(platform).startswith("platform:openai:")
