"""Compatibility shim — real implementation lives in ``app.core.llm``."""
from __future__ import annotations

from app.core.llm.circuit_breaker import (
    COUNTED_FAILURE_CODES,
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerRegistry,
    CircuitState,
    breaker_key_for_route,
    counts_toward_breaker,
    get_default_circuit_breaker_registry,
    reset_default_circuit_breaker_registry,
)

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
