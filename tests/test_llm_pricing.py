"""Per-model pricing snapshot tests (app.core.llm.pricing)."""
from __future__ import annotations

import pytest

from app.core.llm.pricing import (
    PRICES_USD_PER_1M_TOKENS,
    estimate_cost_usd,
    lookup_price,
)

FALLBACK = {"fallback_input_per_1k": 0.001, "fallback_output_per_1k": 0.002}


def test_known_model_uses_per_1m_table():
    # gpt-4o-mini: $0.15 / $0.60 per 1M tokens.
    cost = estimate_cost_usd("gpt-4o-mini", 1_000_000, 500_000, **FALLBACK)
    assert cost == pytest.approx(0.15 + 0.5 * 0.60)


def test_known_models_across_providers():
    assert estimate_cost_usd("claude-sonnet-4-5", 1_000_000, 0, **FALLBACK) == pytest.approx(3.00)
    assert estimate_cost_usd("gemini-2.5-flash", 0, 1_000_000, **FALLBACK) == pytest.approx(2.50)
    assert estimate_cost_usd("deepseek-chat", 1_000_000, 1_000_000, **FALLBACK) == pytest.approx(
        0.27 + 1.10
    )


def test_unknown_model_falls_back_to_per_1k_rates():
    cost = estimate_cost_usd("some-unknown-model", 1000, 2000, **FALLBACK)
    assert cost == pytest.approx(1 * 0.001 + 2 * 0.002)


def test_empty_model_falls_back_and_never_negative():
    assert estimate_cost_usd(None, 1000, 0, **FALLBACK) == pytest.approx(0.001)
    assert estimate_cost_usd("gpt-4o", -100, -50, **FALLBACK) == 0.0


def test_dated_and_prefixed_variants_resolve_to_family_price():
    assert lookup_price("claude-sonnet-4-5-20250929") == PRICES_USD_PER_1M_TOKENS[
        "claude-sonnet-4-5"
    ]
    assert lookup_price("claude-haiku-4-5-20251001") == PRICES_USD_PER_1M_TOKENS[
        "claude-haiku-4-5"
    ]
    assert lookup_price("openai/gpt-4o-mini") == PRICES_USD_PER_1M_TOKENS["gpt-4o-mini"]
    assert lookup_price("GPT-4O-MINI") == PRICES_USD_PER_1M_TOKENS["gpt-4o-mini"]


def test_catalog_major_models_are_priced():
    for model in (
        "gpt-4o",
        "gpt-4.1",
        "gpt-5",
        "claude-opus-4-5",
        "gemini-2.5-pro",
        "gemini-2.0-flash",
        "deepseek-reasoner",
    ):
        assert model in PRICES_USD_PER_1M_TOKENS
