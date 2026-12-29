from __future__ import annotations

import re
from typing import Any

from app.config.settings import settings


PRICES_USD_PER_1M_TOKENS: dict[str, tuple[float, float]] = {

    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-2024-05-13": (5.00, 15.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-pro": (15.00, 120.00),
    "gpt-5.1": (1.25, 10.00),
    "gpt-5.2": (1.75, 14.00),
    "gpt-5.2-pro": (21.00, 168.00),
    "gpt-5.4": (2.50, 15.00),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-5.4-pro": (30.00, 180.00),
    "gpt-5.5": (5.00, 30.00),
    "gpt-5.5-pro": (30.00, 180.00),
    "gpt-5.6": (5.00, 30.00),

    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-opus-4-5": (15.00, 75.00),
    "claude-opus-4-6": (15.00, 75.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-fable-5": (10.00, 50.00),

    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.5-flash": (0.50, 3.00),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-flash-latest": (0.30, 2.50),
    "gemini-flash-lite-latest": (0.10, 0.40),

    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    "deepseek-v4": (0.27, 1.10),
    "deepseek-v4-flash": (0.14, 0.28),
    "deepseek-v4-pro": (0.55, 2.19),
}

_DATE_SUFFIX = re.compile(r"-\d{8}$")


def _normalize_model_id(model: str | None) -> str:
    name = str(model or "").strip().lower()
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    return name


def lookup_price(model: str | None) -> tuple[float, float] | None:
    name = _normalize_model_id(model)
    if not name:
        return None
    if name in PRICES_USD_PER_1M_TOKENS:
        return PRICES_USD_PER_1M_TOKENS[name]
    undated = _DATE_SUFFIX.sub("", name)
    if undated in PRICES_USD_PER_1M_TOKENS:
        return PRICES_USD_PER_1M_TOKENS[undated]

    best: tuple[str, tuple[float, float]] | None = None
    for known, price in PRICES_USD_PER_1M_TOKENS.items():
        if name.startswith(known) and (best is None or len(known) > len(best[0])):
            best = (known, price)
    return best[1] if best else None


def estimate_cost_usd(
    model: str | None,
    input_tokens: int,
    output_tokens: int,
    *,
    fallback_input_per_1k: float | None = None,
    fallback_output_per_1k: float | None = None,
) -> float:
    in_tokens = max(0, int(input_tokens or 0))
    out_tokens = max(0, int(output_tokens or 0))
    price = lookup_price(model)
    if price is not None:
        input_per_1m, output_per_1m = price
        return (in_tokens * input_per_1m + out_tokens * output_per_1m) / 1_000_000
    if fallback_input_per_1k is None or fallback_output_per_1k is None:
        if fallback_input_per_1k is None:
            fallback_input_per_1k = settings.ESTIMATED_INPUT_COST_PER_1K_TOKENS_USD
        if fallback_output_per_1k is None:
            fallback_output_per_1k = settings.ESTIMATED_OUTPUT_COST_PER_1K_TOKENS_USD
    return (
        in_tokens * float(fallback_input_per_1k) + out_tokens * float(fallback_output_per_1k)
    ) / 1000


__all__ = ["PRICES_USD_PER_1M_TOKENS", "estimate_cost_usd", "lookup_price"]


_ = Any
