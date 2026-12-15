"""Shared LLM resolution for pipeline LLM tools (facet.plan/compose/verify).

The route always comes from the current run config (``prepare_gateway_call``
over ``ToolContext.gateway_config``) or a host-injected
``prepared_call_factory(caller=...) -> (gateway, prepared)``. No tool ever
switches to a platform key on its own (plan §11.1): a 429 surfaces as the
usual LLMError, feature-unsupported fallbacks are handled by callers.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def resolve_gateway(ctx: Any, *, caller: str):
    factory = getattr(ctx, "prepared_call_factory", None)
    if callable(factory):
        try:
            return factory(caller)
        except TypeError:
            return factory(caller=caller)
    from app.services.llm.gateway import prepare_gateway_call

    return prepare_gateway_call(getattr(ctx, "gateway_config", None), caller=caller)


async def complete_text(gateway: Any, prepared: Any, messages: list[Any], **kwargs: Any) -> str:
    result = await gateway.complete(prepared, messages, **kwargs)
    return str(getattr(result, "content", "") or "")


async def stream_text(gateway: Any, prepared: Any, messages: list[Any]) -> str:
    parts: list[str] = []
    async for chunk in gateway.stream(prepared, messages):
        delta = getattr(chunk, "delta_text", "")
        if delta:
            parts.append(delta)
    return "".join(parts)
