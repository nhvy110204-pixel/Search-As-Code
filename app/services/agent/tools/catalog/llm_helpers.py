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
