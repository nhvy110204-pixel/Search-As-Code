from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from app.services.llm.gateway import LLMGateway, get_llm_gateway
from app.core.llm.types import LLMStreamChunk


@dataclass(frozen=True)
class ChatStreamChunk:
    content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatCompletionProvider(Protocol):
    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[ChatStreamChunk]:
        ...


def _to_chat_chunk(chunk: LLMStreamChunk) -> ChatStreamChunk:
    usage = chunk.usage or {}
    return ChatStreamChunk(
        content=chunk.delta_text,
        prompt_tokens=int(usage.get("input_tokens", 0) or 0),
        completion_tokens=int(usage.get("output_tokens", 0) or 0),
    )


class OpenAIChatCompletionProvider:
    """Chat completion provider delegating to :class:`LLMGateway` (Phase 1).

    Route resolution (BYOK > legacy > platform keys) and retry/watchdog
    policy now live in the gateway; this class only adapts the streaming
    chunk shape the chat streamer expects.
    """

    def __init__(self, config: dict | None = None, *, gateway: LLMGateway | None = None):
        user_api_keys = {}
        personal_config = None
        if config:
            configurable = config.get("configurable", config)
            if isinstance(configurable, dict):
                user_api_keys = configurable.get("user_api_keys") or {}
                personal_config = configurable.get("user_llm_config")

        self._gateway = gateway or get_llm_gateway()
        self._prepared = self._gateway.prepare_call(
            user_llm_config=personal_config,
            legacy_api_keys=user_api_keys,
            stream=True,
            reasoning_effort=(personal_config or {}).get("reasoning_effort"),
            # The ChatStreamer owns the per-chunk timeout for this path
            # (it maps expiry to the provider_timeout SSE code); disabling
            # the gateway idle watchdog here avoids two timers racing.
            idle_timeout_s=0.0,
            caller="chat.providers",
        )
        self._model_name = self._prepared.model

    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[ChatStreamChunk]:
        async for chunk in self._gateway.stream(self._prepared, messages):
            # Reasoning deltas are not user-visible chat content.
            if chunk.delta_text or chunk.usage:
                yield _to_chat_chunk(chunk)
            elif chunk.finish_reason:
                yield ChatStreamChunk(content="")
