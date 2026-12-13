"""MANUAL live smoke test — skipped unless RUN_LIVE_LLM_SMOKE=1.

Run by hand with real provider keys in the environment, e.g.::

    set RUN_LIVE_LLM_SMOKE=1
    set OPENAI_API_KEY=...        (or the other providers below)
    .venv\\Scripts\\python.exe -m pytest tests/test_live_llm_smoke.py -q -s

Per provider it reads ``OPENAI_API_KEY`` / ``ANTHROPIC_API_KEY`` /
``GOOGLE_API_KEY`` / ``DEEPSEEK_API_KEY`` (there is no backend/.env.example
declaring other names; only ``OPENAI_API_KEY`` also exists as a settings
field and is honoured as the OpenAI fallback). A provider whose key env
var is unset is skipped individually. It exercises the gateway end to
end with a tiny prompt: once by default, and once with the model's first
declared reasoning effort (see ``supported_reasoning_efforts``) as a
sanity check that a declared level is accepted.
"""
from __future__ import annotations

import asyncio
import os

import pytest

from app.config.settings import settings
from app.core.llm.catalog import supported_reasoning_efforts
from app.services.llm.gateway import get_llm_gateway

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_LLM_SMOKE") != "1",
    reason="manual live smoke: set RUN_LIVE_LLM_SMOKE=1 to run",
)

_PROVIDERS = [
    ("openai", "OPENAI_API_KEY", settings.CHAT_MODEL_NAME or "gpt-4o-mini"),
    ("anthropic", "ANTHROPIC_API_KEY", "claude-3-5-sonnet-latest"),
    ("google", "GOOGLE_API_KEY", "gemini-2.5-flash"),
    ("deepseek", "DEEPSEEK_API_KEY", "deepseek-chat"),
]


def _provider_key(provider: str, env_var: str) -> str | None:
    value = os.environ.get(env_var)
    if value:
        return value
    if provider == "openai":
        return getattr(settings, "OPENAI_API_KEY", None) or None
    return None


@pytest.mark.parametrize(
    "provider,env_var,model",
    _PROVIDERS,
    ids=[entry[0] for entry in _PROVIDERS],
)
def test_live_gateway_complete_and_declared_effort(provider, env_var, model):
    api_key = _provider_key(provider, env_var)
    if not api_key:
        pytest.skip(f"{env_var} not set; skipping live {provider} smoke")

    efforts = list(supported_reasoning_efforts(provider, model))
    attempts: list[str | None] = [None]
    if efforts:
        attempts.append(efforts[0])

    async def run():
        gateway = get_llm_gateway()
        contents = []
        for effort in attempts:
            result = await gateway.complete_once(
                [{"role": "user", "content": "Reply with the single word: OK"}],
                user_llm_config={
                    "provider": provider,
                    "api_key": api_key,
                    "model": model,
                },
                reasoning_effort=effort,
                caller="tests.live_llm_smoke",
            )
            contents.append(result.content)
        return contents

    for effort, content in zip(attempts, asyncio.run(run())):
        assert content and content.strip(), (
            f"{provider}/{model} effort={effort!r} returned empty content"
        )
