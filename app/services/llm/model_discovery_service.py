from __future__ import annotations

import logging
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException

from app.core.llm.types import PROVIDER_DEFAULT_BASE_URLS, normalize_provider, redact_secrets
from app.core.logger import service_boundary
from app.schemas.dto.llm_discovery import (
    LlmModelDiscoveryRequest,
    LlmModelDiscoveryResponse,
)

logger = logging.getLogger(__name__)


DISCOVERY_PROVIDERS = frozenset({"openai", "anthropic", "google", "deepseek", "nvidia"})

_DEFAULT_BASE_URLS: dict[str, str] = {
    **PROVIDER_DEFAULT_BASE_URLS,
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "google": "https://generativelanguage.googleapis.com",
}

_TIMEOUT_S = 10.0
_ANTHROPIC_VERSION = "2023-06-01"


def _scrub(text: str, api_key: str) -> str:
    scrubbed = redact_secrets(text or "")
    if api_key:
        scrubbed = scrubbed.replace(api_key, "[REDACTED]")
    return scrubbed


def _validate_base_url(base_url: str | None) -> str | None:
    if base_url is None:
        return None
    candidate = base_url.strip()
    if not candidate:
        return None
    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(
            status_code=400,
            detail="Base URL phải dùng giao thức http hoặc https.",
        )
    return candidate.rstrip("/")


def _parse_compat_models(payload: object) -> list[str]:
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise HTTPException(
            status_code=502,
            detail="Nhà cung cấp trả về định dạng danh sách model không mong đợi.",
        )
    return _dedupe(
        str(entry.get("id") or "").strip()
        for entry in entries
        if isinstance(entry, dict)
    )


def _parse_google_models(payload: object) -> list[str]:
    entries = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise HTTPException(
            status_code=502,
            detail="Nhà cung cấp trả về định dạng danh sách model không mong đợi.",
        )
    names: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        methods = entry.get("supportedGenerationMethods")

        if isinstance(methods, list) and "generateContent" not in methods:
            continue
        name = str(entry.get("name") or "").strip()
        if name.startswith("models/"):
            name = name[len("models/"):]
        if name:
            names.append(name)
    return _dedupe(names)


def _dedupe(values) -> list[str]:
    seen: list[str] = []
    for value in values:
        value = str(value or "").strip()
        if value and value not in seen:
            seen.append(value)
    return seen


class ModelDiscoveryService:
    def __init__(
        self,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_s: float = _TIMEOUT_S,
    ) -> None:
        self._transport = transport
        self._timeout_s = timeout_s

    def _endpoint(
        self, provider: str, base_url: str | None, api_key: str
    ) -> tuple[str, dict[str, str], dict[str, str] | None]:
        base = base_url or _DEFAULT_BASE_URLS[provider]
        if provider == "anthropic":
            return f"{base}/v1/models", {
                "x-api-key": api_key,
                "anthropic-version": _ANTHROPIC_VERSION,
            }, None
        if provider == "google":
            return f"{base}/v1beta/models", {}, {"key": api_key}

        return f"{base}/models", {"Authorization": f"Bearer {api_key}"}, None

    @service_boundary("Discover LLM Models")
    async def list_models(
        self, request: LlmModelDiscoveryRequest
    ) -> LlmModelDiscoveryResponse:
        provider = normalize_provider(request.provider)
        if provider not in DISCOVERY_PROVIDERS:
            raise HTTPException(
                status_code=400,
                detail="Nhà cung cấp không được hỗ trợ để lấy danh sách model.",
            )
        api_key = (request.api_key or "").strip()
        if not api_key:
            raise HTTPException(status_code=400, detail="API key không được để trống.")
        base_url = _validate_base_url(request.base_url)
        url, headers, params = self._endpoint(provider, base_url, api_key)

        try:
            async with httpx.AsyncClient(
                transport=self._transport, timeout=self._timeout_s
            ) as client:
                response = await client.get(url, headers=headers, params=params)
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=502,
                detail="Hết thời gian chờ khi truy vấn nhà cung cấp.",
            ) from None
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=_scrub(
                    f"Không thể kết nối tới nhà cung cấp: {exc}", api_key
                )[:300],
            ) from None

        if not response.is_success:
            detail = _provider_error_detail(response, api_key)
            raise HTTPException(status_code=502, detail=detail)

        try:
            payload = response.json()
        except ValueError:
            raise HTTPException(
                status_code=502,
                detail="Nhà cung cấp trả về định dạng danh sách model không mong đợi.",
            ) from None

        if provider == "google":
            models = _parse_google_models(payload)
        else:
            models = _parse_compat_models(payload)
        return LlmModelDiscoveryResponse(
            provider=provider, models=models, source="live"
        )


def _provider_error_detail(response: httpx.Response, api_key: str) -> str:
    provider_message = ""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            provider_message = str(error.get("message") or "").strip()
        elif isinstance(error, str):
            provider_message = error.strip()
        if not provider_message:
            provider_message = str(payload.get("message") or "").strip()
    cleaned = _scrub(provider_message, api_key)[:300]
    if cleaned:
        return f"Nhà cung cấp trả về lỗi HTTP {response.status_code}: {cleaned}"
    return f"Nhà cung cấp trả về lỗi HTTP {response.status_code}."


__all__ = ["DISCOVERY_PROVIDERS", "ModelDiscoveryService"]
