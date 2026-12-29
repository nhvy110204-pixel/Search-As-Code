from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

_SECRET_PATTERNS = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"AIza[A-Za-z0-9_-]{10,}"),
    re.compile(r"nvapi-[A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{8,}"),
)


def redact_secrets(text: str) -> str:
    redacted = text or ""
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def key_fingerprint(api_key: str | None) -> str:
    if not api_key:
        return "none"
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:8]


class LLMFailureCode(StrEnum):
    RATE_LIMITED = "rate_limited"
    AUTH_FAILED = "auth_failed"
    INVALID_REQUEST = "invalid_request"
    SERVER_ERROR = "server_error"
    TIMEOUT = "timeout"
    CONNECTION_ERROR = "connection_error"
    EMPTY_RESPONSE = "empty_response"
    NOT_CONFIGURED = "not_configured"
    UNSUPPORTED_PROVIDER = "unsupported_provider"
    CANCELLED = "cancelled"
    PROVIDER_ERROR = "provider_error"

    @property
    def is_retryable(self) -> bool:
        return self in {
            LLMFailureCode.RATE_LIMITED,
            LLMFailureCode.SERVER_ERROR,
            LLMFailureCode.TIMEOUT,
            LLMFailureCode.CONNECTION_ERROR,
            LLMFailureCode.EMPTY_RESPONSE,
        }


class LLMError(RuntimeError):
    def __init__(
        self,
        code: LLMFailureCode | str = LLMFailureCode.PROVIDER_ERROR,
        message: str = "",
        *,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
        provider: str = "",
        model: str = "",
        is_retryable: bool | None = None,
    ) -> None:
        self.code = (
            code if isinstance(code, LLMFailureCode) else LLMFailureCode(str(code))
        )
        self.message = redact_secrets(message or self.code.value)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        self.provider = provider
        self.model = model
        self._is_retryable_override = is_retryable
        super().__init__(self.message)

    @property
    def is_retryable(self) -> bool:
        if self._is_retryable_override is not None:
            return self._is_retryable_override
        return self.code.is_retryable

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "message": self.message,
            "status_code": self.status_code,
            "retry_after_seconds": self.retry_after_seconds,
            "provider": self.provider or None,
            "model": self.model or None,
            "retryable": self.is_retryable,
        }

    def __repr__(self) -> str:
        return (
            f"LLMError(code={self.code.value!r}, message={self.message!r}, "
            f"status_code={self.status_code!r}, provider={self.provider!r})"
        )


OPENAI_COMPAT_PROVIDERS = frozenset(
    {"openai", "openai_compat", "azure", "openrouter", "deepseek", "nvidia", "vllm", "ollama", "custom"}
)


PROVIDER_DEFAULT_BASE_URLS: dict[str, str] = {
    "deepseek": "https://api.deepseek.com",
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}


LANGCHAIN_BRIDGE_PROVIDERS = frozenset({"anthropic", "google", "google_genai", "gemini"})


def normalize_provider(provider: str | None) -> str:
    value = str(provider or "").strip().lower()
    if value in {"openai_compat", "openai-compatible"}:
        return "openai"
    if value in {"google_genai", "gemini", "google"}:
        return "google"
    if value in {"nvidia_nim", "nvidia-nim", "nvidia"}:
        return "nvidia"
    return value or "openai"


@dataclass(frozen=True)
class LLMRouteConfig:
    provider: str = "openai"
    model: str = ""
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None
    is_platform: bool = False

    platform_keys: tuple[str, ...] = field(default=(), repr=False)
    timeout_profile: str = "default"

    fallback_routes: tuple["LLMRouteConfig", ...] = ()

    @property
    def api_keys(self) -> tuple[str, ...]:
        keys: list[str] = []
        if self.api_key:
            keys.append(self.api_key)
        for key in self.platform_keys:
            if key and key not in keys:
                keys.append(key)
        return tuple(keys)

    @property
    def key_fingerprint(self) -> str:
        return key_fingerprint(self.api_key)

    @property
    def pool_id(self) -> str:
        if self.is_platform:
            return f"platform:{self.provider}"
        return f"user:{self.provider}:{self.key_fingerprint}"

    @property
    def is_openai_compat(self) -> bool:
        return normalize_provider(self.provider) in OPENAI_COMPAT_PROVIDERS

    def with_api_key(self, api_key: str) -> "LLMRouteConfig":
        return replace(self, api_key=api_key)


@dataclass(frozen=True)
class PreparedLLMCall:
    route: LLMRouteConfig
    messages: tuple[dict[str, Any], ...] = ()
    temperature: float | None = None
    max_tokens: int | None = None

    reasoning_effort: str | None = None
    response_format: dict[str, Any] | None = None

    tools: tuple[dict[str, Any], ...] = ()
    stream: bool = False

    idle_timeout_s: float | None = None

    usage_grace_s: float = 1.0
    caller: str = ""

    @property
    def model(self) -> str:
        return self.route.model

    @property
    def provider(self) -> str:
        return self.route.provider

    @property
    def is_platform(self) -> bool:
        return self.route.is_platform

    @property
    def fallback_routes(self) -> tuple[LLMRouteConfig, ...]:
        if not self.route.is_platform:
            return ()
        return self.route.fallback_routes

    def with_route(self, route: LLMRouteConfig) -> "PreparedLLMCall":
        return replace(self, route=route)


@dataclass(frozen=True)
class LLMStreamChunk:
    delta_text: str = ""
    delta_reasoning: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()
    usage: dict[str, int] | None = None
    finish_reason: str | None = None
    model: str = ""
    provider: str = ""

    @property
    def is_empty(self) -> bool:
        return not (
            self.delta_text
            or self.delta_reasoning
            or self.tool_calls
            or self.usage
            or self.finish_reason
        )


@dataclass(frozen=True)
class LLMResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str | None = None
    model: str = ""
    provider: str = ""
    latency_ms: float | None = None

    @property
    def input_tokens(self) -> int:
        return int(self.usage.get("input_tokens", 0) or 0)

    @property
    def output_tokens(self) -> int:
        return int(self.usage.get("output_tokens", 0) or 0)

    @property
    def total_tokens(self) -> int:
        return int(self.usage.get("total_tokens", 0) or 0) or (
            self.input_tokens + self.output_tokens
        )


def normalize_usage(raw: Any) -> dict[str, int] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        get = raw.get
    else:
        get = lambda name, default=None: getattr(raw, name, default)  # noqa: E731
    input_tokens = int(get("input_tokens", get("prompt_tokens", 0)) or 0)
    output_tokens = int(get("output_tokens", get("completion_tokens", 0)) or 0)
    total = int(get("total_tokens", 0) or 0) or (input_tokens + output_tokens)
    usage: dict[str, int] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total,
    }
    cached = get("cached_tokens") or get("prompt_tokens_details", None)
    if isinstance(cached, dict) and cached.get("cached_tokens"):
        usage["cached_tokens"] = int(cached["cached_tokens"])
    elif cached is not None and not isinstance(cached, dict):
        try:
            usage["cached_tokens"] = int(cached)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            pass
    return usage


__all__ = [
    "LANGCHAIN_BRIDGE_PROVIDERS",
    "OPENAI_COMPAT_PROVIDERS",
    "PROVIDER_DEFAULT_BASE_URLS",
    "LLMError",
    "LLMFailureCode",
    "LLMResult",
    "LLMRouteConfig",
    "LLMStreamChunk",
    "PreparedLLMCall",
    "key_fingerprint",
    "normalize_provider",
    "normalize_usage",
    "redact_secrets",
]
