from typing import Optional


class RAGFlashException(Exception):
    def __init__(self, message: str, is_retryable: bool = False, details: Optional[dict] = None):
        super().__init__(message)
        self.message = message
        self.is_retryable = is_retryable
        self.details = details or {}


class ProviderError(RAGFlashException):
    def __init__(self, message: str, provider_name: str = "unknown", is_retryable: bool = True, details: Optional[dict] = None):
        super().__init__(message, is_retryable=is_retryable, details=details)
        self.provider_name = provider_name


class ProviderRateLimitError(ProviderError):
    def __init__(self, message: str, provider_name: str = "unknown", retry_after_seconds: Optional[float] = None):
        super().__init__(message, provider_name=provider_name, is_retryable=True, details={"retry_after": retry_after_seconds})
        self.retry_after_seconds = retry_after_seconds


class ProviderTimeoutError(ProviderError):
    def __init__(self, message: str, provider_name: str = "unknown"):
        super().__init__(message, provider_name=provider_name, is_retryable=True)


class ProviderConnectionError(ProviderError):
    def __init__(self, message: str, provider_name: str = "unknown"):
        super().__init__(message, provider_name=provider_name, is_retryable=True)


class ProviderAuthError(ProviderError):
    def __init__(self, message: str, provider_name: str = "unknown"):
        super().__init__(message, provider_name=provider_name, is_retryable=False)


class ProviderInvalidInputError(ProviderError):
    def __init__(self, message: str, provider_name: str = "unknown"):
        super().__init__(message, provider_name=provider_name, is_retryable=False)


class ReconciliationError(RAGFlashException):
    def __init__(self, message: str, report: Optional[dict] = None, is_retryable: bool = True):
        super().__init__(message, is_retryable=is_retryable, details=report or {})
        self.report = report or {}


class QuarantineException(RAGFlashException):
    def __init__(self, message: str, reason: str, quality_score: Optional[float] = None):
        super().__init__(message, is_retryable=False, details={"reason": reason, "quality_score": quality_score})
        self.reason = reason
        self.quality_score = quality_score
