"""Phase 3 contract tests: AGENT_RUNTIME_ENGINE flag defaults to langgraph."""
from __future__ import annotations

from typing import get_args

from app.config.settings import Settings


def _required_settings(**overrides):
    values = {
        "APP_ENV": "test",
        "SANDBOX_ALLOW_LOCAL_SUBPROCESS": True,
        "DB_USER": "u",
        "DB_PASSWORD": "p",
        "DB_HOST": "localhost",
        "DB_PORT": 5432,
        "DB_NAME": "db",
        "FRONTEND_URL": "http://localhost:3000",
        "DOMAIN_URL": "http://localhost:8000",
        "ALLOWED_ORIGIN_REGEX": ".*",
        "JWT_SECRET_KEY": "jwt-secret-key-for-test-only-32chars",
        "JWT_REFRESH_SECRET_KEY": "jwt-refresh-secret-for-test-only-32c",
        "JWT_ALGORITHM": "HS256",
        "JWT_ACCESS_TOKEN_EXPIRE_WEEKS": 1,
        "JWT_REFRESH_TOKEN_EXPIRE_WEEKS": 4,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_default_engine_is_langgraph():
    assert _required_settings().AGENT_RUNTIME_ENGINE == "langgraph"


def test_engine_accepts_native_explicitly():
    assert _required_settings(AGENT_RUNTIME_ENGINE="native").AGENT_RUNTIME_ENGINE == "native"


def test_engine_literal_only_allows_the_two_engines():
    annotation = Settings.model_fields["AGENT_RUNTIME_ENGINE"].annotation
    assert set(get_args(annotation)) == {"langgraph", "native"}
    # The declared default itself must stay on langgraph.
    assert Settings.model_fields["AGENT_RUNTIME_ENGINE"].default == "langgraph"
