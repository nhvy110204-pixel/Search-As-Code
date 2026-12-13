"""Phase 4 contract tests: AGENT_RUNTIME_ENGINE defaults to native."""
from __future__ import annotations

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


def test_default_engine_is_native():
    assert _required_settings().AGENT_RUNTIME_ENGINE == "native"
    assert Settings.model_fields["AGENT_RUNTIME_ENGINE"].default == "native"


def test_legacy_engine_value_is_accepted_but_ignored():
    # Existing deployments may still carry the old value in their env; the
    # setting stays a plain string so startup keeps validating, and the
    # stream always runs the native loop (Phase 4 removed the old engine).
    assert _required_settings(AGENT_RUNTIME_ENGINE="langgraph").AGENT_RUNTIME_ENGINE == "langgraph"
    assert _required_settings(AGENT_RUNTIME_ENGINE="native").AGENT_RUNTIME_ENGINE == "native"
