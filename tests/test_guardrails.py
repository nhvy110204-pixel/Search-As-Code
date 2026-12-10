import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from app.guardrails.alignment import build_proactive_refusal
from app.guardrails.redactor import redact_sensitive_data, redact_text, truncate_source_snippets
from app.guardrails.router import check_query_relevance


def _fake_gateway(response_text=None, *, side_effect=None):
    """LLMGateway stand-in: Phase 1 routes the classifier through the gateway."""
    gateway = MagicMock()
    gateway.prepare_call.return_value = SimpleNamespace(model="gpt-4o-mini")
    if side_effect is not None:
        gateway.complete = AsyncMock(side_effect=side_effect)
    else:
        gateway.complete = AsyncMock(
            return_value=SimpleNamespace(content=response_text)
        )
    return gateway

def test_build_proactive_refusal_empty():
    res = build_proactive_refusal([])
    assert "no documents uploaded" in res.lower()
    assert "What was checked:" in res

def test_build_proactive_refusal_files():
    res = build_proactive_refusal(["policy.pdf", "readme.md"])
    assert "policy.pdf" in res
    assert "readme.md" in res
    assert "Please ask questions related to the content" in res

def test_redact_sensitive_data_primitives():
    # Test DB password redaction
    db_url = "postgresql+psycopg://myuser:mypassword123@localhost:5432/mydb"
    assert "postgresql+psycopg://myuser:[REDACTED]@localhost:5432/mydb" in redact_text(db_url)

    # Test OpenAI API key redaction
    openai_key = "sk-proj-abcdefghijklmnopqrstuvwxyz1234567890"
    assert "sk-proj-...[REDACTED]" in redact_text(openai_key)

    # Test Bearer token redaction
    bearer = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ"
    assert "Bearer ...[REDACTED]" in redact_text(bearer)

def test_redact_sensitive_data_recursive():
    payload = {
        "api_key": "sk-proj-abcdefghijklmnopqrstuvwxyz1234567890",
        "nested": {
            "db_conn": "postgresql://dbuser:supersecretpass@localhost:5432/db",
            "safe_val": 42
        },
        "list_val": [
            "sk-proj-anotherkey12345",
            "just safe text"
        ]
    }
    redacted = redact_sensitive_data(payload)
    assert redacted["api_key"] == "sk-proj-...[REDACTED]"
    assert redacted["nested"]["db_conn"] == "postgresql://dbuser:[REDACTED]@localhost:5432/db"
    assert redacted["nested"]["safe_val"] == 42
    assert redacted["list_val"][0] == "sk-proj-...[REDACTED]"
    assert redacted["list_val"][1] == "just safe text"

def test_truncate_source_snippets():
    text = "A" * 1200
    truncated = truncate_source_snippets(text, max_chars=1000)
    assert len(truncated) < 1200
    assert "... [TRUNCATED - EXCEEDED 1000 CHARS LIMIT]" in truncated

@pytest.mark.anyio
async def test_check_query_relevance_empty_files():
    res = await check_query_relevance("What is the capital of France?", [])
    assert res is False

@pytest.mark.anyio
async def test_check_query_relevance_greeting():
    gateway = _fake_gateway("OUT_SCOPE")

    with patch("app.guardrails.router.get_llm_gateway", return_value=gateway):
        res = await check_query_relevance("Hello there!", ["policy.pdf"])
        assert res is False

@pytest.mark.anyio
async def test_check_query_relevance_in_scope():
    gateway = _fake_gateway("IN_SCOPE")

    with patch("app.guardrails.router.get_llm_gateway", return_value=gateway):
        res = await check_query_relevance("What is our security policy?", ["security_policy.pdf"])
        assert res is True

        # Verify it prepared the classifier call through the gateway
        gateway.prepare_call.assert_called_once()
        assert gateway.prepare_call.call_args.kwargs["model_override"] == "gpt-4o-mini"
        assert gateway.prepare_call.call_args.kwargs["temperature"] == 0.0
        messages = gateway.complete.await_args.args[1]
        assert messages[1]["content"] == "User Query: What is our security policy?"

@pytest.mark.anyio
async def test_check_query_relevance_out_scope():
    gateway = _fake_gateway("OUT_SCOPE")

    with patch("app.guardrails.router.get_llm_gateway", return_value=gateway):
        res = await check_query_relevance("How do I make chocolate cake?", ["security_policy.pdf"])
        assert res is False

@pytest.mark.anyio
async def test_check_query_relevance_error_fallback():
    # Verify that if an exception occurs during the LLM call, we fail-open (return True)
    gateway = _fake_gateway(side_effect=Exception("OpenAI timeout"))

    with patch("app.guardrails.router.get_llm_gateway", return_value=gateway):
        res = await check_query_relevance("Some query", ["security_policy.pdf"])
        assert res is True  # Fail-open fallback
