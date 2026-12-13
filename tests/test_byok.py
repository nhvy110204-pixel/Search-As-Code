import pytest
import uuid
import json
from unittest.mock import patch, MagicMock, AsyncMock
from app.core.encryption import encrypt_api_keys, decrypt_api_keys
from app.core.llm_factory import get_llm_client
from app.config.settings import settings
from app.services.chat.stream import ChatStreamService
from app.models.chat_session import ChatSession
from app.models.user import User
from app.schemas.dto.chat import PreparedChatStream

def test_encryption_decryption_success():
    keys = {"openai": "sk-proj-test1234", "anthropic": "sk-ant-test5678"}
    
    # 1. Encrypt keys
    encrypted = encrypt_api_keys(keys)
    assert isinstance(encrypted, str)
    assert len(encrypted) > 0
    
    # 2. Decrypt keys
    decrypted = decrypt_api_keys(encrypted)
    assert decrypted == keys

def test_decryption_empty_and_invalid():
    # Empty input
    assert decrypt_api_keys("") == {}
    assert decrypt_api_keys(None) == {}
    # Invalid key
    assert decrypt_api_keys("not-encrypted-payload") == {}

def test_llm_factory_routing(monkeypatch):
    # Phase 1: llm_factory resolves through the shared gateway resolver and
    # the platform key pool (no LiteLLM proxy settings are read any more).
    monkeypatch.setattr(settings, "CHAT_MODEL_NAME", "gpt-4o-mini")
    monkeypatch.setattr(settings, "PLATFORM_API_KEYS", ["platform-key-1", "platform-key-2"])
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "direct-openai-key")
    monkeypatch.setattr(settings, "PLATFORM_BASE_URL", None)
    monkeypatch.setattr(settings, "PLATFORM_FALLBACK_ROUTES", [])

    # Scenario A: User BYOK key is provided and wins over platform keys
    config_byok = {"configurable": {"user_api_keys": {"openai": "user-key-123"}}}
    client_byok = get_llm_client(config_byok)
    assert client_byok.openai_api_key.get_secret_value() == "user-key-123"
    assert client_byok.openai_api_base is None

    # Scenario B: no user key -> a rotated platform key is used
    config_platform = {}
    client_platform = get_llm_client(config_platform)
    assert client_platform.openai_api_key.get_secret_value() in {
        "platform-key-1",
        "platform-key-2",
    }
    assert client_platform.openai_api_base is None

@pytest.mark.anyio
@patch("app.services.core.redis_service.redis_cache_service.redis")
async def test_stream_sac_events_injects_byok_keys(mock_redis):
    # Native runner host captures the config it is run with, so the test can
    # inspect the configurable key injection exactly as the steps receive it.
    from app.services.agent.runtime.loop import AgentLoopRunner

    captured = {}

    class CapturingHost:
        async def planner(self, state, config=None):
            captured["config"] = config or {}
            return {}

        async def reasoner(self, state, config=None):
            return {"_pending_code": "print('Code')"}

        async def executor(self, state, config=None):
            return {
                "turns": [{"stdout": "ok", "stderr": "", "returncode": 0}],
                "current_turn": 1,
                "execution_status": "completed",
            }

        async def execution_validator(self, state, config=None):
            return {}

        async def observer(self, state, config=None):
            return {"is_complete": True, "stop_reason": "completed"}

        async def finalizer(self, state, config=None):
            return {"final_answer": "Answer"}

        async def citation_validator(self, state, config=None):
            return {"unverified_claims": None, "validated_evidence": []}

        async def memory_extractor(self, state, config=None):
            return {}

    def factory(bus, cancellation):
        return AgentLoopRunner(host=CapturingHost(), bus=bus, cancellation=cancellation)

    # Prepare stream request
    prepared = PreparedChatStream(
        run_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_message_id=uuid.uuid4(),
        assistant_message_id=uuid.uuid4(),
        messages=[{"role": "user", "content": "Hello"}]
    )

    # Encrypt user api key
    user_keys = {"openai": "my-secret-user-key"}
    encrypted_keys = encrypt_api_keys(user_keys)

    # Mock DB Session & lookup
    mock_db = MagicMock()
    mock_session_factory = MagicMock()
    mock_db_session = MagicMock()
    mock_session_factory.return_value = mock_db_session
    
    mock_chat_session = MagicMock()
    mock_chat_session.project_id = uuid.uuid4()
    
    mock_user = MagicMock()
    mock_user.id = prepared.user_id
    mock_user.encrypted_custom_api_keys = encrypted_keys
    
    # Setup DB sequence: both the chat-session and user lookups resolve via
    # execute().scalars().first() — first hit is the session, then the user
    # whose encrypted legacy keys must be the ones decrypted.
    mock_db_session.execute.return_value.scalars.return_value.first.side_effect = [
        mock_chat_session,
        mock_user,
        mock_user,
        mock_user,
    ]

    service = ChatStreamService(db=mock_db, session_factory=mock_session_factory)
    service.outcome = MagicMock()

    async def is_disconnected():
        return False

    # Collect events to trigger generator run
    with patch(
        "app.services.chat.stream._create_native_runner", side_effect=factory
    ):
        events = []
        async for event in service.stream_events(prepared, is_disconnected):
            events.append(event)

    # The decrypted BYOK keys must reach the step config untouched.
    assert len(events) > 0, [(e["event"], e["data"][:200]) for e in events]
    assert "config" in captured, [(e["event"], e["data"][:300]) for e in events]
    assert captured["config"]["configurable"]["user_api_keys"] == {
        "openai": "my-secret-user-key"
    }
