# Reference — Bảng DB & Migrations (30 bảng, 27 migration)

> LƯU Ý: File này được SINH TỰ ĐỘNG bởi `scripts/graph_docs_check.py --write-all`. Đừng sửa tay — sửa code nguồn rồi chạy lại lệnh trên. Kiểm tra độ tươi: `python scripts/graph_docs_check.py`.

Nguồn: `__tablename__` + `ForeignKey`/`relationship` trong `app/models/`. Quan hệ đầy đủ hơn xem thuộc tính `relationship` ở từng model (node sở hữu ở cột Node).

| Bảng | Model | File | Node | Khóa ngoại tới | relationship |
|---|---|---|---|---|---|
| `agent_tool_calls` | `AgentToolCall` | `app/models/agent_tool_call.py` | [10](10-agent-runtime.md) | — | — |
| `audit_logs` | `AuditLog` | `app/models/audit_log.py` | [18](18-observability-audit.md) | — | — |
| `auth_refresh_tokens` | `AuthRefreshToken` | `app/models/auth_refresh_token.py` | [02](02-auth-users-settings.md) | — | — |
| `chat_history_checkpoints` | `ChatHistoryCheckpoint` | `app/models/chat_history_checkpoint.py` | [09](09-chat-sessions-streaming.md) | — | — |
| `chat_messages` | `ChatMessage` | `app/models/chat_message.py` | [09](09-chat-sessions-streaming.md) | — | — |
| `chat_sessions` | `ChatSession` | `app/models/chat_session.py` | [09](09-chat-sessions-streaming.md) | — | — |
| `chat_stream_events` | `ChatStreamEvent` | `app/models/chat_stream_event.py` | [09](09-chat-sessions-streaming.md) | — | — |
| `chat_stream_runs` | `ChatStreamRun` | `app/models/chat_stream_run.py` | [09](09-chat-sessions-streaming.md) | — | — |
| `document_chunk_links` | `DocumentChunkLink` | `app/models/document_chunk_link.py` | [03](03-projects-documents.md) | — | — |
| `document_chunks` | `DocumentChunk` | `app/models/document.py` | [03](03-projects-documents.md) | — | — |
| `documents` | `Document` | `app/models/document.py` | [03](03-projects-documents.md) | — | — |
| `ingestion_tasks` | `IngestionTask` | `app/models/ingestion_task.py` | [04](04-ingestion.md) | — | — |
| `llm_usage_calls` | `LlmUsageCall` | `app/models/llm_usage_call.py` | [08](08-llm-provider-gateway.md) | — | — |
| `memory_events` | `MemoryEvent` | `app/models/memory_event.py` | [15](15-memory.md) | — | — |
| `message_feedbacks` | `MessageFeedback` | `app/models/message_feedback.py` | [09](09-chat-sessions-streaming.md) | — | — |
| `projects` | `Project` | `app/models/project.py` | [03](03-projects-documents.md) | — | — |
| `sac_tasks` | `SACTask` | `app/models/sac_task.py` | [16](16-sac-sdk-runner.md) | — | — |
| `sdk_operations` | `SDKOperation` | `app/models/sdk_operation.py` | [16](16-sac-sdk-runner.md) | — | — |
| `session_event_archives` | `SessionEventArchive` | `app/models/session_event_archive.py` | [09](09-chat-sessions-streaming.md) | — | — |
| `session_events` | `SessionEvent` | `app/models/session_event.py` | [09](09-chat-sessions-streaming.md) | — | — |
| `session_inputs` | `SessionInput` | `app/models/session_input.py` | [09](09-chat-sessions-streaming.md) | — | — |
| `spans` | `Span` | `app/models/span.py` | [18](18-observability-audit.md) | — | — |
| `system_configs` | `SystemConfig` | `app/models/system_config.py` | [01](01-bootstrap-config.md) | — | — |
| `task_artifacts` | `TaskArtifact` | `app/models/task_artifact.py` | [10](10-agent-runtime.md) | — | — |
| `traces` | `Trace` | `app/models/trace.py` | [18](18-observability-audit.md) | — | — |
| `user_api_keys` | `APIKey` | `app/models/api_key.py` | [02](02-auth-users-settings.md) | — | — |
| `user_llm_keys` | `UserLLMKey` | `app/models/user_llm_key.py` | [08](08-llm-provider-gateway.md) | — | — |
| `user_memories` | `UserMemory` | `app/models/user_memory.py` | [15](15-memory.md) | — | — |
| `user_preferences` | `UserPreference` | `app/models/user_preference.py` | [02](02-auth-users-settings.md) | — | — |
| `users` | `User` | `app/models/user.py` | [02](02-auth-users-settings.md) | — | — |

## Migrations (`migrations/versions/`)

- `1bd0446f1053_create_audit_logs_table.py`
- `8f4b8f0f3c2a_chat_stream_runs.py`
- `9c4e7a1b2d3f_memoryupgrade_ltm3.py`
- `a1c9e7f3b502_add_cached_tokens_to_agent_tool_calls.py`
- `a7c3e9d2f501_create_session_events.py`
- `a9b1c3d5e7f9_scope_chunk_hash_uniqueness.py`
- `b2d8f4a6c501_create_llm_usage_calls.py`
- `b3c4d5e6f7a8_create_agent_tool_calls.py`
- `b6f9a7d0c1e3_create_ingestion_tasks_model.py`
- `b7c9e1f3a5d2_add_user_plan_and_session_llm_key.py`
- `c1a2b3c4d5e6_add_ingestion_pipeline_fields.py`
- `c3e9a1b4d702_create_system_configs.py`
- `c4d7e2a91f03_add_discovered_models_to_user_llm_keys.py`
- `c9d8e7f6a5b4_create_session_event_archives.py`
- `d1eecc23602f_initial_models_v1.py`
- `d2a5f7b9c4e1_auth_refresh_tokens.py`
- `d47c9a13b6e2_add_session_event_lookup_indexes.py`
- `d4a7e8b21c09_create_chat_stream_events.py`
- `d5a9c2e7f401_create_chat_history_checkpoints.py`
- `d9a3f7c41b8e_drop_user_llm_key_is_default.py`
- `e7f1a2b3c4d5_add_page_aware_chunk_metadata.py`
- `f2a4b6c8d0e2_link_sac_tasks_to_chat_runs.py`
- `f3b5d7e9a1c3_add_user_llm_keys.py`
- `f4c6e8a0b2d4_add_sac_task_token_budget.py`
- `f5a7c9e1b3d5_add_chunk_fts_index.py`
- `f9b6a8f68a76_add_user_custom_api_keys.py`
- `fc49b22aec3b_merge_multiple_heads.py`
