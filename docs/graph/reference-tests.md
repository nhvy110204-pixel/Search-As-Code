# Reference — Danh mục test (115 file)

> LƯU Ý: File này được SINH TỰ ĐỘNG bởi `scripts/graph_docs_check.py --write-all`. Đừng sửa tay — sửa code nguồn rồi chạy lại lệnh trên. Kiểm tra độ tươi: `python scripts/graph_docs_check.py`.

Nguồn: liệt kê `tests/test_*.py` + dòng đầu docstring của module. Ánh xạ test → node xem ở [22](22-testing-eval-ops.md).

| File | Nhóm (từ đầu tên) | Mô tả đầu docstring |
|---|---|---|
| `test_admin_runtime_config.py` | admin | — |
| `test_agent_commands.py` | agent | Slice G: backend command registry + structured ``command`` field. |
| `test_agent_graph.py` | agent | — |
| `test_agent_mode_wiring.py` | agent | Mode wire-up: request field -> router -> run state -> cache/idempotency. |
| `test_agent_plan_mode.py` | agent | Lát J2/J3: a real Plan mode (registry + review gate) and ask_user pause. |
| `test_agent_prompts.py` | agent | Prompt templates: sha256/length pins guard against silent drift. |
| `test_agent_tool_call_audit.py` | agent | agent_tool_calls audit writer: start/settle lifecycle + fail-safe bounding. |
| `test_agent_tools_document_read.py` | agent | document.list / document.read tools against a real DB. |
| `test_agent_tools_skills_memory_todo.py` | agent | skill.list/skill.read, memory.remember, todo.write tools + FacetTracker todos. |
| `test_agent_tools_t0.py` | agent | T0: tool contract / registry / batch scheduler / mode router (plan §3). |
| `test_agent_tools_t1_t3_t2.py` | agent | T1 catalog/planner, T3 facet pipeline, T2 tool-calling, T4 mode conformance. |
| `test_agent_tools_web.py` | agent | web.search / web.fetch tools: MockTransport + injected DNS resolver. |
| `test_async_db_hot_path.py` | async | Phase 0.5 contract tests: blocking DB work must not block the event loop. |
| `test_audit.py` | audit | — |
| `test_auth_caching.py` | auth | — |
| `test_auth_tokens.py` | auth | — |
| `test_band_consistency.py` | band | Seniority-band consistency + assembled-text numeric checks. |
| `test_budget_step_accounting.py` | budget | Phase 0.5/4 contract tests: the budget is accounted per LLM step. |
| `test_byok.py` | byok | — |
| `test_cancellation_controller.py` | cancellation | Phase 2 contract tests: CancellationController source fusion. |
| `test_capability_routing.py` | capability | Capability routing (AGENT_CAPABILITY_ROUTING_PLAN): pure-unit coverage |
| `test_chaos_phase4.py` | chaos | Phase 4 chaos tests: provider hangs, 429 storms, cancel-in-sandbox, |
| `test_chat_free_loop.py` | chat | Mode Thường (chat / FREE_LOOP): registry/router + free-loop runner + |
| `test_chat_history.py` | chat | — |
| `test_chat_message_citations.py` | chat | — |
| `test_chat_outcome_handler.py` | chat | Phase 0 contract tests for ChatStreamOutcomeHandler. |
| `test_chat_scope_gate.py` | chat | Scope gate for mode Thường (chat): policy resolution, classifier |
| `test_chat_session_llm_key.py` | chat | — |
| `test_chat_stream.py` | chat | — |
| `test_chat_stream_resume.py` | chat | — |
| `test_citation_codeblocks.py` | citation | — |
| `test_citation_mode.py` | citation | Slice F: citation by command (`citation_mode` off\|verified). |
| `test_compute_completion.py` | compute | Phase 4 review P0: compute completion policy. |
| `test_direct_rag_fallback.py` | direct | — |
| `test_direct_rag_gateway.py` | direct | Direct-RAG fallback must route translation + synthesis via LLMGateway. |
| `test_document_chunk_repository.py` | document | — |
| `test_document_summary.py` | document | — |
| `test_eval_golden_grader.py` | eval | Unit test cho grader thuần của bộ câu chuẩn golden (không gọi mạng/LLM). |
| `test_exhaustive_evidence.py` | exhaustive | Exhaustive evidence (SPEED_ACCURACY_PLAN slice D): small projects read whole. |
| `test_facet_grouping.py` | facet | Facet grouping (shared_total allocation facets) + numeric consistency. |
| `test_fanout_batch.py` | fanout | Phase 0.5 contract tests: the internal SDK fanout embeds in one batch. |
| `test_fanout_evidence_semantics.py` | fanout | Phase 0 contract tests: partial fanout evidence must not be over-rejected. |
| `test_fanout_semantics.py` | fanout | Phase 0 contract tests: local SDK and runner must share fanout semantics. |
| `test_guardrails.py` | guardrails | — |
| `test_history_compaction_recovery.py` | history | Production compaction (final aspects): overflow recovery, manual |
| `test_history_followup.py` | history | Follow-up/meta classification, meta bypass, and history compaction. |
| `test_hybrid_retrieval.py` | hybrid | — |
| `test_ingestion_reconciliation.py` | ingestion | — |
| `test_ingestion_state_machine.py` | ingestion | — |
| `test_internal_sdk_retrieval.py` | internal | — |
| `test_langfuse.py` | langfuse | — |
| `test_live_llm_smoke.py` | live | MANUAL live smoke test — skipped unless RUN_LIVE_LLM_SMOKE=1. |
| `test_llm_circuit_breaker.py` | llm | Circuit breaker contract tests: states, counted-code policy, registry. |
| `test_llm_client_pool.py` | llm | Phase 1 contract tests: event-loop-local LRU client pool. |
| `test_llm_gateway_contract.py` | llm | Phase 1 contract tests: LLMGateway normalizes stream() and complete(). |
| `test_llm_gateway_error_paths.py` | llm | Phase 1 error-path contract tests (review follow-ups). |
| `test_llm_model_discovery.py` | llm | Live model-discovery tests (no real network). |
| `test_llm_native_adapters.py` | llm | Native Anthropic/Google adapter + gateway dispatch tests (Phase 1b). |
| `test_llm_pricing.py` | llm | Per-model pricing snapshot tests (app.core.llm.pricing). |
| `test_llm_provider_catalog.py` | llm | — |
| `test_llm_reasoning_effort.py` | llm | — |
| `test_llm_resolver.py` | llm | Phase 1 contract tests: one resolver precedence for every caller. |
| `test_llm_timeout_budgets.py` | llm | Timeout budgets: overall complete() budget, stream attempt deadline, |
| `test_llm_watchdog_retry.py` | llm | Phase 1 contract tests: idle watchdog + retry taxonomy/fallback policy. |
| `test_memory.py` | memory | — |
| `test_memory_api.py` | memory | M3 controller unit tests (service mocked): DTO shaping + ownership->404. |
| `test_memory_consolidator.py` | memory | M1 consolidator + MemoryService consistency tests. |
| `test_memory_l1_recall.py` | memory | M2 tests: L1 stamps (days_ago/dedup), project isolation, planner blocks, |
| `test_memory_working_memory.py` | memory | M0 working-memory tests: spill store/read, locator safety, token budget, |
| `test_native_loop.py` | native | Phase 3 contract tests: native loop semantics with a scripted host. |
| `test_native_loop_continuation.py` | native | Lát E: native multi-turn continuation, tool-pair replay, facet fast-path. |
| `test_native_vs_golden.py` | native | Phase 3 contract tests: engine flag selection + native-vs-golden parity. |
| `test_page_aware_ingestion_metadata.py` | page | — |
| `test_page_aware_metadata.py` | page | — |
| `test_parity_native_langgraph.py` | parity | Phase 4 parity tests: native loop contract vs the golden SSE fixture. |
| `test_parse_handler.py` | parse | — |
| `test_parsing.py` | parsing | — |
| `test_phase4_pdf_integration.py` | phase4 | — |
| `test_phase5_source_preview.py` | phase5 | — |
| `test_phase6_reranker_citation.py` | phase6 | — |
| `test_phase7_citations.py` | phase7 | — |
| `test_planner_parallel_seed.py` | planner | Lát C: planner parallel recall + facet-seeding, deterministic split. |
| `test_project_files_caching.py` | project | — |
| `test_project_service_delete.py` | project | — |
| `test_quality_gate.py` | quality | — |
| `test_react_nodes.py` | react | — |
| `test_redis_caching.py` | redis | — |
| `test_redis_key_pool.py` | redis | Phase 1 contract tests: RedisKeyPool rotation + 2-strike cooldown. |
| `test_redis_rate_limiter.py` | redis | — |
| `test_response_language.py` | response | — |
| `test_retrieval_artifacts.py` | retrieval | — |
| `test_retrieval_quality_gates.py` | retrieval | Bottleneck fixes from the live native-loop test run. |
| `test_retry_backoff.py` | retry | — |
| `test_runner_cancel.py` | runner | Phase 2 contract tests: runner /exec cancellation semantics. |
| `test_runtime_flag.py` | runtime | Phase 4 contract tests: AGENT_RUNTIME_ENGINE defaults to native. |
| `test_sac_api_stream.py` | sac | API-level SSE stream test through ChatStreamService on the native loop. |
| `test_sandbox.py` | sandbox | — |
| `test_sandbox_cancel.py` | sandbox | Phase 2 contract tests: SandboxExecutor cancellation via fake runner. |
| `test_sdk.py` | sdk | — |
| `test_semantic_cache.py` | semantic | — |
| `test_session_event_lifecycle.py` | session | Session event lifecycle: backfill task logic, cold archive, purge. |
| `test_session_event_projector.py` | session | Phase A: session-event projector, shadow-compare, cutover, backfill. |
| `test_session_events.py` | session | Session event log v1 (shadow): append helper, outcome settle wiring, |
| `test_session_events_v2.py` | session | — |
| `test_sse_adapter.py` | sse | Phase 3 contract tests: SACEventAdapter mirrors the golden SSE payloads. |
| `test_sse_contract_golden.py` | sse | Golden SSE contract test for the public chat streaming API. |
| `test_stream_bus.py` | stream | Phase 3 contract tests: StreamBus sequencing/replay/closure. |
| `test_stream_cancel.py` | stream | — |
| `test_stream_disconnect.py` | stream | Phase 0 contract tests for SSE cancellation and disconnect handling. |
| `test_telemetry_recorder.py` | telemetry | Phase 2b contract tests: TelemetryRecorder DB writes + sanitization. |
| `test_token_usage_tracking.py` | token | Run-scoped token usage collection: collector, gateway recording, |
| `test_tool_capability_gate.py` | tool | Tool-capability gate tests: per-model catalog + runtime route probing. |
| `test_tool_token_audit.py` | tool | Lát A (SPEED_ACCURACY_PLAN): LLM token usage flows handler -> ToolResult |
| `test_user_llm_keys.py` | user | — |
| `test_user_preferences.py` | user | Slice H: user preferences as backend source of truth. |
