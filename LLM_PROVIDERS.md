# LLM Providers Runbook

How LLM calls are routed in RAGFlash, which providers are supported, and
how to add a new one. Everything below describes the code as of this file;
anything not yet implemented is marked **TODO** rather than described as
shipped.

## Entry points

| Piece | File | Role |
|---|---|---|
| `LLMGateway` | `app/services/llm/gateway.py` | The single entry point: `complete` / `stream` / `embed`, retries, key rotation, fallback routes, metrics. Callers never build provider clients directly. |
| Resolver | `app/core/llm/resolver.py` | One route precedence for every caller (see below). |
| Catalog | `app/core/llm/catalog.py` | Static provider/model list + per-model reasoning efforts, served at `GET /llm-providers/`. |
| Catalog service | `app/services/llm/catalog_service.py` | Resolves defaults against settings and derives `efforts_by_model`. |
| Retry taxonomy | `app/core/llm/retry.py`, `app/core/llm/types.py` | `LLMError` / `LLMFailureCode`, step-boundary retry with backoff honouring `Retry-After`. |
| Circuit breaker | `app/core/llm/circuit_breaker.py` | Per-credential+model fast-fail breaker, wired into the gateway `complete`/`stream` loops (checked before each attempt; counted failures and successes recorded alongside key-pool hooks). |
| Key pool | `app/core/llm/key_pool.py` | Platform-key rotation; Redis-backed (shared across processes) with in-memory fallback. 429 strikes → cooldown. |
| LangChain factory | `app/core/llm_factory.py` | Legacy only: builds standard LangChain models for resolver-parity tests. No production caller remains — everything goes through the gateway (`prepare_gateway_call` is the agent-step entry point). |

Re-export shims under `app/services/llm/{types,retry,resolver,...}.py`
forward to the `app/core/llm/*` implementations; edit the core modules.

## Supported providers

The UI catalog (`PROVIDER_CATALOG` in `app/core/llm/catalog.py`) lists
four BYOK providers: **openai**, **anthropic**, **google** (Gemini) and
**deepseek**. How each is served by the gateway:

| Provider (normalized) | Serving path | Notes |
|---|---|---|
| `openai` (incl. `openai_compat` alias) | Native OpenAI-compatible adapter (`app/core/llm/adapters/openai_compat.py`) | Custom `base_url` accepted. |
| `azure`, `openrouter`, `deepseek`, `vllm`, `ollama`, `custom` | Native OpenAI-compatible adapter | `OPENAI_COMPAT_PROVIDERS` in `types.py`. DeepSeek/OpenRouter get official default base URLs when none is supplied (`PROVIDER_DEFAULT_BASE_URLS`). |
| `anthropic` | Native adapter (`app/core/llm/adapters/anthropic.py`, Messages API) | BYOK requires a model and rejects a custom `base_url`. |
| `google` (aliases `google_genai`, `gemini`) | Native adapter (`app/core/llm/adapters/google.py`, GenAI API) | BYOK requires a model and rejects a custom `base_url`. |

All production paths — chat stream, agent steps, SDK, direct-RAG fallback —
resolve through `LLMGateway` (`prepare_gateway_call` for RunnableConfig
callers). `LANGCHAIN_BRIDGE_PROVIDERS` in `types.py` remains only as the
resolver's provider classification, not a serving path.

Any other BYOK provider raises `ValueError("Unsupported BYOK provider: …")`
in the resolver.

## Routing precedence

`resolve_llm_route` (`app/core/llm/resolver.py`) is the one precedence for
chat, search-as-code, guardrails, the internal SDK, ingestion and
embeddings:

```
1. BYOK        user_llm_config (per-session personal key, any supported provider)
2. Legacy      legacy_api_keys["openai"] (legacy per-user OpenAI key)
3. Platform    PLATFORM_API_KEYS (rotated by RedisKeyPool)
4. Direct key  OPENAI_API_KEY — appended to the platform pool, deduplicated
5. Fallback    PLATFORM_FALLBACK_ROUTES (first entry becomes the primary route)
```

Notes:

- Steps 3–4 merge into one platform route whose `api_keys` are
  `PLATFORM_API_KEYS` followed by `OPENAI_API_KEY`; the gateway rotates
  over them and records 429 strikes per key fingerprint.
- `PLATFORM_FALLBACK_ROUTES` entries are attached to the platform route
  and are tried **only for platform calls**. A BYOK or legacy-key failure
  always surfaces to the caller — fallback never silently spends someone
  else's platform quota on a BYOK session (see `PreparedLLMCall.fallback_routes`).
- With nothing configured, the resolver returns a key-less platform route
  and the gateway refuses to call it (`NOT_CONFIGURED`).
- API keys never appear in `repr`, logs or metrics — only the 8-char
  `key_fingerprint` (sha256 prefix) and `pool_id`
  (`platform:{provider}` or `user:{provider}:{fingerprint}`).

## Environment variables

Settings live in `app/config/settings.py` (Pydantic; `.env` via
`env_file` — see the file for the full list). LLM-relevant ones:

| Variable | Default | Meaning |
|---|---|---|
| `PLATFORM_API_KEYS` | `[]` | Ordered platform keys, rotated by the key pool. Env format: JSON list (`["sk-…","sk-…"]`) **or** plain comma-separated (`sk-…,sk-…`); both parsed by a field validator. |
| `OPENAI_API_KEY` | `None` | Direct OpenAI key; appended to the platform pool after `PLATFORM_API_KEYS` (deduplicated). Also the OpenAI smoke-test fallback. |
| `PLATFORM_BASE_URL` | `None` | Optional OpenAI-compatible base URL for the platform keys (e.g. a self-hosted endpoint). `None` = provider default. |
| `PLATFORM_FALLBACK_ROUTES` | `[]` | JSON **list** of route dicts (a plain string must be a JSON list or settings parsing fails). Each entry: `{"provider": "openai", "base_url": "…", "api_keys": ["…"], "model": "…"}` — singular `"api_key"` is also accepted. Missing `model` falls back to `CHAT_MODEL_NAME`; missing `base_url` gets the provider default for DeepSeek/OpenRouter. |
| `CHAT_MODEL_NAME` | `gpt-4o-mini` | Default chat model for platform/legacy routes; also becomes the OpenAI catalog entry's `default_model` at read time (the catalog leaves it unset on purpose). |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL_NAME` / `EMBEDDING_DIMENSION` | `openai` / `text-embedding-3-small` / `1536` | Embedding model used by ingestion and `LLMGateway.embed`. |
| `LLM_RETRY_MAX_ATTEMPTS` / `LLM_RETRY_BASE_DELAY_SECONDS` / `LLM_RETRY_MAX_DELAY_SECONDS` | `3` / `0.5` / `30.0` | Step-boundary retry budget and exponential backoff (jittered; `Retry-After` wins verbatim). |
| `LLM_KEY_POOL_COOLDOWN_SECONDS` / `LLM_KEY_POOL_MAX_STRIKES` | `60` / `2` | Platform-key 429 cooldown/strike policy. |
| `LLM_CLIENT_POOL_MAXSIZE` | `64` | Async HTTP client pool size. |

Example:

```dotenv
PLATFORM_API_KEYS=["sk-proj-aaa","sk-proj-bbb"]
# or: PLATFORM_API_KEYS=sk-proj-aaa,sk-proj-bbb
OPENAI_API_KEY=sk-proj-direct
CHAT_MODEL_NAME=gpt-4o-mini
PLATFORM_FALLBACK_ROUTES=[{"provider":"deepseek","api_keys":["ds-key"],"model":"deepseek-chat"}]
```

## Catalog and per-model reasoning efforts

- The catalog is **static deployment data**: `PROVIDER_CATALOG` in
  `app/core/llm/catalog.py`. Its model ids come from a models.dev
  snapshot vendored in DeepTutor dated **2026-09-17** (per the module
  docstring), merged with models this deployment already routes.
  **TODO:** there is no live model discovery against provider
  `/models` endpoints in the backend catalog service today; refresh the
  snapshot by editing `PROVIDER_CATALOG`.
- `LlmCatalogService.list_providers` serves `GET /llm-providers/`
  (authenticated). The OpenAI entry's `default_model` resolves from
  `CHAT_MODEL_NAME` at read time; `supports_base_url` is derived from
  `OPENAI_COMPAT_PROVIDERS` so the catalog cannot drift from routing.
- Reasoning effort is **per model, not per provider**:
  `supported_reasoning_efforts(provider, model)` in `catalog.py` returns
  the accepted levels per family, e.g.
  - GPT-5 family: `minimal/low/medium/high/xhigh` (`gpt-5.6-sol` adds `none`, `max`);
  - o-series: `low/medium/high`;
  - Claude effort-based (`claude-3-7`, `sonnet-4`, `opus-4`, `haiku-4`): `none/low/medium/high`;
    newer adaptive families (`opus-4-7/4-8`, `opus-5`, `sonnet-5`, `fable-5`): `none/adaptive`;
  - Gemini 3 / 2.5 Pro: `minimal/low/medium/high`; Gemini 2.5: `none/low/medium/high`; other Gemini: `low/medium/high`;
  - DeepSeek reasoners: `minimal` (off) / `high` (on) — a binary switch.
  Unknown/non-reasoning models return `()` and the UI hides the selector.
- The gateway validates the requested level in `prepare_call` and
  **drops** an unsupported one to the provider default instead of
  forwarding a level that would 400. Each adapter then maps special
  levels onto its wire shape (Gemini `none` → `thinking_budget=0`;
  Claude `none`/`adaptive` → `thinking` dict, budget levels →
  `budget_tokens`; DeepSeek `minimal` → disabled thinking body).
- Frontend: `useLlmCatalogStore` loads `GET /llm-providers/`; if that
  fails it falls back to a hard-coded offline snapshot
  (`FALLBACK_PROVIDERS` in `chatbot-web-fe/src/store/useLlmCatalogStore.ts`)
  so key forms keep working — keep that snapshot in sync when the
  backend catalog changes materially. The effort pill
  (`effortOptionsForModel` in `src/components/model-selection/effort.ts`)
  always lists **Auto (`''`) first**, then the model's declared levels;
  `''` is a real stored value meaning "provider default", preserved by
  `setSelectedModel(modelId, effort)` when `effort !== undefined`.

## Errors, retries and the circuit breaker

`LLMFailureCode` taxonomy (`app/core/llm/types.py`), mapped in
`map_provider_error` (`retry.py`):

| Code | Source | Retryable |
|---|---|---|
| `rate_limited` | HTTP 429 (honours `Retry-After`) | yes |
| `auth_failed` | HTTP 401/403 | no |
| `invalid_request` | HTTP 400/422 and other 4xx | no |
| `server_error` | HTTP 5xx | yes |
| `timeout` | timeouts | yes |
| `connection_error` | transport failures | yes |
| `empty_response` | provider returned no content | yes |
| `provider_error` | anything else | no (retry policy), **counted by the breaker** |
| `not_configured`, `unsupported_provider`, `cancelled` | local config/cancellation | no |

Retries happen at step boundaries only (whole `complete`, one embed
batch, or a stream before its first chunk); a failure mid-stream is
surfaced, never retried, to avoid duplicating emitted content.

**Circuit breaker** (`app/core/llm/circuit_breaker.py`): per
`{pool_id}:{model}` key (`breaker_key_for_route`), states
CLOSED → OPEN (after 5 consecutive counted failures, default) →
HALF_OPEN (after 60 s, default) → CLOSED (1–2 successful probes) or back
to OPEN (one counted probe failure). Counted codes are the retryable set
plus `provider_error`; `auth_failed`/`invalid_request` and other
config/request failures never trip it (key rotation/validation own
those). State is per-process (thread-locked counters, `time.monotonic`
clock, injectable for tests) — unlike the Redis key pool it is not
shared across workers. **TODO:** gateway wiring (see the module
docstring for the intended call sites).

## Adding a new provider

1. **Catalog entry** — add a `ProviderCatalogEntry` to
   `PROVIDER_CATALOG` in `app/core/llm/catalog.py` (id, label, models,
   `default_model`, `requires_model`, `api_keys_url`). Decide
   `requires_model`: providers whose models are not enumerable/defaultable
   (Anthropic/Google today) must force a model pick.
2. **Efforts table** — extend `supported_reasoning_efforts` for the new
   model's family (return `()` if it takes no effort parameter). The
   catalog service derives `efforts_by_model` and
   `supports_reasoning_effort` from it automatically.
3. **Routing** — pick a serving path:
   - OpenAI-compatible wire API → add the provider id to
     `OPENAI_COMPAT_PROVIDERS` in `types.py` (this also flips
     `supports_base_url` in the catalog) and add a default base URL to
     `PROVIDER_DEFAULT_BASE_URLS` if it differs from OpenAI's.
   - Native wire API → add an adapter under `app/core/llm/adapters/`
     (mirroring the `complete`/`stream` contract and `client_factory`
     injection of `openai_compat.py`) and route to it in
     `gateway.py`'s `_adapter_for`, with any effort-level mapping inside
     the adapter next to the Gemini/Claude/DeepSeek special cases. Do
     not add new LangChain-factory callers.
   - Either way, accept the provider in `_byok_route`
     (`resolver.py`) — including whether a custom `base_url` is allowed
     and whether a model is mandatory — and normalize aliases in
     `normalize_provider` (`types.py`) if the provider has common
     spellings.
4. **Pricing** — add the model to `PRICES_USD_PER_1M_TOKENS` in
   `app/core/llm/pricing.py`. Unknown models fall back to the
   `ESTIMATED_*_PER_1K_TOKENS_USD` settings rates in `estimate_cost_usd`.
   **TODO** (pre-existing): move pricing to a database.
5. **Frontend mirror** — if the offline snapshot matters for the new
   provider, add it to `FALLBACK_PROVIDERS` in
   `chatbot-web-fe/src/store/useLlmCatalogStore.ts`; provider labels live
   in `chatbot-web-fe/src/constants/providers.ts`.
6. **Tests** — resolver precedence/validation (`tests/test_llm_resolver.py`),
   catalog shape (`tests/test_llm_provider_catalog.py`), gateway contract
   (`tests/test_llm_gateway_contract.py`), reasoning effort
   (`tests/test_llm_reasoning_effort.py`), and a live-smoke entry in
   `tests/test_live_llm_smoke.py` if the provider has a key env var.
7. Run the unit suite for the touched areas plus the live smoke test
   (below) with a real key.

## Known limitations

- **Embeddings never use BYOK keys.** `OpenAIEmbeddingProvider` resolves
  its route with no user config and `AsyncOpenAIEmbeddingProvider`
  delegates to `LLMGateway.embed` without one either, so embeddings
  always ride the platform/legacy/env keys. `gateway.embed` also rejects
  bridge (Anthropic/Google) routes with `UNSUPPORTED_PROVIDER`.
- **Catalog is a dated static snapshot** (models.dev, 2026-09-17 per
  `catalog.py`) used as the offline fallback; the add-key form live-fetches
  the provider's real model list via `POST /llm-discovery/models`. The
  frontend's offline fallback snapshot can drift from the catalog.
- **Pricing is a small hard-coded table** in `app/core/llm/pricing.py`
  with a settings-rate fallback for unlisted models; cost figures for
  unlisted models are estimates, not provider truth. The internal SDK
  usage recorder still prices by `CHAT_MODEL_NAME` (no BYOK model in scope).
- **Circuit breaker is per-process** (each gateway instance owns a
  registry; the shared singleton gateway makes it effectively per-worker).
- Platform fallback routes are **platform-only** by design; there is no
  cross-provider fallback for BYOK sessions.

## Smoke tests

Unit/contract tests (no network, safe to run anytime) from `backend/`:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_llm_resolver.py tests/test_llm_provider_catalog.py tests/test_llm_gateway_contract.py tests/test_llm_circuit_breaker.py -q
```

Live smoke test — manual, real keys, real spend. Skipped unless
`RUN_LIVE_LLM_SMOKE=1`; per provider it reads
`OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GOOGLE_API_KEY` /
`DEEPSEEK_API_KEY` from the environment (providers without a key are
skipped individually) and runs one tiny gateway completion per provider,
plus one with the model's first declared reasoning effort:

```powershell
# PowerShell (Windows)
$env:RUN_LIVE_LLM_SMOKE = "1"
$env:OPENAI_API_KEY = "sk-…"        # and/or the other providers
.venv\Scripts\python.exe -m pytest tests/test_live_llm_smoke.py -q -s
```

```bash
# bash (Linux/macOS)
RUN_LIVE_LLM_SMOKE=1 OPENAI_API_KEY=sk-… \
  .venv/bin/python -m pytest tests/test_live_llm_smoke.py -q -s
```

Frontend typecheck after UI changes (from `chatbot-web-fe/`):

```powershell
pnpm typecheck
```
