# 02 — Auth, User, Preferences, Settings, Quota

> Đăng ký/đăng nhập bằng JWT access+refresh, user CRUD, preferences (gồm tool/command/mode preference), settings người dùng, quota theo gói và usage tổng hợp.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: cấp/xác thực JWT (access token ngắn hạn + refresh token lưu hash trong DB), dependency `get_current_user`/`require_admin` dùng cho mọi API, quản lý profile + preferences JSON của user, settings UI (agent/knowledge/provider/onboarding), kiểm tra quota upload/stream theo gói, tổng hợp usage hiển thị cho user.
- Node này **không làm**: lưu API key LLM của user (thuộc [08](08-llm-provider-gateway.md) `user_llm_keys`); BYOK chỉ vào đây qua `llm_key_resolver` của node 08.

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/core/security.py` | Hash mật khẩu (bcrypt qua passlib), tạo/giải mã JWT access & refresh, hash refresh token để lưu DB | `get_password_hash`, `create_access_token`, `decode_access_token`, `hash_token` |
| `app/api/dependencies/auth.py` | Dependency xác thực cho controller: decode JWT → user, cache profile ở Redis (checksum), `require_admin` | `get_current_user`, `require_admin` |
| `app/api/controllers/auth.py` | `POST /register`, `POST /login`, `POST /refresh`, `GET /me`; rate-limit đăng ký | `register`, `login`, `refresh_token`, `get_me` |
| `app/api/controllers/users.py` | CRUD user + `GET/PUT /me/preferences` | `create_user`, `get_me_preferences`, `update_me_preferences` |
| `app/api/controllers/settings.py` | `GET/PUT ''` settings người dùng | `get_settings`, `update_settings` |
| `app/api/controllers/usage.py` | `GET /` usage của user hiện tại | `get_usage` |
| `app/services/user/user_service.py` | Nghiệp vụ user: tạo/sửa/xoá, đổi mật khẩu, audit | `UserService` |
| `app/services/user/preferences_service.py` | Validate + build payload preferences (tool/command/mode allowlist theo registry) | `UserPreferencesService`, `validate_preferences_update` |
| `app/services/user/quota_service.py` | Kiểm tra quota upload theo gói | `get_user_plan`, `check_upload_quota` |
| `app/services/user/usage_service.py` | Tổng hợp usage (gọi budget service của [10](10-agent-runtime.md)) | `UsageService` |
| `app/services/settings/settings_service.py` | Đọc/ghi settings trong `user_preferences` (+ stamp memory_event L1) | `SettingsService` |
| `app/core/internal_sdk_auth.py` | Token nội bộ cho SDK/sandbox: `SDKTaskContext` chứa budget trần theo task | `issue_sdk_task_token`, `get_sdk_task_context` |
| `app/models/user.py` | Bảng `users` | `User` |
| `app/models/auth_refresh_token.py` | Bảng `auth_refresh_tokens` (hash, revoke/expiry) | `AuthRefreshToken` |
| `app/models/user_preference.py` | Bảng `user_preferences` (key-value JSON) | `UserPreference` |
| `app/models/api_key.py` | Bảng `user_api_keys` | `APIKey` |
| `app/repositories/user.py` | Repository user + merge/normalize preferences | `UserRepository`, `merge_user_preferences` |
| `app/repositories/user_preference.py` | Repository preferences | `UserPreferenceRepository` |
| `app/repositories/api_key.py` | Repository API key | `APIKeyRepository` |
| `app/schemas/dto/user.py` | DTO user/auth/preferences (`ToolPreference`, `CommandPreference`, `ModePreference`) | `TokenResponse`, `UserPreferencesUpdate` |
| `app/schemas/dto/settings.py` | DTO settings: `AgentSettings`, `KnowledgeSettings`, `ProviderSettings`, `OnboardingState`, `IngestionDefaults` | `SettingsResponse`, `SettingsUpdate` |
| `app/schemas/dto/usage.py` | DTO usage | `UsageResponse` |

## 3. Flow xác thực

1. `register/login` → `security.create_access_token` (ký `JWT_SECRET_KEY`) + refresh token (ký secret riêng `JWT_REFRESH_SECRET_KEY`, chỉ lưu `hash_token` trong DB) → `TokenResponse`.
2. `POST /refresh` → giải mã, đối chiếu hash trong `auth_refresh_tokens`, cấp access mới (và refresh mới nếu cấu hình xoay vòng).
3. Mọi API protected: `get_current_user` → decode access token → load user (cache Redis theo checksum của profile; sửa user phải tránh cache cũ) → gắn `request.state.user`.
4. `require_admin` kiểm tra `ADMIN_EMAILS`/role cho API admin ([01](01-bootstrap-config.md) runtime-config).

## 4. Dữ liệu & hợp đồng

- Preferences hợp nhất nhiều nguồn: `users.metadata` (legacy) + bảng `user_preferences`. `preferences_service.validate_preferences_update` là cổng validate duy nhất — lọc tool/command/mode theo registry ([12](12-agent-slash-commands.md), [14](14-agent-tools.md), [11](11-agent-modes.md)); giá trị không hợp lệ bị loại/thừa hưởng mặc định chứ không lưu thẳng.
- Settings mặc định provider (`ProviderSettings`) ảnh hưởng provider/model mặc định khi user chưa cấu hình BYOK — nối sang [08](08-llm-provider-gateway.md).

## 5. Invariants / gotchas

- Không bao giờ lưu refresh token thô — chỉ hash. Access token stateless nên không thu hồi được trước khi hết hạn; muốn cắt phiên phải revoke refresh + đổi khóa.
- `get_current_user` có cache Redis: đổi quyền/profile mà không tăng checksum có thể giữ quyền cũ tới khi cache hết hạn.
- Thêm preference mới: sửa cả DTO (`schemas/dto/user.py`) + `validate_preferences_update` + nơi tiêu thụ (thường là [09](09-chat-sessions-streaming.md) `stream_preflight.py`), nếu không sẽ bị lọc mất âm thầm.

## 6. Liên kết graph

- **Upstream**: mọi controller protected ([README.md](README.md#bản-đồ-node)) đều dùng `get_current_user`; [08](08-llm-provider-gateway.md) dùng `llm_key_resolver` cạnh node này.
- **Downstream**: [01](01-bootstrap-config.md) settings/plans; [18](18-observability-audit.md) audit; [19](19-data-layer.md) models/repositories; preferences **tiêu thụ bởi** [09](09-chat-sessions-streaming.md), [13](13-agent-steps.md) planner, [15](15-memory.md).

## 7. Test liên quan

`tests/test_auth_tokens.py`, `tests/test_auth_caching.py`, `tests/test_user_preferences.py`, `tests/test_user_llm_keys.py`, `tests/test_byok.py`
