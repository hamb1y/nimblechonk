# Handling Layer Library Migration (`cpp-httplib` + `nlohmann/json`)

This document records the v1.3 handling-layer refactor on `feat/v1.3-handling-libs`, replacing all hand-rolled POSIX socket HTTP/1.1 framing and manual JSON string concatenation in `handling/api/` with vetted, vendored MIT single-header libraries.

---

## 1. Vendored Libraries (`third_party/`)

Both libraries are committed directly in `third_party/` so `cmake -B build -G Ninja` and `cmake --build build` perform **zero network calls**. Full license texts and attributions are recorded in [LICENSES.md](../third_party/LICENSES.md) and [NOTICE](../NOTICE).

| File | Upstream Project | Release Tag | License | SHA-256 |
|---|---|---|---|---|
| `third_party/httplib.h` | `yhirose/cpp-httplib` | `v0.73.0` | MIT | `e319edbd4013038d77ed4ed682f82f9c143a656da5cd06cd7546495da76a6363` |
| `third_party/json.hpp` | `nlohmann/json` | `v3.12.0` | MIT | `aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63` |

`CMakeLists.txt` adds `${CMAKE_SOURCE_DIR}/third_party` to `NC_INCLUDES`, making `<httplib.h>` and `<json.hpp>` available to `nc_handling` and test targets without modifying `core/`.

---

## 2. Removed Hand-Rolled Socket & JSON Concat Code

### Removed Raw POSIX HTTP/1.1 Framing
Eliminated from `handling/api/http_proto.{h,cpp}` and `handling/api/http_server.{h,cpp}`:
- Raw socket/polling headers: `<sys/socket.h>`, `<poll.h>`, `<netinet/in.h>`, `<arpa/inet.h>`, `<netinet/tcp.h>`.
- Hand-rolled server loop & socket lifecycle: `socket()`, `setsockopt()`, `bind()`, `listen()`, `accept()`, manual `sock_q` worker pool.
- Manual HTTP/1.1 parser & framing helpers: `HttpReq`, `ReqReadStatus`, `read_http_req()` (manual `Content-Length`, `Transfer-Encoding: chunked`, and `Expect: 100-continue` parsing), `send_all()`, `send_str()`, `is_client_disconnected()`, `send_http_body()`, `send_http_json()`.

### Replaced With `httplib::Server`
- **Transport & limits (`configure_http_server_common`)**:
  - Full HTTP/1.1 framing, `Transfer-Encoding: chunked`, keep-alive (`max_count=100`, `timeout=15s`), `TCP_NODELAY`, `read_timeout=60s`, `write_timeout=30s`.
  - `set_payload_max_length(128 MiB)` to support 500K-token JSON prompts and multi-MB base64 multimodal images cleanly.
  - `CPPHTTPLIB_SEND_FLAGS = MSG_NOSIGNAL` on Linux (in addition to `cpp-httplib`'s `SIGPIPE` ignore) so mid-stream client disconnects never trigger `SIGPIPE`.
  - `UnpinnedTaskQueue` wrapping `httplib::ThreadPool(12, 24, 64)` calling `nc_platform_unpin_thread()` once per worker thread so `/health`, `/api/stats`, and the console UI never stall on the pinned engine core.
- **CORS & Auth**:
  - Default CORS headers (`Access-Control-Allow-Origin: *`, `Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key`, `Access-Control-Allow-Methods: GET, POST, OPTIONS`) plus `OPTIONS` preflight handling and optional `Authorization: Bearer` / `X-API-Key` validation in `set_pre_routing_handler`.
- **Streaming SSE (`set_chunked_content_provider("text/event-stream; charset=utf-8", ...)`)**:
  - Used for `POST /v1/chat/completions` (`stream: true`), `POST /v1/completions` (`stream: true`), and `GET /api/events`.
  - Uses `sink.is_writable()` and `sink.write(...)` return values for immediate client-disconnect detection so aborted requests cancel generation/prefill cleanly without wedging the engine thread or leaking `sse_clients`.
  - Captures per-request payloads by `std::shared_ptr` value so provider callbacks never dangle after route handlers return.
- **Static SvelteKit Console Serving (`mount_static_ui_route` + `resolve_static_asset`)**:
  - Serves `handling/web-svelte/build/` (with `web_dir` fallback), immutable `Cache-Control` on `/_app/immutable/*` and `/fonts/*`, SPA fallback for extensionless routes, and defense-in-depth traversal rejection (`..`, `\`, control chars, percent-encoded `%2e`/`%2f`/`%5c`/`%00`, plus `std::filesystem::weakly_canonical` containment verification).
- **Stability Guards & Deadlock-Free Shutdown**:
  - Preserves v1.2.5 `try/catch` guards on both the dedicated engine job loop and HTTP worker threads (`svr.set_exception_handler`).
  - Shutdown marks `eng_stopped = true` and drains pending `eng_q` jobs *before* calling `svr.stop()` and joining the listener thread, preventing worker shutdown deadlocks.

### Eliminated Manual JSON String Concatenation
- **`handling/api/http_proto.{h,cpp}` & `handling/api/http_server.cpp`**:
  - Replaced manual `"{\"choices\":..."` / `json_escape(...)` construction across `/v1/chat/completions`, `/v1/completions`, `/v1/tokenize`, `/v1/models`, `/api/cache/clear`, `/api/cache/spill`, and error responses with `nlohmann::json` builders (`make_error_json`, `make_usage_json`, `make_chat_chunk_json`, `make_chat_completion_json`, `make_text_completion_*`, and `SseDeltaFormatter`).
  - All JSON serialization uses `dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)` so stray invalid UTF-8 bytes can never throw during response serialization.
  - OpenAI request parsing (`parse_chat_completion_request`, `parse_text_completion_request`, `parse_tokenize_request`, `parse_messages_json`) uses `nlohmann::ordered_json` / `nlohmann::json`. Using `nlohmann::ordered_json` preserves caller key order in `tools`, keeping `[AVAILABLE_TOOLS]` canonicalization and Radix prefix cache hits bit-identical.
  - `SseDeltaFormatter` preserves delta coalescing and multi-token `TOOL_NAME` buffering so the opening `tool_calls` SSE chunk always contains the complete trimmed `function.name`.
- **`handling/api/telemetry.{h,cpp}`**:
  - Replaced all `snprintf` + `json_escape` string assembly in `Telemetry::to_metrics_json()` and `Telemetry::to_health_json()` with `nlohmann::json` (sanitizing non-finite floats via `round_finite`), added `Telemetry::to_logs_json()` for `GET /api/logs`, and reimplemented `json_escape()` on top of `nlohmann::json` for backwards compatibility with `handling/telemetry/reporter.cpp`.

---

## 3. Preserved Endpoints & API Contract

All endpoints documented in `handling/web-svelte/API_CONTRACT.md` remain intact:
- `POST /v1/chat/completions` & `POST /chat/completions` (streaming SSE + non-streaming, `reasoning_content`, buffered `tool_calls`, `StopFilter`, `usage`, `stream_options.include_usage`, `max_completion_tokens` + `max_tokens`, multimodal `image_url`)
- `POST /v1/completions` & `POST /completions` (streaming SSE + non-streaming)
- `GET /v1/models`, `GET /models`, `GET /v1/models/:id`
- `POST /v1/tokenize`, `POST /tokenize`
- `GET /health`, `GET /api/status`
- `GET /api/stats`, `/api/stats.json`, `/api/metrics`, `/api/metrics.json`, `/api/logs`, `GET /api/events` (SSE telemetry)
- `POST /api/cache/clear`, `POST /api/cache/spill`
- `OPTIONS *` (CORS preflight) and `/` static SvelteKit console UI

---

## 4. Build & CPU-Only Verification Results

All builds and tests were executed strictly on CPU (RTX 5070 Ti untouched):

- **Full Ninja build**:
  `cmake -B build -G Ninja && cmake --build build -j24` -> **90/90 targets compiled & linked with 0 errors**.
- **`./build/t_handling`** (new CPU-only unit & live localhost `httplib::Server` test suite in `tests/t_handling.cpp`):
  - **60 passed, 0 failed** (verified across 5 consecutive runs).
  - Covers `nlohmann::json` OpenAI request parsing (special chars, quotes, UTF-8/emoji, `max_completion_tokens`, `tools` key-order preservation, multimodal `image_url`, malformed JSON rejection), `SseDeltaFormatter` (multi-token tool names, arg-less `{}` fallback, `reasoning_content`, `usage`, `[DONE]`), `Telemetry` JSON serialization & NaN/Inf sanitization, path traversal rejection (`../`, `%2e%2e`, `%2e%2e%2f`, `\`), and live localhost `httplib::Server` roundtrips (CORS `OPTIONS`, `Transfer-Encoding: chunked` POST, 401 auth, 400 malformed JSON, static asset serving + traversal blocking, streaming SSE `/v1/chat/completions`, mid-stream SSE client-disconnect detection without `SIGPIPE`, and `/api/events` telemetry stream).
- **`./build/t_radix_kv --cpu-only`** (added optional `--cpu-only` flag to `tests/t_radix_kv.cpp` so GPU `test_attn_compact` tests are skipped in CPU-only environments while keeping default behavior unchanged):
  - **25 passed, 0 failed** (YAML config, `StopFilter`, `same_tool_calls`, base64 data-URL, telemetry spool, semver, and updated `nlohmann::json` `parse_messages_json` regression tests).
- **`./build/t_linux_uring`**:
  - **16 passed, 0 failed**.
- **`./build/t_compact --file /home/hamb/models/heretic-mxfp4.ncxmodel/experts2.ncx 4`**:
  - **4/4 PASS (`OK`)** (AVX2, AVX-VNNI, AVX-512 vs scalar).
