// http_server.h — OpenAI-compatible HTTP server (cpp-httplib + nlohmann::json),
// live SSE telemetry, and static SvelteKit console serving.
#pragma once

#include <atomic>
#include <cstddef>
#include <string>

#include "api/http_proto.h"
#include "api/runtime.h"

namespace httplib {
class Server;
} // namespace httplib

namespace nc {

// Configures common HTTP/1.1 transport settings, payload limits, CORS headers,
// OPTIONS preflight, optional API key auth, unpinned worker pool, and JSON error handling.
void configure_http_server_common(httplib::Server& svr,
                                  const std::string& api_key,
                                  size_t payload_max_bytes = 128u << 20);

// Mounts /health, /api/status, /api/metrics(.json), /api/stats(.json), /api/logs,
// and chunked SSE /api/events telemetry stream.
void mount_telemetry_routes(httplib::Server& svr,
                            Telemetry& tele,
                            std::atomic<bool>& stop_flag,
                            std::atomic<int>& sse_clients,
                            int max_sse_clients = 8);

// Mounts static SvelteKit / web console serving with traversal protection and 404 JSON fallback.
void mount_static_ui_route(httplib::Server& svr,
                           const std::string& svelte_dir,
                           const std::string& web_dir);

// Runs the OpenAI-compatible HTTP server until stop_flag is set.
int run_http_server(Runtime& rt, const NimbleConfig& cfg, const std::string& root_dir,
                    std::atomic<bool>& stop_flag);

} // namespace nc
