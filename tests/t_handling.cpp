// t_handling.cpp — 100% CPU-only unit & live localhost integration tests for
// handling/api (cpp-httplib + nlohmann::json): OpenAI parsing, SSE delta formatting,
// Telemetry JSON serialization, path-traversal protection, CORS, chunked POST, and live SSE.
#ifdef __linux__
#ifndef CPPHTTPLIB_SEND_FLAGS
#define CPPHTTPLIB_SEND_FLAGS MSG_NOSIGNAL
#endif
#endif
#include <httplib.h>
#include <json.hpp>
#include <unistd.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "api/http_proto.h"
#include "api/http_server.h"
#include "api/telemetry.h"

using namespace nc;
using nljson = nlohmann::json;

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const char* name) {
    if (ok) {
        g_pass++;
        printf("[PASS] %s\n", name);
    } else {
        g_fail++;
        printf("[FAIL] %s\n", name);
    }
}

// Valid minimal 1x1 RGB PNG (67 bytes), base64-encoded for multimodal image_url tests.
static const char* kTinyPngDataUrl =
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

static std::vector<std::string> split_sse_data_lines(const std::string& wire) {
    std::vector<std::string> out;
    std::istringstream iss(wire);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("data: ", 0) == 0) {
            out.push_back(line.substr(6));
        }
    }
    return out;
}

static void test_openai_request_parsing() {
    // 1. max_completion_tokens overrides max_tokens, special chars & UTF-8, stop array, stream_options
    {
        nljson body = {
            {"model", "mistral-5-nano"},
            {"messages", {
                {{"role", "developer"}, {"content", "Be concise. Quote: \"hi\" \\ slash\nline2"}},
                {{"role", "user"}, {"content", "Hello 世界 🚀 \"quotes\" \t tab"}},
                {{"role", "user"}, {"content", "Follow-up part"}},
            }},
            {"reasoning_effort", "medium"},
            {"max_tokens", 128},
            {"max_completion_tokens", 512},
            {"temperature", 0.25},
            {"top_p", 0.9},
            {"min_p", 0.02},
            {"top_k", 40},
            {"seed", 42},
            {"stream", true},
            {"stream_options", {{"include_usage", true}}},
            {"stop", {"</END>", "STOP"}},
        };
        ChatCompletionRequest req;
        std::string err;
        bool ok = parse_chat_completion_request(body.dump(), "low", 4096, 99, false, req, err);
        check(ok && err.empty(), "parse_chat: valid rich request with special chars/UTF-8");
        check(req.msgs.size() == 2 && req.msgs[0].role == "system" && req.msgs[1].role == "user",
              "parse_chat: maps developer->system & merges consecutive user messages");
        check(req.msgs[0].content == "Be concise. Quote: \"hi\" \\ slash\nline2",
              "parse_chat: preserves quotes/backslashes/newlines in system prompt");
        check(req.msgs[1].content == "Hello 世界 🚀 \"quotes\" \t tab\n\nFollow-up part",
              "parse_chat: preserves UTF-8/emoji/quotes across merged user turns");
        check(req.effort == "high", "parse_chat: normalizes reasoning_effort medium->high");
        check(req.max_new == 512, "parse_chat: max_completion_tokens overrides max_tokens");
        check(req.stream && req.include_usage, "parse_chat: parses stream & stream_options.include_usage");
        check(req.stops.size() == 2 && req.stops[0] == "</END>" && req.stops[1] == "STOP",
              "parse_chat: parses stop sequence array");
        check(req.sp.top_k == 40 && req.sp.seed == 42 && std::fabs(req.sp.temperature - 0.25f) < 1e-5f,
              "parse_chat: parses sampler parameters");
    }

    // 2. Fallback from max_tokens and invalid <=0 max_tokens
    {
        ChatCompletionRequest req;
        std::string err;
        const std::string raw = R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":0,"stop":"HALT"})";
        bool ok = parse_chat_completion_request(raw, "low", 2048, 7, false, req, err);
        check(ok && req.max_new == 2048 && req.stops.size() == 1 && req.stops[0] == "HALT",
              "parse_chat: falls back to default max_tokens when <=0 and parses string stop");
    }

    // 3. Tools key-order preservation (critical for [AVAILABLE_TOOLS] prompt prefix cache)
    {
        const std::string raw = R"({
            "messages": [{"role": "user", "content": "check weather"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"zeta": {"type": "string"}, "alpha": {"type": "number"}},
                        "required": ["zeta"]
                    }
                }
            }]
        })";
        ChatCompletionRequest req;
        std::string err;
        bool ok = parse_chat_completion_request(raw, "low", 1024, 1, false, req, err);
        const size_t pos_z = req.tools_json.find("\"zeta\"");
        const size_t pos_a = req.tools_json.find("\"alpha\"");
        check(ok && pos_z != std::string::npos && pos_a != std::string::npos && pos_z < pos_a,
              "parse_chat: preserves caller JSON key order in canonical tools_json");
    }

    // 4. Multimodal image_url parsing (vision enabled vs disabled)
    {
        nljson mm = {
            {"messages", {
                {
                    {"role", "user"},
                    {"content", {
                        {{"type", "text"}, {"text", "What is in this image?"}},
                        {{"type", "image_url"}, {"image_url", {{"url", kTinyPngDataUrl}}}},
                    }},
                },
            }},
        };
        ChatCompletionRequest req_vis;
        std::string err;
        bool ok_vis = parse_chat_completion_request(mm.dump(), "low", 1024, 1, true, req_vis, err);
        check(ok_vis && req_vis.msgs.size() == 1 && req_vis.msgs[0].parts.size() == 2 &&
                  req_vis.msgs[0].parts[1].kind == ContentPart::IMAGE &&
                  req_vis.msgs[0].parts[1].mime == "image/png" &&
                  !req_vis.msgs[0].parts[1].image.empty(),
              "parse_chat: parses multimodal image_url PNG cleanly when vision enabled");

        ChatCompletionRequest req_novis;
        std::string err_novis;
        bool ok_novis = parse_chat_completion_request(mm.dump(), "low", 1024, 1, false, req_novis, err_novis);
        check(!ok_novis && err_novis.find("vision_encoder") != std::string::npos,
              "parse_chat: rejects multimodal image_url cleanly when vision disabled");
    }

    // 5. Malformed JSON and missing fields
    {
        ChatCompletionRequest req;
        std::string err;
        check(!parse_chat_completion_request("{not valid json", "low", 1024, 1, false, req, err) && !err.empty(),
              "parse_chat: rejects malformed JSON cleanly");
        check(!parse_chat_completion_request("{}", "low", 1024, 1, false, req, err) && err == "missing messages",
              "parse_chat: rejects missing messages cleanly");
    }

    // 6. Text completions & tokenize requests
    {
        TextCompletionRequest treq;
        std::string err;
        check(parse_text_completion_request(R"({"prompt":"Once upon a time","max_tokens":64,"stream":true})",
                                            1024, 11, treq, err) &&
                  treq.prompt == "Once upon a time" && treq.max_new == 64 && treq.stream,
              "parse_text_completion: parses prompt/max_tokens/stream");
        check(!parse_text_completion_request(R"({"prompt":123})", 1024, 11, treq, err),
              "parse_text_completion: rejects non-string prompt");

        TokenizeRequest tok_req;
        check(parse_tokenize_request(R"({"text":"hello","add_bos":true,"return_tokens":true})",
                                     "low", tok_req, err) &&
                  tok_req.is_text && tok_req.text == "hello" && tok_req.add_bos && tok_req.return_tokens,
              "parse_tokenize: parses text mode with add_bos & return_tokens");
        check(!parse_tokenize_request(R"({})", "low", tok_req, err),
              "parse_tokenize: rejects empty object cleanly");
    }
}

static void test_sse_and_json_serialization() {
    // 1. SseDeltaFormatter: reasoning, content with special chars/quotes/UTF-8, multi-token tool name buffering
    SseDeltaFormatter fmt("chatcmpl-99", 1700000000LL, "mistral-5-nano\"test", "nc-1.3.0");
    std::string wire;
    wire += fmt.format_opening_chunk();
    wire += fmt.format_deltas({
        {OutputParser::REASONING, -1, "Think: \"step 1\"\n"},
        {OutputParser::REASONING, -1, "and café 🚀"},
        {OutputParser::CONTENT, -1, "Answer: \\path\\to\\\"file\"\t"},
        {OutputParser::CONTENT, -1, "日本語"},
    });
    // Multi-token tool name split across 3 separate format_deltas calls (with surrounding whitespace)
    wire += fmt.format_deltas({{OutputParser::TOOL_NAME, 0, "  get_"}});
    wire += fmt.format_deltas({{OutputParser::TOOL_NAME, 0, "weather_"}});
    wire += fmt.format_deltas({{OutputParser::TOOL_NAME, 0, "forecast  "}});
    // Followed by tool arguments in two chunks
    wire += fmt.format_deltas({{OutputParser::TOOL_ARGS, 0, "{\"city\":"}});
    wire += fmt.format_deltas({{OutputParser::TOOL_ARGS, 0, "\"Tokyo\"}"}});
    // Second tool call with NO arguments (must flush with "{}" on flush_final=true)
    wire += fmt.format_deltas({{OutputParser::TOOL_NAME, 1, "ping_host"}});
    wire += fmt.format_deltas({}, /*flush_final=*/true);
    wire += fmt.format_finish_chunks("tool_calls", true, 120, 45, 100);

    auto lines = split_sse_data_lines(wire);
    check(!lines.empty() && lines.back() == "[DONE]", "sse_fmt: terminates stream with data: [DONE]");

    std::vector<nljson> events;
    bool all_valid = true;
    for (size_t i = 0; i + 1 < lines.size(); ++i) {
        try {
            events.push_back(nljson::parse(lines[i]));
        } catch (...) {
            all_valid = false;
        }
    }
    check(all_valid && events.size() == 9, "sse_fmt: every SSE data frame parses as valid JSON");

    // Event 0: opening assistant role
    check(events[0]["choices"][0]["delta"]["role"] == "assistant" &&
              events[0]["model"] == "mistral-5-nano\"test",
          "sse_fmt: opening chunk carries assistant role and properly escaped model name");
    // Event 1: coalesced reasoning_content
    check(events[1]["choices"][0]["delta"]["reasoning_content"] == "Think: \"step 1\"\nand café 🚀",
          "sse_fmt: coalesces reasoning_content with quotes/newlines/UTF-8");
    // Event 2: coalesced content
    check(events[2]["choices"][0]["delta"]["content"] == "Answer: \\path\\to\\\"file\"\t日本語",
          "sse_fmt: coalesces content with backslashes/quotes/tabs/CJK");
    // Event 3: single opening tool_calls chunk with full buffered function.name
    const auto& tc0_open = events[3]["choices"][0]["delta"]["tool_calls"][0];
    check(tc0_open["index"] == 0 &&
              tc0_open["id"] == "call_chatcmpl-99_0" &&
              tc0_open["type"] == "function" &&
              tc0_open["function"]["name"] == "get_weather_forecast" &&
              tc0_open["function"]["arguments"] == "",
          "sse_fmt: buffers multi-token tool name into single opening tool_calls chunk");
    // Events 4 & 5: streamed tool arguments
    std::string reassembled_args =
        events[4]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].get<std::string>() +
        events[5]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].get<std::string>();
    check(reassembled_args == "{\"city\":\"Tokyo\"}",
          "sse_fmt: streams tool arguments verbatim");
    // Event 6: tool call 1 flushed with "{}" fallback when no args emitted
    const auto& tc1_open = events[6]["choices"][0]["delta"]["tool_calls"][0];
    check(tc1_open["index"] == 1 &&
              tc1_open["function"]["name"] == "ping_host" &&
              tc1_open["function"]["arguments"] == "{}",
          "sse_fmt: flushes arg-less tool call with '{}' fallback");
    // Event 7: finish chunk, Event 8: usage chunk
    check(events[7]["choices"][0]["finish_reason"] == "tool_calls",
          "sse_fmt: emits finish_reason chunk");
    check(events[8]["choices"].is_array() && events[8]["choices"].empty() &&
              events[8]["usage"]["prompt_tokens"] == 120 &&
              events[8]["usage"]["completion_tokens"] == 45 &&
              events[8]["usage"]["total_tokens"] == 165 &&
              events[8]["usage"]["prompt_tokens_details"]["cached_tokens"] == 100,
          "sse_fmt: emits include_usage chunk with cached_tokens");

    // 2. Non-streaming chat completion JSON
    OutputParser::Result res;
    res.content = "Line 1\n\"quoted\" 🚀";
    res.reasoning = "Internal \"thought\"";
    res.tool_calls = {{"run_cmd", "{\"cmd\":\"echo \\\"hi\\\"\"}"}};
    nljson full = make_chat_completion_json("chatcmpl-100", 1700000001LL, "model-a", "nc-1.3.0",
                                            res, "tool_calls", 50, 20, 40);
    nljson rt_full = nljson::parse(dump_json_safe(full));
    check(rt_full["object"] == "chat.completion" &&
              rt_full["choices"][0]["message"]["content"] == res.content &&
              rt_full["choices"][0]["message"]["reasoning_content"] == res.reasoning &&
              rt_full["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "run_cmd" &&
              rt_full["usage"]["prompt_tokens_details"]["cached_tokens"] == 40,
          "json_resp: non-streaming chat completion round-trips cleanly");

    // 3. Telemetry JSON serialization (including NaN/Inf sanitization & special chars in logs)
    Telemetry tele;
    tele.model_name = "mistral-5-nano\"heretic";
    tele.device_name = "RTX 5070 Ti";
    tele.gpu_arch = "blackwell (sm_120)";
    tele.port = 4001;
    tele.ctx_max = 524288;
    tele.live_decode_tps = NAN;
    tele.ram_arena_gb = INFINITY;
    tele.append_log("12:00:00  quote \"test\" \\ newline\nok");
    tele.record_request("chatcmpl-1", "/v1/chat/completions", 1000, 800, 50, 0.2, 0.5, "stop", "msg-continue");

    nljson jm = nljson::parse(tele.to_metrics_json());
    nljson jh = nljson::parse(tele.to_health_json());
    nljson jl = nljson::parse(tele.to_logs_json());
    check(jm["model"] == "mistral-5-nano\"heretic" &&
              jm["totals"]["requests"] == 1 &&
              jm["last"]["cache_mode"] == "msg-continue" &&
              jm["tiers"]["ram_arena_gb"] == 0.0 &&
              jm["live"]["decode_tps"] == 0.0 &&
              jm["logs"].size() == 1,
          "telemetry_json: metrics JSON valid, preserves special chars, sanitizes NaN/Inf");
    check(jh["status"] == "ok" && jh["model"] == "mistral-5-nano\"heretic" && jl["logs"].size() == 1,
          "telemetry_json: health & logs JSON round-trip cleanly");
}

static void test_path_safety_unit() {
    check(is_safe_rel_path("/"), "path_safety: allows root '/'");
    check(is_safe_rel_path("/_app/immutable/entry.js"), "path_safety: allows normal nested asset");
    check(!is_safe_rel_path(""), "path_safety: rejects empty path");
    check(!is_safe_rel_path("index.html"), "path_safety: rejects missing leading slash");
    check(!is_safe_rel_path("/../etc/passwd"), "path_safety: rejects '..' traversal");
    check(!is_safe_rel_path("/%2e%2e/etc/passwd"), "path_safety: rejects %2e%2e traversal");
    check(!is_safe_rel_path("/%2E%2E%2Fetc/passwd"), "path_safety: rejects uppercase %2E%2E%2F traversal");
    check(!is_safe_rel_path("/foo\\bar"), "path_safety: rejects backslash");
    check(!is_safe_rel_path(std::string("/abc\x01""def")), "path_safety: rejects control chars");
}

// Sends a raw HTTP/1.1 Transfer-Encoding: chunked request to 127.0.0.1:port and returns raw response.
static std::string raw_http_exchange(int port, const std::string& raw_req) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {};
    struct timeval tv{5, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        close(fd);
        return {};
    }
    size_t sent = 0;
    while (sent < raw_req.size()) {
        ssize_t n = send(fd, raw_req.data() + sent, raw_req.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) break;
        sent += (size_t)n;
    }
    std::string resp;
    char buf[4096];
    for (;;) {
        ssize_t r = recv(fd, buf, sizeof(buf), 0);
        if (r <= 0) break;
        resp.append(buf, (size_t)r);
    }
    close(fd);
    return resp;
}

static void test_live_localhost_httplib_server() {
    namespace fs = std::filesystem;
    const fs::path tmp_base = fs::temp_directory_path() / ("nc_handling_test_" + std::to_string(getpid()));
    const fs::path ui_dir = tmp_base / "ui";
    const fs::path imm_dir = ui_dir / "_app" / "immutable";
    fs::remove_all(tmp_base);
    fs::create_directories(imm_dir);

    {
        std::ofstream(tmp_base / "secret.txt") << "TOP_SECRET_OUTSIDE_UI";
        std::ofstream(ui_dir / "index.html") << "<!doctype html><html><body>NimbleChonk UI</body></html>";
        std::ofstream(imm_dir / "app.js") << "console.log('ok');";
    }

    Telemetry tele;
    tele.model_name = "test-model";
    tele.device_name = "CPU-Test";
    tele.append_log("test log entry");

    std::atomic<bool> stop_flag{false};
    std::atomic<int> sse_clients{0};
    std::atomic<int> sse_disconnect_detected{0};

    httplib::Server svr;
    const std::string api_key = "test-secret-key";
    configure_http_server_common(svr, api_key, 16u << 20);
    mount_telemetry_routes(svr, tele, stop_flag, sse_clients, 4);

    // Mock /v1/chat/completions route exercising real parse_chat_completion_request + SseDeltaFormatter + chunked SSE
    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        auto creq = std::make_shared<ChatCompletionRequest>();
        std::string err;
        if (!parse_chat_completion_request(req.body, "low", 256, 1, true, *creq, err)) {
            res.status = 400;
            res.set_header("Cache-Control", "no-cache");
            res.set_content(make_error_json(err, "invalid_request_error"), "application/json; charset=utf-8");
            return;
        }
        if (creq->stream) {
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            res.set_chunked_content_provider(
                "text/event-stream; charset=utf-8",
                [creq](size_t /*offset*/, httplib::DataSink& sink) -> bool {
                    SseDeltaFormatter fmt("chatcmpl-live", 1700000002LL, "test-model", "nc-test");
                    auto send = [&](const std::string& s) {
                        return sink.is_writable() && sink.write(s.data(), s.size());
                    };
                    if (!send(fmt.format_opening_chunk())) return false;
                    if (!send(fmt.format_deltas({{OutputParser::CONTENT, -1, "Echo: " + creq->msgs.back().content}}))) return false;
                    if (!send(fmt.format_deltas({{OutputParser::TOOL_NAME, 0, "calc_"}}))) return false;
                    if (!send(fmt.format_deltas({{OutputParser::TOOL_NAME, 0, "sum"}}))) return false;
                    if (!send(fmt.format_deltas({{OutputParser::TOOL_ARGS, 0, "{\"a\":1}"}}))) return false;
                    if (!send(fmt.format_deltas({}, true))) return false;
                    if (!send(fmt.format_finish_chunks("tool_calls", creq->include_usage, 10, 5, 4))) return false;
                    sink.done();
                    return true;
                });
            return;
        }
        OutputParser::Result out;
        out.content = "NonStream: " + creq->msgs.back().content;
        nljson resp = make_chat_completion_json("chatcmpl-live", 1700000002LL, "test-model", "nc-test",
                                                out, "stop", 10, 5, 4);
        res.status = 200;
        res.set_header("Cache-Control", "no-cache");
        res.set_content(dump_json_safe(resp), "application/json; charset=utf-8");
    });

    // Long SSE route specifically to verify sink.is_writable() disconnect detection
    svr.Get("/api/test_disconnect_sse", [&](const httplib::Request&, httplib::Response& res) {
        res.set_chunked_content_provider(
            "text/event-stream; charset=utf-8",
            [&](size_t /*offset*/, httplib::DataSink& sink) -> bool {
                for (int i = 0; i < 200 && !stop_flag.load(); ++i) {
                    const std::string ev = "data: {\"tick\":" + std::to_string(i) + "}\n\n";
                    if (!sink.is_writable() || !sink.write(ev.data(), ev.size())) {
                        sse_disconnect_detected.fetch_add(1);
                        return false;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                }
                sink.done();
                return true;
            });
    });

    mount_static_ui_route(svr, ui_dir.string(), ui_dir.string());

    const int port = svr.bind_to_any_port("127.0.0.1");
    check(port > 0, "live_http: bound httplib::Server to ephemeral localhost port");

    std::thread server_thr([&]() { svr.listen_after_bind(); });
    for (int i = 0; i < 50 && !svr.is_running(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(5, 0);
    cli.set_write_timeout(5, 0);

    // 1. CORS OPTIONS preflight
    {
        auto r = cli.Options("/v1/chat/completions");
        check(r && r->status == 200 &&
                  r->get_header_value("Access-Control-Allow-Origin") == "*" &&
                  r->get_header_value("Access-Control-Allow-Methods").find("POST") != std::string::npos &&
                  r->get_header_value("Access-Control-Allow-Headers").find("Authorization") != std::string::npos,
              "live_http: OPTIONS preflight returns 200 + CORS headers");
    }

    // 2. Public telemetry routes (/health, /api/stats, /api/metrics.json, /api/logs)
    {
        auto rh = cli.Get("/health");
        auto rs = cli.Get("/api/stats");
        auto rm = cli.Get("/api/metrics.json");
        auto rl = cli.Get("/api/logs");
        check(rh && rh->status == 200 && nljson::parse(rh->body)["status"] == "ok",
              "live_http: GET /health returns valid JSON");
        check(rs && rs->status == 200 && nljson::parse(rs->body)["model"] == "test-model",
              "live_http: GET /api/stats returns valid telemetry JSON");
        check(rm && rm->status == 200 && nljson::parse(rm->body)["device"] == "CPU-Test",
              "live_http: GET /api/metrics.json returns valid telemetry JSON");
        check(rl && rl->status == 200 && nljson::parse(rl->body)["logs"].size() == 1,
              "live_http: GET /api/logs returns valid logs JSON");
    }

    // 3. Auth check (401 without key, 200 with Bearer & X-API-Key)
    {
        auto r_unauth = cli.Post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}]})", "application/json");
        check(r_unauth && r_unauth->status == 401 && nljson::parse(r_unauth->body)["error"]["type"] == "authentication_error",
              "live_http: rejects unauthenticated /v1/ request with 401 JSON");

        httplib::Headers h_bearer = {{"Authorization", "Bearer " + api_key}};
        auto r_ok1 = cli.Post("/v1/chat/completions", h_bearer, R"({"messages":[{"role":"user","content":"hi"}]})", "application/json");
        check(r_ok1 && r_ok1->status == 200 &&
                  nljson::parse(r_ok1->body)["choices"][0]["message"]["content"] == "NonStream: hi",
              "live_http: accepts Authorization: Bearer <key>");

        httplib::Headers h_xkey = {{"X-API-Key", api_key}};
        auto r_ok2 = cli.Post("/v1/chat/completions", h_xkey, R"({"messages":[{"role":"user","content":"yo"}]})", "application/json");
        check(r_ok2 && r_ok2->status == 200 &&
                  nljson::parse(r_ok2->body)["choices"][0]["message"]["content"] == "NonStream: yo",
              "live_http: accepts X-API-Key header");
    }

    // 4. 400 malformed JSON
    {
        httplib::Headers h = {{"Authorization", "Bearer " + api_key}};
        auto r = cli.Post("/v1/chat/completions", h, "{bad json!!!", "application/json");
        check(r && r->status == 400 &&
                  r->get_header_value("Access-Control-Allow-Origin") == "*" &&
                  nljson::parse(r->body).contains("error"),
              "live_http: returns 400 JSON + CORS on malformed JSON");
    }

    // 5. Transfer-Encoding: chunked POST request body
    {
        const std::string p1 = "{\"messages\":[{\"role\":\"user\",";
        const std::string p2 = "\"content\":\"chunked-hello\"}]}";
        std::ostringstream raw;
        raw << "POST /v1/chat/completions HTTP/1.1\r\n"
            << "Host: 127.0.0.1:" << port << "\r\n"
            << "Authorization: Bearer " << api_key << "\r\n"
            << "Content-Type: application/json\r\n"
            << "Transfer-Encoding: chunked\r\n"
            << "Connection: close\r\n\r\n"
            << std::hex << p1.size() << "\r\n" << p1 << "\r\n"
            << std::hex << p2.size() << "\r\n" << p2 << "\r\n"
            << "0\r\n\r\n";
        std::string resp = raw_http_exchange(port, raw.str());
        size_t body_pos = resp.find("\r\n\r\n");
        bool ok_chunked = false;
        if (body_pos != std::string::npos && resp.find("200 OK") != std::string::npos) {
            auto j = nljson::parse(resp.substr(body_pos + 4));
            ok_chunked = (j["choices"][0]["message"]["content"] == "NonStream: chunked-hello");
        }
        check(ok_chunked, "live_http: handles Transfer-Encoding: chunked POST request body");
    }

    // 6. Static asset serving & path traversal rejection
    {
        auto r_root = cli.Get("/");
        auto r_imm = cli.Get("/_app/immutable/app.js");
        auto r_spa = cli.Get("/chat");
        check(r_root && r_root->status == 200 && r_root->body.find("NimbleChonk UI") != std::string::npos,
              "live_http: serves static index.html at '/'");
        check(r_imm && r_imm->status == 200 &&
                  r_imm->get_header_value("Cache-Control").find("immutable") != std::string::npos,
              "live_http: serves /_app/immutable/* with immutable Cache-Control");
        check(r_spa && r_spa->status == 200 && r_spa->body.find("NimbleChonk UI") != std::string::npos,
              "live_http: serves SPA route fallback to index.html");

        // Traversal attempts via raw socket (so client doesn't normalize '..')
        const char* attacks[] = {
            "/../secret.txt",
            "/%2e%2e/secret.txt",
            "/%2e%2e%2fsecret.txt",
            "/..\\secret.txt",
        };
        bool all_blocked = true;
        for (const char* atk : attacks) {
            std::string raw = std::string("GET ") + atk + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            std::string resp = raw_http_exchange(port, raw);
            if (resp.find("TOP_SECRET_OUTSIDE_UI") != std::string::npos ||
                resp.find("200 OK") != std::string::npos) {
                all_blocked = false;
            }
        }
        check(all_blocked, "live_http: rejects all static path traversal attempts (../, %2e%2e, backslash)");
    }

    // 7. Live SSE streaming on POST /v1/chat/completions
    {
        httplib::Headers h = {{"Authorization", "Bearer " + api_key}};
        const std::string req_body = R"({
            "messages":[{"role":"user","content":"stream-me"}],
            "stream":true,
            "stream_options":{"include_usage":true}
        })";
        std::string streamed;
        auto r = cli.Post("/v1/chat/completions", h, req_body, "application/json");
        check(r && r->status == 200 &&
                  r->get_header_value("Content-Type").find("text/event-stream") != std::string::npos,
              "live_http: streaming POST /v1/chat/completions returns 200 text/event-stream");
        if (r) {
            auto data_lines = split_sse_data_lines(r->body);
            bool saw_echo = false, saw_tool = false, saw_usage = false;
            bool done_ok = !data_lines.empty() && data_lines.back() == "[DONE]";
            for (size_t i = 0; i + 1 < data_lines.size(); ++i) {
                auto ev = nljson::parse(data_lines[i]);
                if (!ev["choices"].empty() && ev["choices"][0]["delta"].contains("content")) {
                    if (ev["choices"][0]["delta"]["content"] == "Echo: stream-me") saw_echo = true;
                }
                if (!ev["choices"].empty() && ev["choices"][0]["delta"].contains("tool_calls")) {
                    auto& tc = ev["choices"][0]["delta"]["tool_calls"][0];
                    if (tc.contains("function") && tc["function"].contains("name") &&
                        tc["function"]["name"] == "calc_sum") {
                        saw_tool = true;
                    }
                }
                if (ev.contains("usage") && ev["usage"]["total_tokens"] == 15) saw_usage = true;
            }
            check(done_ok && saw_echo && saw_tool && saw_usage,
                  "live_http: SSE stream delivers content, buffered multi-token tool name, usage, and [DONE]");
        }
    }

    // 8. Live SSE client-disconnect detection (abort socket mid-stream; no SIGPIPE, server cancels cleanly)
    {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        bool got_first_tick = false;
        if (fd >= 0 && connect(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
            struct timeval tv{3, 0};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            const std::string req =
                "GET /api/test_disconnect_sse HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            (void)send(fd, req.data(), req.size(), MSG_NOSIGNAL);
            std::string acc;
            char buf[512];
            for (int k = 0; k < 16; ++k) {
                ssize_t r = recv(fd, buf, sizeof(buf), 0);
                if (r <= 0) break;
                acc.append(buf, (size_t)r);
                if (acc.find("data: {\"tick\":") != std::string::npos) {
                    got_first_tick = true;
                    break;
                }
            }
            close(fd); // abruptly disconnect client mid-stream after provider has started
        }
        for (int i = 0; i < 60 && sse_disconnect_detected.load() == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        check(got_first_tick && sse_disconnect_detected.load() >= 1,
              "live_http: detects mid-stream SSE client disconnect cleanly without SIGPIPE");
    }

    // 9. Live /api/events SSE telemetry stream & clean client count release
    {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        bool got_metrics_event = false;
        if (fd >= 0 && connect(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
            struct timeval tv{3, 0};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            const std::string req =
                "GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            (void)send(fd, req.data(), req.size(), MSG_NOSIGNAL);
            std::string buf_all;
            char tmp[2048];
            for (int k = 0; k < 8; ++k) {
                ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) break;
                buf_all.append(tmp, (size_t)r);
                if (buf_all.find("event: metrics\ndata: ") != std::string::npos &&
                    buf_all.find("\n\n", buf_all.find("event: metrics")) != std::string::npos) {
                    got_metrics_event = true;
                    break;
                }
            }
            close(fd);
        }
        for (int i = 0; i < 60 && sse_clients.load() != 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        check(got_metrics_event && sse_clients.load() == 0,
              "live_http: GET /api/events streams event: metrics and decrements sse_clients on disconnect");
    }

    stop_flag.store(true);
    svr.stop();
    if (server_thr.joinable()) server_thr.join();
    fs::remove_all(tmp_base);
}

static void test_release_regressions() {
    const std::string compacted = R"({"messages":[{"role":"user","content":"question"},
        {"role":"assistant","content":"answer"},{"role":"assistant","content":"summary"},
        {"role":"user","content":"continue"}],"reasoning":{"effort":"xhigh"}})";
    ChatCompletionRequest chat;
    TokenizeRequest tok;
    std::string err;
    check(parse_chat_completion_request(compacted, "low", 100, 1, false, chat, err) &&
          parse_tokenize_request(compacted, "low", tok, err) &&
          chat.msgs.size() == 3 && tok.msgs.size() == 3 &&
          chat.msgs[1].content == "answer\n\nsummary" && chat.msgs[1].content == tok.msgs[1].content &&
          chat.effort == "max" && tok.effort == chat.effort, "Pi compaction matches /tokenize");
    nljson body = nljson::parse(compacted);
    body["enable_thinking"] = false;
    body["messages"] = nljson::parse(R"([{"role":"user","content":"look"},
        {"role":"assistant","tool_calls":[{"function":{"name":"screenshot","arguments":null}}]},
        {"role":"tool","content":[]}])");
    body["messages"][2]["content"].push_back({{"type","image_url"},{"image_url",{{"url",kTinyPngDataUrl}}}});
    check(parse_chat_completion_request(body.dump(), "high", 100, 1, true, chat, err) &&
          chat.effort == "none" && chat_has_images(chat.msgs) && chat.msgs.back().role == "tool",
          "tool result image accepted with thinking disabled");
    check(!parse_chat_completion_request(body.dump(), "high", 100, 1, false, chat, err),
          "tool result image requires vision");
    for (const auto& invalid : {"\"temperature\":-1", "\"top_p\":0", "\"min_p\":2",
                               "\"top_k\":0.5", "\"max_tokens\":4294967296", "\"seed\":1.25", "\"n\":2"}) {
        TextCompletionRequest text;
        check(!parse_text_completion_request(std::string("{\"prompt\":\"test\",") + invalid + "}",
                                             100, 123, text, err) && !err.empty(), invalid);
    }
    SseDeltaFormatter fmt("test", 0, "test", "fp");
    auto wire = fmt.format_deltas({{OutputParser::TOOL_NAME, 0, "  "},
                                   {OutputParser::TOOL_ARGS, 0, "{}"},
                                   {OutputParser::TOOL_NAME, 1, "ping"},
                                   {OutputParser::TOOL_ARGS, 1, "  "}}, true);
    auto chunks = split_sse_data_lines(wire);
    check(chunks.size() == 1 && wire.find("call_test_0") != std::string::npos &&
          wire.find("\"arguments\":\"{}\"") != std::string::npos,
          "SSE omits invalid calls and numbers remaining tools densely");
}

int main(int argc, char** argv) {
    test_release_regressions();
    test_openai_request_parsing();
    test_sse_and_json_serialization();
    test_path_safety_unit();
    if (argc != 2 || std::string(argv[1]) != "--no-network") test_live_localhost_httplib_server();

    printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
