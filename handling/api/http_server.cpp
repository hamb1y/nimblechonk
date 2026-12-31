// http_server.cpp — OpenAI-compatible HTTP server built on cpp-httplib + nlohmann::json,
// live chunked SSE telemetry, JSON stats endpoints, cache controls, and static SvelteKit console serving.
#include "api/http_server.h"

#ifdef __linux__
#ifndef CPPHTTPLIB_SEND_FLAGS
#define CPPHTTPLIB_SEND_FLAGS MSG_NOSIGNAL
#endif
#endif
#include <httplib.h>
#include <json.hpp>
#include <unistd.h>
#include "platform/cpu.h"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "common/cpudispatch.h"
#include "common/version.h"
#include "telemetry/reporter.h"

// Worker thread unpinning uses nc::plat::unpin_current_thread() from platform/cpu.h.

namespace nc {
namespace {

using nljson = nlohmann::json;

// Bounded worker pool that unpins each HTTP worker thread off the engine core
// so /health, /api/stats, and static UI never stall during prefill/decode.
class UnpinnedTaskQueue final : public httplib::TaskQueue {
    httplib::ThreadPool pool_;

public:
    UnpinnedTaskQueue(size_t base_threads, size_t max_threads, size_t max_queued)
        : pool_(base_threads, max_threads, max_queued) {}

    bool enqueue(std::function<void()> fn) override {
        return pool_.enqueue([f = std::move(fn)]() mutable {
            thread_local bool unpinned = []() {
                nc::plat::unpin_current_thread();
                return true;
            }();
            (void)unpinned;
            f();
        });
    }

    void shutdown() override { pool_.shutdown(); }
    size_t max_threads() const override { return pool_.max_threads(); }
};

void set_json_response(httplib::Response& res, int status, const std::string& body) {
    res.status = status;
    res.set_header("Cache-Control", "no-cache");
    res.set_content(body, "application/json; charset=utf-8");
}

struct ActiveReqGuard {
    Telemetry& tele;
    explicit ActiveReqGuard(Telemetry& t, const std::string& cid) : tele(t) {
        std::lock_guard<std::mutex> lk(tele.mu);
        tele.active_req_id = cid;
    }
    ~ActiveReqGuard() {
        std::lock_guard<std::mutex> lk(tele.mu);
        tele.active_req_id.clear();
        if (tele.state != "ready") tele.state = "ready";
    }
};

struct PrefillHooks {
    std::chrono::steady_clock::time_point last_ping = std::chrono::steady_clock::now();
    std::function<void(int, int)> progress;
    std::function<bool()> cancelled;
};

void init_streaming_prefill_hooks(PrefillHooks& h,
                                  httplib::DataSink& sink,
                                  std::atomic<bool>& stop_flag,
                                  bool& client_ok) {
    h.last_ping = std::chrono::steady_clock::now();
    h.progress = [&h, &sink, &stop_flag, &client_ok](int done, int total) {
        if (!client_ok) return;
        if (stop_flag.load() || !sink.is_writable()) {
            client_ok = false;
            return;
        }
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - h.last_ping).count() >= 0.5) {
            h.last_ping = now;
            char ka[64];
            int n = snprintf(ka, sizeof(ka), ": prefilling %d/%d\n\n", done, total);
            if (n > 0 && !sink.write(ka, (size_t)n)) client_ok = false;
        }
    };
    h.cancelled = [&h, &sink, &stop_flag, &client_ok]() -> bool {
        if (!client_ok) return true;
        if (stop_flag.load() || !sink.is_writable()) {
            client_ok = false;
            return true;
        }
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - h.last_ping).count() >= 3.0) {
            h.last_ping = now;
            static constexpr char ka[] = ": keepalive\n\n";
            if (!sink.write(ka, sizeof(ka) - 1)) {
                client_ok = false;
                return true;
            }
        }
        return false;
    };
}

void init_nonstream_prefill_hooks(PrefillHooks& h, std::atomic<bool>& stop_flag) {
    h.progress = {};
    h.cancelled = [&stop_flag]() -> bool { return stop_flag.load(); };
}

bool requires_api_auth(const std::string& path) {
    return path.rfind("/v1/", 0) == 0 ||
           path == "/chat/completions" ||
           path == "/completions" ||
           path == "/models" ||
           path == "/tokenize" ||
           path.rfind("/api/cache/", 0) == 0;
}

} // namespace

void configure_http_server_common(httplib::Server& svr,
                                  const std::string& api_key,
                                  size_t payload_max_bytes) {
    svr.set_payload_max_length(payload_max_bytes);
    svr.set_read_timeout(60, 0);
    svr.set_write_timeout(30, 0);
    svr.set_tcp_nodelay(true);
    svr.set_keep_alive_max_count(100);
    svr.set_keep_alive_timeout(15);

    svr.new_task_queue = []() -> httplib::TaskQueue* {
        return new UnpinnedTaskQueue(12, 24, 64);
    };

    svr.set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
    });

    svr.set_pre_routing_handler([api_key](const httplib::Request& req, httplib::Response& res) {
        if (req.method == "OPTIONS") {
            set_json_response(res, 200, "{}");
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!api_key.empty() && requires_api_auth(req.path)) {
            if (!check_api_auth(req, api_key)) {
                set_json_response(res, 401, make_error_json("invalid or missing API key", "authentication_error"));
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    svr.set_error_handler([](const httplib::Request&, httplib::Response& res) {
        if (!res.body.empty()) return;
        if (res.status == 413) {
            set_json_response(res, 413, make_error_json("request body exceeds payload limit", "invalid_request_error"));
        } else if (res.status == 400) {
            set_json_response(res, 400, make_error_json("malformed HTTP request", "invalid_request_error"));
        } else if (res.status == 404) {
            set_json_response(res, 404, make_error_json("not found", "invalid_request_error"));
        } else {
            const char* msg = httplib::status_message(res.status);
            set_json_response(res, res.status, make_error_json((msg && msg[0]) ? msg : "request error", "server_error"));
        }
    });
}

void mount_telemetry_routes(httplib::Server& svr,
                            Telemetry& tele,
                            std::atomic<bool>& stop_flag,
                            std::atomic<int>& sse_clients,
                            int max_sse_clients) {
    auto send_health = [&tele](const httplib::Request&, httplib::Response& res) {
        set_json_response(res, 200, tele.to_health_json());
    };
    svr.Get("/health", send_health);
    svr.Get("/api/status", send_health);

    auto send_metrics = [&tele](const httplib::Request&, httplib::Response& res) {
        set_json_response(res, 200, tele.to_metrics_json());
    };
    svr.Get("/api/metrics", send_metrics);
    svr.Get("/api/metrics.json", send_metrics);
    svr.Get("/api/stats", send_metrics);
    svr.Get("/api/stats.json", send_metrics);

    svr.Get("/api/logs", [&tele](const httplib::Request&, httplib::Response& res) {
        set_json_response(res, 200, tele.to_logs_json());
    });

    svr.Get("/api/events", [&tele, &stop_flag, &sse_clients, max_sse_clients](
                               const httplib::Request&, httplib::Response& res) {
        if (sse_clients.fetch_add(1) >= max_sse_clients) {
            sse_clients.fetch_sub(1);
            set_json_response(res, 503, make_error_json("too many concurrent telemetry event streams"));
            return;
        }

        struct SseClientGuard {
            std::atomic<int>& cnt;
            explicit SseClientGuard(std::atomic<int>& c) : cnt(c) {}
            ~SseClientGuard() { cnt.fetch_sub(1); }
        };
        auto guard = std::make_shared<SseClientGuard>(sse_clients);

        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream; charset=utf-8",
            [&tele, &stop_flag, guard](size_t /*offset*/, httplib::DataSink& sink) -> bool {
                if (stop_flag.load() || !sink.is_writable()) return false;
                const std::string payload = "event: metrics\ndata: " + tele.to_metrics_json() + "\n\n";
                if (!sink.write(payload.data(), payload.size())) return false;

                bool active = false;
                {
                    std::lock_guard<std::mutex> lk(tele.mu);
                    active = (tele.state != "ready");
                }
                const int sleep_ms = active ? 250 : 1000;
                for (int slept = 0; slept < sleep_ms && !stop_flag.load(); slept += 50) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    if (!sink.is_writable()) return false;
                }
                return !stop_flag.load() && sink.is_writable();
            });
    });
}

void mount_static_ui_route(httplib::Server& svr,
                           const std::string& svelte_dir,
                           const std::string& web_dir) {
    svr.Get(R"(/(.*))", [svelte_dir, web_dir](const httplib::Request& req, httplib::Response& res) {
        if (req.path.rfind("/v1/", 0) == 0 || req.path.rfind("/api/", 0) == 0) {
            set_json_response(res, 404, make_error_json("not found"));
            return;
        }
        std::string full_path;
        bool immutable = false;
        std::string data;
        if (resolve_static_asset(req.path, svelte_dir, web_dir, full_path, immutable) &&
            read_file_bytes(full_path, data)) {
            res.status = 200;
            res.set_header("Cache-Control",
                           immutable ? "public, max-age=31536000, immutable" : "no-cache");
            res.set_content(std::move(data), mime_for_path(full_path));
            return;
        }
        set_json_response(res, 404, make_error_json("not found"));
    });
}

int run_http_server(Runtime& rt, const NimbleConfig& cfg, const std::string& root_dir,
                    std::atomic<bool>& stop_flag) {
    Telemetry tele;
    g_tele = &tele;

    const std::string& host = cfg.server.host;
    const int port = cfg.server.port;
    const std::string& model_name = cfg.model.name;
    const std::string& def_effort = cfg.model.effort;
    const int def_max_tokens = cfg.server.default_max_tokens;
    const std::string web_dir = resolve_path(root_dir, cfg.server.web_dir);
    const std::string svelte_dir = resolve_path(root_dir, "handling/web-svelte/build");
    const std::string api_key = cfg.server.api_key;
    const std::string sys_fp = "nc-" + build_version();
    std::atomic<int> sse_clients{0};
    constexpr int kMaxSseClients = 8;

    {
        std::lock_guard<std::mutex> lk(tele.mu);
        tele.model_name = model_name;
        tele.port = port;
    }
    rt.update_telemetry(tele);

    StatsReporter reporter;
    {
        TelemetryHardwareInfo hw;
        std::lock_guard<std::mutex> lk(tele.mu);
        hw.gpu_name = tele.device_name;
        hw.gpu_arch = tele.gpu_arch;
        hw.cpu_isa = cpu_use_avx512_bf16() ? "avx512_bf16"
                   : (cpu_use_avx512() ? "avx512"
                   : (cpu_use_avxvnni() ? "avxvnni" : "avx2"));
        hw.vram_total_gb = tele.vram_total_gb;
        hw.vram_slab_gb = tele.vram_slab_gb;
        hw.ram_total_gb = (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0 * 1024.0);
        hw.ram_arena_gib = tele.ram_arena_gb;
        hw.cpu_cores = tele.phys_cores_total;
        hw.cpu_threads = tele.phys_cores_used;
        hw.model_name = model_name;
        reporter.init(cfg, root_dir, hw);
    }
    reporter.start_scheduler();

    // Dedicated engine-thread dispatcher: CUDA Driver API contexts and Tiers/CpuExperts
    // are strictly bound to the thread that called rt.init().
    struct EngJob {
        std::function<void()> fn;
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
    };
    std::mutex eng_q_mu;
    std::condition_variable eng_q_cv;
    std::deque<EngJob*> eng_q;
    bool eng_stopped = false;

    auto run_on_engine = [&](std::function<void()> fn) -> bool {
        if (stop_flag.load()) return false;
        EngJob job;
        job.fn = std::move(fn);
        {
            std::lock_guard<std::mutex> lk(eng_q_mu);
            if (eng_stopped || stop_flag.load()) return false;
            eng_q.push_back(&job);
            tele.queued_count.store((int)eng_q.size());
        }
        eng_q_cv.notify_one();
        std::unique_lock<std::mutex> lk(job.mu);
        job.cv.wait(lk, [&] { return job.done; });
        return !eng_stopped;
    };
    std::atomic<u64> req_seq{1};

    httplib::Server svr;
    configure_http_server_common(svr, api_key, 128u << 20);

    // v1.2.5 HTTP worker exception guard
    svr.set_exception_handler([&reporter](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
        try {
            if (ep) std::rethrow_exception(ep);
        } catch (const std::exception& ex) {
            server_log("http worker caught exception: %s", ex.what());
        } catch (...) {
            server_log("http worker caught unknown exception");
        }
        reporter.record_error("runtime_error");
        set_json_response(res, 500, make_error_json("internal server error", "server_error"));
    });

    // Public health, metrics, stats, logs, and SSE telemetry
    mount_telemetry_routes(svr, tele, stop_flag, sse_clients, kMaxSseClients);

    // Cache control API
    svr.Post("/api/cache/clear", [&](const httplib::Request&, httplib::Response& res) {
        nljson out = {{"ok", false}};
        run_on_engine([&]() {
            rt.clear_kv_and_ckpts();
            rt.update_telemetry(tele);
            server_log("cache: live KV & RAM Radix checkpoints cleared via API");
            out = {{"ok", true}, {"live_tokens", 0}, {"checkpoints", 0}};
        });
        set_json_response(res, 200, dump_json_safe(out));
    });

    svr.Post("/api/cache/spill", [&](const httplib::Request&, httplib::Response& res) {
        nljson out = {{"ok", false}};
        run_on_engine([&]() {
            std::string note;
            bool ok = rt.radix.spill_live_to_disk(*rt.eng, &note);
            rt.update_telemetry(tele);
            if (!note.empty()) server_log("cache: %s", note.c_str());
            out = {
                {"ok", ok},
                {"note", note.empty() ? (ok ? "spilled" : "nothing eligible to spill") : note},
                {"disk_entries", rt.radix.disk_entry_count()},
                {"disk_used_mb", (int)std::lround(rt.radix.disk_used_mb())},
            };
        });
        set_json_response(res, 200, dump_json_safe(out));
    });

    // Tokenizer API
    auto handle_tokenize_route = [&](const httplib::Request& req, httplib::Response& res) {
        TokenizeRequest treq;
        std::string parse_err;
        if (!parse_tokenize_request(req.body, def_effort, treq, parse_err)) {
            set_json_response(res, 400, make_error_json(parse_err, "invalid_request_error"));
            return;
        }
        std::vector<int> ids;
        if (treq.is_text) {
            if (treq.add_bos) ids.push_back(rt.tok.bos >= 0 ? rt.tok.bos : 1);
            rt.tok.encode(treq.text, ids);
        } else {
            ids = build_prompt(rt.tok, treq.msgs, treq.effort, treq.tools_json);
        }
        nljson resp = {
            {"model", model_name},
            {"token_count", ids.size()},
            {"max_context_length", rt.eo.max_ctx},
        };
        if (treq.return_tokens) resp["tokens"] = ids;
        set_json_response(res, 200, dump_json_safe(resp));
    };
    svr.Post("/v1/tokenize", handle_tokenize_route);
    svr.Post("/tokenize", handle_tokenize_route);

    // Models API
    auto make_model_obj = [&]() -> nljson {
        return {
            {"id", model_name},
            {"object", "model"},
            {"owned_by", "nimblechonk"},
            {"max_context_length", rt.eo.max_ctx},
            {"vision", rt.vision != nullptr},
        };
    };
    auto handle_models_list = [&](const httplib::Request&, httplib::Response& res) {
        nljson resp = {
            {"object", "list"},
            {"data", nljson::array({make_model_obj()})},
        };
        set_json_response(res, 200, dump_json_safe(resp));
    };
    svr.Get("/v1/models", handle_models_list);
    svr.Get("/models", handle_models_list);

    svr.Get(R"(/v1/models/(.+))", [&](const httplib::Request& req, httplib::Response& res) {
        if (req.matches.size() > 1 && req.matches[1].str() == model_name) {
            set_json_response(res, 200, dump_json_safe(make_model_obj()));
        } else {
            set_json_response(res, 404, make_error_json("model not found", "invalid_request_error"));
        }
    });

    // OpenAI Chat Completions
    auto handle_chat_completions = [&](const httplib::Request& req, httplib::Response& res) {
        auto creq = std::make_shared<ChatCompletionRequest>();
        std::string parse_err;
        if (!parse_chat_completion_request(req.body, def_effort, def_max_tokens,
                                           (u64)time(nullptr) ^ req_seq.load(),
                                           rt.vision != nullptr, *creq, parse_err)) {
            reporter.record_error("parse_error");
            set_json_response(res, 400, make_error_json(parse_err, "invalid_request_error"));
            return;
        }

        const std::string cid = "chatcmpl-" + std::to_string(req_seq.fetch_add(1));
        const long long created = (long long)time(nullptr);

        if (creq->stream) {
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            res.set_chunked_content_provider(
                "text/event-stream; charset=utf-8",
                [&rt, &tele, &reporter, &stop_flag, &run_on_engine, &model_name, &sys_fp,
                 creq, cid, created](size_t /*offset*/, httplib::DataSink& sink) -> bool {
                    bool client_ok = true;
                    auto write_sink = [&](const std::string& s) -> bool {
                        if (!client_ok || s.empty()) return client_ok;
                        if (!sink.is_writable() || !sink.write(s.data(), s.size())) {
                            client_ok = false;
                            return false;
                        }
                        return true;
                    };

                    const bool ran = run_on_engine([&]() {
                        if (stop_flag.load() || !sink.is_writable()) {
                            client_ok = false;
                            return;
                        }
                        rt.enforce_resource_guardrails();
                        ActiveReqGuard active_guard(tele, cid);
                        OutputParser parser(rt.tok);
                        if (stop_flag.load() || !sink.is_writable()) {
                            client_ok = false;
                            return;
                        }

                        SseDeltaFormatter fmt(cid, created, model_name, sys_fp);
                        write_sink(fmt.format_opening_chunk());

                        PrefillHooks hooks;
                        init_streaming_prefill_hooks(hooks, sink, stop_flag, client_ok);

                        std::string acc_content;
                        StopFilter stop_filter(creq->stops);
                        auto res_run = rt.run_chat_completion(
                            creq->msgs, creq->effort, creq->tools_json, creq->sp, creq->max_new, &tele,
                            [&](int tid) -> bool {
                                std::vector<OutputParser::Delta> deltas;
                                bool cont = parser.feed(tid, &deltas);
                                std::vector<OutputParser::Delta> safe_deltas;
                                safe_deltas.reserve(deltas.size());
                                for (auto& d : deltas) {
                                    if (d.channel == OutputParser::CONTENT && !creq->stops.empty()) {
                                        std::string safe = stop_filter.push(d.text);
                                        if (!safe.empty()) {
                                            acc_content += safe;
                                            d.text = std::move(safe);
                                            safe_deltas.push_back(std::move(d));
                                        }
                                        if (stop_filter.hit) break;
                                    } else {
                                        if (d.channel == OutputParser::CONTENT) acc_content += d.text;
                                        safe_deltas.push_back(std::move(d));
                                    }
                                }
                                write_sink(fmt.format_deltas(safe_deltas, false));
                                if (!client_ok || stop_filter.hit) return false;
                                return cont;
                            },
                            hooks.progress, hooks.cancelled);

                        std::vector<OutputParser::Delta> tail;
                        parser.finish(&tail);
                        std::vector<OutputParser::Delta> safe_tail;
                        for (auto& d : tail) {
                            if (d.channel == OutputParser::CONTENT && !creq->stops.empty()) {
                                std::string safe = stop_filter.push(d.text);
                                if (!safe.empty()) {
                                    acc_content += safe;
                                    d.text = std::move(safe);
                                    safe_tail.push_back(std::move(d));
                                }
                            } else {
                                if (d.channel == OutputParser::CONTENT) acc_content += d.text;
                                safe_tail.push_back(std::move(d));
                            }
                        }
                        if (!creq->stops.empty()) {
                            std::string rem = stop_filter.flush();
                            if (!rem.empty()) {
                                acc_content += rem;
                                OutputParser::Delta fd;
                                fd.channel = OutputParser::CONTENT;
                                fd.text = std::move(rem);
                                safe_tail.push_back(std::move(fd));
                            }
                        }
                        write_sink(fmt.format_deltas(safe_tail, /*flush_final=*/true));

                        auto parsed = parser.result();
                        if (!creq->stops.empty()) parsed.content = acc_content;
                        const std::string fr = !parsed.tool_calls.empty()
                                                   ? "tool_calls"
                                                   : (stop_filter.hit ? "stop" : res_run.finish_reason);
                        res_run.finish_reason = fr;

                        if (client_ok) {
                            rt.radix.record_turn(*rt.eng, creq->msgs, creq->effort, creq->tools_json,
                                                 parsed.content, parsed.reasoning, parsed.tool_calls,
                                                 res_run.hit_eos, (size_t)res_run.n_prompt);
                            write_sink(fmt.format_finish_chunks(
                                fr, creq->include_usage, res_run.n_prompt, res_run.n_gen, res_run.n_cached));
                        }

                        tele.record_request(cid, "/v1/chat/completions", res_run.n_prompt, res_run.n_cached,
                                            res_run.n_gen, res_run.t_prefill, res_run.t_gen,
                                            res_run.finish_reason, res_run.cache_mode);
                        rt.update_telemetry(tele);

                        const double gen_tps = res_run.t_gen > 0 ? res_run.n_gen / res_run.t_gen : 0.0;
                        const double pre_tps = res_run.t_prefill > 0 ? (res_run.n_prompt - res_run.n_cached) / res_run.t_prefill : 0.0;
                        reporter.record_generation((uint64_t)std::max(0, res_run.n_gen), gen_tps, pre_tps);
                        server_log("[%s] %s prompt=%d (cached=%d) gen=%d in %.2fs = %.1f tok/s | %s",
                                   cid.c_str(), res_run.cache_mode.c_str(), res_run.n_prompt, res_run.n_cached,
                                   res_run.n_gen, res_run.t_gen, gen_tps,
                                   Runtime::tier_summary(res_run.t1, res_run.t2, res_run.n_gen).c_str());
                    });

                    if (!ran || !client_ok) return false;
                    sink.done();
                    return true;
                });
            return;
        }

        // Non-streaming /v1/chat/completions
        std::string resp_body;
        const bool ran = run_on_engine([&]() {
            if (stop_flag.load()) return;
            rt.enforce_resource_guardrails();
            ActiveReqGuard active_guard(tele, cid);
            OutputParser parser(rt.tok);

            PrefillHooks hooks;
            init_nonstream_prefill_hooks(hooks, stop_flag);

            std::string acc_content;
            StopFilter stop_filter(creq->stops);
            auto res_run = rt.run_chat_completion(
                creq->msgs, creq->effort, creq->tools_json, creq->sp, creq->max_new, &tele,
                [&](int tid) -> bool {
                    std::vector<OutputParser::Delta> deltas;
                    bool cont = parser.feed(tid, &deltas);
                    for (auto& d : deltas) {
                        if (d.channel == OutputParser::CONTENT) {
                            if (!creq->stops.empty()) {
                                acc_content += stop_filter.push(d.text);
                                if (stop_filter.hit) break;
                            } else {
                                acc_content += d.text;
                            }
                        }
                    }
                    if (stop_flag.load() || stop_filter.hit) return false;
                    return cont;
                },
                hooks.progress, hooks.cancelled);

            std::vector<OutputParser::Delta> tail;
            parser.finish(&tail);
            for (auto& d : tail) {
                if (d.channel == OutputParser::CONTENT) {
                    acc_content += creq->stops.empty() ? d.text : stop_filter.push(d.text);
                }
            }
            if (!creq->stops.empty()) acc_content += stop_filter.flush();

            auto parsed = parser.result();
            if (!creq->stops.empty()) parsed.content = acc_content;
            const std::string fr = !parsed.tool_calls.empty()
                                       ? "tool_calls"
                                       : (stop_filter.hit ? "stop" : res_run.finish_reason);
            res_run.finish_reason = fr;

            if (!stop_flag.load()) {
                rt.radix.record_turn(*rt.eng, creq->msgs, creq->effort, creq->tools_json,
                                     parsed.content, parsed.reasoning, parsed.tool_calls,
                                     res_run.hit_eos, (size_t)res_run.n_prompt);
            }

            resp_body = dump_json_safe(make_chat_completion_json(
                cid, created, model_name, sys_fp, parsed, fr,
                res_run.n_prompt, res_run.n_gen, res_run.n_cached));

            tele.record_request(cid, "/v1/chat/completions", res_run.n_prompt, res_run.n_cached,
                                res_run.n_gen, res_run.t_prefill, res_run.t_gen,
                                res_run.finish_reason, res_run.cache_mode);
            rt.update_telemetry(tele);

            const double gen_tps = res_run.t_gen > 0 ? res_run.n_gen / res_run.t_gen : 0.0;
            const double pre_tps = res_run.t_prefill > 0 ? (res_run.n_prompt - res_run.n_cached) / res_run.t_prefill : 0.0;
            reporter.record_generation((uint64_t)std::max(0, res_run.n_gen), gen_tps, pre_tps);
            server_log("[%s] %s prompt=%d (cached=%d) gen=%d in %.2fs = %.1f tok/s | %s",
                       cid.c_str(), res_run.cache_mode.c_str(), res_run.n_prompt, res_run.n_cached,
                       res_run.n_gen, res_run.t_gen, gen_tps,
                       Runtime::tier_summary(res_run.t1, res_run.t2, res_run.n_gen).c_str());
        });

        if (!ran || resp_body.empty()) {
            set_json_response(res, 503, make_error_json("server shutting down", "server_error"));
            return;
        }
        set_json_response(res, 200, resp_body);
    };
    svr.Post("/v1/chat/completions", handle_chat_completions);
    svr.Post("/chat/completions", handle_chat_completions);

    // OpenAI Legacy Text Completions
    auto handle_text_completions = [&](const httplib::Request& req, httplib::Response& res) {
        auto treq = std::make_shared<TextCompletionRequest>();
        std::string parse_err;
        if (!parse_text_completion_request(req.body, def_max_tokens,
                                           (u64)time(nullptr) ^ req_seq.load(),
                                           *treq, parse_err)) {
            reporter.record_error("parse_error");
            set_json_response(res, 400, make_error_json(parse_err, "invalid_request_error"));
            return;
        }

        auto ids = std::make_shared<std::vector<int>>();
        ids->push_back(rt.tok.bos >= 0 ? rt.tok.bos : 1);
        rt.tok.encode(treq->prompt, *ids);

        const std::string cid = "cmpl-" + std::to_string(req_seq.fetch_add(1));
        const long long created = (long long)time(nullptr);

        if (treq->stream) {
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            res.set_chunked_content_provider(
                "text/event-stream; charset=utf-8",
                [&rt, &tele, &reporter, &stop_flag, &run_on_engine, &model_name, &sys_fp,
                 treq, ids, cid, created](size_t /*offset*/, httplib::DataSink& sink) -> bool {
                    bool client_ok = true;
                    auto write_sink = [&](const std::string& s) -> bool {
                        if (!client_ok || s.empty()) return client_ok;
                        if (!sink.is_writable() || !sink.write(s.data(), s.size())) {
                            client_ok = false;
                            return false;
                        }
                        return true;
                    };

                    const bool ran = run_on_engine([&]() {
                        if (stop_flag.load() || !sink.is_writable()) {
                            client_ok = false;
                            return;
                        }
                        rt.enforce_resource_guardrails();
                        ActiveReqGuard active_guard(tele, cid);

                        std::string raw_pending;
                        std::string acc_text;
                        StopFilter stop_filter(treq->stops);
                        auto emit_piece = [&](const std::string& safe) {
                            if (safe.empty()) return;
                            acc_text += safe;
                            if (client_ok) {
                                write_sink(format_sse_data(make_text_completion_chunk_json(
                                    cid, created, model_name, sys_fp, safe, nullptr)));
                            }
                        };
                        auto emit_valid_utf8 = [&](bool flush_all) {
                            std::string piece;
                            size_t i = 0;
                            while (i < raw_pending.size()) {
                                u32 cp = 0;
                                int len = 0;
                                Utf8 st = utf8_next((const u8*)raw_pending.data() + i, raw_pending.size() - i, &cp, &len);
                                if (st == Utf8::INCOMPLETE && !flush_all) break;
                                if (st == Utf8::OK) {
                                    piece.append(raw_pending, i, (size_t)len);
                                    i += (size_t)len;
                                } else {
                                    utf8_append(piece, 0xFFFDu);
                                    i += (size_t)(len > 0 ? len : 1);
                                }
                            }
                            raw_pending.erase(0, i);
                            if (!piece.empty()) emit_piece(treq->stops.empty() ? piece : stop_filter.push(piece));
                            if (flush_all && !treq->stops.empty()) emit_piece(stop_filter.flush());
                        };

                        PrefillHooks hooks;
                        init_streaming_prefill_hooks(hooks, sink, stop_flag, client_ok);

                        auto res_run = rt.run_completion(
                            *ids, treq->sp, treq->max_new, true,
                            [&](int tid) -> bool {
                                if (tid == rt.eos_id || rt.tok.is_special(tid)) return tid != rt.eos_id;
                                raw_pending += rt.tok.token_bytes(tid);
                                emit_valid_utf8(false);
                                return client_ok && !stop_filter.hit;
                            },
                            &tele, hooks.progress, hooks.cancelled);
                        emit_valid_utf8(true);
                        if (stop_filter.hit) res_run.finish_reason = "stop";

                        if (client_ok) {
                            std::string end_ev = format_sse_data(make_text_completion_chunk_json(
                                cid, created, model_name, sys_fp, "", &res_run.finish_reason));
                            if (treq->include_usage) {
                                end_ev += format_sse_data(make_text_completion_usage_chunk_json(
                                    cid, created, model_name, sys_fp,
                                    res_run.n_prompt, res_run.n_gen, res_run.n_cached));
                            }
                            end_ev += "data: [DONE]\n\n";
                            write_sink(end_ev);
                        }

                        tele.record_request(cid, "/v1/completions", res_run.n_prompt, res_run.n_cached,
                                            res_run.n_gen, res_run.t_prefill, res_run.t_gen,
                                            res_run.finish_reason, res_run.cache_mode);
                        rt.update_telemetry(tele);

                        const double gen_tps = res_run.t_gen > 0 ? res_run.n_gen / res_run.t_gen : 0.0;
                        const double pre_tps = res_run.t_prefill > 0 ? (res_run.n_prompt - res_run.n_cached) / res_run.t_prefill : 0.0;
                        reporter.record_generation((uint64_t)std::max(0, res_run.n_gen), gen_tps, pre_tps);
                        server_log("[%s] %s prompt=%d (cached=%d) gen=%d in %.2fs = %.1f tok/s | %s",
                                   cid.c_str(), res_run.cache_mode.c_str(), res_run.n_prompt, res_run.n_cached,
                                   res_run.n_gen, res_run.t_gen, gen_tps,
                                   Runtime::tier_summary(res_run.t1, res_run.t2, res_run.n_gen).c_str());
                    });

                    if (!ran || !client_ok) return false;
                    sink.done();
                    return true;
                });
            return;
        }

        // Non-streaming /v1/completions
        std::string resp_body;
        const bool ran = run_on_engine([&]() {
            if (stop_flag.load()) return;
            rt.enforce_resource_guardrails();
            ActiveReqGuard active_guard(tele, cid);

            std::string raw_pending;
            std::string acc_text;
            StopFilter stop_filter(treq->stops);
            auto emit_valid_utf8 = [&](bool flush_all) {
                std::string piece;
                size_t i = 0;
                while (i < raw_pending.size()) {
                    u32 cp = 0;
                    int len = 0;
                    Utf8 st = utf8_next((const u8*)raw_pending.data() + i, raw_pending.size() - i, &cp, &len);
                    if (st == Utf8::INCOMPLETE && !flush_all) break;
                    if (st == Utf8::OK) {
                        piece.append(raw_pending, i, (size_t)len);
                        i += (size_t)len;
                    } else {
                        utf8_append(piece, 0xFFFDu);
                        i += (size_t)(len > 0 ? len : 1);
                    }
                }
                raw_pending.erase(0, i);
                if (!piece.empty()) acc_text += treq->stops.empty() ? piece : stop_filter.push(piece);
                if (flush_all && !treq->stops.empty()) acc_text += stop_filter.flush();
            };

            PrefillHooks hooks;
            init_nonstream_prefill_hooks(hooks, stop_flag);

            auto res_run = rt.run_completion(
                *ids, treq->sp, treq->max_new, true,
                [&](int tid) -> bool {
                    if (tid == rt.eos_id || rt.tok.is_special(tid)) return tid != rt.eos_id;
                    raw_pending += rt.tok.token_bytes(tid);
                    emit_valid_utf8(false);
                    return !stop_flag.load() && !stop_filter.hit;
                },
                &tele, hooks.progress, hooks.cancelled);
            emit_valid_utf8(true);
            if (stop_filter.hit) res_run.finish_reason = "stop";

            resp_body = dump_json_safe(make_text_completion_json(
                cid, created, model_name, sys_fp, acc_text, res_run.finish_reason,
                res_run.n_prompt, res_run.n_gen, res_run.n_cached));

            tele.record_request(cid, "/v1/completions", res_run.n_prompt, res_run.n_cached,
                                res_run.n_gen, res_run.t_prefill, res_run.t_gen,
                                res_run.finish_reason, res_run.cache_mode);
            rt.update_telemetry(tele);

            const double gen_tps = res_run.t_gen > 0 ? res_run.n_gen / res_run.t_gen : 0.0;
            const double pre_tps = res_run.t_prefill > 0 ? (res_run.n_prompt - res_run.n_cached) / res_run.t_prefill : 0.0;
            reporter.record_generation((uint64_t)std::max(0, res_run.n_gen), gen_tps, pre_tps);
            server_log("[%s] %s prompt=%d (cached=%d) gen=%d in %.2fs = %.1f tok/s | %s",
                       cid.c_str(), res_run.cache_mode.c_str(), res_run.n_prompt, res_run.n_cached,
                       res_run.n_gen, res_run.t_gen, gen_tps,
                       Runtime::tier_summary(res_run.t1, res_run.t2, res_run.n_gen).c_str());
        });

        if (!ran || resp_body.empty()) {
            set_json_response(res, 503, make_error_json("server shutting down", "server_error"));
            return;
        }
        set_json_response(res, 200, resp_body);
    };
    svr.Post("/v1/completions", handle_text_completions);
    svr.Post("/completions", handle_text_completions);

    // Static SvelteKit console serving (registered last so API routes take priority)
    mount_static_ui_route(svr, svelte_dir, web_dir);

    if (!svr.bind_to_port(host, port)) {
        die("bind(%s:%d) failed", host.c_str(), port);
    }

    server_log("NimbleChonk v%s console: http://%s:%d/  |  OpenAI API: http://%s:%d/v1  |  Stats JSON: http://%s:%d/api/stats (model=%s, ctx=%d)",
               build_version().c_str(), host.c_str(), port, host.c_str(), port, host.c_str(), port,
               model_name.c_str(), rt.eo.max_ctx);

    std::thread listen_thr([&]() {
        nc::plat::unpin_current_thread();
        svr.listen_after_bind();
    });

    auto last_active_ts = std::chrono::steady_clock::now();
    bool idle_spilled = false;
    while (!stop_flag.load()) {
        EngJob* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(eng_q_mu);
            eng_q_cv.wait_for(lk, std::chrono::milliseconds(200), [&] { return !eng_q.empty() || stop_flag.load(); });
            if (!eng_q.empty()) {
                job = eng_q.front();
                eng_q.pop_front();
                tele.queued_count.store((int)eng_q.size());
            }
        }
        if (job) {
            try {
                job->fn();
            } catch (const std::exception& ex) {
                server_log("engine job caught exception: %s", ex.what());
                reporter.record_error("runtime_error");
            } catch (...) {
                server_log("engine job caught unknown exception");
                reporter.record_error("runtime_error");
            }
            {
                std::lock_guard<std::mutex> lk(job->mu);
                job->done = true;
                job->cv.notify_one();
            }
            last_active_ts = std::chrono::steady_clock::now();
            idle_spilled = false;
        } else if (!idle_spilled && rt.radix.opts.disk_spillover) {
            double idle_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_active_ts).count();
            if (idle_s >= 300.0) {
                idle_spilled = true;
                std::string note;
                bool spilled = rt.radix.spill_live_to_disk(*rt.eng, &note);
                size_t evicted = rt.radix.evict_ram_checkpoints(1, true);
                if (spilled || evicted > 0) {
                    server_log("idle shedding (%.0fs idle): %s, evicted %zu host RAM checkpoints",
                               idle_s, spilled ? note.c_str() : "no live spill needed", evicted);
                    rt.update_telemetry(tele);
                }
            }
        }
    }

    // Deadlock-free shutdown: unblock any HTTP workers waiting on eng_q BEFORE stopping httplib::Server
    {
        std::lock_guard<std::mutex> lk(eng_q_mu);
        eng_stopped = true;
        while (!eng_q.empty()) {
            EngJob* job = eng_q.front();
            eng_q.pop_front();
            {
                std::lock_guard<std::mutex> jlk(job->mu);
                job->done = true;
                job->cv.notify_one();
            }
        }
    }
    svr.stop();
    if (listen_thr.joinable()) listen_thr.join();

    reporter.stop();
    rt.save_usage();
    g_tele = nullptr;
    fprintf(stderr, "NimbleChonk server stopped cleanly.\n");
    return 0;
}

} // namespace nc
