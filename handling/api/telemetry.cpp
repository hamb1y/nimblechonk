// telemetry.cpp — Thread-safe live telemetry snapshot and logging ring buffer for NimbleChonk.
#include "api/telemetry.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>

#include <json.hpp>

#include "common/version.h"

namespace nc {
namespace {

using nljson = nlohmann::json;

double round_finite(double v, double scale) {
    if (!std::isfinite(v)) return 0.0;
    return std::round(v * scale) / scale;
}

std::string dump_safe(const nljson& j) {
    return j.dump(-1, ' ', false, nljson::error_handler_t::replace);
}

} // namespace

std::atomic<Telemetry*> g_tele{nullptr};

std::string json_escape(std::string_view s) {
    std::string dumped = nljson(std::string(s)).dump(-1, ' ', false, nljson::error_handler_t::replace);
    if (dumped.size() >= 2 && dumped.front() == '"' && dumped.back() == '"') {
        return dumped.substr(1, dumped.size() - 2);
    }
    return dumped;
}

std::string now_hms() {
    time_t t = time(nullptr);
    struct tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif
    char buf[16];
    snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
    return buf;
}

void server_log(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = '\0';
    fprintf(stderr, "%s\n", buf);
    fflush(stderr);
    if (auto* tele = g_tele.load()) {
        tele->append_log(now_hms() + "  " + buf);
    }
}

void Telemetry::append_log(const std::string& line) {
    std::lock_guard<std::mutex> lk(mu);
    logs.push_back(line);
    while (logs.size() > 200) logs.pop_front();
}

void Telemetry::record_request(const std::string& cid, const char* endpoint,
                               int n_prompt, int n_cached, int n_gen,
                               double t_prefill, double t_gen,
                               const std::string& finish_reason, const std::string& cache_mode) {
    double gen_tps = t_gen > 0.0 ? (double)n_gen / t_gen : 0.0;
    double pre_tps = t_prefill > 0.0 ? (double)(n_prompt - n_cached) / t_prefill : 0.0;
    double dur = t_prefill + t_gen;

    RequestRecord rr;
    rr.id = cid;
    rr.time_str = now_hms();
    rr.endpoint = endpoint;
    rr.prompt_tok = n_prompt;
    rr.cached_tok = n_cached;
    rr.gen_tok = n_gen;
    rr.decode_tps = gen_tps;
    rr.prefill_tps = pre_tps;
    rr.prefill_s = t_prefill;
    rr.duration_s = dur;
    rr.finish_reason = finish_reason;
    rr.cache_mode = cache_mode;

    std::lock_guard<std::mutex> lk(mu);
    state = "ready";
    active_req_id.clear();
    live_decode_tps = 0.0;
    live_gen_tokens = 0;
    live_gen_s = 0.0;
    live_prefill_done = 0;
    live_prefill_total = 0;
    live_prefill_s = 0.0;
    live_prefill_tps = 0.0;

    last_decode_tps = gen_tps;
    last_prefill_tps = pre_tps;
    last_prompt_tokens = n_prompt;
    last_cached_tokens = n_cached;
    last_gen_tokens = n_gen;
    last_prefill_s = t_prefill;
    last_gen_s = t_gen;
    last_cache_mode = cache_mode;
    last_finish_reason = finish_reason;

    if (n_gen >= 4 && t_gen >= 0.02 && gen_tps > best_decode_tps) best_decode_tps = gen_tps;
    if ((n_prompt - n_cached) >= 16 && t_prefill >= 0.01 && pre_tps > best_prefill_tps) best_prefill_tps = pre_tps;

    total_requests++;
    total_prompt_tokens += (u64)n_prompt;
    total_cached_tokens += (u64)n_cached;
    total_gen_tokens += (u64)n_gen;
    total_prefill_s += t_prefill;
    total_gen_s += t_gen;

    if (n_gen > 0) {
        decode_hist.push_back(gen_tps);
        while (decode_hist.size() > 60) decode_hist.pop_front();
    }
    if ((n_prompt - n_cached) > 0 && t_prefill > 0.0) {
        prefill_hist.push_back(pre_tps);
        while (prefill_hist.size() > 60) prefill_hist.pop_front();
    }
    recent_reqs.push_front(std::move(rr));
    while (recent_reqs.size() > 30) recent_reqs.pop_back();
}

std::string Telemetry::to_metrics_json() {
    std::lock_guard<std::mutex> lk(mu);
    const double uptime_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
    const int q = queued_count.load();
    const double avg_decode = total_gen_s > 0.0 ? (double)total_gen_tokens / total_gen_s : 0.0;
    const double cache_pct = total_prompt_tokens > 0 ? 100.0 * (double)total_cached_tokens / (double)total_prompt_tokens : 0.0;

    nljson j_decode_hist = nljson::array();
    for (double v : decode_hist) j_decode_hist.push_back(round_finite(v, 100.0));

    nljson j_prefill_hist = nljson::array();
    for (double v : prefill_hist) j_prefill_hist.push_back(round_finite(v, 100.0));

    nljson j_reqs = nljson::array();
    for (const auto& r : recent_reqs) {
        j_reqs.push_back({
            {"id", r.id},
            {"time", r.time_str},
            {"endpoint", r.endpoint},
            {"prompt_tok", r.prompt_tok},
            {"cached_tok", r.cached_tok},
            {"gen_tok", r.gen_tok},
            {"decode_tps", round_finite(r.decode_tps, 100.0)},
            {"prefill_tps", round_finite(r.prefill_tps, 100.0)},
            {"prefill_s", round_finite(r.prefill_s, 1000.0)},
            {"duration_s", round_finite(r.duration_s, 1000.0)},
            {"finish_reason", r.finish_reason},
            {"cache_mode", r.cache_mode},
        });
    }

    const u64 tier_total_hits = vram_hits + ram_hits + misses;
    const double vram_hit_pct = tier_total_hits > 0 ? 100.0 * (double)vram_hits / (double)tier_total_hits : 0.0;
    const double ram_hit_pct = tier_total_hits > 0 ? 100.0 * (double)ram_hits / (double)tier_total_hits : 0.0;
    const double ssd_hit_pct = tier_total_hits > 0 ? 100.0 * (double)misses / (double)tier_total_hits : 0.0;
    const double vram_used_gb = std::max(0.0, vram_total_gb - vram_free_gb);

    const double ctx_used_pct = ctx_max > 0 ? 100.0 * (double)live_tokens / (double)ctx_max : 0.0;
    const double disk_used_pct = disk_max_gb > 0.0 ? 100.0 * (disk_used_mb / 1024.0) / disk_max_gb : 0.0;

    nljson j_ckpts = nljson::array();
    for (const auto& ck : checkpoints) {
        j_ckpts.push_back({
            {"pos", ck.pos},
            {"hits", ck.hits},
            {"label", ck.label},
            {"mb", round_finite(ck.mb, 10.0)},
        });
    }

    const double cpu_used_pct = phys_cores_total > 0 ? 100.0 * (double)phys_cores_used / (double)phys_cores_total : 0.0;
    const double ram_used_pct = ram_limit_gib > 0.0 ? 100.0 * ram_arena_gb / ram_limit_gib : 0.0;

    nljson j_logs = nljson::array();
    for (const auto& l : logs) j_logs.push_back(l);

    nljson j = {
        {"version", build_version()},
        {"commit", build_commit()},
        {"state", state},
        {"model", model_name},
        {"device", device_name},
        {"gpu_arch", gpu_arch},
        {"port", port},
        {"ctx_max", ctx_max},
        {"uptime_s", round_finite(uptime_s, 100.0)},
        {"active_req_id", active_req_id},
        {"queued", q},
        {"live", {
            {"decode_tps", round_finite(live_decode_tps, 100.0)},
            {"gen_tokens", live_gen_tokens},
            {"gen_s", round_finite(live_gen_s, 1000.0)},
            {"prefill_done", live_prefill_done},
            {"prefill_total", live_prefill_total},
            {"prefill_s", round_finite(live_prefill_s, 1000.0)},
            {"prefill_tps", round_finite(live_prefill_tps, 10.0)},
        }},
        {"last", {
            {"decode_tps", round_finite(last_decode_tps, 100.0)},
            {"prefill_tps", round_finite(last_prefill_tps, 100.0)},
            {"prompt_tokens", last_prompt_tokens},
            {"cached_tokens", last_cached_tokens},
            {"gen_tokens", last_gen_tokens},
            {"prefill_s", round_finite(last_prefill_s, 10000.0)},
            {"gen_s", round_finite(last_gen_s, 10000.0)},
            {"cache_mode", last_cache_mode},
            {"finish_reason", last_finish_reason},
        }},
        {"best", {
            {"decode_tps", round_finite(best_decode_tps, 100.0)},
            {"prefill_tps", round_finite(best_prefill_tps, 100.0)},
        }},
        {"totals", {
            {"requests", total_requests},
            {"prompt_tokens", total_prompt_tokens},
            {"cached_tokens", total_cached_tokens},
            {"gen_tokens", total_gen_tokens},
            {"prefill_s", round_finite(total_prefill_s, 10000.0)},
            {"gen_s", round_finite(total_gen_s, 10000.0)},
            {"avg_decode_tps", round_finite(avg_decode, 100.0)},
            {"cache_hit_pct", round_finite(cache_pct, 100.0)},
        }},
        {"decode_hist", std::move(j_decode_hist)},
        {"prefill_hist", std::move(j_prefill_hist)},
        {"requests", std::move(j_reqs)},
        {"tiers", {
            {"n_managed", n_managed},
            {"vram_slots", vram_slots},
            {"ram_slots", ram_slots},
            {"ssd_slots", ssd_slots},
            {"vram_hits", vram_hits},
            {"ram_hits", ram_hits},
            {"misses", misses},
            {"vram_hit_pct", round_finite(vram_hit_pct, 100.0)},
            {"ram_hit_pct", round_finite(ram_hit_pct, 100.0)},
            {"ssd_hit_pct", round_finite(ssd_hit_pct, 100.0)},
            {"promotions", promotions},
            {"evictions", evictions},
            {"pf_used_ready", pf_used_ready},
            {"pf_used_inflight", pf_used_inflight},
            {"ram_arena_gb", round_finite(ram_arena_gb, 100.0)},
            {"vram_dense_gb", round_finite(vram_dense_gb, 100.0)},
            {"vram_slab_gb", round_finite(vram_slab_gb, 100.0)},
            {"kv_gb", round_finite(kv_gb, 1000.0)},
            {"vram_used_gb", round_finite(vram_used_gb, 100.0)},
            {"vram_free_gb", round_finite(vram_free_gb, 100.0)},
            {"vram_total_gb", round_finite(vram_total_gb, 100.0)},
            {"cpu_threads", cpu_threads},
            {"cpu_kernel", cpu_kernel},
            {"expfile_active", expfile_active},
            {"expfile2_active", expfile2_active},
            {"expfile_status", expfile_status},
            {"expfile2_status", expfile2_status},
        }},
        {"strata", {
            {"layers", n_moe},
            {"cols", cells_per_layer},
            {"per_cell", experts_per_cell},
            {"per_layer", experts_per_layer},
            {"vram", strata_vram},
            {"ram", strata_ram},
            {"heat", strata_heat},
        }},
        {"cache", {
            {"live_tokens", live_tokens},
            {"max_ctx", ctx_max},
            {"ctx_used_pct", round_finite(ctx_used_pct, 100.0)},
            {"last_mode", last_cache_mode},
            {"last_miss_reason", last_miss_reason},
            {"trie_nodes", trie_nodes},
            {"disk_entries", disk_entries},
            {"disk_used_mb", round_finite(disk_used_mb, 10.0)},
            {"disk_max_gb", round_finite(disk_max_gb, 10.0)},
            {"disk_used_pct", round_finite(disk_used_pct, 100.0)},
            {"disk_hits", disk_hits},
            {"checkpoints", std::move(j_ckpts)},
        }},
        {"vision", {
            {"enabled", vision_enabled},
            {"kernel", vision_kernel},
            {"threads", vision_threads},
            {"layers", vision_layers},
            {"live_layer", live_vision_layer},
            {"cache_entries", vision_cache_entries},
            {"encoded_total", vision_encoded_total},
            {"last_ms", round_finite(vision_last_ms, 10.0)},
        }},
        {"guardrails", {
            {"ram_limit_gib", round_finite(ram_limit_gib, 10.0)},
            {"ram_used_pct", round_finite(ram_used_pct, 10.0)},
            {"ram_hard_gib", round_finite(ram_hard_gib, 10.0)},
            {"ram_soft_gib", round_finite(ram_soft_gib, 10.0)},
            {"ram_avail_gib", round_finite(ram_avail_gib, 100.0)},
            {"vram_hard_mb", round_finite(vram_hard_mb, 10.0)},
            {"vram_soft_mb", round_finite(vram_soft_mb, 10.0)},
            {"cpu_hard_pct", cpu_hard_pct},
            {"cpu_soft_pct", cpu_soft_pct},
            {"cpu_used_pct", round_finite(cpu_used_pct, 10.0)},
            {"phys_cores_used", phys_cores_used},
            {"phys_cores_total", phys_cores_total},
        }},
        {"logs", std::move(j_logs)},
    };
    return dump_safe(j);
}

std::string Telemetry::to_health_json() {
    std::lock_guard<std::mutex> lk(mu);
    nljson j = {
        {"status", "ok"},
        {"version", build_version()},
        {"state", state},
        {"model", model_name},
        {"vision", vision_enabled},
        {"vram_slots", vram_slots},
        {"ram_slots", ram_slots},
        {"vram_hits", vram_hits},
        {"ram_hits", ram_hits},
        {"misses", misses},
    };
    return dump_safe(j);
}

std::string Telemetry::to_logs_json() {
    std::lock_guard<std::mutex> lk(mu);
    nljson arr = nljson::array();
    for (const auto& l : logs) arr.push_back(l);
    return dump_safe({{"logs", std::move(arr)}});
}

} // namespace nc
