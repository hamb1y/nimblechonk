// telemetry.h — Thread-safe live telemetry snapshot and logging ring buffer for NimbleChonk.
#pragma once

#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "common/base.h"

namespace nc {

std::string json_escape(std::string_view s);
std::string now_hms();

struct RequestRecord {
    std::string id;
    std::string time_str;
    std::string endpoint;
    int prompt_tok = 0;
    int cached_tok = 0;
    int gen_tok = 0;
    double decode_tps = 0.0;
    double prefill_tps = 0.0;
    double prefill_s = 0.0;
    double duration_s = 0.0;
    std::string finish_reason;
    std::string cache_mode;
};

struct CkptInfo {
    int pos = 0;
    u64 hits = 0;
    std::string label;
    double mb = 0.0;
};

struct Telemetry {
    std::mutex mu;
    std::chrono::steady_clock::time_point start_time = std::chrono::steady_clock::now();

    std::string state = "ready"; // "ready", "encoding_image", "prefilling", "generating"
    std::string model_name = "mistral-5-nano-heretic-mxfp4";
    std::string device_name;
    std::string gpu_arch;
    std::string cpu_kernel;
    int cpu_threads = 0;
    int ctx_max = 262144;
    int port = 4001;
    bool expfile_active = false;
    bool expfile2_active = false;
    std::string expfile_status;
    std::string expfile2_status;

    std::string active_req_id;
    std::atomic<int> queued_count{0};

    double live_decode_tps = 0.0;
    int live_gen_tokens = 0;
    double live_gen_s = 0.0;
    int live_prefill_done = 0;
    int live_prefill_total = 0;
    double live_prefill_s = 0.0;
    double live_prefill_tps = 0.0;

    double last_decode_tps = 0.0;
    double last_prefill_tps = 0.0;
    int last_prompt_tokens = 0;
    int last_cached_tokens = 0;
    int last_gen_tokens = 0;
    double last_prefill_s = 0.0;
    double last_gen_s = 0.0;
    std::string last_cache_mode = "cold-reset";
    std::string last_finish_reason;

    double best_decode_tps = 0.0;
    double best_prefill_tps = 0.0;

    u64 total_requests = 0;
    u64 total_prompt_tokens = 0;
    u64 total_cached_tokens = 0;
    u64 total_gen_tokens = 0;
    double total_prefill_s = 0.0;
    double total_gen_s = 0.0;

    std::deque<double> decode_hist;        // capped at 60
    std::deque<double> prefill_hist;       // capped at 60
    std::deque<RequestRecord> recent_reqs; // capped at 30, newest first

    // Expert strata matrix (n_moe x 16 cells, flat arrays)
    int n_moe = 0;
    int cells_per_layer = 16;
    int experts_per_cell = 32;
    int experts_per_layer = 0;
    int n_managed = 0;
    std::vector<int> strata_vram;
    std::vector<int> strata_ram;
    std::vector<int> strata_heat; // 0..100

    // Tier summary
    int vram_slots = 0;
    int ram_slots = 0;
    int ssd_slots = 0;
    u64 vram_hits = 0;
    u64 ram_hits = 0;
    u64 misses = 0;
    u64 promotions = 0;
    u64 evictions = 0;
    u64 pf_used_ready = 0;
    u64 pf_used_inflight = 0;
    double ram_arena_gb = 0.0;
    double vram_dense_gb = 0.0;
    double vram_slab_gb = 0.0;
    double kv_gb = 0.0;
    double vram_free_gb = 0.0;
    double vram_total_gb = 0.0;

    // Radix cache snapshot
    int live_tokens = 0;
    size_t trie_nodes = 0;
    std::string last_miss_reason;
    std::vector<CkptInfo> checkpoints;
    size_t disk_entries = 0;
    double disk_used_mb = 0.0;
    double disk_max_gb = 8.0;
    u64 disk_hits = 0;

    // CPU Vision telemetry
    bool vision_enabled = false;
    std::string vision_kernel;
    int vision_threads = 0;
    int vision_layers = 0;
    int live_vision_layer = 0;
    size_t vision_cache_entries = 0;
    u64 vision_encoded_total = 0;
    double vision_last_ms = 0.0;

    // Resource guardrails (hard + soft caps, physical core accounting)
    double ram_limit_gib = 24.0;
    double ram_hard_gib = 3.0;
    double ram_soft_gib = 4.0;
    double ram_avail_gib = 0.0;
    double vram_hard_mb = 300.0;
    double vram_soft_mb = 512.0;
    int cpu_hard_pct = 90;
    int cpu_soft_pct = 80;
    int phys_cores_used = 0;
    int phys_cores_total = 0;

    // Log ring buffer (last 200 lines)
    std::deque<std::string> logs;

    void append_log(const std::string& line);
    void record_request(const std::string& cid, const char* endpoint,
                        int n_prompt, int n_cached, int n_gen,
                        double t_prefill, double t_gen,
                        const std::string& finish_reason, const std::string& cache_mode);
    std::string to_metrics_json();
    std::string to_health_json();
    std::string to_logs_json();
};

extern std::atomic<Telemetry*> g_tele;
void server_log(const char* fmt, ...);

} // namespace nc
