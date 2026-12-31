// runtime.cpp — Core Runtime lifecycle, guardrails, telemetry snapshot, vision cache, and inference loops.
#include "api/runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "api/http_proto.h"
#include "gpu/dispatch.h"
#include "gpu/policy.h"
#include "gpu/backend.h"
#include "gpu/kernels/expert.h"
#include "gpu/kernels/linear.h"
#include "load/json.h"
#include "platform/cpu.h"
#include "platform/fs.h"
#include "platform/io.h"
#include "platform/mem.h"

namespace nc {

void Runtime::init(const NimbleConfig& cfg, const std::string& exe_dir, const std::string& root_dir,
                   std::atomic<bool>* stop_flag_in) {
    stop_flag = stop_flag_in;

    // Platform io_uring CQE reaper RT knob (reaper is always pinned to spare core 0)
    plat::set_rt_io_thread(cfg.platform.rt_io_thread);

    // Guardrail parameters
    ram_limit_gib = cfg.memory.ram_limit_gib;
    ram_reserve_hard_gib = std::max(0.5, cfg.memory.ram_reserve_hard_gib);
    ram_reserve_soft_gib = std::max(ram_reserve_hard_gib, cfg.memory.ram_reserve_soft_gib);
    vram_reserve_hard_mb = std::max(0.0, cfg.memory.vram_reserve_hard_mb);
    vram_reserve_soft_mb = std::max(vram_reserve_hard_mb, cfg.memory.vram_reserve_soft_mb);
    kv_window = std::max(0, cfg.memory.kv_window);
    kv_sink = std::max(0, cfg.memory.kv_sink);
    cpu_hard_cap_pct = std::clamp(cfg.core.cpu_hard_cap_pct, 10, 100);
    cpu_soft_cap_pct = std::clamp(cfg.core.cpu_soft_cap_pct, 10, cpu_hard_cap_pct);

    radix.opts.enabled = cfg.radix.enabled;
    radix.opts.msg_continue = cfg.radix.msg_continue;
    radix.opts.max_checkpoints = cfg.radix.max_checkpoints;
    radix.opts.min_checkpoint_tokens = cfg.radix.min_checkpoint_tokens;
    radix.opts.checkpoint_stride = cfg.radix.checkpoint_stride;
    radix.opts.disk_spillover = cfg.radix.disk_spillover;
    radix.opts.disk_cache_dir = cfg.radix.disk_cache_dir;
    radix.opts.disk_cache_max_gb = cfg.radix.disk_cache_max_gb;
    radix.opts.disk_min_tokens = cfg.radix.disk_min_tokens;

    std::string ckpt_dir = expand_yaml_string(cfg.model.checkpoint);
    if (ckpt_dir.empty()) ckpt_dir = env_utf8("NC_CKPT");
    if (ckpt_dir.empty()) die("specify model.checkpoint in YAML or --ckpt DIR (or NC_CKPT)");

    plat::create_directory(root_dir + "/data");

    // Kernel cache
    std::string kcache = cfg.tiering.kernel_cache;
    if (kcache != "driver" && !kcache.empty()) {
        gpu::set_kernel_cache({resolve_path(root_dir, kcache)}, 512ull << 20);
    }

    // Open checkpoint & tokenizer
    ck = Checkpoint::open(ckpt_dir);
    std::string tok_path = ckpt_dir + "/tekken.json";
    if (!file_exists(tok_path)) die("tekken.json not found in %s", ckpt_dir.c_str());
    tok = Tekken::load(tok_path);
    eos_id = tok.eos >= 0 ? tok.eos : 2;

    // Initialize Tier 3.5 NVMe Radix spillover cache directory & index
    if (radix.opts.enabled && radix.opts.disk_spillover) {
        radix.init_disk(resolve_path(root_dir, radix.opts.disk_cache_dir), &ck);
    }

    // 12-bit BF16 dense weight packing
    gpu::linear_set_pack12(cfg.core.pack12);
    gpu::linear_tune.ffn_cols = gpu::early_tune.pair_pipe = cfg.core.ffn_cols;
    gpu::linear_tune.ffn1_w2pre = false;
    gpu::linear_tune.p12_l2pre = false;
    gpu::experty_tune = {32, 4, 4, 4, 0, 0};

    const ModelConfig& c = ck.cfg;
    const size_t rec = c.n_moe > 0 ? expert_bytes(c) : 1;
    const size_t n_exp = (size_t)c.n_moe * (size_t)c.n_experts;

    eo.max_ctx = cfg.memory.max_ctx;
    eo.kv_fp8 = cfg.memory.kv_fp8;
    eo.kv_host_kv = cfg.memory.kv_host_kv;
    eo.iq_fp8 = cfg.memory.iq_fp8;
    eo.kv_grow = cfg.memory.kv_grow;
    double soft_mb = vram_reserve_soft_mb;
    double headroom_mb = cfg.core.headroom_mb >= 0.0 ? cfg.core.headroom_mb : soft_mb;
    eo.vram_floor = (size_t)(vram_reserve_hard_mb * 1048576.0);
    eo.vram_reserve = (size_t)(soft_mb * 1048576.0);
    eo.vram_headroom = (size_t)(headroom_mb * 1048576.0);
    eo.handover_bytes = (size_t)(cfg.core.handover_mb * 1048576.0);
    eo.slab_chunk_slots = cfg.core.slab_chunk;
    eo.vram_slots = -1;
    if (cfg.memory.vram_gb > 0.0) {
        eo.vram_slots_max = (int)std::min<double>((double)n_exp, std::max(0.0, cfg.memory.vram_gb * 1e9 / (double)rec));
    }
    gpu::configure_engine(eo, cfg.core.gpu_experts, cfg.core.graphs);

    eo.verbose = !cfg.core.quiet;
    eo.sched = 1;
    eo.fuse = true;
    eo.dense_fp8 = cfg.core.dense_fp8;
    eo.gdp_nvfp4 = cfg.core.gdp_nvfp4;
    eo.head_q6 = cfg.core.head_q6;
    eo.head_fp8 = cfg.core.head_fp8;
    eo.fuse_db = cfg.core.fuse_db;
    eo.rank_sum = true;
    eo.regrow = true;
    eo.early_flush = false;
    eo.head2 = cfg.core.head2;
    eo.draft_head = use_draft_head = cfg.core.draft_head;
    bool mtp_on = cfg.core.mtp_spec;
    eo.mtp = mtp_on;
    eo.mtp_experts = cfg.core.mtp_experts;
    eo.mtp_bits = cfg.core.mtp_bits;
    eo.two_rows = mtp_on;
    mtp_spec.on = mtp_on;
    eo.ffn1 = cfg.core.ffn1;
    eo.slab_cols = true;
    eo.mix11 = true;

    eo.late_lookahead = true;
    eo.bell = cfg.core.bell;
    eo.bell_limit_us = cfg.core.bell_limit_us;
    eo.early_cpu = true;
    eo.lookahead = cfg.tiering.lookahead;
    eo.lookahead_depth = 1;
    eo.lookahead2 = -1;
    eo.emb_cache = cfg.core.emb_cache;
    eo.mix0_cache = cfg.core.mix0_cache;
    eo.host_trim = true;

    eo.warm_guess = cfg.tiering.warm_guess;
    use_gpu_sample = cfg.core.gpu_sample;
    ingest_min = cfg.core.ingest_min_tokens;

    io.gemm_order = 1;
    io.io_graded = true;
    io.host_keep_ram_gb = std::max(cfg.core.ingest_keep_ram_gb, ram_reserve_hard_gib);

    gpu::init();
    if (eo.verbose) {
        server_log("gpu kernels: %s (compiler target %s)", gpu::kernel_profile_desc().c_str(), gpu::compiler_target().c_str());
        server_log("kernel cache: %s", gpu::kernel_cache_desc().c_str());
        server_log("dense weights: 12-bit packing %s", cfg.core.pack12 ? "ON" : "off");
        server_log("vram guardrails: hard floor %.0f MiB, soft reserve %.0f MiB",
                   vram_reserve_hard_mb, vram_reserve_soft_mb);
    }

    eng.reset(new Engine(ck, eo));
    eng->load_pass_kernels(io.gemm_order);
    eo.vram_slots = eng->slab_slots();

    // Route map (prefer .ncxmodel bundled experts-guess.bin if present)
    if (eo.warm_guess > 0 && cfg.tiering.warm) {
        std::string rm = cfg.tiering.route_map;
        std::string f;
        if (rm == "auto") {
            if (file_exists(ck.dir() + "/experts-guess.bin")) f = ck.dir() + "/experts-guess.bin";
            else f = find_data_file(exe_dir, root_dir, "experts-guess.bin");
        } else if (rm != "off") {
            f = resolve_path(root_dir, rm);
        }
        std::string why;
        if (!f.empty() && !eng->load_route_map(f, &why)) {
            server_log("warning: route map %s ignored: %s", f.c_str(), why.c_str());
        } else if (eo.verbose && eng->route_map_ready()) {
            server_log("route map: %s", f.c_str());
        }
    }

    // CPU expert pool with physical-core hard + soft cap guardrails
    phys_cores_total = plat::physical_core_count();
    hard_threads = std::max(1, (int)std::floor((double)phys_cores_total * (double)cpu_hard_cap_pct / 100.0));
    soft_threads = std::max(1, std::min(hard_threads, (int)std::floor((double)phys_cores_total * (double)cpu_soft_cap_pct / 100.0)));
    int target_threads = (cfg.core.threads > 0) ? std::min(cfg.core.threads, hard_threads) : hard_threads;
    cpu.reset(new CpuExperts(c, target_threads, cfg.core.thread_placement));
    cpu->set_pool_tuning(true, false);
    phys_cores_used = cpu->active_threads();
    // Use up to 8 physical cores for prefill RAM/ncxmodel compact->canonical unpacking (cuts GPU idle time in half)
    io.host_threads = std::max(2, std::min(8, hard_threads));
    io.host_inflight = std::max(io.host_inflight, 8);
    if (eo.verbose) {
        server_log("cpu experts (%s): %s", cpu->kernel_name(), cpu->placement().c_str());
        server_log("cpu guardrails: %d / %d physical cores (%.0f%%; hard %d%%=%d, soft %d%%=%d)",
                   phys_cores_used, phys_cores_total,
                   100.0 * (double)phys_cores_used / (double)std::max(1, phys_cores_total),
                   cpu_hard_cap_pct, hard_threads, cpu_soft_cap_pct, soft_threads);
    }

    // Native CPU Pixtral vision encoder (zero VRAM usage, zero slab eviction!)
    if (vision::VisionEncoder::available(ck)) {
        vision.reset(new vision::VisionEncoder(ck, hard_threads));
        if (eo.verbose) {
            const auto& vc = vision->config();
            server_log("vision: Pixtral ViT ready on CPU (%d layers, %d-dim, patch %d, merge %dx%d, %s, %d threads, 0 MiB VRAM)",
                       vc.num_layers, vc.hidden_size, vc.patch_size, vc.spatial_merge_size, vc.spatial_merge_size,
                       vision->kernel_name(), vision->threads());
        }
    }

    // TierOptions with hard RAM ceiling (default 0 = auto: total system RAM - 4 GiB) and SOFT OS MemAvailable reserve.
    plat::SystemMemory ms{};
    plat::query_system_memory(&ms);
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const double total_ram_gib = (double)ms.total_phys / gib;
    const double eff_ram_limit_gib = (ram_limit_gib > 0.0)
                                         ? ram_limit_gib
                                         : std::max(0.0, total_ram_gib - ram_reserve_soft_gib);
    ram_limit_gib = eff_ram_limit_gib;
    const double rest = (double)(n_exp - (size_t)eo.vram_slots) * (double)rec;
    const double extra_host_kv_gib = gpu::host_kv_reserve_gib(*eng, eo);
    const double avail_ram = std::max(0.0, (double)ms.avail_phys - (ram_reserve_soft_gib + extra_host_kv_gib) * gib);
    const double cap_ram = std::max(0.0, (eff_ram_limit_gib - extra_host_kv_gib) * gib);
    double ram = std::min(cap_ram, avail_ram);
    ram -= (double)std::max(0, std::min(eo.emb_cache, c.vocab) - 5120) * (double)c.dim * 2.0;
    ram = std::max(0.0, ram);

    to.ram_bytes = (size_t)std::min(rest, ram);
    to.vram_slots = eo.vram_slots;
    to.usage_path = resolve_path(root_dir, cfg.tiering.usage_path);
    to.n_moe = 0;
    to.lock_memory = cfg.memory.lock_memory;
#ifdef __linux__
    to.elastic_ram = true; // MADV_DONTNEED leaves the range mapped for demand refill.
#endif
    to.half_life_tokens = cfg.tiering.half_life_tokens;
    to.warm = cfg.tiering.warm;
    to.promote_stream = true;
    to.ram_classes = cfg.tiering.ram_classes;
    to.promote_margin = (f32)cfg.tiering.promote_margin;
    to.demote_keep = (cfg.tiering.demote == "ram");
    to.place_by_conv = (cfg.tiering.place_by == "conv");
    to.evict_by_use = (cfg.tiering.evict_by == "use");
    to.miss_split = cfg.tiering.miss_split;
    to.miss_split_all = true;
    to.expfile2_vram = true;
    to.max_rows = eng->options().step_rows();
    to.verbose = eo.verbose;

    if (cfg.tiering.topics != "off") {
        if (cfg.tiering.topics == "auto") {
            to.topics_path = file_exists(ck.dir() + "/experts-topics.bin")
                                 ? (ck.dir() + "/experts-topics.bin")
                                 : find_data_file(exe_dir, root_dir, "experts-topics.bin");
        } else {
            to.topics_path = resolve_path(root_dir, cfg.tiering.topics);
        }
        if (cfg.tiering.topics_any_ident && plat::get_env("NC_TOPICS_ANY_IDENT").empty()) {
            plat::set_env("NC_TOPICS_ANY_IDENT", "1");
        }
    }
    if (ck.is_ncxmodel) {
        to.expfile2_path = ck.ncx_expfile2_path;
        if (eo.verbose) {
            server_log("ncxmodel: using self-contained NimbleChonkXModel bundle (%s)", ck.dir().c_str());
        }
    } else if (cfg.tiering.expfile2 != "off") {
        std::string p2 = (cfg.tiering.expfile2 == "auto")
                             ? find_data_file(exe_dir, root_dir, "experts2.ncx")
                             : resolve_path(root_dir, cfg.tiering.expfile2);
        if (!p2.empty() && cpu->fast() && cpu->threads() >= 3) {
            to.expfile2_path = p2;
        }
    }

    if (eo.verbose) {
        size_t ram_exp = to.ram_bytes / rec;
        size_t ssd_exp = n_exp - (size_t)eo.vram_slots - std::min(n_exp - (size_t)eo.vram_slots, ram_exp);
        server_log("tiers: %zu experts (%.2f MB ea): %d VRAM (%.2f GB), %.2f GiB RAM (%zu experts, %.1f GiB avail, cap %.1f GiB), %zu SSD",
                   n_exp, (double)rec / 1e6, eo.vram_slots, (double)eo.vram_slots * (double)rec / 1e9,
                   (double)to.ram_bytes / gib, ram_exp, (double)ms.avail_phys / gib,
                   eff_ram_limit_gib, ssd_exp);
    }

    tiers.reset(new Tiers(ck, eng->slab(), *cpu, to));
    tiers->load_initial();
    if (eo.lookahead > 0 && (size_t)tiers->n_vram_slots() + (size_t)tiers->n_ram_slots() >= n_exp) {
        eng->set_lookahead(false);
    }

    tpo.rebalance_every = 1;
    tpo.rebalance_async = true;
    tpo.rebalance_moves = cfg.tiering.rebalance_moves;
    tpo.rebalance_moves_starved = cfg.tiering.rebalance_moves_starved;
    tpo.rebalance_starved_loads = cfg.tiering.rebalance_starved_loads;
    tpo.promote_tail = true;
    tpo.read_back = 2;
    tpo.lookahead_off_loads = cfg.tiering.lookahead_min_loads;
    tpo.lookahead_on_loads = cfg.tiering.lookahead_min_loads + 2.0;
    tpo.heat_mode = IngestHeat::automatic;
    tpo.heat_auto_tokens = ((double)to.ram_bytes < 19.0 * gib) ? 0 : 16384;
    tpo.heat_alpha = 0.75;
    tpo.ingest_refill = IngestRefill::after;
    tpo.ingest_vacate_drop = true;
    tpo.verbose = eo.verbose;

    tprov.reset(new TierProvider(*tiers, tpo));
    eng->set_provider(tprov.get());
    eng->set_vram_grow([this](int n) { return tprov->grow_vram(n); });
    eng->set_vram_vacate([this](int keep) { return tprov->vacate_vram(keep); });
    eng->ensure_free();

    // Warm-up token
    Timer tw;
    eng->step_cands(tok.bos >= 0 ? tok.bos : 1, 0.0f);
    if (use_draft_head) eng->draft_warm();
    eng->pair_warm();
    eng->mtp_warm();
    if (mtp_spec.on && (!eng->mtp_ready() || !eng->pair_ready())) {
        server_log("warning: mtp-spec unavailable, falling back to draft-head");
        mtp_spec.on = false;
    }
    tiers->conversation_abort();
    eng->reset();
    eng->ensure_free();
    eng->reset_stats();
    tiers->reset_stats();
    eng->finish_pass_kernels();
    if (eo.verbose) {
        server_log("warm-up done in %.2f s; %.2f GB VRAM free; %d VRAM slots",
                   tw.sec(), (double)gpu::mem_free() / 1e9, eng->slab_slots());
    }
}

void Runtime::balance_ram() {
    if (!to.elastic_ram || !tiers) return;
    const double avail = plat::mem_available_gib();
    if (avail <= 0) return;
    // Leave a gap between releasing and growing. Regrow on demand rather
    // than blocking the next token on a bulk read of every evicted expert.
    double delta = 0;
    if (avail < ram_reserve_hard_gib) delta = avail - ram_reserve_soft_gib;
    else if (avail > ram_reserve_soft_gib + 0.5) delta = 0.25;
    const int changed = tiers->adjust_ram((i64)(delta * 1073741824.0));
    if (changed && eo.verbose)
        server_log("RAM: %.2f GiB available, %+d expert slots, %d active", avail, changed, tiers->n_ram_slots());
}

void Runtime::enforce_resource_guardrails() {
    balance_ram();
    // 1. RAM Hard + Soft Guardrails (checked via /proc/meminfo MemAvailable on engine thread)
    const double avail_gib = plat::mem_available_gib();
    if (avail_gib > 0.0) {
        if (avail_gib < ram_reserve_hard_gib) {
            size_t ev = radix.evict_ram_checkpoints(0, /*keep_root_only=*/true);
            if (ev > 0) {
                server_log("guardrail [RAM HARD]: MemAvailable=%.2f GiB < %.1f GiB floor — evicted %zu non-root RAM checkpoints",
                           avail_gib, ram_reserve_hard_gib, ev);
            }
        } else if (avail_gib < ram_reserve_soft_gib && radix.stateful_node_count() > 1) {
            std::string spill_note;
            if (eng && radix.opts.disk_spillover) {
                radix.spill_live_to_disk(*eng, &spill_note);
            }
            size_t ev = radix.evict_ram_checkpoints(1, /*keep_root_only=*/false);
            if (ev > 0) {
                server_log("guardrail [RAM SOFT]: MemAvailable=%.2f GiB < %.1f GiB target — evicted %zu RAM checkpoints%s%s",
                           avail_gib, ram_reserve_soft_gib, ev,
                           spill_note.empty() ? "" : " (", spill_note.empty() ? "" : (spill_note + ")").c_str());
            }
        }
    }

    // Scale the worker pool against the platform load estimate.
    if (cpu && soft_threads < hard_threads) {
        const double load1 = plat::loadavg_1m();
        const double soft_thresh = (double)phys_cores_total * ((double)cpu_soft_cap_pct / 100.0);
        const int cur = cpu->active_threads();
        if (load1 > soft_thresh) {
            if (cur != soft_threads) {
                cpu->set_active_threads(soft_threads);
                phys_cores_used = cpu->active_threads();
                server_log("guardrail [CPU SOFT]: loadavg=%.2f > %.1f — throttling workers to %d / %d physical cores",
                           load1, soft_thresh, phys_cores_used, phys_cores_total);
            }
            plat::yield_thread();
        } else if (cur != hard_threads) {
            cpu->set_active_threads(hard_threads);
            phys_cores_used = cpu->active_threads();
            server_log("guardrail [CPU]: loadavg=%.2f — restoring workers to %d / %d physical cores",
                       load1, phys_cores_used, phys_cores_total);
        }
    }

    // 3. GPU VRAM hard floor
    if (eng && eo.vram_floor > 0) {
        eng->keep_floor();
    }
}

bool Runtime::maybe_compact_kv_window() {
    if (!eng || kv_window <= 0 || eng->pos() < kv_window) return false;
    const int old_pos = eng->pos();
    const int sink = std::clamp(kv_sink, 0, kv_window / 2);
    const int new_pos = eng->compact_kv_window(kv_window, sink);
    if (new_pos >= old_pos) return false;
    const int keep_tail = new_pos - sink;
    if ((int)radix.kv_ids.size() == old_pos && keep_tail > 0) {
        std::vector<int> compacted;
        compacted.reserve((size_t)new_pos);
        compacted.insert(compacted.end(), radix.kv_ids.begin(), radix.kv_ids.begin() + sink);
        compacted.insert(compacted.end(), radix.kv_ids.end() - keep_tail, radix.kv_ids.end());
        radix.kv_ids.swap(compacted);
    } else if ((int)radix.kv_ids.size() > new_pos) {
        radix.kv_ids.resize((size_t)new_pos);
    }
    radix.on_kv_compacted(sink);
    if (eo.verbose) {
        server_log("kv-window: compacted KV cache %d -> %d tokens (sink=%d, tail=%d; 45 GDP recurrent states preserved)",
                   old_pos, new_pos, sink, keep_tail);
    }
    return true;
}

void Runtime::save_usage() {
    if (tiers) tiers->save_usage(false);
}

void Runtime::clear_kv_and_ckpts() {
    radix.clear(eng.get());
}

void Runtime::update_telemetry(Telemetry& tele) {
    if (!eng || !tiers) return;
    const int n_moe = ck.cfg.n_moe;
    const int per_layer = ck.cfg.n_experts;
    const int cols = 16;
    const int per_cell = std::max(1, (per_layer + cols - 1) / cols);
    const int n_cells = n_moe * cols;
    const int n_man = tiers->n_managed();

    std::vector<int> sv(n_cells, 0), sr(n_cells, 0), sh(n_cells, 0);
    std::vector<f32> cell_heat(n_cells, 0.0f);
    f32 max_h = 0.0f;
    for (int l = 0; l < n_moe; ++l) {
        for (int e = 0; e < per_layer; ++e) {
            int g = l * per_layer + e;
            if (g >= n_man) break;
            int b = std::min(cols - 1, e / per_cell);
            int idx = l * cols + b;
            auto t = tiers->tier_of(g);
            if (t == Tiers::VRAM) sv[idx]++;
            else if (t == Tiers::RAM) sr[idx]++;
            f32 h = tiers->heat_of(g);
            if (h > 0.0f) cell_heat[idx] += h;
        }
    }
    for (int i = 0; i < n_cells; ++i) {
        if (cell_heat[i] > max_h) max_h = cell_heat[i];
    }
    if (max_h > 0.0f) {
        for (int i = 0; i < n_cells; ++i) {
            double norm = (double)cell_heat[i] / (double)max_h;
            int v = (int)std::lround(100.0 * std::pow(std::clamp(norm, 0.0, 1.0), 0.65));
            sh[i] = std::clamp(v, 0, 100);
        }
    }

    auto st = tiers->stats();
    const int vslots = tiers->n_vram_slots();
    const int rslots = tiers->n_ram_slots();
    const int sslots = std::max(0, n_man - vslots - rslots);
    const double gib = 1024.0 * 1024.0 * 1024.0;
    double vfree = (double)gpu::mem_free() / gib;
    double vtot = (double)gpu::mem_total() / gib;
    double vdense = (double)eng->vram_dense_bytes() / gib;
    double vslab = (double)eng->vram_slab_bytes() / gib;
    double kvb = (double)eng->kv_bytes_committed() / gib;
    double r_arena = (double)to.ram_bytes / gib;

    auto rsnaps = radix.snapshot();
    std::vector<CkptInfo> cks;
    cks.reserve(rsnaps.size());
    for (auto& rc : rsnaps) {
        cks.push_back({rc.pos, rc.hits, std::move(rc.label), rc.mb});
    }

    std::lock_guard<std::mutex> lk(tele.mu);
    tele.device_name = gpu::device_name() ? gpu::device_name() : "GPU";
    tele.gpu_arch = gpu::kernel_profile_desc();
    tele.cpu_kernel = cpu ? cpu->kernel_name() : "";
    tele.cpu_threads = cpu ? cpu->threads() : 0;
    tele.ctx_max = eo.max_ctx;
    tele.expfile_active = false;
    tele.expfile2_active = tiers->expfile2_active();
    tele.expfile_status.clear();
    tele.expfile2_status = tiers->expfile2_status();

    tele.n_moe = n_moe;
    tele.cells_per_layer = cols;
    tele.experts_per_cell = per_cell;
    tele.experts_per_layer = per_layer;
    tele.n_managed = n_man;
    tele.strata_vram = std::move(sv);
    tele.strata_ram = std::move(sr);
    tele.strata_heat = std::move(sh);

    tele.vram_slots = vslots;
    tele.ram_slots = rslots;
    tele.ssd_slots = sslots;
    tele.vram_hits = st.hits_vram;
    tele.ram_hits = st.hits_ram;
    tele.misses = st.misses;
    tele.promotions = st.promotions;
    tele.evictions = st.evictions;
    tele.pf_used_ready = st.pf_used_ready;
    tele.pf_used_inflight = st.pf_used_inflight;
    tele.ram_arena_gb = r_arena;
    tele.vram_dense_gb = vdense;
    tele.vram_slab_gb = vslab;
    tele.kv_gb = kvb;
    tele.vram_free_gb = vfree;
    tele.vram_total_gb = vtot;

    tele.live_tokens = (int)radix.kv_ids.size();
    tele.trie_nodes = radix.trie_node_count();
    tele.last_cache_mode = radix.last_mode;
    tele.last_miss_reason = radix.last_miss_reason();
    tele.checkpoints = std::move(cks);
    tele.disk_entries = radix.disk_entry_count();
    tele.disk_used_mb = radix.disk_used_mb();
    tele.disk_max_gb = radix.opts.disk_cache_max_gb;
    tele.disk_hits = radix.disk_hits();

    tele.vision_enabled = (vision != nullptr);
    tele.vision_kernel = vision ? vision->kernel_name() : "";
    tele.vision_threads = vision ? vision->threads() : 0;
    tele.vision_layers = vision ? vision->config().num_layers : 0;
    tele.vision_cache_entries = vision_cache.size();
    tele.vision_encoded_total = vision_encoded_total;
    tele.vision_last_ms = vision_last_ms;

    tele.ram_limit_gib = ram_limit_gib;
    tele.ram_hard_gib = ram_reserve_hard_gib;
    tele.ram_soft_gib = ram_reserve_soft_gib;
    tele.ram_avail_gib = plat::mem_available_gib();
    tele.vram_hard_mb = vram_reserve_hard_mb;
    tele.vram_soft_mb = vram_reserve_soft_mb;
    tele.cpu_hard_pct = cpu_hard_cap_pct;
    tele.cpu_soft_pct = cpu_soft_cap_pct;
    tele.phys_cores_used = cpu ? cpu->active_threads() : phys_cores_used;
    tele.phys_cores_total = phys_cores_total;
}

std::string Runtime::tier_summary(const Tiers::Stats& a, const Tiers::Stats& b, int n_gen) {
    u64 vh = b.hits_vram - a.hits_vram;
    u64 rh = b.hits_ram - a.hits_ram;
    u64 mi = (b.misses - a.misses) + (b.pf_used_inflight - a.pf_used_inflight);
    u64 tot = vh + rh + mi;
    if (tot == 0) return "no routed experts";
    double vp = 100.0 * vh / tot, rp = 100.0 * rh / tot, sp = 100.0 * mi / tot;
    double mpt = n_gen > 0 ? (double)mi / n_gen : 0.0;
    char buf[256];
    snprintf(buf, sizeof(buf), "VRAM %.1f%% | RAM %.1f%% | SSD %.1f%% (%.2f misses/tok, %llu misses)",
             vp, rp, sp, mpt, (unsigned long long)mi);
    return buf;
}

std::shared_ptr<vision::EncodedImage> Runtime::encode_image_cached(const ContentPart& part, std::string& err,
                                                                   Telemetry* tele,
                                                                   const std::function<bool()>& is_cancelled,
                                                                   const std::function<void(int, int)>& on_layer) {
    if (!vision) {
        err = "vision encoder not loaded (add vision.safetensors via tools/ncx_fetch_vision.py)";
        return nullptr;
    }
    for (auto& e : vision_cache) {
        if (e.hash == part.hash && e.img) {
            e.last_used = ++vision_cache_clock;
            return e.img;
        }
    }
    if (tele) {
        std::lock_guard<std::mutex> lk(tele->mu);
        tele->state = "encoding_image";
        tele->live_vision_layer = 0;
        tele->vision_layers = vision->config().num_layers;
    }
    auto enc = std::make_shared<vision::EncodedImage>();
    auto layer_cb = [&](int done, int total) {
        if (tele) {
            std::lock_guard<std::mutex> lk(tele->mu);
            tele->live_vision_layer = done;
            tele->vision_layers = total;
        }
        if (on_layer) on_layer(done, total);
    };
    if (!vision->encode_bytes(part.image.data(), part.image.size(), *enc, &err, is_cancelled, layer_cb)) {
        return nullptr;
    }
    vision_encoded_total++;
    vision_last_ms = enc->encode_ms;
    if (tele) {
        std::lock_guard<std::mutex> lk(tele->mu);
        tele->vision_encoded_total = vision_encoded_total;
        tele->vision_last_ms = vision_last_ms;
        tele->vision_cache_entries = std::min<size_t>(8, vision_cache.size() + 1);
    }
    if (eo.verbose) {
        server_log("vision [CPU %s]: encoded %dx%d -> %d img tokens (decode %.1f ms, prep %.1f ms, ViT %.0f ms, 0 MiB VRAM)",
                   vision->kernel_name(), enc->merged_w * vision->config().patch_size * vision->config().spatial_merge_size,
                   enc->merged_h * vision->config().patch_size * vision->config().spatial_merge_size,
                   enc->num_tokens(), enc->decode_ms, enc->preprocess_ms, enc->encode_ms);
    }
    if (vision_cache.size() >= 8) {
        auto victim = std::min_element(vision_cache.begin(), vision_cache.end(),
                                       [](const VisionCacheEntry& a, const VisionCacheEntry& b) { return a.last_used < b.last_used; });
        vision_cache.erase(victim);
    }
    vision_cache.push_back({part.hash, ++vision_cache_clock, enc});
    return enc;
}

RunResult Runtime::run_with_prefix(const std::vector<int>& ids, size_t common, const std::string& cache_mode,
                                   const SamplerParams& sp, int max_new, bool save_ckpt,
                                   Telemetry* tele, const std::function<bool(int)>& on_token,
                                   const std::function<void(int, int)>& on_prefill_progress,
                                   const std::function<bool()>& is_cancelled,
                                   size_t sys_anchor,
                                   const f32* const* embed_override,
                                   const std::function<void(int)>& on_prompt_checkpoint) {
    RunResult res;
    res.n_prompt = (int)ids.size();
    res.n_cached = (int)common;
    res.cache_mode = cache_mode;
    radix.last_mode = cache_mode;
    if (ids.empty()) return res;

    std::vector<int> feed(ids.begin() + (ptrdiff_t)common, ids.end());
    if (ids.size() >= (size_t)eng->options().max_ctx ||
        eng->pos() + (int)feed.size() >= eng->options().max_ctx) {
        res.finish_reason = "length";
        res.error = "prompt length (" + std::to_string(ids.size()) +
                    " tokens) exceeds max_context_length (" + std::to_string(eng->options().max_ctx) + ")";
        res.error_code = "context_length_exceeded";
        return res;
    }

    if (tele) {
        std::lock_guard<std::mutex> lk(tele->mu);
        tele->state = "prefilling";
        tele->live_gen_tokens = 0;
        tele->live_gen_s = 0.0;
        tele->live_decode_tps = 0.0;
        tele->live_prefill_done = 0;
        tele->live_prefill_total = (int)feed.size();
        tele->live_prefill_s = 0.0;
        tele->live_prefill_tps = 0.0;
    }

    Sampler smp(sp);
    f32 delta = 0.0f;
    const bool gs = use_gpu_sample && smp.cand_delta(&delta);
    const int vocab = eng->cfg().vocab;

    res.t0 = tiers->stats();
    Timer tp;

    size_t first = 0;
    auto prefill_chunk = [&](size_t begin_idx, size_t end_idx) -> bool {
        if (end_idx <= begin_idx) return true;
        int n_chunk = (int)(end_idx - begin_idx);
        auto emit_prog = [&](int done_in_chunk, int /*tot_in_chunk*/) {
            int done_total = (int)begin_idx + done_in_chunk;
            int grand_total = (int)feed.size();
            if (tele) {
                double dt = tp.sec();
                double ptps = (dt > 0.05 && done_total > 0) ? (double)done_total / dt : 0.0;
                std::lock_guard<std::mutex> lk(tele->mu);
                tele->live_prefill_done = done_total;
                tele->live_prefill_total = grand_total;
                tele->live_prefill_s = dt;
                tele->live_prefill_tps = ptps;
                tele->ram_avail_gib = plat::mem_available_gib();
                tele->vram_free_gb = (double)gpu::mem_free() / 1e9;
            }
            if (on_prefill_progress) on_prefill_progress(done_total, grand_total);
        };
        balance_ram();
        const double mem_avail_gib = plat::mem_available_gib();
        const bool allow_ingest = mem_avail_gib >= ram_reserve_hard_gib;
        if (n_chunk >= ingest_min && allow_ingest) {
            IngestOptions io_run = io;
            // Engine::ingest reports (blocks_done, blocks_total); map to fractional tokens in this chunk!
            io_run.progress = [&](int blocks_done, int blocks_total) {
                int tok_in_chunk = (blocks_total > 0)
                                       ? (int)((int64_t)n_chunk * (int64_t)blocks_done / (int64_t)blocks_total)
                                       : 0;
                emit_prog(tok_in_chunk, n_chunk);
            };
            io_run.cancel = [&]() -> bool {
                if (stop_flag && stop_flag->load()) return true;
                if (is_cancelled && is_cancelled()) return true;
                return false;
            };
            const f32* const* ov_chunk = embed_override ? (embed_override + common + begin_idx) : nullptr;
            auto& is = res.last_ingest;
            ++res.ingest_attempts;
            int got = eng->ingest(feed.data() + begin_idx, n_chunk, io_run, &is, ov_chunk);
            if (io_run.cancel()) {
                radix.clear(eng.get());
                return false;
            }
            if (got < 0) {
                // Engine::ingest() returned -1 => start_over() wiped eng->pos() to 0 (e.g. VRAM unpark failure).
                // Never feed a suffix into an empty engine!
                server_log("prefill: ingest reset engine state (%s); clearing radix cache",
                           is.note.empty() ? "unknown reason" : is.note.c_str());
                radix.clear(eng.get());
                res.error = "prefill aborted (" + (is.note.empty() ? std::string("VRAM/memory exhausted") : is.note) + ")";
                res.error_code = "prefill_error";
                return false;
            }
            if (got != n_chunk && n_chunk >= 256) {
                // Retry once with a compact segment before falling back to token prefill.
                server_log("prefill: ingest attempt 1 returned %d/%d (%s) — retrying compact layer-major pass",
                           got, n_chunk, is.note.empty() ? "unknown reason" : is.note.c_str());
                IngestOptions io_low = io_run;
                io_low.host_keep_ram_gb = ram_reserve_hard_gib;
                io_low.segment = std::min(n_chunk, 8192);
                is = IngestStats{};
                ++res.ingest_attempts;
                got = eng->ingest(feed.data() + begin_idx, n_chunk, io_low, &is, ov_chunk);
                if (io_low.cancel()) {
                    radix.clear(eng.get());
                    return false;
                }
                if (got < 0) {
                    server_log("prefill: retry ingest reset engine state (%s); clearing radix cache",
                               is.note.empty() ? "unknown reason" : is.note.c_str());
                    radix.clear(eng.get());
                    res.error = "prefill aborted (" + (is.note.empty() ? std::string("VRAM/memory exhausted") : is.note) + ")";
                    res.error_code = "prefill_error";
                    return false;
                }
            }
            if (got == n_chunk) {
                res.ingested_tokens += got;
                emit_prog(n_chunk, n_chunk);
                radix.kv_ids.insert(radix.kv_ids.end(),
                                    feed.begin() + (ptrdiff_t)begin_idx,
                                    feed.begin() + (ptrdiff_t)end_idx);
                return true;
            }
            server_log("prefill: layer-major ingest returned %d/%d (%s) — falling back to token prefill",
                       got, n_chunk, is.note.empty() ? "unknown reason" : is.note.c_str());
        } else if (n_chunk >= ingest_min && !allow_ingest) {
            server_log("guardrail [RAM OOM]: MemAvailable=%.2f GiB < %.2f GiB critical floor — skipping layer-major ingest, using low-RAM token prefill",
                       mem_avail_gib, ram_reserve_hard_gib);
        }
        for (size_t i = begin_idx; i < end_idx; ++i) {
            if (i != begin_idx && (i - begin_idx) % 16 == 0) balance_ram();
            emit_prog((int)(i - begin_idx), n_chunk);
            if ((stop_flag && stop_flag->load()) || (is_cancelled && is_cancelled())) {
                return false;
            }
            const f32* ov_tok = embed_override ? embed_override[common + i] : nullptr;
            if (ov_tok) eng->step_embed(ov_tok, false);
            else eng->step(feed[i], false);
            radix.kv_ids.push_back(feed[i]);
        }
        return true;
    };

    const size_t n_pass = feed.size() > 0 ? feed.size() - 1 : 0;
    // Optional system+tools Radix anchor: save a dedicated "root" trie node right at the system+tools boundary
    // so new chats/subagents sharing the same system prompt + tool schema immediately hit radix-rewind!
    if (save_ckpt && sys_anchor > common && sys_anchor < ids.size()) {
        const size_t anchor_feed = sys_anchor - common;
        // A reusable checkpoint must not turn a batched prompt into two
        // token-at-a-time passes. Keep the end-of-prompt rewind in either case.
        if (anchor_feed <= n_pass && (n_pass < (size_t)ingest_min ||
            anchor_feed >= (size_t)ingest_min || n_pass - anchor_feed >= (size_t)ingest_min)) {
            if (!prefill_chunk(0, anchor_feed)) {
                res.t_prefill = tp.sec();
                res.t1 = res.t2 = tiers->stats();
                res.finish_reason = "stop";
                return res;
            }
            radix.save_checkpoint(*eng, "root");
            first = anchor_feed;
        }
    }
    if (first < n_pass) {
        if (!prefill_chunk(first, n_pass)) {
            res.t_prefill = tp.sec();
            res.t1 = res.t2 = tiers->stats();
            res.finish_reason = "stop";
            return res;
        }
        first = n_pass;
    }

    const f32* logits = nullptr;
    const LogitCands* cd = nullptr;
    auto step_logits = [&](int tk, const f32* ov = nullptr) {
        if (ov) {
            if (gs) {
                cd = eng->step_embed_cands(ov, delta);
                logits = cd ? nullptr : eng->fetch_logits();
            } else {
                cd = nullptr;
                logits = eng->step_embed(ov, true);
            }
            return;
        }
        if (gs) {
            cd = eng->step_cands(tk, delta);
            logits = cd ? nullptr : eng->fetch_logits();
        } else {
            cd = nullptr;
            logits = eng->step(tk, true);
        }
    };

    if (first < feed.size()) {
        if ((stop_flag && stop_flag->load()) || (is_cancelled && is_cancelled())) {
            res.t_prefill = tp.sec();
            res.t1 = res.t2 = tiers->stats();
            res.finish_reason = "stop";
            return res;
        }
        // Save the forced pre-generation Radix anchor at ids.size() - 1 (RIGHT BEFORE the final prompt
        // token `[/INST]`) so BOTH identical retries (max_rewind = ids.size() - 1) AND multi-turn
        // rewinds (radix-turn-rewind) hit 99.999% cached without a 1-token off-by-one cold-reset!
        if (save_ckpt && !radix.kv_ids.empty()) {
            radix.save_checkpoint(*eng, "", /*force=*/true);
            // The stream can disconnect before the HTTP handler records an answer.
            if (on_prompt_checkpoint) on_prompt_checkpoint(feed.back());
        }
        const f32* ov_last = embed_override ? embed_override[common + feed.size() - 1] : nullptr;
        step_logits(feed.back(), ov_last);
        radix.kv_ids.push_back(feed.back());
    }
    res.t_prefill = tp.sec();
    res.t1 = tiers->stats();

    if (max_new <= 0) {
        maybe_compact_kv_window();
        res.t2 = res.t1;
        return res;
    }

    int tok_id = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : smp.sample(logits, vocab);
    if (tok_id < 0) tok_id = smp.sample(eng->fetch_logits(), vocab);

    maybe_compact_kv_window();

    if (tele) {
        double pre_tps = res.t_prefill > 0.0 ? (double)(res.n_prompt - res.n_cached) / res.t_prefill : 0.0;
        std::lock_guard<std::mutex> lk(tele->mu);
        tele->state = "generating";
        tele->last_prefill_tps = pre_tps;
        tele->last_prefill_s = res.t_prefill;
        tele->last_prompt_tokens = res.n_prompt;
        tele->last_cached_tokens = res.n_cached;
        tele->last_cache_mode = cache_mode;
        tele->live_tokens = (int)radix.kv_ids.size();
    }

    Timer tg;
    double tele_last_s = 0.0, tele_ema_tps = 0.0;
    int tele_last_tok = 0;
    auto stopped = [&]() { return stop_flag && stop_flag->load(); };

    std::unique_ptr<DraftGen> dg;
    if (gs && max_new > 1) {
        MtpSpec ms = mtp_spec;
        ms.on = ms.on && eng->mtp_ready();
        if (ms.on || (use_draft_head && eng->draft_ready())) {
            dg.reset(new DraftGen(*eng, smp, delta, eos_id, DraftFault{}, ms, &mtp_policy, use_draft_head));
        }
    }

    for (int step = 0; step < max_new; ++step) {
        if (step % 16 == 0) balance_ram();
        res.n_gen++;
        if (tele && (res.n_gen == 1 || res.n_gen == 4 || (res.n_gen & 15) == 0)) {
            double dt = tg.sec();
            // Instantaneous rate over the last telemetry interval (EMA-smoothed),
            // not the cumulative average since generation started: the panel
            // should visibly track speed changes during a long generation.
            double ltps = 0.0;
            if (tele_last_tok > 0 && dt > tele_last_s) {
                double inst = (double)(res.n_gen - tele_last_tok) / (dt - tele_last_s);
                tele_ema_tps = tele_ema_tps > 0.0 ? 0.65 * tele_ema_tps + 0.35 * inst : inst;
                ltps = tele_ema_tps;
            } else if (res.n_gen >= 2 && dt >= 0.02) {
                ltps = (double)res.n_gen / dt;
            }
            tele_last_s = dt;
            tele_last_tok = res.n_gen;
            const auto st = tiers->stats();
            std::lock_guard<std::mutex> lk(tele->mu);
            tele->live_gen_tokens = res.n_gen;
            tele->live_gen_s = dt;
            if (ltps > 0.0) tele->live_decode_tps = ltps;
            tele->live_tokens = (int)radix.kv_ids.size();
            tele->vram_hits = st.hits_vram;
            tele->ram_hits = st.hits_ram;
            tele->misses = st.misses;
            tele->ram_avail_gib = plat::mem_available_gib();
        }

        bool keep_going = on_token(tok_id);
        if (tok_id == eos_id) {
            res.finish_reason = "stop";
            res.hit_eos = true;
            break;
        }
        if (!keep_going) {
            res.finish_reason = "stop";
            break;
        }
        if (step + 1 >= max_new || eng->pos() + 1 >= eng->options().max_ctx || stopped()) {
            res.finish_reason = "length";
            break;
        }

        if (dg) {
            int next_id = dg->next(tok_id, max_new - step - 1);
            radix.kv_ids.push_back(tok_id);
            tok_id = next_id;
            if (kv_window > 0 && eng->pos() >= kv_window) {
                dg->settle();
                if ((int)radix.kv_ids.size() > eng->pos()) radix.kv_ids.resize((size_t)eng->pos());
                maybe_compact_kv_window();
            }
        } else {
            step_logits(tok_id);
            radix.kv_ids.push_back(tok_id);
            tok_id = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : smp.sample(logits, vocab);
            if (tok_id < 0) tok_id = smp.sample(eng->fetch_logits(), vocab);
            if (kv_window > 0 && eng->pos() >= kv_window) {
                maybe_compact_kv_window();
            }
        }
    }
    if (dg) dg->settle();
    if ((int)radix.kv_ids.size() > eng->pos()) radix.kv_ids.resize((size_t)eng->pos());
    if ((int)radix.kv_ids.size() != eng->pos()) {
        server_log("warning: decode kv_ids drift (%zu != %d); resetting radix cache",
                   radix.kv_ids.size(), eng->pos());
        radix.clear(eng.get());
    }

    res.t_gen = tg.sec();
    res.t2 = tiers->stats();
    return res;
}

RunResult Runtime::run_completion(const std::vector<int>& ids, const SamplerParams& sp, int max_new,
                                  bool reuse_kv, const std::function<bool(int)>& on_token,
                                  Telemetry* tele,
                                  const std::function<void(int, int)>& on_prefill_progress,
                                  const std::function<bool()>& is_cancelled) {
    if (ids.size() < (size_t)eng->options().max_ctx) radix.last_conv.eos = false;
    std::string mode;
    size_t common = radix.resolve_prefix_ids(*eng, ids, reuse_kv, mode);
    return run_with_prefix(ids, common, mode, sp, max_new, reuse_kv, tele, on_token,
                           on_prefill_progress, is_cancelled);
}

RunResult Runtime::run_chat_completion(const std::vector<ChatMessage>& msgs, const std::string& effort,
                                       const std::string& tools_json, const SamplerParams& sp, int max_new,
                                       Telemetry* tele, const std::function<bool(int)>& on_token,
                                       const std::function<void(int, int)>& on_prefill_progress,
                                       const std::function<bool()>& is_cancelled) {
    if (chat_has_images(msgs)) {
        if (!vision) {
            RunResult err_res;
            err_res.finish_reason = "stop";
            err_res.error = "vision encoder not loaded";
            err_res.error_code = "vision_error";
            return err_res;
        }
        const auto& vc = vision->config();
        std::vector<std::shared_ptr<vision::EncodedImage>> encoded;
        std::vector<ImageLayout> layouts;
        std::string enc_err;

        // Check if this extends the active live multimodal conversation (Tier 1 msg-continue: skips re-prefilling images!)
        if (radix.extends_last_conv(*eng, msgs, effort, tools_json)) {
            const size_t n_prev = radix.last_conv.msgs.size();
            std::vector<int> ids = radix.kv_ids;
            const size_t common = ids.size();
            ids.push_back(eos_id);
            std::vector<PromptEmbedRef> tail_refs;
            int img_cursor = 0;
            for (size_t i = n_prev + 1; i < msgs.size(); ++i) {
                const ChatMessage& m = msgs[i];
                if (chat_implied_turn(msgs, i)) ids.push_back(eos_id);
                if (m.role == "user" || m.role == "tool") {
                    for (const ContentPart& p : m.parts) {
                        if (p.kind == ContentPart::IMAGE) {
                            auto e = encode_image_cached(p, enc_err, tele, is_cancelled, on_prefill_progress);
                            if (!e) {
                                RunResult r;
                                r.finish_reason = "stop";
                                if (!(is_cancelled && is_cancelled()) && !(stop_flag && stop_flag->load())) {
                                    server_log("vision error: %s", enc_err.c_str());
                                    r.error = enc_err.empty() ? "failed to decode/encode image" : enc_err;
                                    r.error_code = "vision_error";
                                }
                                return r;
                            }
                            layouts.push_back({e->merged_h, e->merged_w});
                            encoded.push_back(std::move(e));
                        }
                    }
                    auto render = m.role == "user" ? chat_user_mm : chat_tool_result_mm;
                    render(tok, m, vc.image_token_id, vc.image_break_token_id, vc.image_end_token_id,
                                 layouts, img_cursor, ids, tail_refs);
                } else if (m.role == "assistant") {
                    chat_assistant(tok, m, ids);
                }
            }
            if (msgs.back().role != "assistant") chat_append_no_think(tok, effort, ids);
            if (ids.size() >= (size_t)eng->options().max_ctx) {
                RunResult r;
                r.n_prompt = (int)ids.size();
                r.finish_reason = "length";
                r.cache_mode = "overflow";
                r.error = "prompt length (" + std::to_string(ids.size()) +
                          " tokens) exceeds max_context_length (" + std::to_string(eng->options().max_ctx) + ")";
                r.error_code = "context_length_exceeded";
                return r;
            }
            radix.kv_has_images = true;
            std::vector<const f32*> embed_ov(ids.size(), nullptr);
            const int dim = vision->text_dim();
            for (const auto& r : tail_refs) {
                embed_ov[r.token_index] = encoded[(size_t)r.image_ordinal]->embeds.data() + (size_t)r.patch_index * (size_t)dim;
            }
            return run_with_prefix(ids, common, "msg-continue", sp, max_new, false, tele, on_token,
                                   on_prefill_progress, is_cancelled, 0,
                                   tail_refs.empty() ? nullptr : embed_ov.data());
        }

        // Full multimodal prompt: encode all images on CPU (hash-cached) and build [IMG] token grid + embed_override
        for (const ChatMessage& m : msgs) {
            for (const ContentPart& p : m.parts) {
                if (p.kind == ContentPart::IMAGE) {
                    auto e = encode_image_cached(p, enc_err, tele, is_cancelled, on_prefill_progress);
                    if (!e) {
                        RunResult r;
                        r.finish_reason = "stop";
                        if (!(is_cancelled && is_cancelled()) && !(stop_flag && stop_flag->load())) {
                            server_log("vision error: %s", enc_err.c_str());
                            r.error = enc_err.empty() ? "failed to decode/encode image" : enc_err;
                            r.error_code = "vision_error";
                        }
                        return r;
                    }
                    layouts.push_back({e->merged_h, e->merged_w});
                    encoded.push_back(std::move(e));
                }
            }
        }
        std::vector<PromptEmbedRef> refs;
        std::vector<int> ids = build_prompt_mm(tok, msgs, effort, vc.image_token_id, vc.image_break_token_id,
                                               vc.image_end_token_id, layouts, refs, tools_json);
        if (ids.size() >= (size_t)eng->options().max_ctx) {
            RunResult r;
            r.n_prompt = (int)ids.size();
            r.finish_reason = "length";
            r.cache_mode = "overflow";
            r.error = "prompt length (" + std::to_string(ids.size()) +
                      " tokens) exceeds max_context_length (" + std::to_string(eng->options().max_ctx) + ")";
            r.error_code = "context_length_exceeded";
            return r;
        }
        std::vector<const f32*> embed_ov(ids.size(), nullptr);
        const int dim = vision->text_dim();
        for (const auto& r : refs) {
            embed_ov[r.token_index] = encoded[(size_t)r.image_ordinal]->embeds.data() + (size_t)r.patch_index * (size_t)dim;
        }
        // Only reuse token-ID prefix strictly BEFORE the first image token (avoids [IMG]=10 collisions across different images!)
        const size_t first_img = refs.empty() ? ids.size() : refs[0].token_index;
        std::vector<int> pre_ids(ids.begin(), ids.begin() + (ptrdiff_t)first_img);
        std::string mode;
        size_t common = pre_ids.empty()
                            ? (radix.clear(eng.get()), mode = "cold-reset", (size_t)0)
                            : radix.resolve_prefix_ids(*eng, pre_ids, true, mode, /*allow_full_match=*/true);
        if (common > first_img) common = first_img;
        radix.kv_has_images = true;
        return run_with_prefix(ids, common, mode, sp, max_new, false, tele, on_token,
                               on_prefill_progress, is_cancelled, 0, embed_ov.data());
    }

    size_t common = 0;
    std::string mode;
    std::vector<int> ids = radix.resolve_chat(*eng, tok, eos_id, msgs, effort, tools_json, common, mode);
    if (mode == "overflow" || ids.size() >= (size_t)eng->options().max_ctx) {
        RunResult r;
        r.n_prompt = (int)ids.size();
        r.finish_reason = "length";
        r.cache_mode = "overflow";
        r.error = "prompt length (" + std::to_string(ids.size()) +
                  " tokens) exceeds max_context_length (" + std::to_string(eng->options().max_ctx) + ")";
        r.error_code = "context_length_exceeded";
        return r;
    }
    size_t sys_anchor = 0;
    if (radix.opts.enabled && common == 0 &&
        ((!msgs.empty() && msgs[0].role == "system") || !tools_json.empty())) {
        std::vector<int> hdr;
        const std::string* sys = (!msgs.empty() && msgs[0].role == "system") ? &msgs[0].content : nullptr;
        chat_begin(tok, sys, effort, tools_json, hdr);
        if ((int)hdr.size() >= radix.opts.min_checkpoint_tokens &&
            hdr.size() < ids.size() &&
            std::equal(hdr.begin(), hdr.end(), ids.begin())) {
            sys_anchor = hdr.size();
        }
    }
    return run_with_prefix(ids, common, mode, sp, max_new, true, tele, on_token,
                           on_prefill_progress, is_cancelled, sys_anchor, nullptr,
                           [&](int last_token) { radix.remember_prompt(msgs, effort, tools_json, last_token); });
}

} // namespace nc
