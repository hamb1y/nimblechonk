// t_radix_kv.cpp — Unit tests for Wave B:
//   1. GPU attn_compact_window (FP32 & FP8, non-overlapping & overlapping sink+tail)
//   2. YAML config parsing & dumping for kv_window, kv_sink, vram_reserve_soft_mb, dense_fp8, mtp_spec
//   3. Multi-branch Radix Trie structural tests via public snapshot/eviction/edge invariants
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "api/http_proto.h"
#include "api/http_server.h"
#include "config/yaml_config.h"
#include "gpu/nvidia/profile.h"
#include "gpu/nvidia/nvrtc_target.h"
#include "gpu/kernels/attn.h"
#include "gpu/backend.h"
#include "radix/radix_cache.h"
#include "telemetry/reporter.h"
#include "update/updater.h"
#include "vision/img_decode.h"

using namespace nc;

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

static void test_attn_compact(bool fp8, int len, int sink, int tail, const char* label) {
    gpu::AttDims d{};
    d.dim = 64;
    d.heads = 4;
    d.head_dim = 128;
    d.idx_heads = 2;
    d.idx_dim = 64;
    d.idx_topk = 64;
    d.idx_eps = 1e-5f;

    std::vector<f32> ones_d(d.dim, 1.0f), zeros_d(d.dim, 0.0f);
    std::vector<f32> ones_k(d.idx_dim, 1.0f), zeros_k(d.idx_dim, 0.0f);

    gpu::AttOpts ao{};
    ao.fp8 = fp8;
    ao.grow = false;

    gpu::AttCore* att = gpu::attn_create(d, ones_d, zeros_d, ones_k, zeros_k, 512, ao);
    gpu::AttCacheLayout lay = gpu::attn_cache_layout(att);

    // Fill each array with a unique deterministic byte pattern per (array, row, byte_offset)
    std::vector<std::vector<u8>> src(lay.n_arrays);
    std::vector<const void*> src_ptrs(lay.n_arrays);
    for (int a = 0; a < lay.n_arrays; ++a) {
        src[a].resize((size_t)len * lay.stride[a]);
        for (int r = 0; r < len; ++r) {
            u8* row = src[a].data() + (size_t)r * lay.stride[a];
            for (size_t j = 0; j < lay.stride[a]; ++j) {
                row[j] = (u8)(((r * 37 + a * 101 + (int)j * 13) ^ 0x5A) & 0xFF);
            }
        }
        src_ptrs[a] = src[a].data();
    }

    gpu::attn_import(att, 0, len, src_ptrs.data());
    check(gpu::attn_len(att) == len, (std::string(label) + ": import len").c_str());

    gpu::attn_compact_window(att, sink, tail);
    gpu::sync();
    const int want_len = sink + tail;
    check(gpu::attn_len(att) == want_len, (std::string(label) + ": compacted len").c_str());

    std::vector<std::vector<u8>> dst(lay.n_arrays);
    std::vector<void*> dst_ptrs(lay.n_arrays);
    for (int a = 0; a < lay.n_arrays; ++a) {
        dst[a].resize((size_t)want_len * lay.stride[a], 0);
        dst_ptrs[a] = dst[a].data();
    }
    gpu::attn_export(att, 0, want_len, dst_ptrs.data());

    bool exact = true;
    const int src_tail0 = len - tail;
    for (int a = 0; a < lay.n_arrays && exact; ++a) {
        const size_t st = lay.stride[a];
        // Check sink rows [0..sink)
        if (sink > 0 && memcmp(dst[a].data(), src[a].data(), (size_t)sink * st) != 0) exact = false;
        // Check tail rows [sink..sink+tail) == orig [len-tail..len)
        if (tail > 0 && memcmp(dst[a].data() + (size_t)sink * st,
                               src[a].data() + (size_t)src_tail0 * st,
                               (size_t)tail * st) != 0) exact = false;
    }
    check(exact, (std::string(label) + ": byte-exact sink+tail preservation").c_str());
    gpu::attn_destroy(att);
}

static void test_yaml_config() {
    const std::string yaml = R"(
memory:
  vram_reserve_hard_mb: 300.0
  vram_reserve_soft_mb: 352.0
  kv_window: 8192
  kv_sink: 64
core:
  dense_fp8: true
  mtp_spec: true
)";
    NimbleConfig cfg;
    std::string err;
    bool ok = parse_yaml_config(yaml, cfg, &err);
    check(ok, "yaml_config: parse Wave B fields");
    check(cfg.memory.vram_reserve_hard_mb == 300.0 && cfg.memory.vram_reserve_soft_mb == 352.0,
          "yaml_config: hard/soft VRAM floors");
    check(cfg.memory.kv_window == 8192 && cfg.memory.kv_sink == 64,
          "yaml_config: kv_window & kv_sink");
    check(cfg.core.dense_fp8 && cfg.core.mtp_spec,
          "yaml_config: dense_fp8 & mtp_spec");

    std::string dumped = dump_yaml_config(cfg, "test");
    NimbleConfig round;
    bool ok2 = parse_yaml_config(dumped, round, &err);
    check(ok2 && round.memory.kv_window == 8192 && round.memory.kv_sink == 64 &&
          round.core.dense_fp8 && round.core.mtp_spec &&
          round.memory.vram_reserve_soft_mb == 352.0,
          "yaml_config: round-trip dump->parse");
}

static void test_handling_and_radix_helpers() {
    // 1. StopFilter holdback across streaming chunks (never leaks partial stop prefix)
    {
        StopFilter sf({"</END>", "STOP"});
        std::string out;
        out += sf.push("Hello ");
        out += sf.push("world</E");
        check(!sf.hit && out == "Hello wor", "StopFilter: holds back partial stop suffix");
        out += sf.push("ND>trailing");
        check(sf.hit && out == "Hello world", "StopFilter: truncates cleanly at stop without leak");
        out += sf.flush();
        check(out == "Hello world", "StopFilter: flush after hit returns empty");
    }
    {
        StopFilter sf({"</END>"});
        std::string out;
        out += sf.push("Clean </E");
        out += sf.push("xit text");
        out += sf.flush();
        check(!sf.hit && out == "Clean </Exit text", "StopFilter: flushes non-matching prefix cleanly");
    }

    // 2. Semantic JSON equivalence in same_tool_calls (reordered keys, whitespace, "" == "{}")
    {
        std::vector<ToolCall> a = {{"read", "{\"path\": \"/a/b.txt\", \"limit\": 100}"}};
        std::vector<ToolCall> b = {{"read", "{\"limit\":100,\"path\":\"/a/b.txt\"}"}};
        std::vector<ToolCall> c = {{"read", "{\"limit\":200,\"path\":\"/a/b.txt\"}"}};
        std::vector<ToolCall> d = {{"web",  "{\"limit\":100,\"path\":\"/a/b.txt\"}"}};
        std::vector<ToolCall> e1 = {{"ping", ""}};
        std::vector<ToolCall> e2 = {{"ping", "{ }"}};
        check(same_tool_calls(a, b), "same_tool_calls: key-order & whitespace invariant");
        check(!same_tool_calls(a, c), "same_tool_calls: detects value mismatch");
        check(!same_tool_calls(a, d), "same_tool_calls: detects tool name rewrite");
        check(same_tool_calls(e1, e2), "same_tool_calls: treats empty args == '{}'");
    }

    // 3. Base64 & data-URL parser
    {
        std::string mime, err;
        std::vector<u8> bytes;
        bool ok = vision::parse_data_url("data:image/png;base64,SGVsbG8=", mime, bytes, &err);
        check(ok && mime == "image/png" && bytes.size() == 5 && memcmp(bytes.data(), "Hello", 5) == 0,
              "vision::parse_data_url: decodes valid base64 data URI");
        check(!vision::parse_data_url("https://example.com/a.png", mime, bytes, &err),
              "vision::parse_data_url: rejects non-data URLs cleanly");
    }

    // 4. Telemetry installation ID, overwrite reset, spool persistence, and semver comparison
    {
        std::string tmp_id = "/tmp/nc_test_iid_" + std::to_string(getpid());
        std::string tmp_spool = "/tmp/nc_test_spool_" + std::to_string(getpid()) + ".json";
        remove(tmp_id.c_str());
        remove(tmp_spool.c_str());

        std::string id1 = load_or_create_installation_id(tmp_id);
        std::string id1_again = load_or_create_installation_id(tmp_id);
        check(valid_installation_id(id1) && id1 == id1_again,
              "telemetry: 48-hex installation_id created and persisted");

        std::string id2 = reset_installation_id(tmp_id);
        std::string id2_read = load_or_create_installation_id(tmp_id);
        check(valid_installation_id(id2) && id2 != id1 && id2 == id2_read,
              "telemetry: reset_installation_id strictly overwrites without appending");

        NimbleConfig tcfg;
        tcfg.telemetry.id_path = tmp_id;
        tcfg.telemetry.spool_path = tmp_spool;
        tcfg.telemetry.offline = true;
        tcfg.telemetry.extended = false;
        TelemetryHardwareInfo hw;
        hw.gpu_name = "RTX 5070 Ti";
        hw.model_name = "mistral-5-nano-heretic-mxfp4";
        {
            StatsReporter rep;
            rep.init(tcfg, "", hw);
            rep.record_generation(1234, 185.5, 3450.0);
            rep.record_error("parse_error");
            std::string basic_json = rep.build_payload_json(utc_day_string());
            check(basic_json.find("\"tokens\":1234") != std::string::npos &&
                  basic_json.find("\"extended\"") == std::string::npos,
                  "telemetry: basic payload contains tokens and omits extended");
            check(rep.flush_pending(true) == 0, "telemetry: --offline suppresses network flush");
        }
        {
            tcfg.telemetry.extended = true;
            StatsReporter rep2;
            rep2.init(tcfg, "", hw);
            std::string ext_json = rep2.build_payload_json(utc_day_string());
            check(ext_json.find("\"tokens\":1234") != std::string::npos &&
                  ext_json.find("\"extended\"") != std::string::npos &&
                  ext_json.find("\"parse_error\":1") != std::string::npos,
                  "telemetry: spool reloads across restarts and includes extended when opted in");
        }
        remove(tmp_id.c_str());
        remove(tmp_spool.c_str());

        check(compare_semver("1.2.3", "1.2.4") < 0 &&
              compare_semver("v1.2.3", "1.2.3") == 0 &&
              compare_semver("1.3.0", "v1.2.9") > 0,
              "updater: compare_semver handles v-prefix and major/minor/patch");
    }

    // 5. v1.2.5 stability regression tests: malformed messages, tool_call JSON, StopFilter 1-char splits
    {
        std::vector<ChatMessage> out;
        std::string err;
        nlohmann::json bad_empty = nlohmann::json::parse("[]");
        check(!parse_messages_json(bad_empty, out, err) && !err.empty(),
              "http_proto: rejects empty messages array cleanly");

        err.clear();
        const char* bad_img_raw = "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{}}]}]";
        nlohmann::json bad_img = nlohmann::json::parse(bad_img_raw);
        check(!parse_messages_json(bad_img, out, err) && !err.empty(),
              "http_proto: rejects missing image_url cleanly");

        StopFilter sf({"<|STOP|>"});
        std::string acc;
        const std::string input = "abc<|STOP|>xyz";
        for (char c : input) {
            std::string piece(1, c);
            acc += sf.push(piece);
            if (sf.hit) break;
        }
        check(sf.hit && acc == "abc", "StopFilter: handles 1-byte streaming stop boundary");
        check(sf.flush().empty(), "StopFilter: empty flush after 1-byte hit");
    }

    // 6. Multi-arch GPU dispatch resolution across Ampere/Ada/Hopper/Blackwell
    {
        auto a100 = gpu::resolve_profile(80, "NVIDIA A100-SXM4-80GB");
        auto r3090 = gpu::resolve_profile(86, "NVIDIA GeForce RTX 3090");
        auto r4090 = gpu::resolve_profile(89, "NVIDIA GeForce RTX 4090");
        auto h100 = gpu::resolve_profile(90, "NVIDIA H100 80GB HBM3");
        auto b200 = gpu::resolve_profile(100, "NVIDIA B200");
        auto b300 = gpu::resolve_profile(103, "NVIDIA B300");
        auto r5070ti = gpu::resolve_profile(120, "NVIDIA GeForce RTX 5070 Ti");
        check(a100.arch == gpu::GpuArch::AmpereA100 && !a100.has_hw_e4m3 && a100.gemm_tc_bm_large == 128 && !a100.is_consumer_geforce,
              "arch_dispatch: sm_80 maps to AmpereA100 (128 BM, SW E4M3)");
        check(r3090.arch == gpu::GpuArch::AmpereGA10x && r3090.is_consumer_geforce && r3090.gemm_tc_bm_large == 64,
              "arch_dispatch: sm_86 maps to AmpereGA10x GeForce (64 BM)");
        check(r4090.arch == gpu::GpuArch::Ada && r4090.has_hw_e4m3 && !r4090.has_nvfp4 && !r4090.has_wgmma,
              "arch_dispatch: sm_89 maps to Ada (HW E4M3, no FP4/WGMMA)");
        check(h100.arch == gpu::GpuArch::Hopper && h100.has_wgmma && h100.has_tma && !h100.has_nvfp4,
              "arch_dispatch: sm_90 maps to Hopper (WGMMA+TMA, no FP4)");
        check(b200.arch == gpu::GpuArch::BlackwellDC && b200.has_tcgen05 && b200.has_tmem && !b200.is_sm103,
              "arch_dispatch: sm_100 maps to BlackwellDC (tcgen05+TMEM)");
        check(b300.arch == gpu::GpuArch::BlackwellDC && b300.has_tcgen05 && b300.is_sm103,
              "arch_dispatch: sm_103 maps to BlackwellDC (is_sm103)");
        check(r5070ti.arch == gpu::GpuArch::BlackwellRTX && r5070ti.has_mma_block_scale && !r5070ti.has_tcgen05 && r5070ti.is_consumer_geforce,
              "arch_dispatch: sm_120 maps to BlackwellRTX (mma.sync block_scale, no tcgen05)");
    }
}

static void test_interrupted_chat() {
    RadixCache cache;
    std::vector<ChatMessage> prompt(1);
    prompt[0].role = "user";
    prompt[0].content = "Explain this document";
    cache.kv_ids.assign(4095, 17);
    cache.test_insert_checkpoint(cache.kv_ids, "turn");
    cache.last_conv.eos = true;
    cache.remember_prompt(prompt, "high", "[]", 42);
    // The client gets only part of the generated output. No record_turn call.
    cache.kv_ids.insert(cache.kv_ids.end(), {42, 201, 202, 203});
    check(!cache.last_conv.eos, "disconnect does not mark partial output complete");
    check(cache.test_turn_depth(prompt, "high", "[]") == 4095, "retry reuses all but final prompt token");
    auto next = prompt;
    next.resize(3);
    next[1].role = "assistant";
    next[1].content = "Partial reply";
    next[2].role = "user";
    next[2].content = "Continue";
    check(cache.test_turn_depth(next, "high", "[]") == 4095, "follow-up after stop keeps prompt checkpoint");
    check(!cache.test_turn_depth(next, "low", "[]") && !cache.test_turn_depth(next, "high", "[1]"),
          "effort and tools must still match after stop");
    next[0].content = "Different document";
    check(!cache.test_turn_depth(next, "high", "[]"), "changed user message invalidates interrupted turn");
    cache.opts.msg_continue = false;
    check(!cache.test_turn_depth(prompt, "high", "[]"), "disabled message reuse respected");
    cache.opts.msg_continue = true;
    cache.on_kv_compacted(16);
    check(!cache.test_turn_depth(prompt, "high", "[]"), "window compaction invalidates interrupted turn");
}

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }
    if (!cpu_only) {
        gpu::init();
        // Non-overlapping compaction (sink=16, tail=64, len=300 -> src_tail0=236 > 80)
        test_attn_compact(false, 300, 16, 64, "FP32 non-overlap");
        test_attn_compact(true,  300, 16, 64, "FP8 non-overlap");
        // Overlapping compaction (sink=32, tail=200, len=250 -> dst [32..232) overlaps src [50..250)!)
        test_attn_compact(false, 250, 32, 200, "FP32 overlap");
        test_attn_compact(true,  250, 32, 200, "FP8 overlap");
        // Zero sink edge case
        test_attn_compact(true,  200, 0, 128, "FP8 zero-sink");
    }
    check(gpu::select_nvrtc_target(120, 128, {80, 90, 120}) == "compute_120a", "NVRTC exact RTX target");
    check(gpu::select_nvrtc_target(121, 128, {80, 90, 120}) == "compute_120", "older NVRTC emits portable PTX");
    check(gpu::select_nvrtc_target(89, 130, {90, 120, 86}) == "compute_86", "NVRTC never exceeds device capability");
    check(gpu::select_nvrtc_target(86, 110, {70, 75}).empty(), "NVRTC minimum capability enforced");
    NimbleConfig old;
    std::string err;
    check(parse_yaml_config("tiering:\n  expfile: auto\ndflash2:\n  enabled: false\n  verify_k: 4\n", old, &err),
          "old installer defaults still load");
    check(!parse_yaml_config("dflash2:\n  enabled: true\n", old, &err), "active legacy drafter needs explicit migration");
    NimbleConfig bench;
    check(!apply_bench_limits(bench, 0) && !apply_bench_limits(bench, 10), "bench refuses unknown or low available RAM");
    check(apply_bench_limits(bench, 27) && bench.memory.ram_limit_gib == 8 && !bench.memory.lock_memory &&
          bench.memory.vram_reserve_hard_mb >= 2048, "bench leaves desktop headroom");
    bench.memory.ram_limit_gib = 24;
    check(apply_bench_limits(bench, 16) && bench.memory.ram_limit_gib == 6, "bench caps oversized serving config");
    bench.memory.ram_limit_gib = 2;
    check(apply_bench_limits(bench, 16) && bench.memory.ram_limit_gib == 2, "bench honors smaller explicit limits");
    test_interrupted_chat();
    test_yaml_config();
    test_handling_and_radix_helpers();

    printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
