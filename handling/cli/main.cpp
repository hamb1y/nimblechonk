// main.cpp — Clean NimbleChonk CLI: serve | run | bench | sweep | config
#include <signal.h>
#ifdef NC_HIP
#include <hip/hip_runtime_api.h>
#include "kernels/gpu/hip_target.h"
#endif

#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "api/http_server.h"
#include "api/telemetry.h"
#include "common/base.h"
#include "common/cpudispatch.h"
#include "common/program_dir.h"
#include "common/version.h"
#include "config/yaml_config.h"
#include "kernels/gpu/graph.h"
#include "platform/fs.h"
#include "platform/mem.h"
#include "telemetry/reporter.h"
#include "update/updater.h"
#include "vision/img_decode.h"
#include <filesystem>
#include "subprocess.h"

using namespace nc;

static std::atomic<bool> g_stop{false};
static void on_signal(int) { g_stop.store(true); }

struct CliArgs {
    std::string cmd;
    std::vector<std::string> pos;
    std::map<std::string, std::string> kv;
    bool has(const char* k) const { return kv.find(k) != kv.end(); }
    std::string str(const char* k, const std::string& def = "") const {
        auto it = kv.find(k);
        return it != kv.end() ? it->second : def;
    }
    int integer(const char* k, int def) const {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        errno = 0;
        char* end = nullptr;
        long v = std::strtol(it->second.c_str(), &end, 10);
        if (end == it->second.c_str() || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) {
            die("invalid integer for --%s: '%s'", k, it->second.c_str());
        }
        return (int)v;
    }
    double num(const char* k, double def) const {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        errno = 0;
        char* end = nullptr;
        double v = std::strtod(it->second.c_str(), &end);
        if (end == it->second.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) {
            die("invalid number for --%s: '%s'", k, it->second.c_str());
        }
        return v;
    }
    bool flag(const char* k, bool def = false) const {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        const auto& v = it->second;
        return v.empty() || v == "1" || v == "on" || v == "true" || v == "yes";
    }
};

static CliArgs parse_cli(int argc, char** argv) {
    CliArgs a;
    int i = 1;
    if (i < argc && argv[i][0] != '-') a.cmd = argv[i++];
    while (i < argc) {
        std::string arg = argv[i++];
        if (arg.rfind("--", 0) == 0) {
            std::string key = arg.substr(2);
            size_t eq = key.find('=');
            if (eq != std::string::npos) {
                a.kv[key.substr(0, eq)] = key.substr(eq + 1);
            } else if (i < argc && !(argv[i][0] == '-' && argv[i][1] == '-')) {
                a.kv[key] = argv[i++];
            } else {
                a.kv[key] = "on";
            }
        } else {
            a.pos.push_back(arg);
        }
    }
    return a;
}

static std::string get_exe_dir() {
    return program_dir_utf8();
}

static bool update_telemetry_extended_yaml(const std::string& path, bool enabled) {
    std::error_code ec;
    auto parent = std::filesystem::path(reinterpret_cast<const char8_t*>(path.c_str())).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    if (ec) return false;
    std::vector<std::string> lines;
    {
        std::ifstream ifs(path);
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            lines.push_back(line);
        }
    }
    std::vector<std::string> out;
    bool in_t = false;
    bool saw_t = false;
    bool done = false;
    const std::string replacement = std::string("  extended: ") + (enabled ? "true" : "false");
    for (const auto& l : lines) {
        size_t a = 0;
        while (a < l.size() && (l[a] == ' ' || l[a] == '\t')) ++a;
        std::string st = l.substr(a);
        if (!st.empty() && st[0] != '#' && a == 0) {
            in_t = (st == "telemetry:");
            if (in_t) saw_t = true;
        }
        if (in_t && a > 0 && st.rfind("extended", 0) == 0) {
            size_t p = 8;
            while (p < st.size() && (st[p] == ' ' || st[p] == '\t')) ++p;
            if (p < st.size() && st[p] == ':') {
                out.push_back(replacement);
                done = true;
                continue;
            }
        }
        out.push_back(l);
    }
    if (!done) {
        if (!saw_t) {
            if (!out.empty() && !out.back().empty()) out.push_back("");
            out.push_back("telemetry:");
        }
        out.push_back(replacement);
    }
    std::string tmp = path + ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    for (const auto& l : out) ofs << l << "\n";
    ofs.flush();
    ofs.close();
    if (!ofs) {
        plat::remove_file(tmp);
        return false;
    }
    return plat::replace_file(tmp, path);
}

static std::string parent_dir(const std::string& d) {
    size_t cut = d.find_last_of('/');
    return cut == std::string::npos ? "." : d.substr(0, cut);
}

static std::string load_effective_config(const CliArgs& a, const std::string& root_d, NimbleConfig& cfg) {
    std::string src_path;
    if (a.has("config")) {
        src_path = expand_yaml_string(a.str("config"));
        std::string err;
        if (!load_yaml_config(src_path, cfg, &err)) {
            die("config error: %s", err.c_str());
        }
    } else {
        src_path = find_default_config(root_d);
        if (!src_path.empty()) {
            std::string err;
            if (!load_yaml_config(src_path, cfg, &err)) {
                die("config error in %s: %s", src_path.c_str(), err.c_str());
            }
        }
    }
    apply_cli_overrides(cfg, a.kv);
    return src_path;
}

static int cmd_run(const CliArgs& a, const NimbleConfig& cfg, const std::string& exe_d, const std::string& root_d) {
    Runtime rt;
    rt.init(cfg, exe_d, root_d, &g_stop);

    SamplerParams sp;
    sp.temperature = (f32)a.num("temp", 0.6);
    sp.min_p = (f32)a.num("min-p", 0.005);
    sp.top_p = (f32)a.num("top-p", 1.0);
    sp.top_k = a.integer("top-k", 0);
    sp.seed = (u64)a.integer("seed", 42);

    std::string effort = cfg.model.effort;
    std::string sys = a.str("system", "");
    int max_tokens = a.has("max-tokens") ? a.integer("max-tokens", 2048) : 2048;
    bool show_thinking = a.flag("show-thinking", false);

    std::string prompt = a.str("prompt", "");
    if (a.has("prompt-file")) {
        std::vector<char> buf;
        if (!read_file(a.str("prompt-file"), buf)) die("cannot read %s", a.str("prompt-file").c_str());
        prompt.assign(buf.begin(), buf.end());
    }

    std::vector<ChatMessage> msgs;
    if (!sys.empty()) msgs.push_back({"system", sys});
    std::vector<ContentPart> pending_images;
    auto attach_image_file = [&](const std::string& raw_path) -> bool {
        std::string p = expand_yaml_string(raw_path);
        std::vector<char> raw;
        if (!read_file(p, raw) || raw.empty()) {
            fprintf(stderr, "error: cannot read image '%s'\n", p.c_str());
            return false;
        }
        ContentPart cp;
        cp.kind = ContentPart::IMAGE;
        cp.image.assign(reinterpret_cast<const u8*>(raw.data()), reinterpret_cast<const u8*>(raw.data()) + raw.size());
        std::string ierr;
        if (!vision::image_container_ok(cp.image.data(), cp.image.size(), &ierr)) {
            fprintf(stderr, "error: invalid image '%s': %s\n", p.c_str(), ierr.c_str());
            return false;
        }
        cp.hash = vision::content_hash64(cp.image.data(), cp.image.size());
        pending_images.push_back(std::move(cp));
        fprintf(stderr, "[attached image: %s (%zu KB)]\n", p.c_str(), raw.size() / 1024);
        return true;
    };
    if (a.has("image")) {
        if (!attach_image_file(a.str("image"))) return 1;
    }

    auto do_turn = [&](const std::string& user_text) {
        ChatMessage um;
        um.role = "user";
        um.content = user_text;
        if (!pending_images.empty()) {
            for (auto& img : pending_images) um.parts.push_back(std::move(img));
            pending_images.clear();
            if (!user_text.empty()) {
                ContentPart tp;
                tp.kind = ContentPart::TEXT;
                tp.text = user_text;
                um.parts.push_back(std::move(tp));
            }
        }
        msgs.push_back(std::move(um));
        OutputParser parser(rt.tok);
        bool in_think = false;

        auto r = rt.run_chat_completion(msgs, effort, "", sp, max_tokens, nullptr, [&](int tid) -> bool {
            std::vector<OutputParser::Delta> deltas;
            bool cont = parser.feed(tid, &deltas);
            for (const auto& d : deltas) {
                if (d.channel == OutputParser::REASONING) {
                    if (show_thinking) {
                        if (!in_think) { fputs("<think>\n", stdout); in_think = true; }
                        fwrite(d.text.data(), 1, d.text.size(), stdout);
                        fflush(stdout);
                    }
                } else if (d.channel == OutputParser::CONTENT) {
                    if (in_think) { fputs("\n</think>\n", stdout); in_think = false; }
                    fwrite(d.text.data(), 1, d.text.size(), stdout);
                    fflush(stdout);
                }
            }
            return cont;
        });
        if (!r.error.empty()) {
            fprintf(stderr, "generation failed: %s\n", r.error.c_str());
            msgs.pop_back();
            return false;
        }
        std::vector<OutputParser::Delta> tail;
        parser.finish(&tail);
        for (const auto& d : tail) {
            if (d.channel == OutputParser::CONTENT) fwrite(d.text.data(), 1, d.text.size(), stdout);
        }
        if (in_think) fputs("\n</think>\n", stdout);
        fputc('\n', stdout);
        fflush(stdout);

        auto parsed = parser.result();
        rt.radix.record_turn(*rt.eng, msgs, effort, "", parsed.content, parsed.reasoning, parsed.tool_calls,
                             r.hit_eos, r.pre_gen_pos, r.pre_gen_last_tok);
        ChatMessage am;
        am.role = "assistant";
        am.content = parsed.content;
        am.reasoning = parsed.reasoning;
        am.tool_calls = parsed.tool_calls;
        msgs.push_back(std::move(am));

        double gen_tps = r.t_gen > 0 ? r.n_gen / r.t_gen : 0.0;
        double pre_tps = r.t_prefill > 0 ? (r.n_prompt - r.n_cached) / r.t_prefill : 0.0;
        fprintf(stderr, "[prompt %d (%d cached, %s) in %.2fs (%.1f tok/s) | gen %d tok in %.2fs = %.2f tok/s | %s]\n",
                r.n_prompt, r.n_cached, r.cache_mode.c_str(), r.t_prefill, pre_tps, r.n_gen, r.t_gen, gen_tps,
                Runtime::tier_summary(r.t1, r.t2, r.n_gen).c_str());
        return true;
    };

    if (!prompt.empty() || !pending_images.empty()) {
        if (!do_turn(prompt.empty() ? "Describe this image in detail." : prompt)) return 1;
    } else {
        fprintf(stderr, "NimbleChonk interactive chat ready (/image PATH to attach, /reset to clear, /exit to quit).\n");
        std::string line;
        while (!g_stop.load()) {
            fputs("\n> ", stdout);
            fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line == "/exit" || line == "/quit") break;
            if (line == "/reset") {
                msgs.clear();
                pending_images.clear();
                if (!sys.empty()) msgs.push_back({"system", sys});
                rt.clear_kv_and_ckpts();
                fprintf(stderr, "[reset]\n");
                continue;
            }
            if (line.rfind("/image ", 0) == 0) {
                std::string p = line.substr(7);
                while (!p.empty() && (p.front() == ' ' || p.front() == '\t')) p.erase(p.begin());
                attach_image_file(p);
                continue;
            }
            if (line.empty()) continue;
            do_turn(line);
        }
    }
    rt.save_usage();
    return 0;
}

static int cmd_bench(const CliArgs& a, const NimbleConfig& cfg, const std::string& exe_d, const std::string& root_d) {
    Runtime rt;
    rt.init(cfg, exe_d, root_d, &g_stop);

    SamplerParams sp;
    sp.temperature = (f32)a.num("temp", 0.0);
    sp.min_p = (f32)a.num("min-p", 0.005);
    sp.seed = (u64)a.integer("seed", 42);

    int tokens = a.integer("tokens", 256);
    int repeat = a.integer("repeat", 2);
    std::string prompt = a.str("prompt",
        "Write a fast, clean C++20 implementation of a lock-free single-producer single-consumer ring buffer "
        "with cache-line padding, proper acquire/release memory ordering, batch push/pop, and unit tests.");
    if (a.has("prompt-file")) {
        std::vector<char> buf;
        if (!read_file(a.str("prompt-file"), buf)) die("cannot read %s", a.str("prompt-file").c_str());
        prompt.assign(buf.begin(), buf.end());
    }

    std::vector<ChatMessage> msgs = {{"user", prompt}};
    std::vector<int> ids = build_prompt(rt.tok, msgs, cfg.model.effort);

    for (int r = 0; r < repeat && !g_stop.load(); ++r) {
        rt.eng->reset_stats();
        rt.tiers->reset_stats();
        auto res = rt.run_completion(ids, sp, tokens, false, [](int) { return true; });
        if (!res.error.empty()) { fprintf(stderr, "%s\n", res.error.c_str()); return 1; }
        double gen_tps = res.t_gen > 0 ? res.n_gen / res.t_gen : 0.0;
        double pre_tps = res.t_prefill > 0 ? res.n_prompt / res.t_prefill : 0.0;
        const auto& es = rt.eng->stats();
        const auto& ts = rt.tiers->stats();
        fprintf(stderr, "pass %d/%d: prompt %d tok in %.2fs (%.1f tok/s) | gen %d tok in %.2fs = %.2f tok/s | %s\n",
                r + 1, repeat, res.n_prompt, res.t_prefill, pre_tps, res.n_gen, res.t_gen, gen_tps,
                Runtime::tier_summary(res.t1, res.t2, res.n_gen).c_str());
        const auto gs = gpu::graph_stats();
        fprintf(stderr, "  [prof ms] queue=%.1f syncA=%.1f route=%.1f la=%.1f finish=%.1f logits=%.1f end=%.1f | bell gates=%llu given_up=%llu spin=%.1fms | cpu_eval=%.1fms launches=%llu | graphs built=%llu launched=%llu single=%llu build=%.1fms\n",
                es.sec[PH_QUEUE] * 1e3, es.sec[PH_SYNC_A] * 1e3, es.sec[PH_ROUTE] * 1e3, es.sec[PH_LOOKAHEAD] * 1e3,
                es.sec[PH_FINISH] * 1e3, es.sec[PH_LOGITS] * 1e3, es.sec[PH_END] * 1e3,
                (unsigned long long)es.bell.gates, (unsigned long long)es.bell.given_up, es.bell.spin_us / 1e3,
                ts.ms_eval, (unsigned long long)es.launches,
                (unsigned long long)gs.built, (unsigned long long)gs.launched, (unsigned long long)gs.single, gs.build_ms);
    }
    rt.save_usage();
    return 0;
}

static int cmd_sweep(const CliArgs& a, const NimbleConfig& cfg, const std::string& exe_d, const std::string& root_d) {
    Runtime rt;
    rt.init(cfg, exe_d, root_d, &g_stop);

    const int tokens = a.integer("tokens", 192);
    SamplerParams sp;
    sp.temperature = (f32)a.num("temp", 0.0);
    sp.min_p = (f32)a.num("min-p", 0.005);
    sp.seed = (u64)a.integer("seed", 42);

    struct Case { const char* name; const char* prompt; };
    const Case cases[] = {
        {"code", "Write a clean C++20 lock-free SPSC ring buffer with cache-line padding and acquire/release atomics."},
        {"prose", "Explain how Linux io_uring eliminates syscall overhead for random NVMe reads in three crisp paragraphs."},
        {"reasoning", "Prove by induction that the sum of the first n odd positive integers equals n squared."},
    };

    printf("%-12s %8s %8s %10s %10s\n", "CASE", "PROMPT", "GEN", "PRE_TPS", "DEC_TPS");
    for (const auto& tc : cases) {
        if (g_stop.load()) break;
        std::vector<ChatMessage> msgs = {{"user", tc.prompt}};
        std::vector<int> ids = build_prompt(rt.tok, msgs, cfg.model.effort);
        auto res = rt.run_completion(ids, sp, tokens, false, [](int) { return true; });
        double pre_tps = res.t_prefill > 0 ? res.n_prompt / res.t_prefill : 0.0;
        double dec_tps = res.t_gen > 0 ? res.n_gen / res.t_gen : 0.0;
        printf("%-12s %8d %8d %10.1f %10.2f\n", tc.name, res.n_prompt, res.n_gen, pre_tps, dec_tps);
    }
    rt.save_usage();
    return 0;
}

static int cmd_doctor(const NimbleConfig& cfg, const std::string& cfg_src, const std::string& root_d) {
    printf("NimbleChonk Doctor (v%s, commit %s%s)\n",
           build_version().c_str(), build_commit().c_str(), build_dirty() ? ", dirty" : "");
    printf("  Root dir:   %s\n", root_d.c_str());
    printf("  Config:     %s\n", cfg_src.empty() ? "(built-in defaults)" : cfg_src.c_str());
    printf("  CPU ISA:    %s (AVX-512=%s, AVX-512 BF16=%s, AVX-VNNI=%s)\n",
           cpu_kernel_name(),
           cpu_has_avx512() ? "yes" : "no",
           cpu_has_avx512_bf16() ? "yes" : "no",
           cpu_has_avxvnni() ? "yes" : "no");
    plat::SystemMemory sm{};
    plat::query_system_memory(&sm);
    double ram_total = (double)sm.total_phys / (1024.0 * 1024.0 * 1024.0);
    double ram_avail = (double)sm.avail_phys / (1024.0 * 1024.0 * 1024.0);
    printf("  Host RAM:   %.2f GiB total, %.2f GiB available\n", ram_total, ram_avail);

    std::string ckpt = expand_yaml_string(cfg.model.checkpoint);
    std::error_code file_error;
    printf("  Model dir:  %s (%s)\n", ckpt.c_str(), plat::path_exists(ckpt) ? "found" : "MISSING");
    std::string ef2 = ckpt + "/experts2.ncx";
    if (auto size = std::filesystem::file_size(std::filesystem::path(reinterpret_cast<const char8_t*>(ef2.c_str())), file_error); !file_error) {
        printf("  experts2:   %.2f GiB (%s)\n", (double)size / (1024.0 * 1024.0 * 1024.0), ef2.c_str());
    }
    std::string vis = ckpt + "/vision.safetensors";
    printf("  vision:     %s\n", plat::path_exists(vis) ? "present (CPU Pixtral ViT)" : "not installed");

    const std::string df_target = plat::path_exists(ckpt) ? ckpt : root_d;
    uint64_t free_bytes = 0;
    if (plat::disk_free_bytes(df_target, &free_bytes)) {
        double free_gib = (double)free_bytes / (1024.0 * 1024.0 * 1024.0);
        printf("  Disk free:  %.2f GiB (%s)\n", free_gib, df_target.c_str());
    }
    printf("  GPU:\n");
    fflush(stdout);
#ifdef NC_HIP
    // Query the same visible device the engine uses, without requiring a separate management utility.
    hipDeviceProp_t props{};
    size_t free_bytes = 0, total_bytes = 0;
    hipError_t err = hipGetDeviceProperties(&props, 0);
    if (err == hipSuccess) err = hipMemGetInfo(&free_bytes, &total_bytes);
    if (err == hipSuccess) {
        int gen = gpu::hip_generation(props.gcnArchName, props.warpSize);
        if (gen) printf("    HIP target: RDNA %d (experimental)\n", gen);
        else printf("    Unsupported HIP target or wave size\n");
        printf("    HIP: %s (%s, wave%d), %.0f MiB total, %.0f MiB free\n", props.name, props.gcnArchName,
               props.warpSize, total_bytes / 1048576.0, free_bytes / 1048576.0);
    } else {
        printf("    HIP device 0 unavailable: %s\n", hipGetErrorString(err));
    }
#else
    int rc = system((std::string("nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader") + discard_stderr).c_str());
    if (rc != 0) printf("    (nvidia-smi unavailable)\n");
#endif
    printf("  Telemetry:  %s | extended=%s | endpoint=%s\n",
           cfg.telemetry.offline ? "offline" : "online",
           cfg.telemetry.extended ? "on" : "off",
           cfg.telemetry.endpoint.empty() ? "(local spool only)" : cfg.telemetry.endpoint.c_str());
    printf("  Updates:    auto_update=%s | check_on_startup=%s\n",
           cfg.updates.auto_update ? "on" : "off",
           cfg.updates.check_on_startup ? "on" : "off");
    return 0;
}

static void print_usage(FILE* out) {
    fprintf(out,
            "NimbleChonk (%s) — Native MoE Engine (core/ + handling/)\n"
            "Usage:\n"
            "  nimblechonk serve        [--config FILE] [--ckpt DIR] [--host 127.0.0.1] [--port 4001]\n"
            "  nimblechonk run          [--config FILE] [--ckpt DIR] [--prompt TEXT] [--image PATH] [--effort none|low|high|max] [--show-thinking]\n"
            "  nimblechonk bench        [--config FILE] [--ckpt DIR] [--tokens N] [--repeat R]\n"
            "  nimblechonk sweep        [--config FILE] [--ckpt DIR] [--tokens N]\n"
            "  nimblechonk topics-build [--traces FILE] [--base FILE] [--out FILE] [--clusters 64]\n"
            "  nimblechonk update       [--check] [--yes]\n"
            "  nimblechonk doctor       [--config FILE]\n"
            "  nimblechonk telemetry    [show | reset-id | extended on|off]\n"
            "  nimblechonk config       [--config FILE] [overrides...]\n"
            "Common overrides:\n"
            "  --offline  --auto-update on|off  --no-auto-update  --extended-telemetry on|off\n"
            "  --ram-gb G (24.0)  --ram-reserve-hard-gib G (3.0)  --ram-reserve-soft-gib G (4.0)\n"
            "  --vram-gb G (0=auto)  --vram-reserve-hard-mb M (300)  --vram-reserve-soft-mb M (512)\n"
            "  --cpu-hard-cap-pct P (90)  --cpu-soft-cap-pct P (80)  --rt-io-thread on|off\n"
            "  --disk-spillover on|off  --disk-cache-dir DIR  --disk-cache-max-gb G (8.0)  --disk-min-tokens N (1024)\n"
            "  --ctx N (524288)   --expfile2 auto|off|PATH  --no-lock\n"
            "  --kv-host-kv on|off  --gdp-nvfp4 on|off  --head-q6 on|off  --head-fp8 on|off\n"
            "  --mtp-experts N  --mtp-bits 2|4\n",
            build_version().c_str());
}

int main(int argc, char** argv) {
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
#ifdef SIGPIPE
    signal(SIGPIPE, SIG_IGN);
#endif
    pin_start_dir(true);

    CliArgs a = parse_cli(argc, argv);
    if (a.has("help") || a.cmd == "help" || (argc == 2 && std::string(argv[1]) == "-h")) {
        print_usage(stdout);
        return 0;
    }
    if (a.cmd.empty() && a.has("version")) {
        printf("nimblechonk %s\n", build_version().c_str());
        return 0;
    }

    std::string exe_d = get_exe_dir();
    std::string root_d = parent_dir(exe_d);
    NimbleConfig cfg;
    std::string cfg_src = load_effective_config(a, root_d, cfg);

    if (a.cmd == "config") {
        fputs(dump_yaml_config(cfg, cfg_src.empty() ? "built-in defaults" : cfg_src).c_str(), stdout);
        return 0;
    }
    if (a.cmd == "doctor") {
        return cmd_doctor(cfg, cfg_src, root_d);
    }
    if (a.cmd == "update") {
        return cmd_update(cfg, root_d, a.flag("check", false), a.flag("yes", false));
    }
    if (a.cmd == "telemetry") {
        std::string sub = a.pos.empty() ? "show" : a.pos[0];
        if (sub == "show" || sub == "status") {
            StatsReporter rep;
            TelemetryHardwareInfo hw;
            hw.model_name = cfg.model.name;
            rep.init(cfg, root_d, hw);
            fputs(rep.describe_status().c_str(), stdout);
            return 0;
        }
        if (sub == "reset-id") {
            std::string p = expand_yaml_string(cfg.telemetry.id_path);
            std::string nid = reset_installation_id(p);
            if (nid.empty()) { fprintf(stderr, "Failed to reset installation ID\n"); return 1; }
            printf("Installation ID reset (%s): %s\n", p.c_str(), nid.c_str());
            return 0;
        }
        if (sub == "extended") {
            std::string val = a.pos.size() >= 2 ? a.pos[1] : "";
            if (val != "on" && val != "off" && val != "true" && val != "false") {
                fprintf(stderr, "Usage: nimblechonk telemetry extended on|off\n");
                return 1;
            }
            bool en = (val == "on" || val == "true");
            std::string target_cfg = cfg_src.empty() ? expand_yaml_string("~/.config/nimblechonk/config.yaml") : cfg_src;
            if (!update_telemetry_extended_yaml(target_cfg, en)) {
                fprintf(stderr, "error: failed to update %s\n", target_cfg.c_str());
                return 1;
            }
            printf("Extended telemetry %s in %s\n", en ? "enabled" : "disabled", target_cfg.c_str());
            return 0;
        }
        fprintf(stderr, "Usage: nimblechonk telemetry [show | reset-id | extended on|off]\n");
        return 1;
    }
    if (a.cmd == "serve") {
        maybe_handle_startup_update(cfg, root_d, argc, argv);
        Runtime rt;
        rt.init(cfg, exe_d, root_d, &g_stop);
        return run_http_server(rt, cfg, root_d, g_stop);
    }
    if (a.cmd == "run") {
        maybe_handle_startup_update(cfg, root_d, argc, argv);
        return cmd_run(a, cfg, exe_d, root_d);
    }
    if (a.cmd == "bench") return cmd_bench(a, cfg, exe_d, root_d);
    if (a.cmd == "sweep") return cmd_sweep(a, cfg, exe_d, root_d);
    if (a.cmd == "topics-build") {
        std::string script = root_d + "/tools/topics_cluster.py";
        std::string cmd = "python3 " + shell_quote(script);
        if (a.has("traces")) cmd += " --traces " + shell_quote(a.str("traces"));
        if (a.has("base")) cmd += " --base " + shell_quote(a.str("base"));
        if (a.has("out")) cmd += " --out " + shell_quote(a.str("out"));
        if (a.has("clusters")) cmd += " --clusters " + std::to_string(a.integer("clusters", 64));
        return system(cmd.c_str()) == 0 ? 0 : 1;
    }

    print_usage(stderr);
    return 1;
}
