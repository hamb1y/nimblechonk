// reporter.cpp — Implementation of NimbleChonk daily UTC stats & opt-in extended telemetry.
#include "telemetry/reporter.h"

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif
#include <filesystem>
#include <json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <sstream>

#include "common/version.h"
#include "platform/fs.h"
#include "subprocess.h"

namespace nc {

namespace {

using Json = nlohmann::json;

std::string serialize(const Json& value) {
    return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}

double rounded(double v) {
    const double scaled = v * 100.0;
    return std::isfinite(scaled) ? std::round(scaled) / 100.0 : 0.0;
}

bool offline_env() {
    std::string value = plat::get_env("NIMBLECHONK_OFFLINE");
    for (auto& c : value) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

// Unique sibling files keep replacements on the same filesystem. Exclusive
// creation avoids truncating a stale file or following a pre-existing symlink.
std::string write_temp(const std::string& path, const std::string& contents) {
    if (path.empty()) return {};
    const auto suffix = generate_installation_id();
    if (suffix.empty()) return {};
    const std::string tmp = path + ".tmp." + suffix;
    std::error_code ec;
    auto parent = std::filesystem::path(reinterpret_cast<const char8_t*>(path.c_str())).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    if (ec) return {};
#ifdef _WIN32
    FILE* file = plat::fopen_utf8(tmp, "wbx");
    if (!file) return {};
#else
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) return {};
    FILE* file = fdopen(fd, "wb");
    if (!file) {
        close(fd);
        plat::remove_file(tmp);
        return {};
    }
#endif
    const bool written = fwrite(contents.data(), 1, contents.size(), file) == contents.size();
    if (fclose(file) == 0 && written) return tmp;
    plat::remove_file(tmp);
    return {};
}

bool write_atomic(const std::string& path, const std::string& contents) {
    const auto tmp = write_temp(path, contents);
    if (tmp.empty()) return false;
    if (plat::replace_file(tmp, path)) return true;
    plat::remove_file(tmp);
    return false;
}

std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) b--;
    return s.substr(a, b - a);
}

std::string sanitize_error_cat(const std::string& raw) {
    std::string out;
    for (char c : raw) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-') out.push_back(c);
        else if (c >= 'A' && c <= 'Z') out.push_back((char)(c - 'A' + 'a'));
    }
    if (out.empty()) return "runtime_error";
    if (out.size() > 32) out.resize(32);
    return out;
}

std::string parse_github_owner_repo(const std::string& remote_url) {
    std::string u = trim_ws(remote_url);
    std::string tail;
    const std::string https_pfx = "https://github.com/";
    const std::string http_pfx = "http://github.com/";
    const std::string ssh_pfx = "git@github.com:";
    const std::string ssh_url_pfx = "ssh://git@github.com/";
    if (u.rfind(https_pfx, 0) == 0) tail = u.substr(https_pfx.size());
    else if (u.rfind(http_pfx, 0) == 0) tail = u.substr(http_pfx.size());
    else if (u.rfind(ssh_pfx, 0) == 0) tail = u.substr(ssh_pfx.size());
    else if (u.rfind(ssh_url_pfx, 0) == 0) tail = u.substr(ssh_url_pfx.size());
    else return "";

    if (tail.size() > 4 && tail.compare(tail.size() - 4, 4, ".git") == 0) {
        tail.resize(tail.size() - 4);
    }
    while (!tail.empty() && tail.back() == '/') tail.pop_back();
    size_t slash = tail.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 >= tail.size()) return "";
    if (tail.find('/', slash + 1) != std::string::npos) return "";
    for (char c : tail) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '/';
        if (!ok) return "";
    }
    return tail;
}

} // namespace

std::string utc_day_string(int64_t unix_sec) {
    time_t t = unix_sec >= 0 ? (time_t)unix_sec : time(nullptr);
    struct tm g{};
#ifdef _WIN32
    gmtime_s(&g, &t);
#else
    gmtime_r(&t, &g);
#endif
    char buf[16];
    snprintf(buf, sizeof(buf), "%04d-%02d-%02d", g.tm_year + 1900, g.tm_mon + 1, g.tm_mday);
    return buf;
}

std::string generate_installation_id() {
    uint8_t raw[24]{};
    if (!plat::random_bytes(raw, sizeof(raw))) return {};
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(48, '0');
    for (size_t i = 0; i < 24; ++i) {
        out[2 * i] = kHex[raw[i] >> 4];
        out[2 * i + 1] = kHex[raw[i] & 0x0F];
    }
    return out;
}

bool valid_installation_id(const std::string& id) {
    if (id.size() != 48) return false;
    for (char c : id) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

std::string reset_installation_id(const std::string& path) {
    std::string id = generate_installation_id();
    if (id.empty() || !write_atomic(path, id + "\n")) return {};
    return id;
}

std::string load_or_create_installation_id(const std::string& path) {
    if (FILE* f = plat::fopen_utf8(path, "rb")) {
        char buf[128]{};
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        std::string existing = trim_ws(std::string(buf, n));
        if (valid_installation_id(existing)) return existing;
    }
    return reset_installation_id(path);
}

void detect_public_github_fork(const std::string& root_dir, bool offline, bool& is_public_fork, std::string& public_repo) {
    is_public_fork = false;
    public_repo.clear();
    if (offline || offline_env() || root_dir.empty()) return;

    int rc = -1;
    std::string remote = run_capture("git -C " + shell_quote(root_dir) + " remote get-url origin" + discard_stderr, &rc);
    if (rc != 0) return;
    std::string slug = parse_github_owner_repo(remote);
    if (slug.empty()) return;

    // Lowercase compare against upstream canonical repo
    std::string low = slug;
    for (char& c : low) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    if (low == "hamb1y/nimblechonk") return;

    // Verify public reachability without any credentials; private repos return 404 and are never reported.
    std::string code = trim_ws(run_capture(
        std::string("curl -q -sS --max-time 3 -o ") + discard_output +
        " -w \"%{http_code}\" -H \"User-Agent: nimblechonk\" --url " +
        shell_quote("https://api.github.com/repos/" + slug) + discard_stderr, &rc));
    if (rc == 0 && code == "200") {
        is_public_fork = true;
        public_repo = slug;
    }
}

StatsReporter::~StatsReporter() {
    stop();
}

void StatsReporter::init(const NimbleConfig& cfg, const std::string& root_dir, const TelemetryHardwareInfo& hw) {
    std::lock_guard<std::mutex> lk(mu_);
    root_dir_ = root_dir;
    hw_ = hw;
    offline_ = cfg.telemetry.offline || offline_env();
    fork_checked_ = fork_public_ = false;
    fork_repo_.clear();
    extended_ = cfg.telemetry.extended;
    id_path_ = expand_yaml_string(cfg.telemetry.id_path);
    spool_path_ = expand_yaml_string(cfg.telemetry.spool_path);
    endpoint_ = cfg.telemetry.endpoint;
    if (const char* env_url = std::getenv("NIMBLECHONK_STATS_URL"); env_url && *env_url) {
        endpoint_ = env_url;
    }
    while (!endpoint_.empty() && endpoint_.back() == '/') endpoint_.pop_back();

    install_id_ = load_or_create_installation_id(id_path_);
    load_spool_locked();

    // Ensure today's entry exists for DAU tracking
    const std::string today = utc_day_string();
    auto& e = spool_[today];
    if (e.day.empty()) e.day = today;
    save_spool_locked();
}

void StatsReporter::start_scheduler() {
    if (running_.exchange(true)) return;
    sched_thread_ = std::thread([this]() { scheduler_loop(); });
}

void StatsReporter::stop() {
    if (!running_.exchange(false)) return;
    if (sched_thread_.joinable()) sched_thread_.join();
}

void StatsReporter::record_generation(uint64_t gen_tokens, double decode_tps, double prefill_tps) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string today = utc_day_string();
    auto& e = spool_[today];
    if (e.day.empty()) e.day = today;
    e.tokens += gen_tokens;
    e.requests += 1;
    if (std::isfinite(decode_tps) && decode_tps > 0.0) {
        if (decode_tps > e.decode_tps_peak) e.decode_tps_peak = decode_tps;
        e.decode_tps_sum += decode_tps;
        e.decode_samples += 1;
    }
    if (std::isfinite(prefill_tps) && prefill_tps > e.prefill_tps_peak) e.prefill_tps_peak = prefill_tps;
    // Prune finalized entries older than 90 days in-memory too
    while (spool_.size() > 90 && spool_.begin()->second.finalized) {
        spool_.erase(spool_.begin());
    }
    save_spool_locked();
}

void StatsReporter::record_error(const std::string& category) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string today = utc_day_string();
    auto& e = spool_[today];
    if (e.day.empty()) e.day = today;
    e.errors[sanitize_error_cat(category)] += 1;
    save_spool_locked();
}

void StatsReporter::load_spool_locked() {
    spool_.clear();
    std::ifstream file(std::filesystem::path(reinterpret_cast<const char8_t*>(spool_path_.c_str())), std::ios::binary);
    if (!file) return;
    const auto j = Json::parse(file, nullptr, false);
    const auto days = j.find("days");
    if (days == j.end() || !days->is_array()) return;
    auto count = [](const Json& value) -> uint64_t {
        if (value.is_number_unsigned()) return value.get<uint64_t>();
        if (value.is_number_integer()) return std::max<int64_t>(0, value.get<int64_t>());
        return 0;
    };
    for (const auto& jd : *days) {
        if (!jd.is_object() || !jd.contains("day") || !jd["day"].is_string()) continue;
        DailySpoolEntry e;
        e.day = jd["day"].get<std::string>();
        if (e.day.size() != 10) continue;
        auto counter = [&](const char* name) -> uint64_t {
            return jd.contains(name) ? count(jd[name]) : 0;
        };
        auto speed = [&](const char* name) {
            return jd.contains(name) && jd[name].is_number() ? jd[name].get<double>() : 0.0;
        };
        e.tokens = counter("tokens");
        e.requests = counter("requests");
        e.reported_tokens = counter("reported_tokens");
        e.finalized = jd.contains("finalized") && jd["finalized"] == true;
        e.decode_tps_peak = speed("decode_tps_peak");
        e.decode_tps_sum = speed("decode_tps_sum");
        e.decode_samples = counter("decode_samples");
        e.prefill_tps_peak = speed("prefill_tps_peak");
        if (jd.contains("errors") && jd["errors"].is_object()) {
            for (const auto& [name, n] : jd["errors"].items()) {
                e.errors[sanitize_error_cat(name)] = count(n);
            }
        }
        spool_[e.day] = std::move(e);
    }
}

void StatsReporter::save_spool_locked() const {
    if (spool_path_.empty()) return;
    Json days = Json::array();
    const size_t skip = spool_.size() > 90 ? spool_.size() - 90 : 0;
    size_t idx = 0;
    for (const auto& [day, e] : spool_) {
        if (idx++ < skip && e.finalized) continue;
        days.push_back({
            {"day", day}, {"tokens", e.tokens}, {"requests", e.requests},
            {"reported_tokens", e.reported_tokens}, {"finalized", e.finalized},
            {"decode_tps_peak", e.decode_tps_peak}, {"decode_tps_sum", e.decode_tps_sum},
            {"decode_samples", e.decode_samples}, {"prefill_tps_peak", e.prefill_tps_peak},
            {"errors", e.errors},
        });
    }
    write_atomic(spool_path_, serialize({{"installation_id", install_id_}, {"days", std::move(days)}}) + "\n");
}

static std::string make_payload(const DailySpoolEntry& e, const std::string& id,
                                const TelemetryHardwareInfo& hw, bool extended,
                                bool fork_public, const std::string& fork_repo) {
    Json payload = {{"event", "daily_report"}, {"id", id}, {"day", e.day}, {"tokens", e.tokens}};
    if (extended) {
        const double avg = e.decode_samples ? e.decode_tps_sum / e.decode_samples : 0.0;
        payload["extended"] = {
            {"version", build_version()}, {"commit", build_commit()}, {"dirty", build_dirty()},
            {"fork_public", fork_public}, {"model", hw.model_name},
            {"hardware", {
                {"gpu", hw.gpu_name}, {"vram_gb", rounded(hw.vram_total_gb)},
                {"cpu_cores", hw.cpu_cores}, {"ram_gb", rounded(hw.ram_total_gb)},
                {"cpu_isa", hw.cpu_isa},
            }},
            {"hardware_used", {
                {"gpu_arch", hw.gpu_arch}, {"vram_slab_gb", rounded(hw.vram_slab_gb)},
                {"ram_arena_gib", rounded(hw.ram_arena_gib)}, {"cpu_threads", hw.cpu_threads},
            }},
            {"speeds", {
                {"decode_tps_peak", rounded(e.decode_tps_peak)}, {"decode_tps_avg", rounded(avg)},
                {"prefill_tps_peak", rounded(e.prefill_tps_peak)},
            }},
            {"requests", e.requests}, {"errors", e.errors},
        };
        if (fork_public && !fork_repo.empty()) payload["extended"]["fork_repo"] = fork_repo;
    }
    return serialize(payload);
}

std::string StatsReporter::build_payload_json(const std::string& day) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = spool_.find(day);
    DailySpoolEntry empty;
    empty.day = day;
    return make_payload(it == spool_.end() ? empty : it->second, install_id_, hw_, extended_,
                        fork_public_, fork_repo_);
}

bool StatsReporter::post_day_payload(const std::string& payload_json) const {
    if (offline_ || offline_env() || endpoint_.empty() || install_id_.empty()) return false;
    const auto tmp = write_temp(spool_path_, payload_json);
    if (tmp.empty()) return false;
    int rc = -1;
    const auto url = endpoint_ + "/v1/nimblechonk/events";
    const auto code = trim_ws(run_capture(
        std::string("curl -q -sS --globoff --max-time 5 -o ") + discard_output +
        " -w \"%{http_code}\" -H \"Content-Type: application/json\" --data-binary " +
        shell_quote("@" + tmp) + " --url " + shell_quote(url) + discard_stderr, &rc));
    plat::remove_file(tmp);
    return rc == 0 && (code == "200" || code == "201" || code == "202" || code == "204");
}

int StatsReporter::flush_pending(bool include_today) {
    if (offline_ || offline_env() || endpoint_.empty() || install_id_.empty()) return 0;

    // Lazily run public-only fork check once if extended telemetry is opted in
    bool need_fork_check = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (extended_ && !fork_checked_) {
            fork_checked_ = true;
            need_fork_check = true;
        }
    }
    if (need_fork_check) {
        bool pub = false;
        std::string slug;
        detect_public_github_fork(root_dir_, offline_, pub, slug);
        std::lock_guard<std::mutex> lk(mu_);
        fork_public_ = pub;
        fork_repo_ = slug;
    }

    const std::string today = utc_day_string();
    std::vector<std::string> to_send;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& kv : spool_) {
            const auto& e = kv.second;
            if (e.day < today) {
                if (!e.finalized || e.tokens > e.reported_tokens) to_send.push_back(e.day);
            } else if (include_today && e.day == today) {
                if (e.tokens > e.reported_tokens || e.reported_tokens == 0) to_send.push_back(e.day);
            }
        }
    }

    int sent = 0;
    for (const auto& day : to_send) {
        std::string payload;
        uint64_t sent_tokens;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = spool_.find(day);
            if (it == spool_.end()) continue;
            sent_tokens = it->second.tokens;
            payload = make_payload(it->second, install_id_, hw_, extended_, fork_public_, fork_repo_);
        }
        if (post_day_payload(payload)) {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = spool_.find(day);
            if (it != spool_.end()) {
                // Tokens generated during the upload still need to be sent.
                auto& e = it->second;
                e.reported_tokens = std::max(e.reported_tokens, sent_tokens);
                if (day < today) e.finalized = e.reported_tokens == e.tokens;
                save_spool_locked();
            }
            sent++;
        } else {
            // Stop on first network failure; will catch up automatically on next schedule tick
            break;
        }
    }
    return sent;
}

void StatsReporter::scheduler_loop() {
    // Catch up any missed prior UTC days shortly after startup
    for (int i = 0; i < 30 && running_.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (running_.load()) flush_pending(false);

    std::string last_utc_day = utc_day_string();
    while (running_.load()) {
        for (int i = 0; i < 300 && running_.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        if (!running_.load()) break;
        std::string cur_day = utc_day_string();
        if (cur_day != last_utc_day) {
            // 00:00 UTC rollover -> report completed UTC day(s)
            last_utc_day = cur_day;
            flush_pending(false);
        } else {
            // Also retry any previously missed prior days when connectivity resumes
            flush_pending(false);
        }
    }
}

std::string StatsReporter::describe_status() const {
    const std::string today = utc_day_string();
    std::string payload = build_payload_json(today);
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t lifetime_tokens = 0;
    int pending_days = 0;
    for (const auto& kv : spool_) {
        lifetime_tokens += kv.second.tokens;
        if (kv.second.day < today && !kv.second.finalized) pending_days++;
    }
    std::ostringstream os;
    os << "NimbleChonk Telemetry Status\n"
       << "  mode:            " << (offline_ ? "offline (--offline: zero network calls)" : "online (00:00 UTC daily + catch-up)") << "\n"
       << "  basic stats:     " << (offline_ ? "paused (--offline)" : "active (installation ID, DAU/WAU/MAU, daily tokens)") << "\n"
       << "  extended stats:  " << (extended_ ? "enabled (opt-in)" : "disabled (opt-in via `nimblechonk telemetry extended on`)") << "\n"
       << "  installation_id: " << install_id_ << " (" << id_path_ << ")\n"
       << "  endpoint:        " << (endpoint_.empty() ? "(not configured; spooling locally until configured)" : endpoint_) << "\n"
       << "  spool:           " << spool_.size() << " UTC day(s), " << lifetime_tokens << " cumulative tokens, "
       << pending_days << " prior day(s) pending catch-up\n"
       << "  sample payload (" << today << "):\n"
       << "    " << payload << "\n";
    return os.str();
}

} // namespace nc
