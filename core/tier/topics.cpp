// topics.cpp - see topics.h
#include "topics.h"
#include "platform/cpu.h"
#include "platform/fs.h"
#include "platform/io.h"
#include "platform/platform.h"

#include <algorithm>
#include <numeric>

namespace nc::topics {
namespace {
struct Header {
    char magic[8];
    u32 version, n_ord, n_exp, rows;
    u64 ident, hash, zero;
};
static_assert(sizeof(Header) == 48, "library file header");

u64 mix(u64 h, const u8* p, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { u64 v; memcpy(&v, p + i, 8); h = (h ^ v) * 0x100000001B3ull; h ^= h >> 29; }
    for (; i < n; i++) h = (h ^ p[i]) * 0x100000001B3ull;
    return h ^ (h >> 32);
}
u64 file_hash(Header h, const std::vector<u8>& q) {
    h.hash = 0;
    return mix(mix(0xCBF29CE484222325ull, (const u8*)&h, sizeof h), q.data(), q.size());
}
struct Handle {
    plat::FileHandle h{};
    ~Handle() { if (h) plat::close_file(h); }
};
} // namespace

void add_row(Library& l, const u32* counts, u64 tokens) {
    const size_t n = l.n(), at = l.q.size();
    l.q.resize(at + n);
    for (size_t g = 0; g < n; g++) {
        const double f = tokens ? std::min(1.0, (double)counts[g] / (double)tokens) : 0.0;
        l.q[at + g] = (u8)std::lround(255.0 * std::sqrt(f));
    }
    l.rows++;
}

bool save(const std::string& path, const Library& l, std::string* why) {
    if (l.rows < 1 || l.rows > MAX_ROWS || l.q.size() != (size_t)l.rows * l.n() || !l.n()) { *why = "nothing to write, or too many rows"; return false; }
    Header hd;
    memcpy(hd.magic, "NCTOPIC1", 8);
    hd.version = 1;
    hd.n_ord = (u32)l.n_ord; hd.n_exp = (u32)l.n_exp; hd.rows = (u32)l.rows;
    hd.ident = l.ident;
    hd.hash = hd.zero = 0;
    hd.hash = file_hash(hd, l.q);
    const std::string tmp = path + ".tmp";
    {
        uint32_t err = 0;
        Handle f{plat::open_file(tmp, plat::OPEN_WRITE | plat::OPEN_CREATE_ALWAYS | plat::OPEN_EXCLUSIVE, nullptr, &err)};
        uint32_t put = 0;
        if (!f.h || plat::write_sync(f.h, &hd, sizeof hd, &put, &err) != plat::IoStatus::Ok || put != sizeof hd ||
            plat::write_sync(f.h, l.q.data(), (uint32_t)l.q.size(), &put, &err) != plat::IoStatus::Ok || put != l.q.size() || !plat::flush_file(f.h)) {
            *why = strf("cannot write %s (%s)", tmp.c_str(), plat::error_string(err ? err : plat::last_error()).c_str());
            return false;
        }
    }
    uint32_t rerr = 0;
    if (!plat::replace_file(tmp, path, &rerr)) {
        *why = strf("cannot rename %s (%s)", tmp.c_str(), plat::error_string(rerr).c_str());
        return false;
    }
    return true;
}

LibraryPtr load(const std::string& path, int n_ord, int n_exp, u64 ident, std::string* why) {
    uint32_t err = 0;
    Handle f{plat::open_file(path, plat::OPEN_READ | plat::OPEN_EXISTING, nullptr, &err)};
    if (!f.h) { *why = strf("cannot open it (%s)", plat::error_string(err).c_str()); return nullptr; }
    Header hd;
    uint32_t got = 0;
    uint64_t sz = 0;
    if (!plat::file_size(f.h, &sz) || plat::read_sync(f.h, &hd, sizeof hd, &got) != plat::IoStatus::Ok || got != sizeof hd) { *why = "too short"; return nullptr; }
    if (memcmp(hd.magic, "NCTOPIC1", 8) != 0 || hd.version != 1 || hd.zero != 0) { *why = "not a library of a known version (1)"; return nullptr; }
    if (n_ord < 1 || n_exp < 1 || hd.n_ord != (u32)n_ord || hd.n_exp != (u32)n_exp) { *why = "made for a different number of experts"; return nullptr; }
    if (hd.rows < 1 || hd.rows > (u32)MAX_ROWS) { *why = strf("%u rows (1 to %d)", hd.rows, MAX_ROWS); return nullptr; }
    const u64 bytes = (u64)hd.rows * (u64)n_ord * (u64)n_exp;
    if (bytes > 0x40000000ull || sz != sizeof hd + bytes) { *why = "unexpected file size"; return nullptr; }
    const std::string any_id = plat::get_env("NC_TOPICS_ANY_IDENT");
    if (hd.ident != ident && !(!any_id.empty() && any_id[0] == '1')) { *why = "made for a different checkpoint"; return nullptr; }
    auto l = std::make_shared<Library>();
    l->n_ord = n_ord; l->n_exp = n_exp; l->rows = (int)hd.rows;
    l->ident = hd.ident;
    l->q.resize((size_t)bytes);
    if (plat::read_sync(f.h, l->q.data(), (uint32_t)bytes, &got) != plat::IoStatus::Ok || got != (uint32_t)bytes) { *why = "cannot read the rows"; return nullptr; }
    if (file_hash(hd, l->q) != hd.hash) { *why = "damaged (its hash does not match)"; return nullptr; }
    return l;
}

// ------------------------------------------------------------------------------------------------ model
static f32 rate(int b) { const f32 x = (f32)b * (1.0f / 255.0f); return x * x; }

Model::Model(LibraryPtr l) : l_(std::move(l)), lp_((size_t)l_->rows * 256), idf_(l_->n(), 1.0f) {
    const size_t n = l_->n();
    for (int b = 0; b < 256; b++) seen_[b] = 1.0f - std::exp(-500.0f * rate(b));
    std::vector<int> df(n, 0);
    for (int r = 0; r < l_->rows; r++) {
        const u8* q = l_->q.data() + (size_t)r * n;
        double mean = 0;
        for (size_t g = 0; g < n; g++) {
            mean += rate(q[g]);
            if (q[g] >= 24) df[g]++; // active in this cluster (rate >= ~0.88%)
        }
        mean /= (double)n;
        for (int b = 0; b < 256; b++) lp_[(size_t)r * 256 + (size_t)b] = (f32)std::log(0.9 * rate(b) + 0.1 * mean + 1e-4);
    }
    // Smooth inverse cluster-frequency weighting: domain-specific experts carry stronger topic signal
    // than ubiquitous syntax/punctuation experts, clamped to [0.5, 2.0] for numerical stability.
    const double denom_base = (double)l_->rows + 1.0;
    for (size_t g = 0; g < n; g++) {
        double raw = std::log(denom_base / ((double)df[g] + 1.0)) + 0.5;
        idf_[g] = (f32)std::clamp(raw, 0.5, 2.0);
    }
}

std::vector<double> Model::weights_weighted(const std::vector<f32>& counts) const {
    const size_t n = l_->n();
    if (counts.size() != n) die("topics: %zu counts for %zu experts", counts.size(), n);
    std::vector<std::pair<u32, f32>> used;               // (expert, weighted_uses)
    used.reserve(2048);
    double sum = 0;
    for (size_t g = 0; g < n; g++) {
        if (counts[g] > 1e-6f) {
            const f32 wu = counts[g] * idf_[g];
            used.push_back({(u32)g, wu});
            sum += (double)wu;
        }
    }
    std::vector<double> w((size_t)l_->rows, 0.0);
    for (int r = 0; r < l_->rows && sum > 0; r++) {
        const u8* q = l_->q.data() + (size_t)r * n;
        const f32* t = lp_.data() + (size_t)r * 256;
        double s = 0;
        for (const auto& u : used) s += (double)u.second * t[q[u.first]];
        w[(size_t)r] = s / sum;
    }
    const double top = *std::max_element(w.begin(), w.end());
    // Slightly sharper temperature (0.16 vs 0.20) once IDF reduces noise, giving tighter cluster focus
    double z = 0;
    for (double& x : w) z += x = std::exp((x - top) / 0.16);
    for (double& x : w) x /= z;
    return w;
}

std::vector<double> Model::weights(const std::vector<u32>& counts) const {
    std::vector<f32> fc(counts.size());
    for (size_t i = 0; i < counts.size(); i++) fc[i] = (f32)counts[i];
    return weights_weighted(fc);
}

std::vector<f32> Model::predict(const std::vector<double>& w) const {
    const size_t n = l_->n();
    if (w.size() != (size_t)l_->rows) die("topics: %zu weights for %d rows", w.size(), l_->rows);
    std::vector<f32> p(n, 0.0f);
    for (int r = 0; r < l_->rows; r++) {
        const f32 x = (f32)w[(size_t)r];
        if (!(x > 1e-6f)) continue;
        const u8* q = l_->q.data() + (size_t)r * n;
        f32 t[256];
        for (int b = 0; b < 256; b++) t[b] = x * seen_[b];
        for (size_t g = 0; g < n; g++) p[g] += t[q[g]];
    }
    return p;
}

std::vector<f32> prior_of(const std::vector<f32>& score) {
    const size_t n = score.size();
    std::vector<int> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return score[(size_t)a] > score[(size_t)b]; });
    std::vector<f32> p(n);
    for (size_t i = 0; i < n; i++) p[(size_t)o[i]] = (f32)(0.5 * (1.0 - (double)i / (double)n));
    return p;
}

// ------------------------------------------------------------------------------------------------ worker
Worker::Worker(LibraryPtr l) : m_(std::move(l)), th_([this] { run(); }) {}
Worker::~Worker() {
    { std::lock_guard<std::mutex> g(mu_); quit_ = true; }
    cv_.notify_one();
    th_.join();
}
void Worker::post(std::vector<u32> counts, std::vector<f32> history) {
    if (counts.size() != m_.lib().n() || history.size() != counts.size()) die("topics: counts of %zu experts, %zu expected", counts.size(), m_.lib().n());
    { std::lock_guard<std::mutex> g(mu_); counts_.swap(counts); history_.swap(history); job_ = true; ready_ = false; gen_++; }
    cv_.notify_one();
}
bool Worker::take(std::vector<f32>& prior) {
    std::unique_lock<std::mutex> g(mu_, std::try_to_lock);
    if (!g.owns_lock() || !ready_) return false;
    prior.swap(out_);
    ready_ = false;
    return true;
}
void Worker::cancel() {
    std::lock_guard<std::mutex> g(mu_);
    job_ = ready_ = false;
    prev_counts_.clear();
    ema_counts_.clear();
    gen_++;
}
void Worker::run() {
    plat::set_current_thread_low_priority();       // the engine's threads come first
    std::vector<u32> c;
    std::vector<f32> history;
    std::vector<u32> prev_local;
    std::vector<f32> ema_local;
    u64 last_cancel_gen = 0;
    std::unique_lock<std::mutex> g(mu_);
    for (;;) {
        cv_.wait(g, [&] { return quit_ || job_; });
        if (quit_) return;
        job_ = false;
        const u64 id = gen_;
        const bool reset_ema = prev_counts_.empty() || id != last_cancel_gen + 1;
        c.swap(counts_);
        history.swap(history_);
        prev_counts_ = c;
        g.unlock();

        const size_t n = c.size();
        if (reset_ema || prev_local.size() != n || ema_local.size() != n) {
            prev_local.assign(n, 0);
            ema_local.assign(n, 0.0f);
        }
        // Exponential-forgetting recent activation focus + session context blend (70% recent EMA / 30% cumulative)
        constexpr f32 kDecay = 0.65f;
        std::vector<f32> blended(n);
        bool reset_detected = false;
        for (size_t i = 0; i < n; i++) {
            if (c[i] < prev_local[i]) { reset_detected = true; break; }
        }
        if (reset_detected) {
            std::fill(prev_local.begin(), prev_local.end(), 0);
            std::fill(ema_local.begin(), ema_local.end(), 0.0f);
        }
        for (size_t i = 0; i < n; i++) {
            const f32 delta = (f32)(c[i] - prev_local[i]);
            prev_local[i] = c[i];
            ema_local[i] = kDecay * ema_local[i] + delta;
            blended[i] = 0.70f * ema_local[i] + 0.30f * (f32)c[i];
        }

        std::vector<double> w = m_.weights_weighted(blended);
        std::vector<f32> p = m_.predict(w);
        // Online co-activation boost: gently prioritize experts actively firing in the current EMA window
        // so hot cluster peers stay pinned in RAM across turn transitions.
        for (size_t i = 0; i < n; i++) {
            const f32 recent_boost = (ema_local[i] > 0.0f) ? (0.35f * std::min(1.0f, ema_local[i] * 0.25f)) : 0.0f;
            p[i] = history[i] + LIBRARY_WEIGHT * (p[i] + recent_boost);
        }
        p = prior_of(p);
        g.lock();
        last_cancel_gen = id;
        if (id == gen_) { out_.swap(p); ready_ = true; }
    }
}

} // namespace nc::topics
