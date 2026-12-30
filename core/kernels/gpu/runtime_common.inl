// Included in nc::gpu by the selected backend. Keep scheduling and accounting identical on both drivers.
static std::mutex g_held_mu;
static std::unordered_map<dptr, size_t> g_held;
static std::atomic<u64> g_held_bytes{0};
static std::atomic<double> g_held_ms{0};
u64 device_bytes() { return g_held_bytes.load(); }
double device_alloc_ms() { return g_held_ms.load(); }
static void held_add(size_t bytes) {
    g_held_bytes += bytes;
    g_held_ms.store(allocation_clock_ms());
}
void device_note(long long bytes) { if (bytes >= 0) held_add((size_t)bytes); else g_held_bytes -= (u64)-bytes; }
static void track_allocation(dptr p, size_t bytes) {
    std::lock_guard<std::mutex> g(g_held_mu);
    g_held[p] = bytes;
    held_add(bytes);
}
static void forget_allocation(dptr p) {
    std::lock_guard<std::mutex> g(g_held_mu);
    auto it = g_held.find(p);
    if (it != g_held.end()) { g_held_bytes -= it->second; g_held.erase(it); }
}
dptr alloc(size_t bytes) {
    const dptr p = try_alloc(bytes);
    if (!p) die("GPU out of memory: wanted %.1f MB, %.1f MB free", bytes / 1e6, mem_free() / 1e6);
    return p;
}

static std::mutex g_ksrc_mu;
static u64 g_ksrc_hash = 0xCBF29CE484222325ull;
u64 kernel_source_hash() { std::lock_guard<std::mutex> lk(g_ksrc_mu); return g_ksrc_hash; }
static thread_local bool g_side = false;          // use_context() was called on this thread
static std::atomic<SideRule> g_side_rule{SideRule::cached_only};
static thread_local double g_side_sec = 0;
void set_side_rule(SideRule r) { g_side_rule.store(r); }
void side_wait() {
    if (!g_side) return;
    while (g_side_rule.load() == SideRule::cached_only && g_side_sec > 2.0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (g_side_rule.load() == SideRule::stop) throw SideStopped();
}
static void begin_compile(const char* source) {
    NC_CHECK(g_init, "gpu::init() not called");
    if (g_side) {
        if (g_side_rule.load() == SideRule::stop) throw SideStopped();
        return;
    }
    std::lock_guard<std::mutex> lk(g_ksrc_mu);
    for (const unsigned char* p = (const unsigned char*)source; *p; p++) g_ksrc_hash = (g_ksrc_hash ^ *p) * 0x100000001B3ull;
}
static void end_compile(const Timer& t) {
    device_note(0);
    if (g_side) g_side_sec += t.sec();
}

// ---- kernel probe (cuda.h kprobe_bytes; measurement only, NC_KPROBE=1)
struct KpRec { Fn f; Event e0, e1; u64 bytes; u32 thr; };
struct KpAgg { u64 n = 0; double ms = 0, ms_max = 0; u64 bytes = 0; u32 thr = 0; };
static std::mutex g_kp_mu;
static std::vector<KpRec> g_kp_pend;
static std::vector<Event> g_kp_free;
static std::unordered_map<Fn, std::string> g_kp_names;
static std::vector<std::pair<Fn, KpAgg>> g_kp_agg;
static thread_local u64 g_kp_bytes = 0;
void kprobe_bytes(u64 n) { g_kp_bytes = n; }
static Fn named_function(Fn f, Module* m, const char* entry) {
    std::lock_guard<std::mutex> lk(g_kp_mu);
    g_kp_names.emplace(f, m->name + ":" + entry);
    return f;
}
static void kp_drain() {                                    // caller holds g_kp_mu
    for (const KpRec& r : g_kp_pend) {
        const float ms = probe_ms(r.e0, r.e1);
        KpAgg* a = nullptr;
        for (auto& p : g_kp_agg) if (p.first == r.f) { a = &p.second; break; }
        if (!a) { g_kp_agg.push_back({r.f, KpAgg()}); a = &g_kp_agg.back().second; }
        a->n++; a->ms += ms; a->ms_max = std::max(a->ms_max, (double)ms); a->bytes += r.bytes; a->thr = r.thr;
        g_kp_free.push_back(r.e0); g_kp_free.push_back(r.e1);
    }
    g_kp_pend.clear();
}
static void kp_report() {
    std::lock_guard<std::mutex> lk(g_kp_mu);
    kp_drain();
    double tot = 0;
    for (auto& p : g_kp_agg) tot += p.second.ms;
    fprintf(stderr, "kprobe: %zu kernel entry points, %.3f ms of GPU time in total\n", g_kp_agg.size(), tot);
    fprintf(stderr, "kprobe: %-34s %9s %11s %9s %9s %13s %8s %9s\n", "kernel", "calls", "total ms", "mean us", "max us", "bytes/call", "GB/s", "threads");
    std::sort(g_kp_agg.begin(), g_kp_agg.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    for (auto& p : g_kp_agg) {
        const KpAgg& a = p.second;
        fprintf(stderr, "kprobe: %-34s %9llu %11.3f %9.2f %9.1f %13.0f %8.1f %9u\n", g_kp_names.at(p.first).c_str(), (unsigned long long)a.n, a.ms,
                1000.0 * a.ms / (double)a.n, 1000.0 * a.ms_max, (double)a.bytes / (double)a.n, a.ms > 0 ? (double)a.bytes / (a.ms * 1e6) : 0.0, a.thr);
    }
}
bool kprobe_active() {
    static const bool enabled = [] {
        const char* e = getenv("NC_KPROBE");
        if (!e || e[0] != '1' || !g_async_ok) return false;
        atexit(kp_report);
        fprintf(stderr, "kprobe: on (timing events around every kernel launch: measurement only, slower host)\n");
        return true;
    }();
    return enabled;
}
static Event kp_event() {
    if (g_kp_free.empty()) return event_create(false, true);
    Event e = g_kp_free.back(); g_kp_free.pop_back(); return e;
}

static u64 g_launches = 0;
u64 launch_count() { return g_launches; }
void launch(Fn f, u32 gx, u32 gy, u32 gz, u32 bx, u32 by, u32 bz, u32 shared_bytes, void** args) {
    g_launches++;
    if (graph_take(f, gx, gy, gz, bx, by, bz, shared_bytes, args)) return;
    launch_now(f, gx, gy, gz, bx, by, bz, shared_bytes, args);
}
void launch_now(Fn f, u32 gx, u32 gy, u32 gz, u32 bx, u32 by, u32 bz, u32 shared_bytes, void** args) {
    if (kprobe_active()) {                                  // graphs and the probe are mutually exclusive
        std::lock_guard<std::mutex> lk(g_kp_mu);
        Event e0 = kp_event(), e1 = kp_event();
        record(e0);
        driver_launch(f, gx, gy, gz, bx, by, bz, shared_bytes, args);
        record(e1);
        g_kp_pend.push_back({f, e0, e1, g_kp_bytes, gx * gy * gz * bx * by * bz});
        g_kp_bytes = 0;
        if (g_kp_pend.size() >= 4096) kp_drain();
        return;
    }
    g_kp_bytes = 0;
    driver_launch(f, gx, gy, gz, bx, by, bz, shared_bytes, args);
}

void flush(Stream s) { (void)stream_done(s); }
void flush() { flush(current_stream()); }
void record(Event e) { record(e, current_stream()); }
void upload_async(dptr dst, const void* src, size_t bytes) { upload_async(dst, src, bytes, current_stream()); }
void download_async(void* dst, dptr src, size_t bytes) { download_async(dst, src, bytes, current_stream()); }
u64 event_spin(Event e, double timeout_s) {
    u64 n = 0;
    Timer t;
    for (;;) {
        n++;
        if (event_done(e)) return n;
        if ((n & 1023) == 0 && t.sec() > timeout_s) die("event_spin: event not complete after %.1f s (never flushed / recorded?)", timeout_s);
        _mm_pause();
    }
}
static thread_local dptr g_run_if = 0;
void set_run_if(dptr p) { g_run_if = p; }
dptr run_if() { return g_run_if; }
u64 spin_u32(const volatile u32* p, u32 value, double timeout_s) {
    graph_cut();
    u64 n = 0;
    Timer t;
    for (;;) {
        n++;
        if (*p == value) { std::atomic_thread_fence(std::memory_order_acquire); return n; }
        if ((n & 4095) == 0 && t.sec() > timeout_s) die("spin_u32: flag is %u, expected %u after %.1f s", *p, value, timeout_s);
        _mm_pause();
    }
}

// ---- weight run-ahead (cuda.h). RDNA2 has no equivalent of the NVIDIA L2 hint:
// do not enqueue ranges or extend the grid with prefetch blocks there.
AheadTune ahead_tune;
static thread_local AheadArg g_ahead{};
static thread_local int g_ahead_n = 0;
void run_ahead(dptr p, size_t bytes) {
#ifdef NC_HIP
    (void)p; (void)bytes;
#else
    if (!p || g_ahead_n >= kAheadRanges) return;
    size_t have = 0;
    for (int i = 0; i < g_ahead_n; i++) have += (size_t)g_ahead.n[i] * 32;
    bytes = std::min(bytes, have < kAheadMaxBytes ? kAheadMaxBytes - have : 0);
    if (bytes < 32) return;
    g_ahead.p[g_ahead_n] = p & ~(dptr)31;
    g_ahead.n[g_ahead_n++] = (u32)(bytes / 32);             // whole sectors inside the range
#endif
}
bool ahead_pending() { return g_ahead_n > 0; }
int ahead_take(AheadArg* a, int grid, int threads) {
    memset(a, 0, sizeof *a);
    if (!g_ahead_n) { a->first = grid; return 0; }
    *a = g_ahead;
    size_t lines = 0;
    for (int i = 0; i < g_ahead_n; i++) lines += g_ahead.n[i];
    g_ahead = AheadArg{};
    g_ahead_n = 0;
    a->first = grid;
    a->blocks = (int)std::max<size_t>(1, std::min<size_t>((size_t)std::max(1, ahead_tune.blocks), (lines + (size_t)threads - 1) / (size_t)threads));
    a->loads = std::max(1, ahead_tune.loads);
    return a->blocks;
}
const char* const AHEAD_KSRC = R"KS(
struct AheadArg { unsigned long long p[4]; unsigned n[4]; int first, blocks, loads, pad; };
__device__ __forceinline__ bool ahead_block(const AheadArg& a) {
    if ((int)blockIdx.x < a.first) return false;
#ifndef NC_HIP
    unsigned i = (blockIdx.x - a.first) * blockDim.x + threadIdx.x;
    const unsigned step = a.blocks * blockDim.x;
    for (int r = 0; r < 4; ++r) {
        for (; i < a.n[r]; i += step) asm volatile("prefetch.global.L2 [%0];" :: "l"(a.p[r] + 32ull * i));
        i -= a.n[r];
    }
#endif
    return true;
}
)KS";
