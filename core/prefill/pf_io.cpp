// pf_io.cpp — see pf_io.h.
#include "pf_io.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

#include "kernels/gpu/cuda.h"
#include "platform/cpu.h"
#include "platform/io.h"
#include "platform/platform.h"

namespace nc::prefill {

namespace {
constexpr u64 kSector = 4096;
constexpr uintptr_t kKeySsd = 1;
constexpr uintptr_t kKeyHost = 2;
constexpr uintptr_t kKeyWake = 3;

struct Run { int job; int shard; u64 off; std::vector<int> ids; int moe = -1; bool host() const { return shard < 0; } };
struct Buf {
    u8* base = nullptr;            // alloc_pinned result (freed)
    u8* p = nullptr;               // sector-aligned start inside it
    int state = 0;                 // 0 free, 1 reading, 2 handed over (waiting for copies), 3 complete/held, 4 copied/held for keep
    Run run;
    u64 aligned = 0;               // file offset of p[0]
    bool io_done = false;
    plat::IoCompletion io_comp{};
    Timer t;
    double due = 0;                // IoDebug: seconds after issue before completion may be observed
};
struct Job { int pending = 0; int moe = -1; std::vector<u8> listed; };
}

struct ExpertReader::Impl {
    Checkpoint ck;
    size_t rec = 0;
    int run_records = 8, inflight = 2;
    size_t buf_bytes = 0;
    std::vector<plat::FileHandle> h;
    std::vector<u64> fsize;
    plat::AsyncIoQueue ioq{128, 1};
    std::vector<Buf> bufs;
    std::deque<Run> todo;
    std::map<int, Job> jobs;
    std::map<int, std::vector<ExpertLoc>> loc_cache;
    // observation clock
    Timer clock;
    double last_obs = 0, first_issue = -1, last_done = 0;
    int n_reading = 0;
    IoDebug dbg;
    u32 rng = 0x9E3779B9u;
    // host source: worker threads fill host runs record by record; remaining[b] = records of buffer b not filled yet
    HostSource hs;
    bool has_hs = false;
    std::unique_ptr<std::atomic<int>[]> remaining;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::pair<int, int>> tasks;     // (buffer, record index in its run)
    std::deque<std::pair<int, int>> keeps;     // the same for HostSource::keep, served when tasks is empty
    int n_keep = 0;                            // buffers in state 4
    bool quit = false;
    int n_host = 0;                            // host runs in flight

    void record_completion(const plat::IoCompletion& c) {
        if (c.user_key == kKeySsd && c.user_ptr) {
            Buf* b = static_cast<Buf*>(c.user_ptr);
            b->io_comp = c;
            b->io_done = true;
        }
    }

    void drain_io_nonblocking() {
        plat::IoCompletion c{};
        while (ioq.poll_completion(&c, 0)) {
            record_completion(c);
        }
    }

    void worker() {
        plat::unpin_current_thread();
        for (;;) {
            std::pair<int, int> t;
            bool keep;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || !tasks.empty() || !keeps.empty(); });
                keep = tasks.empty();
                std::deque<std::pair<int, int>>& q = keep ? keeps : tasks;
                if (q.empty()) return;
                t = q.front();
                q.pop_front();
            }
            Buf& b = bufs[(size_t)t.first];
            if (keep) hs.keep(b.run.moe, b.run.ids[(size_t)t.second], b.p + (b.run.off - b.aligned) + (size_t)t.second * rec);
            else hs.fill(b.run.moe, b.run.ids[(size_t)t.second], b.p + (size_t)t.second * rec);
            if (remaining[(size_t)t.first].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                ioq.post_user(kKeyHost, nullptr);
            }
        }
    }

    void wait_host(Buf& b) {
        const size_t i = (size_t)(&b - &bufs[0]);
        while (remaining[i].load(std::memory_order_acquire) != 0) plat::sleep_ms(1);
    }

    void wait_ssd_inflight() {
        for (;;) {
            bool any = false;
            for (const Buf& b : bufs) {
                if (b.state == 1 && !b.run.host() && !b.io_done) { any = true; break; }
            }
            if (!any) return;
            plat::IoCompletion c{};
            if (ioq.poll_completion(&c, 50)) record_completion(c);
        }
    }
};

ExpertReader::ExpertReader(const Checkpoint& ck, size_t rec_bytes, int n_buffers, int run_records, int inflight) : m_(new Impl) {
    Impl& m = *m_;
    m.ck = ck;
    m.rec = rec_bytes;
    if (n_buffers < 1 || run_records < 1 || inflight < 1) die("ExpertReader: n_buffers %d, run_records %d, inflight %d", n_buffers, run_records, inflight);
    if (!m.ioq.is_valid()) die("ExpertReader: failed to initialize async I/O queue");
    m.run_records = run_records;
    m.inflight = std::min(inflight, n_buffers);
    m.buf_bytes = ((size_t)run_records * rec_bytes + 2 * kSector + kSector - 1) & ~(size_t)(kSector - 1);
    for (int s = 0; s < ck.n_shards(); s++) {
        uint32_t err = 0;
        plat::FileHandle f = plat::open_file(
            ck.shard_path(s),
            plat::OPEN_READ | plat::OPEN_EXISTING | plat::OPEN_DIRECT | plat::OPEN_ASYNC | plat::OPEN_SHARE_WRITE,
            nullptr, &err);
        if (!f) die("ExpertReader: cannot open %s unbuffered (%s)", ck.shard_path(s).c_str(), plat::error_string(err).c_str());
        if (!m.ioq.bind_file(f, kKeySsd)) die("ExpertReader: cannot bind %s to async I/O queue", ck.shard_path(s).c_str());
        m.h.push_back(f);
        m.fsize.push_back(ck.shard_size(s));
    }
    m.bufs.resize((size_t)n_buffers);
    for (Buf& b : m.bufs) {
        b.base = (u8*)gpu::alloc_pinned(m.buf_bytes + kSector);
        b.p = (u8*)(((uintptr_t)b.base + kSector - 1) & ~(uintptr_t)(kSector - 1));
    }
    m.remaining.reset(new std::atomic<int>[(size_t)n_buffers]);
    for (int i = 0; i < n_buffers; i++) m.remaining[(size_t)i].store(0);
    m.clock.reset();
}

ExpertReader::~ExpertReader() {
    Impl& m = *m_;
    for (Buf& b : m.bufs) {
        if (b.state == 1 && b.run.host()) m.wait_host(b);
    }
    m.wait_ssd_inflight();
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.quit = true;
    }
    m.cv.notify_all();
    for (auto& t : m.workers) t.join();
    for (Buf& b : m.bufs) {
        if (b.base) gpu::free_pinned(b.base);
    }
    for (plat::FileHandle& f : m.h) plat::close_file(f);
    delete m_;
}

void ExpertReader::set_debug(const IoDebug& d) { m_->dbg = d; }

void ExpertReader::set_host_source(const HostSource& hs) {
    Impl& m = *m_;
    if (m.has_hs) die("ExpertReader::set_host_source: already set");
    if (!m.jobs.empty()) die("ExpertReader::set_host_source after add()");
    if (!hs.is_host || !hs.fill || hs.threads < 1 || hs.inflight < 1) die("ExpertReader::set_host_source: incomplete source");
    m.hs = hs;
    m.has_hs = true;
    for (int i = 0; i < hs.threads; i++) m.workers.emplace_back([&m] { m.worker(); });
}

int ExpertReader::cancel_all() {
    Impl& m = *m_;
    int dropped = 0;
    for (Run& r : m.todo) {
        Job& J = m.jobs[r.job];
        for (int e : r.ids) J.listed[(size_t)e] = 0;
        J.pending -= (int)r.ids.size();
        dropped += (int)r.ids.size();
    }
    m.todo.clear();
    st_.cancelled += (u64)dropped;
    return dropped;
}

size_t ExpertReader::pinned_bytes() const { return m_->bufs.size() * (m_->buf_bytes + kSector); }

const std::vector<ExpertLoc>& ExpertReader::locs(int moe_ord) {
    auto it = m_->loc_cache.find(moe_ord);
    if (it == m_->loc_cache.end()) {
        if (m_->ck.is_ncxmodel) {
            std::vector<ExpertLoc> dummy((size_t)m_->ck.cfg.n_experts);
            it = m_->loc_cache.emplace(moe_ord, std::move(dummy)).first;
        } else {
            it = m_->loc_cache.emplace(moe_ord, expert_locs(m_->ck, moe_ord)).first;
        }
    }
    return it->second;
}

void ExpertReader::add(int job, int moe_ord, const std::vector<int>& ids, const std::vector<int>& order) {
    Impl& m = *m_;
    const std::vector<ExpertLoc>& L = locs(moe_ord);
    Job& J = m.jobs[job];
    if (J.moe < 0) { J.moe = moe_ord; J.listed.assign(L.size(), 0); }
    if (J.moe != moe_ord) die("ExpertReader::add: job %d is MoE %d, not %d", job, J.moe, moe_ord);
    std::vector<int> v = ids;
    for (int e : v) if (e < 0 || e >= (int)L.size()) die("ExpertReader::add: expert %d out of range", e);
    std::vector<int> rk;
    if (!order.empty()) {
        if (order.size() != ids.size()) die("ExpertReader::add: %zu places for %zu experts", order.size(), ids.size());
        rk.assign(L.size(), 0);
        for (size_t i = 0; i < ids.size(); i++) rk[(size_t)ids[i]] = order[i];
    }
    std::sort(v.begin(), v.end(), [&](int a, int b) {
        if (!rk.empty() && rk[(size_t)a] != rk[(size_t)b]) return rk[(size_t)a] < rk[(size_t)b];
        return L[(size_t)a].shard != L[(size_t)b].shard ? L[(size_t)a].shard < L[(size_t)b].shard : L[(size_t)a].offset < L[(size_t)b].offset;
    });
    for (int e : v) {
        if (J.listed[(size_t)e]) die("ExpertReader::add: expert %d listed twice, or already queued for job %d", e, job);
        J.listed[(size_t)e] = 1;
    }
    size_t at = m.todo.size();
    while (at > 0 && m.todo[at - 1].job > job) at--;
    std::vector<Run> nr;
    if (m.has_hs) {
        std::vector<int> ssd;
        for (int e : v) {
            if (!m.hs.is_host(moe_ord, e)) { ssd.push_back(e); continue; }
            if (nr.empty() || (int)nr.back().ids.size() >= m.run_records) nr.push_back(Run{job, -1, 0, {}, moe_ord});
            nr.back().ids.push_back(e);
        }
        v.swap(ssd);
    }
    const size_t n_host_runs = nr.size();
    for (int e : v) {
        const ExpertLoc& l = L[(size_t)e];
        if (l.offset + m.rec > m.fsize[(size_t)l.shard]) die("ExpertReader: expert %d record leaves shard %d", e, l.shard);
        Run* r = nr.size() > n_host_runs ? &nr.back() : (n_host_runs == 0 && at > 0 && m.todo[at - 1].job == job ? &m.todo[at - 1] : nullptr);
        if (r && !r->host() && r->shard == l.shard && (int)r->ids.size() < m.run_records && r->off + (u64)r->ids.size() * m.rec == l.offset) { r->ids.push_back(e); continue; }
        nr.push_back(Run{job, l.shard, l.offset, {e}, moe_ord});
    }
    m.todo.insert(m.todo.begin() + (long long)at, std::make_move_iterator(nr.begin()), std::make_move_iterator(nr.end()));
    J.pending += (int)ids.size();
}

int ExpertReader::cancel(int job, const std::function<bool(int e)>& keep) {
    Impl& m = *m_;
    auto jt = m.jobs.find(job);
    if (jt == m.jobs.end()) return 0;
    int dropped = 0;
    std::deque<Run> out;
    for (Run& r : m.todo) {
        if (r.job != job) { out.push_back(std::move(r)); continue; }
        Run cur{r.job, r.shard, 0, {}, r.moe};
        for (size_t i = 0; i < r.ids.size(); i++) {
            const int e = r.ids[i];
            if (keep(e)) {
                if (cur.ids.empty() && !r.host()) cur.off = r.off + (u64)i * m.rec;
                cur.ids.push_back(e);
            } else {
                dropped++;
                jt->second.listed[(size_t)e] = 0;
                if (!cur.ids.empty()) { out.push_back(cur); cur.ids.clear(); }
            }
        }
        if (!cur.ids.empty()) out.push_back(std::move(cur));
    }
    m.todo.swap(out);
    jt->second.pending -= dropped;
    st_.cancelled += (u64)dropped;
    return dropped;
}

bool ExpertReader::queued(int job, int e) const {
    auto it = m_->jobs.find(job);
    return it != m_->jobs.end() && e >= 0 && e < (int)it->second.listed.size() && it->second.listed[(size_t)e];
}

int ExpertReader::pending(int job) const {
    auto it = m_->jobs.find(job);
    return it == m_->jobs.end() ? 0 : it->second.pending;
}

bool ExpertReader::service_jobs(const OnRecord& on_record, const Done& done, const Ready& ready) {
    Impl& m = *m_;
    m.drain_io_nonblocking();
    {
        const double now = m.clock.sec();
        if (m.n_reading > 0) st_.sec_inflight += now - m.last_obs;
        m.last_obs = now;
    }
    // 1. completed reads -> state 3 (complete) -> records handed over once their job may be staged (ready)
    for (Buf& b : m.bufs) {
        if (b.state == 1 && b.run.host()) {
            if (m.remaining[(size_t)(&b - &m.bufs[0])].load(std::memory_order_acquire) != 0) continue;
            st_.sec_host += b.t.sec();
            st_.host_records += b.run.ids.size();
            st_.host_runs++;
            m.n_host--;
            b.state = 3;
        } else if (b.state == 1) {
            if (!b.io_done) continue;
            if (b.due > 0 && b.t.sec() < b.due) continue;
            const plat::IoCompletion& c = b.io_comp;
            if (!c.ok && !c.eof) {
                die("ExpertReader: read of shard %d at %llu failed (%s)", b.run.shard,
                    (unsigned long long)b.aligned, plat::error_string(c.err).c_str());
            }
            const u64 need = b.run.off + (u64)b.run.ids.size() * m.rec - b.aligned;
            if ((u64)c.bytes < need) {
                die("ExpertReader: short read of shard %d at %llu: %u bytes, %llu needed",
                    b.run.shard, (unsigned long long)b.aligned, c.bytes, (unsigned long long)need);
            }
            st_.bytes += c.bytes;
            st_.sec_busy += b.t.sec();
            m.last_done = m.clock.sec();
            st_.records += b.run.ids.size();
            b.io_done = false;
            b.state = 3;
        }
        if (b.state != 3 || (ready && !ready(b.run.job))) continue;
        const u8* base = b.run.host() ? b.p : b.p + (b.run.off - b.aligned);
        for (size_t i = 0; i < b.run.ids.size(); i++) on_record(b.run.job, b.run.ids[i], base + i * m.rec);
        m.jobs[b.run.job].pending -= (int)b.run.ids.size();
        b.state = 2;
    }
    // 2. recycle buffers whose copies are done
    for (Buf& b : m.bufs) {
        if (b.state == 4 && m.remaining[(size_t)(&b - &m.bufs[0])].load(std::memory_order_acquire) == 0) { b.state = 0; m.n_keep--; }
        if (b.state != 2) continue;
        bool all = true;
        for (int e : b.run.ids) all = all && done(b.run.job, e);
        if (!all) continue;
        b.state = 0;
        if (!m.hs.want_keep || b.run.host()) continue;
        const size_t bi = (size_t)(&b - &m.bufs[0]);
        std::vector<std::pair<int, int>> k;
        for (size_t i = 0; i < b.run.ids.size(); i++) if (m.hs.want_keep(b.run.job, b.run.moe, b.run.ids[i])) k.push_back({(int)bi, (int)i});
        if (k.empty()) continue;
        if (m.n_keep >= m.hs.keep_buffers) { st_.not_kept += k.size(); continue; }
        st_.kept += k.size();
        m.remaining[bi].store((int)k.size(), std::memory_order_release);
        b.state = 4;
        m.n_keep++;
        { std::lock_guard<std::mutex> lk(m.mu); m.keeps.insert(m.keeps.end(), k.begin(), k.end()); }
        m.cv.notify_all();
    }
    // 3. issue SSD and host requests
    int n_reading = 0;
    for (Buf& b : m.bufs) n_reading += b.state == 1 && !b.run.host();
    size_t scan = 0;
    for (Buf& b : m.bufs) {
        if (b.state != 0) continue;
        while (scan < m.todo.size()) {
            if (m.todo[scan].job != m.todo[0].job) { scan = m.todo.size(); break; }
            const bool h = m.todo[scan].host();
            if (h ? m.n_host < m.hs.inflight : n_reading < m.inflight) break;
            scan++;
            if (n_reading >= m.inflight && (!m.has_hs || m.n_host >= m.hs.inflight)) { scan = m.todo.size(); break; }
        }
        if (scan >= m.todo.size()) break;
        b.run = std::move(m.todo[scan]);
        m.todo.erase(m.todo.begin() + (long long)scan);
        if (b.run.host()) {
            const size_t bi = (size_t)(&b - &m.bufs[0]);
            m.remaining[bi].store((int)b.run.ids.size(), std::memory_order_release);
            b.t.reset();
            b.due = 0;
            b.state = 1;
            m.n_host++;
            {
                std::lock_guard<std::mutex> lk(m.mu);
                for (size_t i = 0; i < b.run.ids.size(); i++) m.tasks.push_back({(int)bi, (int)i});
            }
            m.cv.notify_all();
            continue;
        }
        b.aligned = b.run.off & ~(kSector - 1);
        const u64 end = b.run.off + (u64)b.run.ids.size() * m.rec;
        u64 len = (end - b.aligned + kSector - 1) & ~(kSector - 1);
        if (len > m.buf_bytes) die("ExpertReader: request of %llu bytes exceeds the buffer", (unsigned long long)len);
        u64 at = b.aligned;
        b.due = 0;
        if (m.dbg.delay_ms > 0 || m.dbg.jitter_ms > 0) {
            m.rng = m.rng * 1664525u + 1013904223u;
            b.due = (m.dbg.delay_ms + (m.dbg.jitter_ms > 0 ? (int)((m.rng >> 8) % (u32)(m.dbg.jitter_ms + 1)) : 0)) * 1e-3;
        }
        if ((long long)st_.requests == m.dbg.fail_request) at += 1;
        if ((long long)st_.requests == m.dbg.short_request) {
            if (len > kSector) len -= kSector;
            else at = (m.fsize[(size_t)b.run.shard] + kSector - 1) & ~(kSector - 1);
        }
        b.io_done = false;
        b.t.reset();
        if (m.first_issue < 0) m.first_issue = m.clock.sec();
        plat::IoRequest req{};
        req.file = m.h[(size_t)b.run.shard];
        req.offset = at;
        req.buf = b.p;
        req.len = (uint32_t)len;
        req.user_key = kKeySsd;
        req.user_ptr = &b;
        req.is_write = false;
        if (!m.ioq.submit(req)) {
            die("ExpertReader: async read submit shard %d at %llu, %llu bytes failed",
                b.run.shard, (unsigned long long)b.aligned, (unsigned long long)len);
        }
        b.state = 1;
        st_.requests++;
        n_reading++;
    }
    m.n_reading = n_reading;
    if (m.first_issue >= 0) st_.sec_first_last = m.last_done - m.first_issue;
    return n_reading == 0 && m.n_host == 0 && m.todo.empty();
}

void ExpertReader::wait_any(int ms) {
    if (m_->dbg.delay_ms > 0 || m_->dbg.jitter_ms > 0) {
        plat::sleep_ms(1);
        return;
    }
    bool copying = false;
    for (const Buf& b : m_->bufs) copying = copying || b.state == 2;
    int eff_ms = copying ? std::min(ms, 1) : ms;
    plat::IoCompletion c{};
    if (m_->ioq.poll_completion(&c, eff_ms)) {
        m_->record_completion(c);
        m_->drain_io_nonblocking();
    }
}

void ExpertReader::wake() {
    m_->ioq.post_user(kKeyWake, nullptr);
}

// ---- single set (schedule 0): job 0
void ExpertReader::begin(int moe_ord, const std::vector<int>& ids) {
    Impl& m = *m_;
    int pend = 0;
    for (auto& j : m.jobs) pend += j.second.pending;
    if (pend != 0 || !m.todo.empty()) die("ExpertReader::begin: the previous set is not done (%d records pending)", pend);
    m.jobs.erase(0);
    add(0, moe_ord, ids);
}

bool ExpertReader::service(const std::function<void(int, const u8*)>& on_record, const std::function<bool(int)>& done) {
    service_jobs([&](int, int e, const u8* p) { on_record(e, p); }, [&](int, int e) { return done(e); });
    return pending(0) == 0 && m_->todo.empty();
}

double ExpertReader::drain(const std::function<void(int, const u8*)>& on_record, const std::function<bool(int)>& done) {
    Timer t;
    while (!service(on_record, done)) wait_any(2);
    return t.sec();
}

void ExpertReader::quiesce_jobs(const Done& done) {
    for (;;) {
        m_->drain_io_nonblocking();
        bool busy = false;
        for (Buf& b : m_->bufs) {
            if (b.state == 1 && b.run.host()) { m_->wait_host(b); die("ExpertReader::quiesce: a host run is still in flight"); }
            if (b.state == 1) { m_->wait_ssd_inflight(); die("ExpertReader::quiesce: a read is still in flight"); }
            if (b.state == 3) die("ExpertReader::quiesce: a completed request of job %d was never handed over", b.run.job);
            if (b.state == 2) {
                bool all = true;
                for (int e : b.run.ids) all = all && done(b.run.job, e);
                if (all) b.state = 0; else busy = true;
            }
        }
        if (!busy) return;
        plat::yield_thread();
    }
}
void ExpertReader::quiesce(const std::function<bool(int)>& done) { quiesce_jobs([&](int, int e) { return done(e); }); }

} // namespace nc::prefill
