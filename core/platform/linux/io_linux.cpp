// io_linux.cpp — Linux O_DIRECT + liburing batched async I/O backend.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "platform/io.h"
#include "platform/cpu.h"

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace nc::plat {

namespace {

std::string norm_path(const std::string& in) {
    std::string s = in;
    if (s.rfind("\\\\?\\", 0) == 0) s = s.substr(4);
    for (char& c : s) {
        if (c == '\\') c = '/';
    }
    while (s.size() > 1 && s[0] == '/' && s[1] == '/') s.erase(s.begin());
    return s;
}

struct FileImpl {
    int fd = -1;
    int fd_buf = -1; // buffered fallback fd when OPEN_DIRECT is active
    std::string path;
    uint32_t flags = 0;
    bool delete_on_close = false;
};

OpenError errno_to_open_err(int e) {
    switch (e) {
    case 0: return OpenError::Ok;
    case ENOENT:
    case ENOTDIR: return OpenError::NotFound;
    case ETXTBSY:
    case EAGAIN:
    case EBUSY: return OpenError::Busy;
    default: return OpenError::Other;
    }
}

int flags_to_posix(uint32_t flags) {
    int oflags = 0;
    if ((flags & OPEN_READ) && (flags & OPEN_WRITE)) oflags |= O_RDWR;
    else if (flags & OPEN_WRITE) oflags |= O_WRONLY;
    else oflags |= O_RDONLY;

    if (flags & OPEN_CREATE_NEW) oflags |= O_CREAT | O_EXCL;
    else if (flags & OPEN_CREATE_ALWAYS) oflags |= O_CREAT | O_TRUNC;
    if (flags & OPEN_WRITE_THROUGH) oflags |= O_DSYNC;
    return oflags;
}

ssize_t pread_loop(int fd, int fd_buf, void* buf, size_t len, uint64_t off, int* out_errno) {
    size_t total = 0;
    int cur = fd;
    while (total < len) {
        ssize_t r = ::pread(cur, static_cast<uint8_t*>(buf) + total, len - total, static_cast<off_t>(off + total));
        if (r < 0) {
            if (errno == EINTR) continue;
            if (errno == EINVAL && cur == fd && fd_buf >= 0) {
                cur = fd_buf;
                continue;
            }
            if (out_errno) *out_errno = errno;
            return -1;
        }
        if (r == 0) break;
        total += static_cast<size_t>(r);
    }
    if (out_errno) *out_errno = 0;
    return static_cast<ssize_t>(total);
}

ssize_t pwrite_loop(int fd, int fd_buf, const void* buf, size_t len, uint64_t off, int* out_errno) {
    size_t total = 0;
    int cur = fd;
    while (total < len) {
        ssize_t r = ::pwrite(cur, static_cast<const uint8_t*>(buf) + total, len - total, static_cast<off_t>(off + total));
        if (r < 0) {
            if (errno == EINTR) continue;
            if (errno == EINVAL && cur == fd && fd_buf >= 0) {
                cur = fd_buf;
                continue;
            }
            if (out_errno) *out_errno = errno;
            return -1;
        }
        if (r == 0) break;
        total += static_cast<size_t>(r);
    }
    if (out_errno) *out_errno = 0;
    return static_cast<ssize_t>(total);
}

void apply_rt_sched(pthread_t tid, bool enable) {
    struct sched_param sp{};
    if (enable) {
        sp.sched_priority = 10;
        (void)pthread_setschedparam(tid, SCHED_FIFO, &sp);
    } else {
        sp.sched_priority = 0;
        (void)pthread_setschedparam(tid, SCHED_OTHER, &sp);
    }
}

struct RtRegistry {
    std::mutex mu;
    bool rt_enabled = false;
    std::vector<pthread_t> reapers;
};

RtRegistry& rt_registry() {
    static RtRegistry reg;
    return reg;
}

} // namespace

FileHandle open_file(const std::string& path, uint32_t flags, OpenError* open_err, uint32_t* sys_err) {
    std::string p = norm_path(path);
    int oflags = flags_to_posix(flags);
    bool want_direct = (flags & OPEN_DIRECT) != 0;
    int fd = -1;
    int fd_buf = -1;
    if (want_direct) {
        fd = ::open(p.c_str(), oflags | O_DIRECT, 0644);
        if (fd < 0) {
            fd = ::open(p.c_str(), oflags, 0644);
        } else {
            int bflags = oflags & ~(O_CREAT | O_TRUNC | O_EXCL);
            fd_buf = ::open(p.c_str(), bflags, 0644);
        }
    } else {
        fd = ::open(p.c_str(), oflags, 0644);
    }
    if (fd < 0) {
        int e = errno;
        if (open_err) *open_err = errno_to_open_err(e);
        if (sys_err) *sys_err = static_cast<uint32_t>(e);
        return {};
    }
    if (open_err) *open_err = OpenError::Ok;
    if (sys_err) *sys_err = 0;
    auto* f = new FileImpl();
    f->fd = fd;
    f->fd_buf = fd_buf;
    f->path = std::move(p);
    f->flags = flags;
    f->delete_on_close = (flags & OPEN_TEMP_DELETE) != 0;
    return FileHandle{f};
}

FileHandle reopen_file(FileHandle orig, uint32_t flags, uint32_t* sys_err) {
    auto* f = static_cast<FileImpl*>(orig.impl);
    if (!f || f->path.empty()) {
        if (sys_err) *sys_err = EBADF;
        return {};
    }
    return open_file(f->path, flags | OPEN_EXISTING, nullptr, sys_err);
}

void close_file(FileHandle& fh) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f) return;
    fh.impl = nullptr;
    if (f->fd >= 0) ::close(f->fd);
    if (f->fd_buf >= 0) ::close(f->fd_buf);
    if (f->delete_on_close && !f->path.empty()) ::unlink(f->path.c_str());
    delete f;
}

bool file_size(FileHandle fh, uint64_t* out_bytes) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->fd < 0 || !out_bytes) return false;
    struct stat st{};
    if (::fstat(f->fd, &st) != 0) return false;
    *out_bytes = static_cast<uint64_t>(st.st_size);
    return true;
}

bool set_file_size(FileHandle fh, uint64_t bytes) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->fd < 0) return false;
    return ::ftruncate(f->fd, static_cast<off_t>(bytes)) == 0;
}

bool set_io_priority_low(FileHandle fh) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    return f && f->fd >= 0;
}

uint32_t storage_sector_size(FileHandle fh) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    return (f && f->fd >= 0) ? 4096u : 0u;
}

bool flush_file(FileHandle fh) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->fd < 0) return false;
    return ::fsync(f->fd) == 0;
}

IoStatus pread_exact(FileHandle fh, uint64_t offset, void* dst, uint32_t len,
                     uint32_t* got, uint32_t* sys_err) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->fd < 0) {
        if (got) *got = 0;
        if (sys_err) *sys_err = EBADF;
        return IoStatus::Error;
    }
    int err = 0;
    ssize_t n = pread_loop(f->fd, f->fd_buf, dst, len, offset, &err);
    if (n < 0) {
        if (got) *got = 0;
        if (sys_err) *sys_err = static_cast<uint32_t>(err);
        return IoStatus::Error;
    }
    if (got) *got = static_cast<uint32_t>(n);
    if (sys_err) *sys_err = 0;
    if (n == 0 && len > 0) return IoStatus::Eof;
    return IoStatus::Ok;
}

IoStatus pwrite_exact(FileHandle fh, uint64_t offset, const void* src, uint32_t len,
                      uint32_t* written, uint32_t* sys_err) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->fd < 0) {
        if (written) *written = 0;
        if (sys_err) *sys_err = EBADF;
        return IoStatus::Error;
    }
    int err = 0;
    ssize_t n = pwrite_loop(f->fd, f->fd_buf, src, len, offset, &err);
    if (n < 0) {
        if (written) *written = 0;
        if (sys_err) *sys_err = static_cast<uint32_t>(err);
        return IoStatus::Error;
    }
    if (written) *written = static_cast<uint32_t>(n);
    if (sys_err) *sys_err = 0;
    return IoStatus::Ok;
}

IoStatus read_sync(FileHandle fh, void* dst, uint32_t len, uint32_t* got, uint32_t* sys_err) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->fd < 0) {
        if (got) *got = 0;
        if (sys_err) *sys_err = EBADF;
        return IoStatus::Error;
    }
    ssize_t r;
    do {
        r = ::read(f->fd, dst, len);
    } while (r < 0 && errno == EINTR);
    if (r < 0) {
        if (got) *got = 0;
        if (sys_err) *sys_err = static_cast<uint32_t>(errno);
        return IoStatus::Error;
    }
    if (got) *got = static_cast<uint32_t>(r);
    if (sys_err) *sys_err = 0;
    if (r == 0 && len > 0) return IoStatus::Eof;
    return IoStatus::Ok;
}

IoStatus write_sync(FileHandle fh, const void* src, uint32_t len, uint32_t* written, uint32_t* sys_err) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->fd < 0) {
        if (written) *written = 0;
        if (sys_err) *sys_err = EBADF;
        return IoStatus::Error;
    }
    ssize_t r;
    do {
        r = ::write(f->fd, src, len);
    } while (r < 0 && errno == EINTR);
    if (r < 0) {
        if (written) *written = 0;
        if (sys_err) *sys_err = static_cast<uint32_t>(errno);
        return IoStatus::Error;
    }
    if (written) *written = static_cast<uint32_t>(r);
    if (sys_err) *sys_err = 0;
    return IoStatus::Ok;
}

// ------------------------------------------------------------------ AsyncIoQueue (Linux io_uring)
struct AsyncIoQueue::Impl {
    static constexpr unsigned kMaxChunk = 0x7ffff000u;
    static constexpr uintptr_t kShutdownTag = 1u;

    struct Op {
        int fd = -1;
        int fd_buf = -1;
        bool is_write = false;
        void* buf = nullptr;
        uint32_t len = 0;
        uint64_t off = 0;
        uint32_t done_bytes = 0;
        uintptr_t user_key = 0;
        void* user_ptr = nullptr;
        bool used_buf_fallback = false;
    };

    struct io_uring ring{};
    std::mutex sq_mu;
    bool ring_ok = false;
    bool valid = false;
    std::atomic<bool> stopping{false};

    std::thread reaper_thread;
    pthread_t reaper_tid{};
    bool reaper_registered = false;

    // Fallback thread pool when io_uring is blocked (e.g. seccomp container)
    std::mutex fb_mu;
    std::condition_variable fb_cv;
    std::deque<Op*> fb_q;
    std::vector<std::thread> fb_threads;

    // Completion queue (multi-consumer safe for Tiers worker pool)
    std::mutex cq_mu;
    std::condition_variable cq_cv;
    std::deque<IoCompletion> cq;

    explicit Impl(uint32_t queue_depth) {
        uint32_t depth = std::clamp(queue_depth, 16u, 4096u);
        // Unpin calling thread during ring init so kernel iou-wrk-* workers do not inherit single-core engine affinity
        cpu_set_t prev_set;
        CPU_ZERO(&prev_set);
        bool had_aff = (pthread_getaffinity_np(pthread_self(), sizeof(prev_set), &prev_set) == 0);
        unpin_current_thread();

        int rc = io_uring_queue_init(depth, &ring, 0);
        if (rc == 0) {
            cpu_set_t iowq_set;
            CPU_ZERO(&iowq_set);
            if (pthread_getaffinity_np(pthread_self(), sizeof(iowq_set), &iowq_set) == 0) {
                (void)io_uring_register_iowq_aff(&ring, sizeof(iowq_set), &iowq_set);
            }
            // Probe io_uring_enter via NOP SQE to catch seccomp/container filters early
            bool enter_ok = false;
            struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
            if (sqe) {
                io_uring_prep_nop(sqe);
                io_uring_sqe_set_data(sqe, nullptr);
                int sret = io_uring_submit_and_wait(&ring, 1);
                if (sret >= 0) {
                    struct io_uring_cqe* cqe = nullptr;
                    if (io_uring_peek_cqe(&ring, &cqe) == 0 && cqe) {
                        enter_ok = (cqe->res == 0);
                        io_uring_cqe_seen(&ring, cqe);
                    }
                }
            }
            if (enter_ok) {
                ring_ok = true;
                valid = true;
                reaper_thread = std::thread([this] {
                    unpin_current_thread();
                    reaper_loop();
                });
                if (had_aff) pthread_setaffinity_np(pthread_self(), sizeof(prev_set), &prev_set);
                return;
            }
            io_uring_queue_exit(&ring);
        }

        // Graceful fallback to pread/pwrite worker pool
        ring_ok = false;
        valid = true;
        constexpr int kFallbackThreads = 4;
        fb_threads.reserve(kFallbackThreads);
        for (int i = 0; i < kFallbackThreads; ++i) {
            fb_threads.emplace_back([this] {
                unpin_current_thread();
                fallback_loop();
            });
        }
        if (had_aff) pthread_setaffinity_np(pthread_self(), sizeof(prev_set), &prev_set);
    }

    ~Impl() {
        stopping.store(true, std::memory_order_release);
        if (ring_ok) {
            {
                std::lock_guard<std::mutex> lk(sq_mu);
                struct io_uring_sqe* sqe = get_sqe_locked();
                if (sqe) {
                    io_uring_prep_nop(sqe);
                    io_uring_sqe_set_data(sqe, reinterpret_cast<void*>(kShutdownTag));
                    (void)submit_flush_locked();
                }
            }
            if (reaper_thread.joinable()) reaper_thread.join();
            io_uring_queue_exit(&ring);
        } else {
            {
                std::lock_guard<std::mutex> lk(fb_mu);
            }
            fb_cv.notify_all();
            for (auto& t : fb_threads) {
                if (t.joinable()) t.join();
            }
            for (Op* op : fb_q) delete op;
            fb_q.clear();
        }
    }

    void push_completion(const IoCompletion& c) {
        {
            std::lock_guard<std::mutex> lk(cq_mu);
            cq.push_back(c);
        }
        cq_cv.notify_one();
    }

    void finish_op(Op* op, int fatal_err) {
        IoCompletion c{};
        c.user_key = op->user_key;
        c.user_ptr = op->user_ptr;
        c.bytes = op->done_bytes;
        if (fatal_err != 0) {
            c.ok = false;
            c.eof = false;
            c.err = static_cast<uint32_t>(fatal_err);
        } else if (op->done_bytes == 0 && op->len > 0) {
            c.ok = false;
            c.eof = true;
            c.err = 0;
        } else {
            c.ok = true;
            c.eof = false;
            c.err = 0;
        }
        delete op;
        push_completion(c);
    }

    static void prep_op(struct io_uring_sqe* sqe, Op* op) {
        int use_fd = op->used_buf_fallback ? op->fd_buf : op->fd;
        void* ptr = static_cast<uint8_t*>(op->buf) + op->done_bytes;
        unsigned rem = static_cast<unsigned>(std::min<uint32_t>(op->len - op->done_bytes, kMaxChunk));
        uint64_t off = op->off + op->done_bytes;
        if (op->is_write) io_uring_prep_write(sqe, use_fd, ptr, rem, off);
        else io_uring_prep_read(sqe, use_fd, ptr, rem, off);
        io_uring_sqe_set_data(sqe, op);
    }

    int submit_flush_locked() {
        int sret;
        while ((sret = io_uring_submit(&ring)) == -EINTR || sret == -EAGAIN || sret == -EBUSY) {
            sched_yield();
        }
        return sret;
    }

    struct io_uring_sqe* get_sqe_locked() {
        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (sqe) return sqe;
        if (submit_flush_locked() < 0) return nullptr;
        for (int retry = 0; !sqe && retry < 1000; ++retry) {
            sched_yield();
            if (submit_flush_locked() < 0) return nullptr;
            sqe = io_uring_get_sqe(&ring);
        }
        return sqe;
    }

    size_t submit_ops(Op* const* ops, size_t count) {
        if (count == 0) return 0;
        if (ring_ok) {
            std::lock_guard<std::mutex> lk(sq_mu);
            size_t accepted = 0;
            size_t pending_in_sq = 0;
            for (size_t i = 0; i < count; ++i) {
                Op* op = ops[i];
                if (op->len == 0) {
                    finish_op(op, 0);
                    accepted++;
                    continue;
                }
                struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                if (!sqe) {
                    if (pending_in_sq > 0) {
                        if (submit_flush_locked() < 0) {
                            // Fail remaining unsubmitted ops
                            for (size_t j = i; j < count; ++j) delete ops[j];
                            return accepted;
                        }
                        pending_in_sq = 0;
                    }
                    sqe = get_sqe_locked();
                    if (!sqe) {
                        for (size_t j = i; j < count; ++j) delete ops[j];
                        return accepted;
                    }
                }
                prep_op(sqe, op);
                pending_in_sq++;
                accepted++;
            }
            if (pending_in_sq > 0) {
                if (submit_flush_locked() < 0) {
                    // Submission failed
                    return 0;
                }
            }
            return accepted;
        }

        // Fallback pool
        size_t accepted = 0;
        {
            std::lock_guard<std::mutex> lk(fb_mu);
            for (size_t i = 0; i < count; ++i) {
                Op* op = ops[i];
                if (op->len == 0) {
                    finish_op(op, 0);
                } else {
                    fb_q.push_back(op);
                }
                accepted++;
            }
        }
        if (count == 1) fb_cv.notify_one();
        else fb_cv.notify_all();
        return accepted;
    }

    void submit_retry_batch(const std::vector<Op*>& ops) {
        if (ops.empty()) return;
        std::vector<Op*> failed;
        {
            std::lock_guard<std::mutex> lk(sq_mu);
            std::vector<Op*> queued;
            queued.reserve(ops.size());
            for (Op* op : ops) {
                struct io_uring_sqe* sqe = get_sqe_locked();
                if (!sqe) {
                    failed.push_back(op);
                    continue;
                }
                prep_op(sqe, op);
                queued.push_back(op);
            }
            if (!queued.empty() && submit_flush_locked() < 0) {
                for (Op* op : queued) failed.push_back(op);
            }
        }
        for (Op* op : failed) finish_op(op, EAGAIN);
    }

    void reaper_loop() {
        // Pin bounded CQE reaper to core 0 (spare OS core outside AVX-512 workers)
        {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(0, &set);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
            (void)pthread_setname_np(pthread_self(), "nc_uring_cqe");

            auto& reg = rt_registry();
            std::lock_guard<std::mutex> lk(reg.mu);
            reaper_tid = pthread_self();
            reaper_registered = true;
            reg.reapers.push_back(reaper_tid);
            if (reg.rt_enabled) apply_rt_sched(reaper_tid, true);
        }

        std::vector<Op*> retry_ops;
        retry_ops.reserve(64);
        bool done_shutdown = false;
        while (!done_shutdown) {
            struct io_uring_cqe* cqe = nullptr;
            int ret = io_uring_wait_cqe(&ring, &cqe);
            if (ret < 0) {
                if (ret == -EINTR || ret == -EAGAIN) continue;
                if (stopping.load(std::memory_order_acquire)) break;
                sched_yield();
                continue;
            }
            retry_ops.clear();
            unsigned head = 0;
            unsigned count = 0;
            io_uring_for_each_cqe(&ring, head, cqe) {
                count++;
                void* ud = io_uring_cqe_get_data(cqe);
                if (reinterpret_cast<uintptr_t>(ud) == kShutdownTag) {
                    done_shutdown = true;
                    continue;
                }
                auto* op = static_cast<Op*>(ud);
                if (!op) continue;
                int res = cqe->res;
                if (res == -EINVAL && !op->used_buf_fallback && op->fd_buf >= 0) {
                    op->used_buf_fallback = true;
                    retry_ops.push_back(op);
                } else if (res == -EINTR || res == -EAGAIN) {
                    retry_ops.push_back(op);
                } else if (res > 0) {
                    op->done_bytes += static_cast<uint32_t>(res);
                    if (op->done_bytes < op->len) {
                        retry_ops.push_back(op);
                    } else {
                        finish_op(op, 0);
                    }
                } else if (res == 0) {
                    finish_op(op, 0);
                } else {
                    finish_op(op, -res);
                }
            }
            io_uring_cq_advance(&ring, count);
            if (!retry_ops.empty()) submit_retry_batch(retry_ops);
        }

        if (reaper_registered) {
            auto& reg = rt_registry();
            std::lock_guard<std::mutex> lk(reg.mu);
            auto& v = reg.reapers;
            v.erase(std::remove(v.begin(), v.end(), reaper_tid), v.end());
            reaper_registered = false;
        }
    }

    void fallback_loop() {
        for (;;) {
            Op* op = nullptr;
            {
                std::unique_lock<std::mutex> lk(fb_mu);
                fb_cv.wait(lk, [this] { return !fb_q.empty() || stopping.load(std::memory_order_acquire); });
                if (fb_q.empty()) {
                    if (stopping.load(std::memory_order_acquire)) return;
                    continue;
                }
                op = fb_q.front();
                fb_q.pop_front();
            }
            int err_no = 0;
            ssize_t n = op->is_write
                ? pwrite_loop(op->fd, op->fd_buf, op->buf, op->len, op->off, &err_no)
                : pread_loop(op->fd, op->fd_buf, op->buf, op->len, op->off, &err_no);
            if (n >= 0) op->done_bytes = static_cast<uint32_t>(n);
            finish_op(op, n < 0 ? err_no : 0);
        }
    }
};

AsyncIoQueue::AsyncIoQueue(uint32_t queue_depth, uint32_t /*concurrency*/)
    : impl_(new Impl(queue_depth)) {}

AsyncIoQueue::~AsyncIoQueue() {
    delete impl_;
}

bool AsyncIoQueue::is_valid() const { return impl_ && impl_->valid; }
bool AsyncIoQueue::using_uring() const { return impl_ && impl_->ring_ok; }

bool AsyncIoQueue::bind_file(FileHandle fh, uintptr_t /*default_key*/) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    return impl_ && impl_->valid && f && f->fd >= 0;
}

bool AsyncIoQueue::submit(const IoRequest& req) {
    return submit_batch(&req, 1) == 1;
}

size_t AsyncIoQueue::submit_batch(const IoRequest* reqs, size_t count) {
    if (!impl_ || !impl_->valid || !reqs || count == 0) return 0;
    std::vector<Impl::Op*> ops;
    ops.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        auto* f = static_cast<FileImpl*>(reqs[i].file.impl);
        if (!f || f->fd < 0) {
            for (auto* op : ops) delete op;
            return 0;
        }
        auto* op = new Impl::Op();
        op->fd = f->fd;
        op->fd_buf = f->fd_buf;
        op->is_write = reqs[i].is_write;
        op->buf = reqs[i].buf;
        op->len = reqs[i].len;
        op->off = reqs[i].offset;
        op->user_key = reqs[i].user_key;
        op->user_ptr = reqs[i].user_ptr;
        ops.push_back(op);
    }
    return impl_->submit_ops(ops.data(), ops.size());
}

bool AsyncIoQueue::post_user(uintptr_t user_key, void* user_ptr, uint32_t bytes) {
    if (!impl_ || !impl_->valid) return false;
    IoCompletion c{};
    c.user_key = user_key;
    c.user_ptr = user_ptr;
    c.bytes = bytes;
    c.ok = true;
    c.eof = false;
    c.err = 0;
    impl_->push_completion(c);
    return true;
}

bool AsyncIoQueue::poll_completion(IoCompletion* out, int timeout_ms) {
    if (!impl_ || !impl_->valid || !out) return false;
    std::unique_lock<std::mutex> lk(impl_->cq_mu);
    if (impl_->cq.empty()) {
        if (timeout_ms == 0) return false;
        if (timeout_ms < 0) {
            impl_->cq_cv.wait(lk, [this] { return !impl_->cq.empty(); });
        } else {
            if (!impl_->cq_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                       [this] { return !impl_->cq.empty(); })) {
                return false;
            }
        }
    }
    *out = impl_->cq.front();
    impl_->cq.pop_front();
    return true;
}

size_t AsyncIoQueue::drain_completions(IoCompletion* out, size_t max_count, int timeout_ms) {
    if (!impl_ || !impl_->valid || !out || max_count == 0) return 0;
    std::unique_lock<std::mutex> lk(impl_->cq_mu);
    if (impl_->cq.empty()) {
        if (timeout_ms == 0) return 0;
        if (timeout_ms < 0) {
            impl_->cq_cv.wait(lk, [this] { return !impl_->cq.empty(); });
        } else {
            if (!impl_->cq_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                       [this] { return !impl_->cq.empty(); })) {
                return 0;
            }
        }
    }
    size_t n = 0;
    while (n < max_count && !impl_->cq.empty()) {
        out[n++] = impl_->cq.front();
        impl_->cq.pop_front();
    }
    return n;
}

void set_rt_io_thread(bool enable) {
    auto& reg = rt_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.rt_enabled = enable;
    for (pthread_t tid : reg.reapers) {
        apply_rt_sched(tid, enable);
    }
}

} // namespace nc::plat
