// io.h — Direct-I/O files, positional synchronous I/O, and batched async I/O queues.
// Linux backend: O_DIRECT + buffered fallback + liburing (batched SQE submit) + thread-pool fallback.
// Win32 backend: FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED + IOCP completion queue.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace nc::plat {

struct FileHandle {
    void* impl = nullptr;
    explicit operator bool() const { return impl != nullptr; }
    bool valid() const { return impl != nullptr; }
    bool operator==(const FileHandle& o) const { return impl == o.impl; }
    bool operator!=(const FileHandle& o) const { return impl != o.impl; }
};

enum OpenFlags : uint32_t {
    OPEN_READ          = 1u << 0,
    OPEN_WRITE         = 1u << 1,
    OPEN_CREATE_NEW    = 1u << 2,
    OPEN_CREATE_ALWAYS = 1u << 3,
    OPEN_EXISTING      = 1u << 4,
    OPEN_DIRECT        = 1u << 5,  // Bypass OS page cache (O_DIRECT / FILE_FLAG_NO_BUFFERING)
    OPEN_ASYNC         = 1u << 6,  // Async / overlapped I/O capable
    OPEN_WRITE_THROUGH = 1u << 7,  // Write-through durability hint
    OPEN_SEQUENTIAL    = 1u << 8,  // Sequential access hint
    OPEN_TEMP_DELETE   = 1u << 9,  // Delete file on close
    OPEN_SHARE_WRITE   = 1u << 10, // Allow concurrent writers (Win32)
    OPEN_EXCLUSIVE     = 1u << 11, // Disallow concurrent sharing (Win32)
};

enum class IoStatus : uint8_t {
    Ok = 0,
    Eof = 1,
    Error = 2,
};

enum class OpenError : uint8_t {
    Ok = 0,
    NotFound = 1,
    Busy = 2,
    Other = 3,
};

FileHandle open_file(const std::string& path, uint32_t flags,
                     OpenError* open_err = nullptr, uint32_t* sys_err = nullptr);
FileHandle reopen_file(FileHandle orig, uint32_t flags, uint32_t* sys_err = nullptr);
void close_file(FileHandle& fh);

bool file_size(FileHandle fh, uint64_t* out_bytes);
bool set_file_size(FileHandle fh, uint64_t bytes);
bool set_io_priority_low(FileHandle fh);
uint32_t storage_sector_size(FileHandle fh);
bool flush_file(FileHandle fh);

// Positional synchronous read/write (safe on both sync and OPEN_ASYNC|OPEN_DIRECT handles).
// Automatically handles short/interrupted reads and Linux O_DIRECT unaligned fallback.
IoStatus pread_exact(FileHandle fh, uint64_t offset, void* dst, uint32_t len,
                     uint32_t* got = nullptr, uint32_t* sys_err = nullptr);
IoStatus pwrite_exact(FileHandle fh, uint64_t offset, const void* src, uint32_t len,
                      uint32_t* written = nullptr, uint32_t* sys_err = nullptr);

// Stream-position synchronous read/write (for sequential non-overlapped files).
IoStatus read_sync(FileHandle fh, void* dst, uint32_t len,
                   uint32_t* got = nullptr, uint32_t* sys_err = nullptr);
IoStatus write_sync(FileHandle fh, const void* src, uint32_t len,
                    uint32_t* written = nullptr, uint32_t* sys_err = nullptr);

// ------------------------------------------------------------------ Async I/O Queue
struct IoRequest {
    FileHandle file{};
    uint64_t offset = 0;
    void* buf = nullptr;
    uint32_t len = 0;
    uintptr_t user_key = 0;
    void* user_ptr = nullptr;
    bool is_write = false;
};

struct IoCompletion {
    uintptr_t user_key = 0;
    void* user_ptr = nullptr;
    uint32_t bytes = 0;
    bool ok = false;
    bool eof = false;
    uint32_t err = 0;
};

class AsyncIoQueue {
  public:
    explicit AsyncIoQueue(uint32_t queue_depth = 512, uint32_t concurrency = 0);
    ~AsyncIoQueue();
    AsyncIoQueue(const AsyncIoQueue&) = delete;
    AsyncIoQueue& operator=(const AsyncIoQueue&) = delete;

    bool is_valid() const;
    bool using_uring() const;

    // Associates a file handle with this queue (required on Win32 IOCP; no-op on Linux io_uring).
    bool bind_file(FileHandle fh, uintptr_t default_key = 0);

    // Submit a single async read/write request.
    bool submit(const IoRequest& req);

    // Submit a batch of async read/write requests (single io_uring_submit syscall on Linux).
    // Returns number of requests accepted for execution (0..count).
    size_t submit_batch(const IoRequest* reqs, size_t count);

    // Post a synthetic completion packet (for worker thread wakeups / task dispatch / shutdown).
    bool post_user(uintptr_t user_key, void* user_ptr, uint32_t bytes = 0);

    // Wait for one completion. timeout_ms < 0: infinite; 0: non-blocking; > 0: milliseconds.
    // Returns true if a completion was dequeued into *out; false on timeout or invalid queue.
    bool poll_completion(IoCompletion* out, int timeout_ms);

    // Dequeue up to max_count completions (blocking up to timeout_ms for the first one).
    size_t drain_completions(IoCompletion* out, size_t max_count, int timeout_ms);

  private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Best-effort real-time scheduling (SCHED_FIFO prio 10 on Linux) for the bounded io_uring CQE reaper.
void set_rt_io_thread(bool enable);

} // namespace nc::plat
