// io_win32.cpp — Win32 direct-I/O + overlapped IOCP async I/O backend.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#if !defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0602
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#include "platform/io.h"  // before the Windows OPEN_EXISTING macro
#include <windows.h>

#include <algorithm>
#include <cstring>
#include <string>

namespace nc::plat {

namespace {

std::wstring utf8_to_wide(const std::string& utf8) {
    if (utf8.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), w.data(), n);
    for (wchar_t& c : w) {
        if (c == L'/') c = L'\\';
    }
    return w;
}

std::wstring widen_long_path(const std::string& utf8) {
    std::wstring w = utf8_to_wide(utf8);
    if (w.empty()) return w;
    if (w.size() >= 4 && w[0] == L'\\' && w[1] == L'\\' && (w[2] == L'?' || w[2] == L'.') && w[3] == L'\\') {
        return w;
    }
    DWORD need = GetFullPathNameW(w.c_str(), 0, nullptr, nullptr);
    if (need == 0) return w;
    std::wstring full(static_cast<size_t>(need), L'\0');
    DWORD got = GetFullPathNameW(w.c_str(), need, full.data(), nullptr);
    if (got == 0 || got >= need) return w;
    full.resize(static_cast<size_t>(got));
    if (full.size() < 248) return w.size() < 248 ? w : full;
    if (full.size() >= 2 && full[0] == L'\\' && full[1] == L'\\') return L"\\\\?\\UNC\\" + full.substr(2);
    return L"\\\\?\\" + full;
}

struct FileImpl {
    HANDLE handle = INVALID_HANDLE_VALUE;
    HANDLE handle_buf = INVALID_HANDLE_VALUE; // Companion buffered handle for unaligned OPEN_DIRECT fallback
    bool overlapped = false;
    uint32_t sector_size = 4096;
};

uint32_t query_sector_size_raw(HANDLE h) {
    if (h == INVALID_HANDLE_VALUE) return 4096u;
    FILE_STORAGE_INFO si{};
    if (!GetFileInformationByHandleEx(h, FileStorageInfo, &si, sizeof(si))) return 4096u;
    uint32_t s = std::max<uint32_t>(si.LogicalBytesPerSector, si.PhysicalBytesPerSectorForAtomicity);
    return (s == 0 || (s & (s - 1)) != 0) ? 4096u : s;
}

inline bool is_direct_aligned(uint64_t off, const void* buf, uint32_t len, uint32_t sector) {
    const uint64_t mask = static_cast<uint64_t>(sector) - 1ull;
    return ((off & mask) == 0) && ((len & mask) == 0) &&
           ((reinterpret_cast<uintptr_t>(buf) & static_cast<uintptr_t>(mask)) == 0);
}

HANDLE transfer_handle(FileImpl* file, uint64_t offset, const void* buffer, uint32_t len) {
    if (file->handle_buf != INVALID_HANDLE_VALUE &&
        !is_direct_aligned(offset, buffer, len, file->sector_size)) return file->handle_buf;
    return file->handle;
}

OpenError winerr_to_open_err(DWORD e) {
    switch (e) {
    case ERROR_SUCCESS: return OpenError::Ok;
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND: return OpenError::NotFound;
    case ERROR_SHARING_VIOLATION:
    case ERROR_LOCK_VIOLATION: return OpenError::Busy;
    default: return OpenError::Other;
    }
}

DWORD flags_to_access(uint32_t flags) {
    DWORD access = 0;
    if (flags & OPEN_READ) access |= GENERIC_READ;
    if (flags & OPEN_WRITE) access |= GENERIC_WRITE;
    if (access == 0) access = GENERIC_READ;
    return access;
}

DWORD flags_to_share(uint32_t flags) {
    if (flags & OPEN_EXCLUSIVE) return 0;
    DWORD share = FILE_SHARE_READ | FILE_SHARE_DELETE;
    if (flags & OPEN_SHARE_WRITE) share |= FILE_SHARE_WRITE;
    return share;
}

DWORD flags_to_disp(uint32_t flags) {
    if (flags & OPEN_CREATE_NEW) return CREATE_NEW;
    if (flags & OPEN_CREATE_ALWAYS) return CREATE_ALWAYS;
    return OPEN_EXISTING;
}

DWORD flags_to_winflags(uint32_t flags) {
    DWORD wf = FILE_ATTRIBUTE_NORMAL;
    if (flags & OPEN_DIRECT) wf |= FILE_FLAG_NO_BUFFERING;
    if (flags & OPEN_ASYNC) wf |= FILE_FLAG_OVERLAPPED;
    if (flags & OPEN_WRITE_THROUGH) wf |= FILE_FLAG_WRITE_THROUGH;
    if (flags & OPEN_SEQUENTIAL) wf |= FILE_FLAG_SEQUENTIAL_SCAN;
    if (flags & OPEN_TEMP_DELETE) wf |= FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE;
    return wf;
}

HANDLE open_companion_buffered(HANDLE orig, uint32_t flags, const std::wstring& path = {}) {
    uint32_t buf_flags = flags & ~(OPEN_DIRECT | OPEN_CREATE_NEW | OPEN_CREATE_ALWAYS | OPEN_TEMP_DELETE);
    DWORD share = flags_to_share(flags);
    // Companion handle is best-effort (fails cleanly if OPEN_EXCLUSIVE was requested)
    if (share == 0) return INVALID_HANDLE_VALUE;
    if (!path.empty()) {
        // Prefer reopening by path: ReOpenFile does not reliably preserve
        // FILE_FLAG_OVERLAPPED for the companion handle.
        HANDLE h = CreateFileW(path.c_str(), flags_to_access(buf_flags), share, nullptr, OPEN_EXISTING,
                               flags_to_winflags(buf_flags), nullptr);
        if (h != INVALID_HANDLE_VALUE) return h;
    }
    return ReOpenFile(orig, flags_to_access(buf_flags), share, flags_to_winflags(buf_flags));
}

} // namespace

FileHandle open_file(const std::string& path, uint32_t flags, OpenError* open_err, uint32_t* sys_err) {
    std::wstring wp = widen_long_path(path);
    HANDLE h = CreateFileW(wp.c_str(), flags_to_access(flags), flags_to_share(flags), nullptr,
                           flags_to_disp(flags), flags_to_winflags(flags), nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        if (open_err) *open_err = winerr_to_open_err(e);
        if (sys_err) *sys_err = static_cast<uint32_t>(e);
        return {};
    }
    if (open_err) *open_err = OpenError::Ok;
    if (sys_err) *sys_err = 0;
    auto* f = new FileImpl();
    f->handle = h;
    f->overlapped = (flags & OPEN_ASYNC) != 0;
    f->sector_size = query_sector_size_raw(h);
    if (flags & OPEN_DIRECT) {
        f->handle_buf = open_companion_buffered(h, flags, wp);
    }
    return FileHandle{f};
}

FileHandle reopen_file(FileHandle orig, uint32_t flags, uint32_t* sys_err) {
    auto* f = static_cast<FileImpl*>(orig.impl);
    if (!f || f->handle == INVALID_HANDLE_VALUE) {
        if (sys_err) *sys_err = ERROR_INVALID_HANDLE;
        return {};
    }
    HANDLE h = ReOpenFile(f->handle, flags_to_access(flags), flags_to_share(flags), flags_to_winflags(flags));
    if (h == INVALID_HANDLE_VALUE) {
        if (sys_err) *sys_err = static_cast<uint32_t>(GetLastError());
        return {};
    }
    if (sys_err) *sys_err = 0;
    auto* nf = new FileImpl();
    nf->handle = h;
    nf->overlapped = (flags & OPEN_ASYNC) != 0;
    nf->sector_size = query_sector_size_raw(h);
    if (flags & OPEN_DIRECT) {
        nf->handle_buf = open_companion_buffered(h, flags);
    }
    return FileHandle{nf};
}

void close_file(FileHandle& fh) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f) return;
    fh.impl = nullptr;
    if (f->handle_buf != INVALID_HANDLE_VALUE) CloseHandle(f->handle_buf);
    if (f->handle != INVALID_HANDLE_VALUE) CloseHandle(f->handle);
    delete f;
}

bool file_size(FileHandle fh, uint64_t* out_bytes) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->handle == INVALID_HANDLE_VALUE || !out_bytes) return false;
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(f->handle, &sz)) return false;
    *out_bytes = static_cast<uint64_t>(sz.QuadPart);
    return true;
}

bool set_file_size(FileHandle fh, uint64_t bytes) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->handle == INVALID_HANDLE_VALUE) return false;
    FILE_END_OF_FILE_INFO eof{};
    eof.EndOfFile.QuadPart = static_cast<LONGLONG>(bytes);
    return SetFileInformationByHandle(f->handle, FileEndOfFileInfo, &eof, sizeof(eof)) != 0;
}

bool set_io_priority_low(FileHandle fh) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->handle == INVALID_HANDLE_VALUE) return false;
    FILE_IO_PRIORITY_HINT_INFO pi{};
    pi.PriorityHint = IoPriorityHintLow;
    return SetFileInformationByHandle(f->handle, FileIoPriorityHintInfo, &pi, sizeof(pi)) != 0;
}

uint32_t storage_sector_size(FileHandle fh) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->handle == INVALID_HANDLE_VALUE) return 0;
    return f->sector_size ? f->sector_size : 4096u;
}

bool flush_file(FileHandle fh) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->handle == INVALID_HANDLE_VALUE) return false;
    return FlushFileBuffers(f->handle) != 0;
}

IoStatus pread_exact(FileHandle fh, uint64_t offset, void* dst, uint32_t len,
                     uint32_t* got, uint32_t* sys_err) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->handle == INVALID_HANDLE_VALUE) {
        if (got) *got = 0;
        if (sys_err) *sys_err = ERROR_INVALID_HANDLE;
        return IoStatus::Error;
    }
    const HANDLE h = transfer_handle(f, offset, dst, len);
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFull);
    ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    HANDLE ev = nullptr;
    if (f->overlapped) {
        ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ev) {
            if (got) *got = 0;
            if (sys_err) *sys_err = static_cast<uint32_t>(GetLastError());
            return IoStatus::Error;
        }
        // Low bit set prevents IOCP notification if handle is bound to a completion port
        ov.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(ev) | 1u);
    }
    DWORD n = 0;
    BOOL ok = ReadFile(h, dst, len, f->overlapped ? nullptr : &n, &ov);
    DWORD err = ok ? ERROR_SUCCESS : GetLastError();
    if (f->overlapped) {
        if (ok || err == ERROR_IO_PENDING) {
            ok = GetOverlappedResult(h, &ov, &n, TRUE);
            err = ok ? ERROR_SUCCESS : GetLastError();
        }
        CloseHandle(ev);
    }
    if (got) *got = static_cast<uint32_t>(n);
    if (sys_err) *sys_err = static_cast<uint32_t>(err);
    if (ok) return (n == 0 && len > 0) ? IoStatus::Eof : IoStatus::Ok;
    if (err == ERROR_HANDLE_EOF) return IoStatus::Eof;
    return IoStatus::Error;
}

IoStatus pwrite_exact(FileHandle fh, uint64_t offset, const void* src, uint32_t len,
                      uint32_t* written, uint32_t* sys_err) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->handle == INVALID_HANDLE_VALUE) {
        if (written) *written = 0;
        if (sys_err) *sys_err = ERROR_INVALID_HANDLE;
        return IoStatus::Error;
    }
    const HANDLE h = transfer_handle(f, offset, src, len);
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFull);
    ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    HANDLE ev = nullptr;
    if (f->overlapped) {
        ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ev) {
            if (written) *written = 0;
            if (sys_err) *sys_err = static_cast<uint32_t>(GetLastError());
            return IoStatus::Error;
        }
        ov.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(ev) | 1u);
    }
    DWORD n = 0;
    BOOL ok = WriteFile(h, src, len, f->overlapped ? nullptr : &n, &ov);
    DWORD err = ok ? ERROR_SUCCESS : GetLastError();
    if (f->overlapped) {
        if (ok || err == ERROR_IO_PENDING) {
            ok = GetOverlappedResult(h, &ov, &n, TRUE);
            err = ok ? ERROR_SUCCESS : GetLastError();
        }
        CloseHandle(ev);
    }
    if (written) *written = static_cast<uint32_t>(n);
    if (sys_err) *sys_err = static_cast<uint32_t>(err);
    return ok ? IoStatus::Ok : IoStatus::Error;
}

IoStatus read_sync(FileHandle fh, void* dst, uint32_t len, uint32_t* got, uint32_t* sys_err) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->handle == INVALID_HANDLE_VALUE) {
        if (got) *got = 0;
        if (sys_err) *sys_err = ERROR_INVALID_HANDLE;
        return IoStatus::Error;
    }
    DWORD n = 0;
    if (!ReadFile(f->handle, dst, len, &n, nullptr)) {
        DWORD e = GetLastError();
        if (got) *got = static_cast<uint32_t>(n);
        if (sys_err) *sys_err = static_cast<uint32_t>(e);
        return (e == ERROR_HANDLE_EOF) ? IoStatus::Eof : IoStatus::Error;
    }
    if (got) *got = static_cast<uint32_t>(n);
    if (sys_err) *sys_err = 0;
    return (n == 0 && len > 0) ? IoStatus::Eof : IoStatus::Ok;
}

IoStatus write_sync(FileHandle fh, const void* src, uint32_t len, uint32_t* written, uint32_t* sys_err) {
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->handle == INVALID_HANDLE_VALUE) {
        if (written) *written = 0;
        if (sys_err) *sys_err = ERROR_INVALID_HANDLE;
        return IoStatus::Error;
    }
    DWORD n = 0;
    if (!WriteFile(f->handle, src, len, &n, nullptr)) {
        DWORD e = GetLastError();
        if (written) *written = static_cast<uint32_t>(n);
        if (sys_err) *sys_err = static_cast<uint32_t>(e);
        return IoStatus::Error;
    }
    if (written) *written = static_cast<uint32_t>(n);
    if (sys_err) *sys_err = 0;
    return IoStatus::Ok;
}

// ------------------------------------------------------------------ AsyncIoQueue (Win32 IOCP)
struct AsyncIoQueue::Impl {
    struct WinOp {
        OVERLAPPED ov{};
        uintptr_t user_key = 0;
        void* user_ptr = nullptr;
        uint32_t len = 0;
        bool is_io = true;
    };

    HANDLE port = nullptr;

    explicit Impl(uint32_t concurrency) {
        port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, concurrency);
    }

    ~Impl() {
        if (port) CloseHandle(port);
    }
};

AsyncIoQueue::AsyncIoQueue(uint32_t /*queue_depth*/, uint32_t concurrency)
    : impl_(new Impl(concurrency)) {}

AsyncIoQueue::~AsyncIoQueue() {
    delete impl_;
}

bool AsyncIoQueue::is_valid() const { return impl_ && impl_->port != nullptr; }
bool AsyncIoQueue::using_uring() const { return false; }

bool AsyncIoQueue::bind_file(FileHandle fh, uintptr_t default_key) {
    if (!is_valid()) return false;
    auto* f = static_cast<FileImpl*>(fh.impl);
    if (!f || f->handle == INVALID_HANDLE_VALUE) return false;
    if (!f->overlapped || !CreateIoCompletionPort(f->handle, impl_->port, default_key, 0)) return false;
    return f->handle_buf == INVALID_HANDLE_VALUE ||
           CreateIoCompletionPort(f->handle_buf, impl_->port, default_key, 0) != nullptr;
}

bool AsyncIoQueue::submit(const IoRequest& req) {
    if (!is_valid()) return false;
    auto* f = static_cast<FileImpl*>(req.file.impl);
    if (!f || f->handle == INVALID_HANDLE_VALUE) return false;
    if (!f->overlapped) return false;
    if (req.len == 0) return post_user(req.user_key, req.user_ptr, 0);
    const HANDLE h = transfer_handle(f, req.offset, req.buf, req.len);
    auto* op = new Impl::WinOp();
    op->ov.Offset = static_cast<DWORD>(req.offset & 0xFFFFFFFFull);
    op->ov.OffsetHigh = static_cast<DWORD>(req.offset >> 32);
    op->user_key = req.user_key;
    op->user_ptr = req.user_ptr;
    op->len = req.len;
    op->is_io = true;
    BOOL ok = req.is_write
        ? WriteFile(h, req.buf, req.len, nullptr, &op->ov)
        : ReadFile(h, req.buf, req.len, nullptr, &op->ov);
    if (!ok) {
        DWORD e = GetLastError();
        // An immediate EOF posts no IOCP packet. Deliver it like a zero-byte
        // async read so every accepted request has exactly one completion.
        if (e == ERROR_HANDLE_EOF && !req.is_write &&
            PostQueuedCompletionStatus(impl_->port, 0, req.user_key, &op->ov)) return true;
        if (e != ERROR_IO_PENDING) {
            delete op;
            return false;
        }
    }
    return true;
}

size_t AsyncIoQueue::submit_batch(const IoRequest* reqs, size_t count) {
    if (!is_valid() || !reqs) return 0;
    size_t accepted = 0;
    for (size_t i = 0; i < count; ++i) {
        if (submit(reqs[i])) accepted++;
        else break;
    }
    return accepted;
}

bool AsyncIoQueue::post_user(uintptr_t user_key, void* user_ptr, uint32_t bytes) {
    if (!is_valid()) return false;
    auto* op = new Impl::WinOp();
    op->user_key = user_key;
    op->user_ptr = user_ptr;
    op->len = bytes;
    op->is_io = false;
    if (!PostQueuedCompletionStatus(impl_->port, bytes, static_cast<ULONG_PTR>(user_key), &op->ov)) {
        delete op;
        return false;
    }
    return true;
}

bool AsyncIoQueue::poll_completion(IoCompletion* out, int timeout_ms) {
    if (!is_valid() || !out) return false;
    DWORD bytes = 0;
    ULONG_PTR key = 0;
    LPOVERLAPPED pov = nullptr;
    DWORD ms = (timeout_ms < 0) ? INFINITE : static_cast<DWORD>(timeout_ms);
    BOOL ok = GetQueuedCompletionStatus(impl_->port, &bytes, &key, &pov, ms);
    if (!pov) return false;
    auto* op = reinterpret_cast<Impl::WinOp*>(pov);
    out->user_key = op->user_key;
    out->user_ptr = op->user_ptr;
    out->bytes = static_cast<uint32_t>(bytes);
    if (ok) {
        out->ok = !(op->is_io && bytes == 0 && op->len > 0);
        out->eof = (op->is_io && bytes == 0 && op->len > 0);
        out->err = 0;
    } else {
        DWORD e = GetLastError();
        out->ok = false;
        out->eof = (e == ERROR_HANDLE_EOF);
        out->err = static_cast<uint32_t>(e);
    }
    delete op;
    return true;
}

size_t AsyncIoQueue::drain_completions(IoCompletion* out, size_t max_count, int timeout_ms) {
    if (!out || max_count == 0) return 0;
    if (!poll_completion(&out[0], timeout_ms)) return 0;
    size_t n = 1;
    while (n < max_count && poll_completion(&out[n], 0)) {
        n++;
    }
    return n;
}

void set_rt_io_thread(bool /*enable*/) {}

} // namespace nc::plat
