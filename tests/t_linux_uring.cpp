// t_linux_uring.cpp — Native core/platform/ cross-platform OS handler verification test:
//   - Direct I/O + batched liburing AsyncIoQueue (Linux) / IOCP (Win32)
//   - Single & 16-piece batched multi-chunk reads (submit_batch + drain_completions)
//   - Unaligned O_DIRECT buffered fallback
//   - Hugepage vm_alloc + checked vm_lock
//   - Synthetic post_user wakeup packets, synchronous pread_exact/pwrite_exact
//   - Partial EOF and past-EOF handling
//   - Portable Event, random_bytes, and SHA-256
#include "platform/cpu.h"
#include "platform/fs.h"
#include "platform/io.h"
#include "platform/mem.h"
#include "platform/platform.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace plat = nc::plat;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const char* name, const char* detail = "") {
    if (ok) {
        g_pass++;
        printf("[PASS] %s%s%s\n", name, detail[0] ? " — " : "", detail);
    } else {
        g_fail++;
        printf("[FAIL] %s%s%s\n", name, detail[0] ? " — " : "", detail);
    }
}

static inline uint8_t pattern_byte(uint64_t off) {
    uint64_t x = off * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 30);
    x *= 0x94D049BB133111EBULL;
    x ^= (x >> 31);
    return static_cast<uint8_t>(x & 0xFFu);
}

static void fill_pattern(uint8_t* buf, uint64_t off, size_t len) {
    for (size_t i = 0; i < len; ++i) buf[i] = pattern_byte(off + i);
}

static bool verify_pattern(const uint8_t* buf, uint64_t off, size_t len, uint64_t* bad_off = nullptr) {
    for (size_t i = 0; i < len; ++i) {
        if (buf[i] != pattern_byte(off + i)) {
            if (bad_off) *bad_off = off + i;
            return false;
        }
    }
    return true;
}

static bool write_test_file(const std::string& path, size_t total_size) {
    plat::FileHandle fh = plat::open_file(path, plat::OPEN_WRITE | plat::OPEN_CREATE_ALWAYS);
    if (!fh) return false;
    const size_t chunk = 1u << 20;
    std::vector<uint8_t> buf(chunk);
    size_t written_total = 0;
    while (written_total < total_size) {
        size_t take = (total_size - written_total < chunk) ? (total_size - written_total) : chunk;
        fill_pattern(buf.data(), written_total, take);
        uint32_t wr = 0;
        if (plat::write_sync(fh, buf.data(), static_cast<uint32_t>(take), &wr) != plat::IoStatus::Ok || wr != take) {
            plat::close_file(fh);
            return false;
        }
        written_total += take;
    }
    plat::flush_file(fh);
    plat::close_file(fh);
    return true;
}

struct ReadPiece {
    uint64_t off = 0;
    uint32_t len = 0;
    uint8_t* buf = nullptr;
    int id = 0;
};

static double run_async_batch(plat::FileHandle fh, plat::AsyncIoQueue& q,
                              const std::vector<ReadPiece*>& pieces, const char* label) {
    std::vector<plat::IoRequest> reqs;
    reqs.reserve(pieces.size());
    for (ReadPiece* p : pieces) {
        plat::IoRequest r{};
        r.file = fh;
        r.offset = p->off;
        r.buf = p->buf;
        r.len = p->len;
        r.user_key = 0xC0DEULL;
        r.user_ptr = p;
        r.is_write = false;
        reqs.push_back(r);
    }

    auto t0 = std::chrono::steady_clock::now();
    size_t accepted = q.submit_batch(reqs.data(), reqs.size());
    if (accepted != reqs.size()) {
        char msg[128];
        snprintf(msg, sizeof(msg), "submit_batch accepted=%zu want=%zu", accepted, reqs.size());
        check(false, label, msg);
        return 0.0;
    }

    size_t total_bytes = 0;
    size_t done = 0;
    bool all_ok = true;
    char err_msg[256]{};
    std::vector<plat::IoCompletion> comps(pieces.size());
    while (done < pieces.size()) {
        size_t n = q.drain_completions(comps.data(), pieces.size() - done, 10000);
        if (n == 0) {
            all_ok = false;
            snprintf(err_msg, sizeof(err_msg), "drain_completions timeout at done=%zu/%zu", done, pieces.size());
            break;
        }
        for (size_t i = 0; i < n; ++i) {
            const auto& c = comps[i];
            auto* p = static_cast<ReadPiece*>(c.user_ptr);
            if (!c.ok || !p || c.bytes != p->len || c.user_key != 0xC0DEULL) {
                all_ok = false;
                snprintf(err_msg, sizeof(err_msg), "completion mismatch ok=%d bytes=%u want=%u key=%llu err=%u",
                         c.ok ? 1 : 0, c.bytes, p ? p->len : 0u,
                         static_cast<unsigned long long>(c.user_key), c.err);
                break;
            }
            uint64_t bad = 0;
            if (!verify_pattern(p->buf, p->off, p->len, &bad)) {
                all_ok = false;
                snprintf(err_msg, sizeof(err_msg), "data mismatch at off=%llu", static_cast<unsigned long long>(bad));
                break;
            }
            total_bytes += c.bytes;
            done++;
        }
        if (!all_ok) break;
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double mbs = sec > 0.0 ? (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) / sec : 0.0;

    char detail[128];
    snprintf(detail, sizeof(detail), "%zu bytes across %zu ops in %.2f ms (%.1f MiB/s)",
             total_bytes, pieces.size(), sec * 1000.0, mbs);
    check(all_ok, label, all_ok ? detail : err_msg);
    return mbs;
}

int main() {
#ifdef _WIN32
    const auto temp = plat::get_env("TEMP");
    const std::string dir = temp.empty() ? plat::current_dir() : temp;
#else
    const std::string dir = "/tmp";
#endif
    const std::string path = dir + "/chonk_uring_test_" + std::to_string(plat::current_process_id()) + ".bin";
    const size_t kBaseSize = 32u << 20; // 32 MiB

    // 1. Create 32 MiB deterministic test file
    bool created = write_test_file(path, kBaseSize);
    check(created, "create 32 MiB test file");
    if (!created) return 1;

    // 2. Open with OPEN_DIRECT | OPEN_ASYNC + AsyncIoQueue
    uint32_t sys_err = 0;
    plat::FileHandle fh = plat::open_file(path,
                                          plat::OPEN_READ | plat::OPEN_EXISTING | plat::OPEN_DIRECT | plat::OPEN_ASYNC,
                                          nullptr, &sys_err);
    check(fh.valid(), "open_file OPEN_DIRECT|OPEN_ASYNC");
    if (!fh) {
        plat::remove_file(path);
        return 1;
    }

    uint64_t fsz = 0;
    check(plat::file_size(fh, &fsz) && fsz == kBaseSize, "file_size matches 32 MiB");

    plat::AsyncIoQueue ioq(512);
    check(ioq.is_valid(), "AsyncIoQueue(512) valid", ioq.using_uring() ? "backend=io_uring" : "backend=fallback");
    check(ioq.bind_file(fh, 0xC0DEULL), "AsyncIoQueue::bind_file");

    // 3. Test aligned 4KB, 256KB, and 3.3MB (845 * 4096) O_DIRECT async reads
    auto test_single_aligned = [&](size_t off, uint32_t len, const char* name) {
        auto* buf = static_cast<uint8_t*>(plat::aligned_alloc(len, 4096));
        memset(buf, 0xAA, len);
        ReadPiece p{off, len, buf, 0};
        run_async_batch(fh, ioq, {&p}, name);
        plat::aligned_free(buf);
    };
    test_single_aligned(0, 4096, "aligned 4KB O_DIRECT async read");
    test_single_aligned(4096 * 123, 256 * 1024, "aligned 256KB O_DIRECT async read");
    test_single_aligned(4096 * 512, 845 * 4096, "aligned 3.3MB O_DIRECT async read");

    // 4. Test 16-piece batched multi-chunk submit_batch + drain_completions and measure throughput
    {
        constexpr int kPieces = 16;
        constexpr uint32_t kPieceLen = 2u << 20; // 16 * 2 MiB = 32 MiB
        auto* arena = static_cast<uint8_t*>(plat::aligned_alloc(kBaseSize, 4096));
        memset(arena, 0x55, kBaseSize);
        std::vector<ReadPiece> store(kPieces);
        std::vector<ReadPiece*> ptrs;
        std::vector<plat::IoRequest> reqs(kPieces);
        for (int i = 0; i < kPieces; ++i) {
            store[i] = ReadPiece{static_cast<uint64_t>(i) * kPieceLen, kPieceLen,
                                 arena + static_cast<size_t>(i) * kPieceLen, i};
            ptrs.push_back(&store[i]);
            reqs[i] = plat::IoRequest{fh, store[i].off, store[i].buf, store[i].len, 0xC0DEULL, &store[i], false};
        }

        // Warmup batch
        run_async_batch(fh, ioq, ptrs, "16-piece batched 32 MiB O_DIRECT read (warmup)");

        // 10 rounds (320 MiB total) via single submit_batch per round
        auto t0 = std::chrono::steady_clock::now();
        constexpr int kRounds = 10;
        bool ok_all = true;
        plat::IoCompletion comps[kPieces];
        for (int r = 0; r < kRounds && ok_all; ++r) {
            if (ioq.submit_batch(reqs.data(), kPieces) != kPieces) {
                ok_all = false;
                break;
            }
            int done = 0;
            while (done < kPieces) {
                size_t n = ioq.drain_completions(comps, static_cast<size_t>(kPieces - done), 10000);
                if (n == 0) {
                    ok_all = false;
                    break;
                }
                for (size_t i = 0; i < n; ++i) {
                    auto* p = static_cast<ReadPiece*>(comps[i].user_ptr);
                    if (!comps[i].ok || !p || comps[i].bytes != p->len) ok_all = false;
                    done++;
                }
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double total_mib = static_cast<double>(kRounds * kBaseSize) / (1024.0 * 1024.0);
        double mbs = sec > 0.0 ? total_mib / sec : 0.0;
        bool data_ok = verify_pattern(arena, 0, kBaseSize);
        char msg[128];
        snprintf(msg, sizeof(msg), "%.0f MiB in %.2f ms (%.1f MiB/s)", total_mib, sec * 1000.0, mbs);
        check(ok_all && data_ok, "16-piece batched 32 MiB x10 throughput", msg);
        plat::aligned_free(arena);
    }

    // 5. Test unaligned read fallback (fd_buf) via non-4K offset, length, and buffer address
    {
        std::vector<uint8_t> raw(10000 + 17, 0xCC);
        uint8_t* unaligned_buf = raw.data() + 13;
        const uint64_t unaligned_off = 12345;
        const uint32_t unaligned_len = 7777;
        ReadPiece p{unaligned_off, unaligned_len, unaligned_buf, 99};
        run_async_batch(fh, ioq, {&p}, "unaligned O_DIRECT async fallback via fd_buf");

        memset(unaligned_buf, 0xDD, unaligned_len);
        uint32_t got = 0;
        plat::IoStatus st = plat::pread_exact(fh, unaligned_off, unaligned_buf, unaligned_len, &got);
        check(st == plat::IoStatus::Ok && got == unaligned_len &&
              verify_pattern(unaligned_buf, unaligned_off, unaligned_len),
              "unaligned O_DIRECT pread_exact fallback");
    }

    // 6. A denied lock must be reported to the caller.
    {
        void* vm = plat::vm_alloc(32u << 20);
        check(vm != nullptr, "vm_alloc");
        if (vm) {
            uint32_t error = 0;
            bool locked = plat::vm_lock(vm, 4096, &error);
            check(locked ? !error : error != 0, "vm_lock reports OS status");
            if (locked) plat::vm_unlock(vm, 4096);
#ifdef __linux__
            error = 0;
            check(!plat::vm_lock(nullptr, 4096, &error) && error != 0, "invalid mlock fails");
#endif
            check(plat::vm_free(vm, 32u << 20), "vm_free 32 MiB");
        }
    }

    // 7. Test post_user synthetic wakeup packet + non-blocking poll_completion
    {
        int sentinel = 42;
        plat::IoCompletion c{};
        check(!ioq.poll_completion(&c, 0), "poll_completion(0) empty queue returns false");
        check(ioq.post_user(0xBEEFULL, &sentinel, 123), "post_user synthetic packet");
        check(ioq.poll_completion(&c, 1000) && c.ok && c.user_key == 0xBEEFULL &&
              c.user_ptr == &sentinel && c.bytes == 123,
              "poll_completion receives synthetic user packet");
    }

    // 8. Test synchronous pread_exact on aligned range + Event + SHA-256 + random_bytes
    {
        const uint32_t len = 256 * 1024;
        auto* buf = static_cast<uint8_t*>(plat::aligned_alloc(len, 4096));
        memset(buf, 0x33, len);
        uint32_t got = 0;
        plat::IoStatus st = plat::pread_exact(fh, 4096 * 17, buf, len, &got);
        check(st == plat::IoStatus::Ok && got == len && verify_pattern(buf, 4096 * 17, len),
              "pread_exact aligned 256KB on OPEN_DIRECT|OPEN_ASYNC handle");
        plat::aligned_free(buf);

        plat::Event ev(false, false);
        check(!ev.wait(0), "Event auto-reset unsignaled poll returns false");
        ev.signal();
        check(ev.wait(1000) && !ev.wait(0), "Event auto-reset signal -> wait -> resets");

        uint8_t digest[32]{};
        plat::sha256("abc", 3, digest);
        static const uint8_t kSha256Abc[32] = {
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
            0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad};
        check(memcmp(digest, kSha256Abc, 32) == 0, "plat::sha256(\"abc\") matches NIST vector");

        uint8_t rnd[32]{};
        bool rok = plat::random_bytes(rnd, sizeof(rnd));
        uint8_t or_all = 0;
        for (uint8_t b : rnd) or_all |= b;
        check(rok && or_all != 0, "plat::random_bytes returns non-zero entropy");
    }

    // 9. Test EOF partial read (last 4KB block extending past file end) and strictly past EOF
    {
        plat::close_file(fh);
        const size_t kPartialTail = 1337;
        const size_t kTailSize = kBaseSize + kPartialTail;
        check(write_test_file(path, kTailSize), "rewrite file with 1337-byte partial tail");

        plat::FileHandle fh2 = plat::open_file(path,
                                               plat::OPEN_READ | plat::OPEN_EXISTING | plat::OPEN_DIRECT | plat::OPEN_ASYNC);
        plat::AsyncIoQueue ioq2(64);
        ioq2.bind_file(fh2, 0xE0FULL);

        auto* buf = static_cast<uint8_t*>(plat::aligned_alloc(4096, 4096));
        memset(buf, 0x77, 4096);

        plat::IoRequest req{fh2, kBaseSize, buf, 4096, 0xE0FULL, buf, false};
        bool submitted = ioq2.submit(req);
        plat::IoCompletion c{};
        bool polled = ioq2.poll_completion(&c, 5000);
        bool pat_ok = c.ok && c.bytes == kPartialTail && verify_pattern(buf, kBaseSize, kPartialTail);
        char msg[128];
        snprintf(msg, sizeof(msg), "ok=%d bytes=%u want=%zu err=%u", c.ok ? 1 : 0, c.bytes, kPartialTail, c.err);
        check(submitted && polled && c.user_key == 0xE0FULL && pat_ok,
              "O_DIRECT EOF partial 4KB read (1337 bytes)", msg);

        // Read strictly past EOF returns ok=false, eof=true, bytes=0
        plat::IoRequest eof_req{fh2, kBaseSize + 4096, buf, 4096, 0xE0FULL, buf, false};
        submitted = ioq2.submit(eof_req);
        c = plat::IoCompletion{};
        polled = ioq2.poll_completion(&c, 5000);
        snprintf(msg, sizeof(msg), "ok=%d eof=%d bytes=%u err=%u", c.ok ? 1 : 0, c.eof ? 1 : 0, c.bytes, c.err);
        check(submitted && polled && !c.ok && c.eof && c.bytes == 0,
              "O_DIRECT read strictly past EOF returns eof=true", msg);

        plat::aligned_free(buf);
        plat::close_file(fh2);
    }

    plat::remove_file(path);
    printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
