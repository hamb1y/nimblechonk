// mem_linux.cpp — Linux virtual/hugepage/pinned/aligned memory and /proc RAM queries.
#include "platform/mem.h"

#include <errno.h>
#include <sys/mman.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>

namespace nc::plat {

namespace {
std::mutex g_vm_mu;
std::unordered_map<void*, size_t> g_vm_sizes;

// /proc/meminfo is host-wide even inside a systemd scope. Include the
// process's cgroup v2 ceiling when sizing experts and the prefill reader.
uint64_t usable_bytes(uint64_t host) {
    static const std::string dir = [] {
        std::ifstream groups("/proc/self/cgroup");
        std::string line;
        while (std::getline(groups, line))
            if (line.starts_with("0::/")) return "/sys/fs/cgroup" + line.substr(3) + "/";
        return std::string{};
    }();
    uint64_t limit, used;
    if (!dir.empty() && std::ifstream(dir + "memory.max") >> limit &&
        std::ifstream(dir + "memory.current") >> used)
        return std::min(host, limit > used ? limit - used : uint64_t{0});
    return host;
}
} // namespace

void* vm_alloc(size_t bytes, uint32_t* sys_err) {
    if (bytes == 0) bytes = 4096;
    const size_t aligned = (bytes + 4095ull) & ~4095ull;
    void* p = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        if (sys_err) *sys_err = static_cast<uint32_t>(errno);
        return nullptr;
    }
#ifdef MADV_HUGEPAGE
    if (aligned >= (2ull << 20)) (void)::madvise(p, aligned, MADV_HUGEPAGE);
#endif
    {
        std::lock_guard<std::mutex> lk(g_vm_mu);
        g_vm_sizes[p] = aligned;
    }
    if (sys_err) *sys_err = 0;
    return p;
}

bool vm_free(void* ptr, size_t bytes) {
    if (!ptr) return true;
    size_t sz = bytes;
    {
        std::lock_guard<std::mutex> lk(g_vm_mu);
        auto it = g_vm_sizes.find(ptr);
        if (it != g_vm_sizes.end()) {
            sz = it->second;
            g_vm_sizes.erase(it);
        }
    }
    if (sz == 0) return true;
    return ::munmap(ptr, sz) == 0;
}

bool vm_decommit(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return true;
    return ::madvise(ptr, bytes, MADV_DONTNEED) == 0;
}

bool vm_lock(void* ptr, size_t bytes, uint32_t* sys_err) {
    if (bytes && ::mlock(ptr, bytes) != 0) {
        if (sys_err) *sys_err = static_cast<uint32_t>(errno);
        return false;
    }
    if (sys_err) *sys_err = 0;
    return true;
}

void vm_unlock(void* ptr, size_t bytes) {
    if (ptr && bytes > 0) (void)::munlock(ptr, bytes);
}

void* aligned_alloc(size_t bytes, size_t align) {
    if (align < sizeof(void*)) align = sizeof(void*);
    void* p = nullptr;
    if (::posix_memalign(&p, align, bytes ? bytes : align) != 0) return nullptr;
    return p;
}

void aligned_free(void* ptr) {
    ::free(ptr);
}

WorkingSetState query_working_set() {
    return {};  // Linux has no adjustable Windows working-set quota.
}

bool set_working_set(size_t /*min_bytes*/, size_t /*max_bytes*/, uint32_t* sys_err) {
    if (sys_err) *sys_err = 0;
    return true;
}

bool query_system_memory(SystemMemory* out) {
    if (!out) return false;
    *out = SystemMemory{};
    uint64_t total_kb = 0, avail_kb = 0, swap_tot = 0, swap_free = 0;
    std::ifstream f("/proc/meminfo");
    if (!f) return false;
    std::string k, unit;
    uint64_t v = 0;
    while (f >> k >> v) {
        std::getline(f, unit);
        if (k == "MemTotal:") total_kb = v;
        else if (k == "MemAvailable:") avail_kb = v;
        else if (k == "SwapTotal:") swap_tot = v;
        else if (k == "SwapFree:") swap_free = v;
    }
    out->total_phys = total_kb * 1024ull;
    out->avail_phys = usable_bytes(avail_kb * 1024ull);
    out->total_commit = (total_kb + swap_tot) * 1024ull;
    out->avail_commit = (avail_kb + swap_free) * 1024ull;
    out->load_pct = total_kb ? static_cast<uint32_t>(100ull * (total_kb - avail_kb) / total_kb) : 0u;
    return true;
}

double mem_available_gib() {
    uint64_t avail_kb = 0;
    std::ifstream f("/proc/meminfo");
    std::string k, unit;
    uint64_t v = 0;
    while (f >> k >> v) {
        std::getline(f, unit);
        if (k == "MemAvailable:") {
            avail_kb = v;
            break;
        }
    }
    return static_cast<double>(usable_bytes(avail_kb * 1024ull)) / 1073741824.0;
}

bool query_process_memory(ProcessMemory* out) {
    if (!out) return false;
    *out = ProcessMemory{};
    uint64_t rss_kb = 0, peak_kb = 0;
    std::ifstream f("/proc/self/status");
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::sscanf(line.c_str() + 6, "%llu", reinterpret_cast<unsigned long long*>(&rss_kb));
        } else if (line.rfind("VmHWM:", 0) == 0) {
            std::sscanf(line.c_str() + 6, "%llu", reinterpret_cast<unsigned long long*>(&peak_kb));
        }
    }
    out->rss_bytes = rss_kb * 1024ull;
    out->peak_rss_bytes = peak_kb * 1024ull;
    out->commit_bytes = rss_kb * 1024ull;
    out->peak_commit_bytes = peak_kb * 1024ull;
    return true;
}

} // namespace nc::plat
