// cpu_linux.cpp — Linux CPU topology, hybrid P-core detection, thread affinity, monotonic clock, errors.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "platform/cpu.h"
#include "platform/platform.h"

#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <fstream>
#include <map>
#include <string>

namespace nc::plat {

namespace {

std::atomic<uint64_t> g_initial_proc_mask{0};
std::atomic<uint64_t> g_engine_pin_mask{0};

// Logical CPUs of efficiency cores on hybrid Intel processors ("16-27"), 0 on homogeneous CPUs.
uint64_t efficiency_cpu_mask() {
    std::ifstream f("/sys/devices/cpu_atom/cpus");
    uint64_t mask = 0;
    for (int a = 0; f >> a;) {
        int b = a;
        if (f.peek() == '-') {
            f.get();
            f >> b;
        }
        for (int i = a; i <= b && i < 64; ++i) {
            if (i >= 0) mask |= (1ull << i);
        }
        if (f.peek() == ',') f.get();
    }
    return mask;
}

} // namespace

uint32_t last_error() {
    return static_cast<uint32_t>(errno);
}

std::string error_string(uint32_t err) {
    char buf[256] = {};
#if defined(_GNU_SOURCE) && defined(__GLIBC__)
    const char* s = ::strerror_r(static_cast<int>(err), buf, sizeof(buf));
    return s ? std::string(s) : ("errno " + std::to_string(err));
#else
    if (::strerror_r(static_cast<int>(err), buf, sizeof(buf)) == 0) return std::string(buf);
    return "errno " + std::to_string(err);
#endif
}

std::vector<CpuCoreInfo> query_cpu_cores() {
    long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 1;
    if (ncpu > 64) ncpu = 64;
    std::map<std::pair<int, int>, uint64_t> cores;
    for (int i = 0; i < static_cast<int>(ncpu); ++i) {
        int pkg = 0, cid = i;
        std::ifstream f1("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/physical_package_id");
        if (f1) f1 >> pkg;
        std::ifstream f2("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/core_id");
        if (f2) f2 >> cid;
        cores[{pkg, cid}] |= (1ull << i);
    }
    const uint64_t ecpus = efficiency_cpu_mask();
    std::vector<CpuCoreInfo> out;
    out.reserve(cores.size());
    for (const auto& [k, mask] : cores) {
        CpuCoreInfo info{};
        info.logical_mask = mask;
        info.efficiency_class = (ecpus && !(mask & ecpus)) ? 1u : 0u;
        out.push_back(info);
    }
    return out;
}

int physical_core_count() {
    long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) return 1;
    if (ncpu > 256) ncpu = 256;
    std::map<std::pair<int, int>, int> cores;
    for (int i = 0; i < static_cast<int>(ncpu); ++i) {
        int pkg = 0, cid = i;
        std::ifstream f1("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/physical_package_id");
        if (f1) f1 >> pkg;
        std::ifstream f2("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/core_id");
        if (f2) f2 >> cid;
        cores[{pkg, cid}]++;
    }
    return cores.empty() ? 1 : static_cast<int>(cores.size());
}

bool query_process_affinity(uint64_t* proc_mask, uint64_t* sys_mask) {
    cpu_set_t set;
    CPU_ZERO(&set);
    uint64_t pm = 0;
    if (::sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (int i = 0; i < 64; ++i) {
            if (CPU_ISSET(i, &set)) pm |= (1ull << i);
        }
    }
    long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    uint64_t sm = (n == 64) ? ~0ull : ((1ull << n) - 1ull);
    if (!pm) pm = sm;
    if (proc_mask) *proc_mask = pm;
    if (sys_mask) *sys_mask = sm;
    return true;
}

uint64_t set_current_thread_affinity(uint64_t mask) {
    if (!mask) return 0;
    cpu_set_t old_set;
    CPU_ZERO(&old_set);
    uint64_t old_mask = 0;
    if (::pthread_getaffinity_np(pthread_self(), sizeof(old_set), &old_set) == 0) {
        for (int i = 0; i < 64; ++i) {
            if (CPU_ISSET(i, &old_set)) old_mask |= (1ull << i);
        }
    }
    if (old_mask && (old_mask & (old_mask - 1)) != 0) {
        uint64_t expected = 0;
        g_initial_proc_mask.compare_exchange_strong(expected, old_mask, std::memory_order_relaxed);
    }
    if ((mask & (mask - 1)) == 0 && old_mask && (old_mask & (old_mask - 1)) != 0) {
        uint64_t expected = 0;
        g_engine_pin_mask.compare_exchange_strong(expected, mask, std::memory_order_relaxed);
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < 64; ++i) {
        if ((mask >> i) & 1ull) CPU_SET(i, &set);
    }
    (void)::pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    return old_mask ? old_mask : mask;
}

void unpin_current_thread() {
    uint64_t m = g_initial_proc_mask.load(std::memory_order_relaxed);
    if (!m) {
        uint64_t sysm = 0;
        query_process_affinity(&m, &sysm);
        if (!m || (m & (m - 1)) == 0) m = sysm;
    }
    // Keep CPU 0 free for OS/GPU IRQs and keep the engine's pinned core free for CUDA dispatch
    if (__builtin_popcountll(static_cast<unsigned long long>(m)) >= 4) {
        uint64_t filtered = m & ~1ull;
        uint64_t eng = g_engine_pin_mask.load(std::memory_order_relaxed);
        if (eng && __builtin_popcountll(static_cast<unsigned long long>(filtered & ~eng)) >= 2) {
            filtered &= ~eng;
        }
        if (filtered) m = filtered;
    }
    if (!m) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < 64; ++i) {
        if ((m >> i) & 1ull) CPU_SET(i, &set);
    }
    (void)::pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

void set_current_thread_low_priority() {
    (void)::setpriority(PRIO_PROCESS, 0, 5);
}

uint64_t current_thread_id() {
    return static_cast<uint64_t>(::syscall(SYS_gettid));
}

uint32_t current_process_id() {
    return static_cast<uint32_t>(::getpid());
}

double loadavg_1m() {
    double l1 = 0.0;
    std::ifstream f("/proc/loadavg");
    if (f) f >> l1;
    return l1;
}

int64_t monotonic_ns() {
    struct timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);
}

void sleep_ms(uint32_t ms) {
    if (ms == 0) {
        ::sched_yield();
    } else {
        struct timespec req{};
        req.tv_sec = static_cast<time_t>(ms / 1000u);
        req.tv_nsec = static_cast<long>((ms % 1000u) * 1000000u);
        ::nanosleep(&req, nullptr);
    }
}

void yield_thread() {
    ::sched_yield();
}

} // namespace nc::plat
