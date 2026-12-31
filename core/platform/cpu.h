// cpu.h — CPU topology, hybrid P-core detection, thread affinity/pinning, monotonic clock, sync primitives.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <vector>

namespace nc::plat {

struct CpuCoreInfo {
    uint64_t logical_mask = 0;   // Bitmask of logical CPUs belonging to this physical core (up to 64)
    uint8_t efficiency_class = 0; // Higher = higher performance (P-core > E-core on hybrid CPUs)
};

// Enumerate physical cores with logical CPU masks and hybrid efficiency classes.
std::vector<CpuCoreInfo> query_cpu_cores();
int physical_core_count();

// Process and thread CPU affinity masks (up to 64 logical CPUs).
bool query_process_affinity(uint64_t* proc_mask, uint64_t* sys_mask);
uint64_t set_current_thread_affinity(uint64_t mask);

// Unpin a background/worker thread from a single-core engine mask while keeping CPU 0 and the
// engine's pinned core free for OS/GPU IRQs and CUDA dispatch.
void unpin_current_thread();

void set_current_thread_low_priority();

uint64_t current_thread_id();
uint32_t current_process_id();

// 1-minute system load average (0.0 on platforms without loadavg).
double loadavg_1m();

// High-resolution monotonic clock.
int64_t monotonic_ns();
inline double monotonic_sec() { return static_cast<double>(monotonic_ns()) * 1e-9; }
inline double monotonic_ms() { return static_cast<double>(monotonic_ns()) * 1e-6; }

void sleep_ms(uint32_t ms);
void yield_thread();

// Lightweight portable Event (auto-reset or manual-reset).
class Event {
  public:
    explicit Event(bool manual_reset = false, bool initial_state = false)
        : manual_(manual_reset), signaled_(initial_state) {}
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    void signal() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            signaled_ = true;
        }
        if (manual_) cv_.notify_all();
        else cv_.notify_one();
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        signaled_ = false;
    }

    // timeout_ms < 0: infinite; 0: non-blocking poll; > 0: wait up to timeout_ms.
    bool wait(int timeout_ms = -1) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!signaled_) {
            if (timeout_ms == 0) return false;
            if (timeout_ms < 0) {
                cv_.wait(lk, [this] { return signaled_; });
            } else {
                if (!cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [this] { return signaled_; }))
                    return false;
            }
        }
        if (!manual_) signaled_ = false;
        return true;
    }

  private:
    std::mutex mu_;
    std::condition_variable cv_;
    bool manual_ = false;
    bool signaled_ = false;
};

// Lightweight portable counting semaphore.
class Semaphore {
  public:
    explicit Semaphore(int initial = 0) : count_(initial) {}
    Semaphore(const Semaphore&) = delete;
    Semaphore& operator=(const Semaphore&) = delete;

    void release(int n = 1) {
        if (n <= 0) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            count_ += n;
        }
        if (n == 1) cv_.notify_one();
        else cv_.notify_all();
    }

    void acquire() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return count_ > 0; });
        --count_;
    }

  private:
    std::mutex mu_;
    std::condition_variable cv_;
    int count_ = 0;
};

} // namespace nc::plat

// Compatibility symbol kept for minimal-diff merge boundary with handling/api/http_server.cpp.
inline void nc_platform_unpin_thread() { ::nc::plat::unpin_current_thread(); }
